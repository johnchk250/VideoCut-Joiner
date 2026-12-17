from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from premium_state import ExportJobSnapshot
from video_engine import (
    FFmpegTools,
    MediaInfo,
    VideoEngineError,
    detect_black_ranges,
    detect_scene_changes,
    export_video,
    extract_preview_frame,
    extract_thumbnail_strip,
    extract_waveform_image,
    probe_media,
    scan_keyframes,
    step_frame_timestamp,
)


CACHE_DIR = Path.home() / ".videocut_joiner_premium" / "cache"


class _WorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(object)


class _Worker(QRunnable):
    def __init__(self, function: Callable[[], object]) -> None:
        super().__init__()
        self.function = function
        self.signals = _WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            result = self.function()
        except BaseException as exc:
            self.signals.failed.emit(exc)
        else:
            self.signals.finished.emit(result)


class JobController(QObject):
    sourceLoaded = Signal(int, object)
    sourceFailed = Signal(int, str)
    keyframesReady = Signal(int, object)
    analysisFailed = Signal(int, str)
    timelineAssetsReady = Signal(int, object)
    frameStepReady = Signal(int, float)
    previewFrameReady = Signal(int, str)
    suggestionsReady = Signal(int, object)
    exportProgress = Signal(float, str)
    exportFinished = Signal(object)
    exportFailed = Signal(str)
    exportStateChanged = Signal(bool)
    keywordScanProgress = Signal(int, float, str)
    keywordScanFinished = Signal(int, object)
    keywordScanFailed = Signal(int, str)
    batchItemProgress = Signal(int, int, int, float, str)
    batchItemFinished = Signal(int, int, object)
    batchFinished = Signal(int, object)
    batchFailed = Signal(int, str)
    batchStateChanged = Signal(bool)
    silenceCutProgress = Signal(int, float, str)
    silenceCutFinished = Signal(int, object)
    silenceCutFailed = Signal(int, str)

    def __init__(self, tools: FFmpegTools, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.tools = tools
        self.pool = QThreadPool.globalInstance()
        self._tokens: dict[str, int] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._export_active = False
        self._batch_active = False
        self._workers: set[_Worker] = set()

    def _next_token(self, kind: str) -> int:
        old = self._cancels.get(kind)
        if old:
            old.set()
        token = self._tokens.get(kind, 0) + 1
        self._tokens[kind] = token
        self._cancels[kind] = threading.Event()
        return token

    def _start(
        self,
        function: Callable[[], object],
        on_finished: Callable[[object], None],
        on_failed: Callable[[BaseException], None],
    ) -> None:
        worker = _Worker(function)
        self._workers.add(worker)

        def finished(result: object) -> None:
            try:
                on_finished(result)
            finally:
                self._workers.discard(worker)

        def failed(exc: BaseException) -> None:
            try:
                on_failed(exc)
            finally:
                self._workers.discard(worker)

        worker.signals.finished.connect(finished)
        worker.signals.failed.connect(failed)
        self.pool.start(worker)

    def load_source(self, path: str) -> int:
        token = self._next_token("source")
        cancel = self._cancels["source"]

        def work() -> MediaInfo:
            return probe_media(self.tools, path, cancel_event=cancel)

        def done(result: object) -> None:
            if token == self._tokens.get("source"):
                self.sourceLoaded.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("source") and "cancelled" not in str(exc).lower():
                self.sourceFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def analyze_keyframes(self, media: MediaInfo) -> int:
        token = self._next_token("keyframes")
        cancel = self._cancels["keyframes"]

        def work() -> list[float]:
            try:
                source_stat = Path(media.path).stat()
            except OSError:
                source_stat = None

            cache_path = None
            if source_stat is not None:
                identity = hashlib.sha256(media.path.casefold().encode("utf-8")).hexdigest()[:24]
                cache_path = CACHE_DIR / f"keyframes-{identity}.json"
                try:
                    if cache_path.exists():
                        payload = json.loads(cache_path.read_text(encoding="utf-8"))
                        if (
                            int(payload.get("size", -1)) == source_stat.st_size
                            and int(payload.get("mtime_ns", -1)) == source_stat.st_mtime_ns
                        ):
                            values = [float(value) for value in payload.get("keyframes", [])]
                            if values:
                                return values
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass

            values = scan_keyframes(self.tools, media, cancel_event=cancel)
            if cache_path is not None and source_stat is not None:
                try:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps({
                        "size": source_stat.st_size,
                        "mtime_ns": source_stat.st_mtime_ns,
                        "keyframes": values,
                    }), encoding="utf-8")
                except OSError:
                    pass
            return values

        def done(result: object) -> None:
            if token == self._tokens.get("keyframes"):
                self.keyframesReady.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("keyframes") and "cancelled" not in str(exc).lower():
                self.analysisFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    @staticmethod
    def _asset_key(media: MediaInfo, start: float, end: float, width: int) -> str:
        try:
            stat = Path(media.path).stat()
            identity = f"{media.path.casefold()}|{stat.st_size}|{stat.st_mtime_ns}"
        except OSError:
            identity = media.path.casefold()
        raw = f"{identity}|{start:.3f}|{end:.3f}|{width}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def request_timeline_assets(self, media: MediaInfo, start: float, end: float, width: int) -> int:
        token = self._next_token("timeline")
        cancel = self._cancels["timeline"]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = self._asset_key(media, start, end, width)
        strip = CACHE_DIR / f"thumb-{key}.jpg"
        try:
            stat = Path(media.path).stat()
            wf_raw = f"{media.path.casefold()}|{stat.st_size}|{stat.st_mtime_ns}"
        except OSError:
            wf_raw = media.path.casefold()
        waveform_key = hashlib.sha256(wf_raw.encode("utf-8")).hexdigest()[:24]
        waveform = CACHE_DIR / f"wave-{waveform_key}.png"

        def work() -> dict[str, str | bool]:
            if not strip.exists():
                count = max(6, min(18, width // 120 if width > 0 else 12))
                extract_thumbnail_strip(
                    self.tools, media.path, start, end, str(strip),
                    count=count, thumb_width=144, thumb_height=81,
                    cancel_event=cancel,
                )
            has_waveform = waveform.exists()
            if media.has_audio and not has_waveform:
                has_waveform = extract_waveform_image(
                    self.tools, media.path, str(waveform),
                    width=2000, height=180, cancel_event=cancel,
                )
            return {
                "thumbnail": str(strip) if strip.exists() else "",
                "waveform": str(waveform) if has_waveform else "",
                "start": start,
                "end": end,
            }

        def done(result: object) -> None:
            if token == self._tokens.get("timeline"):
                self.timelineAssetsReady.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("timeline") and "cancelled" not in str(exc).lower():
                self.analysisFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def request_frame_step(self, media: MediaInfo, position: float, direction: int) -> int:
        token = self._next_token("frame-step")
        cancel = self._cancels["frame-step"]

        def work() -> float:
            return step_frame_timestamp(self.tools, media, position, direction, cancel_event=cancel)

        def done(result: object) -> None:
            if token == self._tokens.get("frame-step"):
                self.frameStepReady.emit(token, float(result))

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("frame-step") and "cancelled" not in str(exc).lower():
                self.analysisFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def request_preview_frame(self, media: MediaInfo, position: float, width: int = 720, height: int = 405) -> int:
        token = self._next_token("preview-frame")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        destination = CACHE_DIR / f"preview-{token % 8}.png"

        def work() -> str:
            extract_preview_frame(
                self.tools, media.path, position, str(destination),
                width=max(160, width), height=max(90, height),
            )
            return str(destination)

        def done(result: object) -> None:
            if token == self._tokens.get("preview-frame"):
                self.previewFrameReady.emit(token, str(result))

        def failed(_exc: BaseException) -> None:
            pass

        self._start(work, done, failed)
        return token

    def analyze_suggestions(self, media: MediaInfo) -> int:
        token = self._next_token("suggestions")
        cancel = self._cancels["suggestions"]

        def work() -> dict:
            scenes = detect_scene_changes(self.tools, media, cancel_event=cancel)
            if cancel.is_set():
                raise VideoEngineError("Operation cancelled.")
            black = detect_black_ranges(self.tools, media, cancel_event=cancel)
            return {"scenes": scenes, "black_ranges": black}

        def done(result: object) -> None:
            if token == self._tokens.get("suggestions"):
                self.suggestionsReady.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("suggestions") and "cancelled" not in str(exc).lower():
                self.analysisFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def start_export(self, snapshot: ExportJobSnapshot) -> bool:
        if self._export_active:
            return False
        self._export_active = True
        self.exportStateChanged.emit(True)
        cancel = threading.Event()
        self._cancels["export"] = cancel

        def progress(value: float, message: str) -> None:
            self.exportProgress.emit(float(value), str(message))

        def work():
            return export_video(
                self.tools,
                snapshot.media,
                snapshot.retained_ranges,
                snapshot.output_path,
                requested_mode=snapshot.requested_mode,
                keyframes=snapshot.keyframes,
                progress=progress,
                cancel_event=cancel,
                hardware_preference=snapshot.hardware_preference,
                deep_validation=snapshot.deep_validation,
                join_transition=snapshot.join_transition,
                chapter_titles=snapshot.chapter_titles or None,
            )

        def done(result: object) -> None:
            self._export_active = False
            self.exportStateChanged.emit(False)
            self.exportFinished.emit(result)

        def failed(exc: BaseException) -> None:
            self._export_active = False
            self.exportStateChanged.emit(False)
            if "cancelled" in str(exc).lower():
                self.exportFailed.emit("Export cancelled")
            else:
                self.exportFailed.emit(str(exc))

        self._start(work, done, failed)
        return True

    def start_keyword_scan(
        self,
        video_path: str,
        settings: object,
        *,
        force_rescan: bool = False,
        media_info: object = None,
    ) -> int:
        token = self._next_token("keywords")
        cancel = self._cancels["keywords"]

        def progress(value: float, message: str) -> None:
            if token == self._tokens.get("keywords") and not cancel.is_set():
                self.keywordScanProgress.emit(token, float(value), str(message))

        def work():
            from auto_vcj import run_keyword_video_scan

            return run_keyword_video_scan(
                video_path=video_path,
                settings=settings,
                ffmpeg_exe=self.tools.ffmpeg,
                ffprobe_exe=self.tools.ffprobe,
                cancel=cancel,
                progress_cb=progress,
                save_project=False,
                force_rescan=force_rescan,
                media_info=media_info,
            )

        def done(result: object) -> None:
            if token == self._tokens.get("keywords") and not cancel.is_set():
                self.keywordScanFinished.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("keywords"):
                if isinstance(exc, InterruptedError) or "cancel" in str(exc).lower():
                    self.keywordScanFailed.emit(token, "Keyword scan cancelled")
                else:
                    self.keywordScanFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def cancel_keyword_scan(self) -> None:
        # Advance the token AND signal cancellation so stale signals from the
        # interrupted scan are immediately suppressed and a 2nd scan can start at once.
        self._next_token("keywords")

    def start_batch_keyword_export(
        self,
        video_paths: list[str],
        settings: object,
        *,
        output_dir: str = "",
        save_project: bool = True,
        export_trimmed_video: bool = True,
        export_mode: str = "Smart Auto",
        hardware_preference: str = "auto",
        deep_validation: bool = False,
        force_rescan: bool = False,
        join_transition: str = "clean",
    ) -> int:
        if self._batch_active or self._export_active:
            return 0
        self._batch_active = True
        self.batchStateChanged.emit(True)
        token = self._next_token("batch_keywords")
        cancel = self._cancels["batch_keywords"]

        def item_progress(item_idx: int, total: int, frac: float, message: str) -> None:
            if token == self._tokens.get("batch_keywords"):
                self.batchItemProgress.emit(token, int(item_idx), int(total), float(frac), str(message))

        def item_done(item_idx: int, item_result: object) -> None:
            if token == self._tokens.get("batch_keywords"):
                self.batchItemFinished.emit(token, int(item_idx), item_result)

        def work():
            from auto_vcj import run_batch_keyword_export

            return run_batch_keyword_export(
                video_paths=video_paths,
                settings=settings,
                tools=self.tools,
                output_dir=output_dir or None,
                save_project=save_project,
                export_trimmed_video=export_trimmed_video,
                export_mode=export_mode,
                hardware_preference=hardware_preference,
                deep_validation=deep_validation,
                force_rescan=force_rescan,
                join_transition=join_transition,
                cancel=cancel,
                item_progress_cb=item_progress,
                item_done_cb=item_done,
            )

        def done(result: object) -> None:
            self._batch_active = False
            self.batchStateChanged.emit(False)
            if token == self._tokens.get("batch_keywords"):
                self.batchFinished.emit(token, result)

        def failed(exc: BaseException) -> None:
            self._batch_active = False
            self.batchStateChanged.emit(False)
            if token == self._tokens.get("batch_keywords"):
                if isinstance(exc, InterruptedError) or "cancel" in str(exc).lower():
                    self.batchFailed.emit(token, "Batch processing cancelled")
                else:
                    self.batchFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def cancel_batch_keyword_export(self) -> None:
        cancel = self._cancels.get("batch_keywords")
        if cancel:
            cancel.set()

    def start_silence_cut(
        self,
        media: MediaInfo,
        *,
        min_silence_sec: float = 0.80,
        pad_sec: float = 0.25,
    ) -> int:
        token = self._next_token("silence_cut")
        cancel = self._cancels["silence_cut"]

        def progress(value: float, message: str) -> None:
            if token == self._tokens.get("silence_cut") and not cancel.is_set():
                self.silenceCutProgress.emit(token, float(value), str(message))

        def work():
            from keyword_scanner import detect_speech_ranges, preferred_english_audio_stream

            audio_idx = preferred_english_audio_stream(media)
            return detect_speech_ranges(
                Path(media.path),
                ffmpeg_exe=self.tools.ffmpeg,
                min_silence_sec=min_silence_sec,
                pad_sec=pad_sec,
                audio_stream_index=audio_idx,
                cancel=cancel,
                progress_cb=progress,
            )

        def done(result: object) -> None:
            if token == self._tokens.get("silence_cut") and not cancel.is_set():
                self.silenceCutFinished.emit(token, result)

        def failed(exc: BaseException) -> None:
            if token == self._tokens.get("silence_cut") and "cancel" not in str(exc).lower():
                self.silenceCutFailed.emit(token, str(exc))

        self._start(work, done, failed)
        return token

    def cancel_export(self) -> None:
        cancel = self._cancels.get("export")
        if cancel:
            cancel.set()

    def cancel_background(self) -> None:
        for kind, event in self._cancels.items():
            if kind != "export":
                event.set()

    @property
    def export_active(self) -> bool:
        return self._export_active

    @property
    def batch_active(self) -> bool:
        return self._batch_active
