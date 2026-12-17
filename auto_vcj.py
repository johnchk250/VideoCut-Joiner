#!/usr/bin/env python3
"""Batch & shared orchestration for Keyword Auto-Cut -> VideoCut Joiner (.vcj.json)."""
from __future__ import annotations

import argparse
from collections import deque
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    OfflineSpeechScanner,
    SubtitleSource,
    WordItem,
    compute_rms_envelope_from_wav,
    extract_subtitle_words,
    find_keyword_matches,
    get_asr_model_spec,
    is_audio_non_english,
    list_subtitle_sources,
    load_rms_envelope_cache,
    parse_queries,
    preferred_english_audio_stream,
)
from premium_state import EditDecisionList, ExportSettings, ProjectState
from sentence_segmenter import (
    OfflinePunctuator,
    SentenceClip,
    build_sentence_clips,
    merge_range_metadata,
    range_meta_key,
)
from video_engine import FFmpegTools, TimeRange, format_time, probe_media


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".wmv", ".flv"}

_SHARED_SCANNER = OfflineSpeechScanner()
_SHARED_PUNCTUATOR = OfflinePunctuator()


@dataclass(frozen=True)
class KeywordScanResult:
    source_path: str
    duration: float
    words_count: int
    raw_matches_count: int
    clips: tuple[SentenceClip, ...]
    from_cache: bool
    project_path: Optional[str] = None
    source_used: str = "speech"
    source_label: str = "Offline English Speech AI"
    keywords_searched: tuple[str, ...] = ()
    words: tuple[WordItem, ...] = ()
    rms_envelope: object = None


@dataclass(frozen=True)
class BatchVideoResult:
    source_path: str
    status: str  # "done" | "no_matches" | "failed" | "cancelled"
    clips_count: int = 0
    kept_duration: float = 0.0
    source_duration: float = 0.0
    project_path: Optional[str] = None
    output_video_path: Optional[str] = None
    message: str = ""
    words_count: int = 0


@dataclass(frozen=True)
class BatchJobSummary:
    results: tuple[BatchVideoResult, ...]
    cancelled: bool = False

    @property
    def done_count(self) -> int:
        return sum(1 for r in self.results if r.status == "done")

    @property
    def no_matches_count(self) -> int:
        return sum(1 for r in self.results if r.status == "no_matches")

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "failed")


def default_keyword_project_path(video_path: str | Path) -> Path:
    vp = Path(video_path)
    return vp.with_name(f"{vp.stem}_keywords.vcj.json")


def default_keyword_output_path(video_path: str | Path) -> Path:
    vp = Path(video_path)
    return vp.with_name(f"{vp.stem}_keywords_cut{vp.suffix or '.mp4'}")


def collect_video_paths(paths: Sequence[str | Path]) -> List[Path]:
    """Expand mixed files and folders into a deduplicated, ordered list of supported videos."""
    seen: set[str] = set()
    out: List[Path] = []
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        candidates: List[Path] = []
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                candidates.append(p)
        elif p.is_dir():
            candidates.extend(
                sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in VIDEO_EXTENSIONS)
            )
        for cand in candidates:
            resolved = cand.resolve()
            key = str(resolved).casefold()
            if key not in seen:
                seen.add(key)
                out.append(resolved)
    return out


def resolve_batch_output_paths(
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    used_stems: Optional[set[str]] = None,
) -> tuple[Path, Path]:
    """Return (project_path, output_video_path) for one batch item.

    When output_dir is blank/None, files are placed beside the source video.
    When output_dir is specified, both files go inside output_dir, disambiguating
    colliding basenames across different source folders automatically.
    """
    vp = Path(video_path).resolve()
    ext = vp.suffix or ".mp4"
    target_dir = Path(output_dir).expanduser().resolve() if (output_dir and str(output_dir).strip()) else vp.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    base_stem = vp.stem
    stem = base_stem
    if used_stems is not None:
        counter = 2
        while f"{str(target_dir).casefold()}|{stem.casefold()}" in used_stems:
            stem = f"{base_stem}_{counter}"
            counter += 1
        used_stems.add(f"{str(target_dir).casefold()}|{stem.casefold()}")

    proj_path = target_dir / f"{stem}_keywords.vcj.json"
    out_video_path = target_dir / f"{stem}_keywords_cut{ext}"
    if out_video_path.resolve() == vp:
        out_video_path = target_dir / f"{stem}_keywords_trimmed{ext}"
    return proj_path, out_video_path


def build_project_from_clips(
    video_path: str | Path,
    clips: Sequence[SentenceClip],
    duration: float,
    output_path: Optional[str | Path] = None,
    export_mode: str = "Smart Auto",
    join_transition: str = "clean",
) -> ProjectState:
    vp = str(Path(video_path).resolve())
    out = str(Path(output_path).resolve()) if output_path else str(default_keyword_output_path(video_path))
    ranges = [clip.time_range for clip in clips]
    edl = EditDecisionList(remove_marked=False).with_ranges(ranges, duration)
    meta = merge_range_metadata(edl.ranges, existing_meta=None, new_clips=clips)
    return ProjectState(
        source=vp,
        output=out,
        edl=edl,
        export=ExportSettings(
            mode=export_mode,
            hardware_preference="auto",
            deep_validation=False,
            join_transition=join_transition,
        ),
        position=edl.ranges[0].start if edl.ranges else 0.0,
        zoom_seconds=120.0,
        range_meta=meta,
    )


def _resolve_scan_source(
    video_path: Path,
    source_mode: str,
    media_info: object = None,
    ffprobe_exe: Optional[str] = None,
) -> tuple[str, Optional[SubtitleSource]]:
    mode = (source_mode or "auto").strip()
    subs = list_subtitle_sources(video_path, media_info=media_info, ffprobe_exe=ffprobe_exe)

    if mode.startswith(("sub:", "subfile:")):
        for s in subs:
            if s.spec == mode:
                return ("subtitles", s)
        if subs:
            return ("subtitles", subs[0])
        raise RuntimeError("The selected subtitle track is not available for this video.")

    if mode == "subtitles":
        if not subs:
            raise RuntimeError("No embedded text subtitles or sidecar .srt/.vtt files were found for this video.")
        return ("subtitles", subs[0])

    if mode == "auto":
        has_audio = getattr(media_info, "has_audio", True) if media_info is not None else True
        if not has_audio and subs:
            return ("subtitles", subs[0])
        if media_info is not None and is_audio_non_english(media_info):
            eng_sub = next((s for s in subs if s.is_english), None)
            if eng_sub is not None:
                return ("subtitles", eng_sub)

    return ("speech", None)


def run_keyword_video_scan(
    video_path: str | Path,
    settings: KeywordPresetSettings,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    scanner: Optional[OfflineSpeechScanner] = None,
    punctuator: Optional[OfflinePunctuator] = None,
    *,
    save_project: Optional[bool] = None,
    force_rescan: bool = False,
    media_info: object = None,
    ffprobe_exe: Optional[str] = None,
) -> KeywordScanResult:
    """Run full offline keyword scan + natural sentence segmentation + optional silence snapping."""
    if cancel and cancel.is_set():
        raise InterruptedError("Keyword scan cancelled.")

    vp = Path(video_path).resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    if not settings.keywords:
        raise ValueError("Enter at least one keyword to search for.")

    sc = scanner or _SHARED_SCANNER
    pu = punctuator or _SHARED_PUNCTUATOR
    duration_hint = float(getattr(media_info, "duration", 0.0) or 0.0) if media_info is not None else 0.0
    audio_stream_idx = preferred_english_audio_stream(media_info) if media_info is not None else None

    resolved_kind, sub_source = _resolve_scan_source(
        vp,
        settings.source_mode,
        media_info=media_info,
        ffprobe_exe=ffprobe_exe,
    )

    with tempfile.TemporaryDirectory(prefix="vcj_kw_scan_") as td:
        wav_path = Path(td) / "audio_16k.wav"
        from_cache = False

        if resolved_kind == "subtitles" and sub_source is not None:
            if progress_cb:
                progress_cb(0.20, f"Reading {sub_source.label}...")
            duration, words = extract_subtitle_words(
                vp,
                sub_source,
                ffmpeg_exe=ffmpeg_exe,
                cancel=cancel,
                duration_hint=duration_hint,
            )
            source_used = "subtitles"
            source_label = sub_source.label
            if progress_cb:
                progress_cb(0.75, f"Indexed {len(words):,} words from {sub_source.label}")
        else:
            asr_spec = get_asr_model_spec(settings.asr_model_tier)
            duration, words, from_cache = sc.transcribe_words(
                vp,
                ffmpeg_exe=ffmpeg_exe,
                include_punctuation=settings.use_punctuation,
                cancel=cancel,
                progress_cb=progress_cb,
                wav_dest=wav_path,
                force_rescan=force_rescan,
                audio_stream_index=audio_stream_idx,
                asr_tier=asr_spec.tier,
                hotwords=settings.keywords if asr_spec.supports_hotwords else None,
                hotword_boost=settings.hotword_boost,
                preprocess_audio=settings.preprocess_audio,
            )
            source_used = "speech"
            source_label = f"Offline Speech AI ({asr_spec.tier})"

        if duration_hint > 0:
            duration = duration_hint

        if cancel and cancel.is_set():
            raise InterruptedError("Keyword scan cancelled.")

        if progress_cb:
            progress_cb(0.84, "Matching keywords...")
        matches = find_keyword_matches(words, settings.keywords, smart=settings.smart_match)

        punct_fn: Optional[Callable[[str], Optional[str]]] = None
        if matches and settings.use_punctuation:
            if progress_cb:
                progress_cb(0.88, "Preparing sentence boundary analysis...")
            # Only load punctuation model if needed; reports download progress if not cached yet.
            def _punct_progress(frac: float, msg: str) -> None:
                if progress_cb:
                    progress_cb(0.88 + 0.04 * max(0.0, min(1.0, frac)), msg)

            def _restore(text: str) -> Optional[str]:
                return pu.restore(text, cancel=cancel, progress_cb=_punct_progress)

            punct_fn = _restore

        if matches and progress_cb:
            if settings.silence_snap_ms > 0:
                progress_cb(0.93, "Resolving sentence boundaries & snapping quiet edges...")
            else:
                progress_cb(0.93, "Resolving natural sentence boundaries...")

        has_audio = getattr(media_info, "has_audio", True) if media_info is not None else True
        snap_wav = wav_path if wav_path.exists() else None
        rms_env = None
        if has_audio:
            rms_env = load_rms_envelope_cache(
                vp,
                audio_stream_index=audio_stream_idx,
                preprocess_audio=settings.preprocess_audio,
            )
            if rms_env is None and snap_wav is not None:
                rms_env = compute_rms_envelope_from_wav(snap_wav)
        needs_audio_probe = settings.silence_snap_ms > 0 or getattr(settings, "after_effect_hold_sec", 0.0) > 0.0
        snap_video = vp if (rms_env is None and snap_wav is None and has_audio and needs_audio_probe) else None

        clips = build_sentence_clips(
            words=words,
            duration=duration,
            settings=settings,
            matches=matches,
            punctuate_fn=punct_fn,
            wav_path=snap_wav,
            video_path=snap_video,
            ffmpeg_exe=ffmpeg_exe,
            audio_stream_index=audio_stream_idx,
            cancel=cancel,
            rms_envelope=rms_env,
        )

        if cancel and cancel.is_set():
            raise InterruptedError("Keyword scan cancelled.")

        should_save = settings.auto_save_project if save_project is None else bool(save_project)
        saved_project: Optional[str] = None
        if clips and should_save:
            proj_path = default_keyword_project_path(vp)
            project = build_project_from_clips(vp, clips, duration)
            project.save(proj_path)
            saved_project = str(proj_path)

        if progress_cb:
            progress_cb(1.0, f"Found {len(clips)} sentence clip(s) from {len(matches)} match(es)")

        return KeywordScanResult(
            source_path=str(vp),
            duration=duration,
            words_count=len(words),
            raw_matches_count=len(matches),
            clips=tuple(clips),
            from_cache=from_cache,
            project_path=saved_project,
            source_used=source_used,
            source_label=source_label,
            keywords_searched=tuple(settings.keywords),
            words=tuple(words),
            rms_envelope=rms_env,
        )


@dataclass(frozen=True)
class _PreparedBatchExport:
    idx: int
    video_path: Path
    media: object
    clips: tuple[SentenceClip, ...]
    duration: float
    words_count: int
    proj_path: Path
    out_video_path: Path


def run_batch_keyword_export(
    video_paths: Sequence[str | Path],
    settings: KeywordPresetSettings,
    tools: Optional[FFmpegTools] = None,
    *,
    output_dir: Optional[str | Path] = None,
    save_project: bool = True,
    export_trimmed_video: bool = True,
    export_mode: str = "Smart Auto",
    hardware_preference: str = "auto",
    deep_validation: bool = False,
    force_rescan: bool = False,
    join_transition: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    scanner: Optional[OfflineSpeechScanner] = None,
    punctuator: Optional[OfflinePunctuator] = None,
    item_progress_cb: Optional[Callable[[int, int, float, str], None]] = None,
    item_done_cb: Optional[Callable[[int, BatchVideoResult], None]] = None,
    pipeline_prefetch: int = 2,
) -> BatchJobSummary:
    """Process multiple videos: scan keywords, save .vcj.json, and export trimmed video.

    When exporting trimmed videos across multiple files (and ``pipeline_prefetch > 0``),
    speech/keyword scanning runs in a pipelined producer-consumer loop alongside video
    export so the next video's speech is analyzed while the current video exports.

    Videos with zero keyword matches are skipped (no project file or video export created)
    and recorded with status='no_matches'. Returned summary results always preserve input order.
    """
    from video_engine import export_video, scan_keyframes

    if not settings.keywords:
        raise ValueError("Enter at least one keyword to search for.")
    if not save_project and not export_trimmed_video:
        raise ValueError("Select at least one output: timestamp project (.vcj.json) or trimmed video export.")

    resolved_tools = tools or FFmpegTools.resolve(Path(__file__).resolve().parent)
    videos = collect_video_paths(video_paths)
    if not videos:
        raise ValueError("Add at least one supported video file to the batch queue.")

    used_stems: set[str] = set()
    total = len(videos)
    eff_transition = join_transition if join_transition is not None else getattr(settings, "join_transition", "clean")
    results: List[Optional[BatchVideoResult]] = [None] * total
    was_cancelled = False

    cond = threading.Condition()
    cb_lock = threading.Lock()
    ready_queue: deque[_PreparedBatchExport] = deque()
    scan_done = False

    def _is_cancelled() -> bool:
        return bool(cancel is not None and cancel.is_set())

    def _is_cancel_exc(exc: BaseException) -> bool:
        return isinstance(exc, InterruptedError) or _is_cancelled() or ("cancel" in str(exc).lower())

    def _emit_progress(item_idx: int, frac: float, msg: str) -> None:
        if item_progress_cb:
            clamped = max(0.0, min(1.0, float(frac)))
            with cb_lock:
                item_progress_cb(item_idx, total, clamped, msg)

    def _finish_item(item_idx: int, res_item: BatchVideoResult) -> None:
        nonlocal was_cancelled
        with cond:
            results[item_idx] = res_item
            if res_item.status == "cancelled":
                was_cancelled = True
        if item_done_cb:
            with cb_lock:
                item_done_cb(item_idx, res_item)

    def _scan_one_video(idx: int, vp: Path) -> Optional[_PreparedBatchExport]:
        if _is_cancelled():
            _finish_item(idx, BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled"))
            return None
        try:
            _emit_progress(idx, 0.02, f"Probing {vp.name}...")
            media = probe_media(resolved_tools, str(vp), cancel_event=cancel)

            scan_span = 0.50 if export_trimmed_video else 0.85

            def _scan_prog(frac: float, msg: str) -> None:
                _emit_progress(idx, 0.05 + scan_span * max(0.0, min(1.0, frac)), msg)

            scan_res = run_keyword_video_scan(
                vp,
                settings,
                ffmpeg_exe=resolved_tools.ffmpeg,
                ffprobe_exe=resolved_tools.ffprobe,
                cancel=cancel,
                progress_cb=_scan_prog,
                scanner=scanner,
                punctuator=punctuator,
                save_project=False,
                force_rescan=force_rescan,
                media_info=media,
            )

            if not scan_res.clips:
                res_item = BatchVideoResult(
                    source_path=str(vp),
                    status="no_matches",
                    clips_count=0,
                    kept_duration=0.0,
                    source_duration=scan_res.duration,
                    message=f"No matches ({scan_res.words_count:,} words via {scan_res.source_label})",
                    words_count=scan_res.words_count,
                )
                _emit_progress(idx, 1.0, f"No matches in {vp.name}")
                _finish_item(idx, res_item)
                return None

            proj_path, out_video_path = resolve_batch_output_paths(
                vp,
                output_dir=output_dir,
                used_stems=used_stems,
            )
            return _PreparedBatchExport(
                idx=idx,
                video_path=vp,
                media=media,
                clips=scan_res.clips,
                duration=scan_res.duration,
                words_count=scan_res.words_count,
                proj_path=proj_path,
                out_video_path=out_video_path,
            )
        except BaseException as exc:
            if _is_cancel_exc(exc):
                res_item = BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled")
            else:
                res_item = BatchVideoResult(
                    source_path=str(vp),
                    status="failed",
                    message=str(exc) or exc.__class__.__name__,
                )
            _finish_item(idx, res_item)
            return None

    def _execute_export_stage(item: _PreparedBatchExport) -> None:
        idx = item.idx
        vp = item.video_path
        if _is_cancelled():
            _finish_item(idx, BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled"))
            return
        try:
            saved_proj_str: Optional[str] = None
            if save_project:
                _emit_progress(
                    idx,
                    0.57 if export_trimmed_video else 0.94,
                    f"Saving timestamp project {item.proj_path.name}...",
                )
                project = build_project_from_clips(
                    vp,
                    item.clips,
                    item.duration,
                    output_path=item.out_video_path,
                    export_mode=export_mode,
                    join_transition=eff_transition,
                )
                project.save(item.proj_path)
                saved_proj_str = str(item.proj_path)

            saved_video_str: Optional[str] = None
            done_msg = f"Saved project ({len(item.clips)} clip(s))"
            done_name = item.proj_path.name

            if export_trimmed_video:
                keyframes: Optional[List[float]] = None
                if export_mode != "Accurate Same-Format":
                    _emit_progress(idx, 0.60, f"Scanning keyframes for {vp.name}...")
                    keyframes = scan_keyframes(resolved_tools, item.media, cancel_event=cancel)

                def _export_prog(frac: float, msg: str) -> None:
                    _emit_progress(idx, 0.65 + 0.35 * max(0.0, min(1.0, frac)), msg)

                _emit_progress(idx, 0.65, f"Exporting {item.out_video_path.name}...")
                chapter_titles = [
                    f"{', '.join(c.keywords)}: {c.sentence_text[:60]}" if c.keywords else f"Clip {i}"
                    for i, c in enumerate(item.clips, 1)
                ]
                export_res = export_video(
                    resolved_tools,
                    item.media,
                    [c.time_range for c in item.clips],
                    str(item.out_video_path),
                    requested_mode=export_mode,
                    keyframes=keyframes,
                    progress=_export_prog,
                    cancel_event=cancel,
                    hardware_preference=hardware_preference,
                    deep_validation=deep_validation,
                    join_transition=eff_transition,
                    chapter_titles=chapter_titles,
                )
                saved_video_str = str(item.out_video_path)
                done_msg = f"Exported via {export_res.used_mode} ({len(item.clips)} clip(s))"
                done_name = item.out_video_path.name

            kept_dur = sum(c.duration for c in item.clips)
            res_item = BatchVideoResult(
                source_path=str(vp),
                status="done",
                clips_count=len(item.clips),
                kept_duration=round(kept_dur, 3),
                source_duration=item.duration,
                project_path=saved_proj_str,
                output_video_path=saved_video_str,
                message=done_msg,
                words_count=item.words_count,
            )
            _emit_progress(idx, 1.0, f"Done: {done_name}")
            _finish_item(idx, res_item)
        except BaseException as exc:
            if _is_cancel_exc(exc):
                res_item = BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled")
            else:
                res_item = BatchVideoResult(
                    source_path=str(vp),
                    status="failed",
                    message=str(exc) or exc.__class__.__name__,
                )
            _finish_item(idx, res_item)

    max_prefetch = max(0, int(pipeline_prefetch))
    use_pipeline = bool(export_trimmed_video and total > 1 and max_prefetch > 0)

    if not use_pipeline:
        for idx, vp in enumerate(videos):
            prepared = _scan_one_video(idx, vp)
            if prepared is not None:
                _execute_export_stage(prepared)
    else:
        export_busy = False
        export_exited = False
        export_error: Optional[BaseException] = None

        def _export_worker() -> None:
            nonlocal export_busy, export_exited, export_error
            try:
                while True:
                    with cond:
                        while not ready_queue and not scan_done:
                            cond.wait(timeout=0.05)
                        if not ready_queue and scan_done:
                            return
                        item = ready_queue.popleft()
                        export_busy = True
                        cond.notify_all()
                    try:
                        _execute_export_stage(item)
                    finally:
                        with cond:
                            export_busy = False
                            cond.notify_all()
            except BaseException as exc:
                export_error = exc
            finally:
                with cond:
                    export_busy = False
                    export_exited = True
                    cond.notify_all()

        export_thread = threading.Thread(target=_export_worker, name="vcj-batch-export", daemon=True)
        export_thread.start()
        try:
            for idx, vp in enumerate(videos):
                with cond:
                    while len(ready_queue) >= max_prefetch and not _is_cancelled() and not export_exited:
                        cond.wait(timeout=0.05)

                prepared = _scan_one_video(idx, vp)
                if prepared is None:
                    continue

                if _is_cancelled():
                    _finish_item(
                        idx,
                        BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled"),
                    )
                    continue

                with cond:
                    should_announce_queued = export_busy or bool(ready_queue)
                if should_announce_queued:
                    _emit_progress(
                        idx,
                        0.55,
                        f"Scan complete ({len(prepared.clips)} clip(s)) — queued for export",
                    )
                with cond:
                    ready_queue.append(prepared)
                    cond.notify_all()
        finally:
            with cond:
                scan_done = True
                cond.notify_all()
            export_thread.join()

        if export_error is not None:
            raise export_error

    final_results: List[BatchVideoResult] = []
    for idx, vp in enumerate(videos):
        res = results[idx]
        if res is None:
            was_cancelled = True
            res = BatchVideoResult(source_path=str(vp), status="cancelled", message="Cancelled")
        final_results.append(res)

    return BatchJobSummary(results=tuple(final_results), cancelled=was_cancelled)


def _iter_videos(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-scan English videos for fixed keywords and generate VideoCut Joiner (.vcj.json) projects."
    )
    parser.add_argument("target", help="Path to a video file or a folder containing videos")
    parser.add_argument(
        "-k",
        "--keywords",
        default="",
        help="Comma-separated keywords (defaults to your saved VideoCut Joiner keyword preset)",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="Comma-separated words or phrases to exclude when they appear in a matched sentence",
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Use strict exact word matching instead of Smart Match",
    )
    parser.add_argument(
        "--no-punct",
        action="store_true",
        help="Disable offline punctuation restoration (use pause boundaries only)",
    )
    parser.add_argument(
        "--buffer",
        type=float,
        default=None,
        help="Fallback buffer in seconds when no adjacent sentence is available (default: 3.5)",
    )
    parser.add_argument(
        "--context-sentences",
        type=int,
        default=None,
        help="Full sentences to capture before and after each keyword sentence (default: 1; 0 = keyword sentence only)",
    )
    parser.add_argument(
        "--bridge-gap",
        type=float,
        default=None,
        help="Bridge active-speech clips separated by up to this many seconds into one continuous stream (default: 3.5)",
    )
    parser.add_argument(
        "--after-effect",
        type=float,
        default=None,
        help="Max acoustic reaction/after-effect hold in seconds after speech (default: 1.5)",
    )
    parser.add_argument(
        "--min-clip",
        type=float,
        default=None,
        help="Minimum clip floor in seconds to avoid tiny blip cuts (default: 3.2)",
    )
    parser.add_argument(
        "--transition",
        choices=("clean", "dip_black", "cross_dissolve"),
        default=None,
        help="Join transition between clips when exporting: clean (default), dip_black, or cross_dissolve",
    )
    parser.add_argument(
        "--no-snap",
        action="store_true",
        help="Disable silence-trough audio edge snapping",
    )
    parser.add_argument(
        "--model",
        choices=sorted(ASR_MODELS.keys()),
        default=None,
        help="Offline ASR quality tier: fast (Parakeet 110M), accurate (Parakeet TDT 0.6B), or hotwords (Zipformer boosted)",
    )
    parser.add_argument(
        "--hotword-boost",
        type=float,
        default=None,
        help="Hotword boosting score (0.5-6.0) when using --model hotwords (default: 2.0)",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Disable FFmpeg speech normalization/high-pass audio preprocessing before VAD",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Optional output folder for generated .vcj.json projects and exported videos (default: source folder)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Also export the trimmed keep-mode video immediately using FFmpeg Smart Auto",
    )
    args = parser.parse_args(argv)

    settings = KeywordPresetSettings.load()
    if args.keywords.strip():
        settings.keywords = parse_queries(args.keywords)
    if args.exclude.strip():
        settings.exclude_keywords = parse_queries(args.exclude)
    if not settings.keywords:
        print("Error: No keywords provided and no saved preset found. Pass --keywords \"word1, word2\".", file=sys.stderr)
        return 2
    if args.exact:
        settings.smart_match = False
    if args.no_punct:
        settings.use_punctuation = False
    if args.buffer is not None:
        settings.fallback_buffer_sec = max(0.0, float(args.buffer))
    if args.context_sentences is not None:
        settings.context_sentences = max(0, min(5, int(args.context_sentences)))
    if args.bridge_gap is not None:
        settings.merge_gap_sec = max(0.0, float(args.bridge_gap))
    if args.after_effect is not None:
        settings.after_effect_hold_sec = max(0.0, min(5.0, float(args.after_effect)))
    if args.min_clip is not None:
        settings.min_clip_sec = max(0.0, min(20.0, float(args.min_clip)))
    if args.transition:
        settings.join_transition = args.transition
    if args.no_snap:
        settings.silence_snap_ms = 0
    if args.model:
        settings.asr_model_tier = args.model
    if args.hotword_boost is not None:
        settings.hotword_boost = max(0.5, min(6.0, float(args.hotword_boost)))
    if args.no_preprocess:
        settings.preprocess_audio = False
    settings.auto_save_project = True

    videos = _iter_videos(Path(args.target))
    if not videos:
        print(f"No video files found at: {args.target}", file=sys.stderr)
        return 1

    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    print(f"Keywords ({'Smart Match' if settings.smart_match else 'Exact'}): {', '.join(settings.keywords)}")
    print(f"Scanning {len(videos)} video(s)...\n")

    used_stems: set[str] = set()
    custom_out_dir = args.output_dir.strip() or None
    for index, vp in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {vp.name}")

        def _prog(frac: float, msg: str) -> None:
            sys.stdout.write(f"\r  {int(frac * 100):3d}% | {msg:<70}")
            sys.stdout.flush()

        try:
            media = probe_media(tools, str(vp))
            res = run_keyword_video_scan(
                vp,
                settings,
                ffmpeg_exe=tools.ffmpeg,
                ffprobe_exe=tools.ffprobe,
                progress_cb=_prog,
                save_project=False,
                media_info=media,
            )
            sys.stdout.write("\n")
            if not res.clips:
                print(f"  -> No matching keywords found ({res.words_count} words via {res.source_label}).\n")
                continue
            proj_path, out_path = resolve_batch_output_paths(vp, output_dir=custom_out_dir, used_stems=used_stems)
            build_project_from_clips(
                vp, res.clips, res.duration, output_path=out_path, join_transition=settings.join_transition
            ).save(proj_path)
            print(f"  -> {len(res.clips)} clip(s) via {res.source_label}, saved to: {proj_path}")
            for i, clip in enumerate(res.clips, 1):
                kw_str = ", ".join(clip.keywords)
                print(f"     {i:2d}. {format_time(clip.start)} -> {format_time(clip.end)}  [{kw_str}]  {clip.sentence_text}")
            if args.export:
                from video_engine import export_video, scan_keyframes

                keyframes = scan_keyframes(tools, media)
                export_video(
                    tools,
                    media,
                    [c.time_range for c in res.clips],
                    str(out_path),
                    requested_mode="Smart Auto",
                    keyframes=keyframes,
                    join_transition=settings.join_transition,
                )
                print(f"  -> Exported video: {out_path}")
            print()
        except Exception as exc:
            sys.stdout.write("\n")
            print(f"  -> ERROR: {exc}\n", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
