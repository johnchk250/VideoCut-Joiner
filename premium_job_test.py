from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication  # noqa: E402

import premium_jobs  # noqa: E402
from premium_jobs import JobController  # noqa: E402
from premium_state import ExportJobSnapshot  # noqa: E402
from video_engine import ExportResult, FFmpegTools, MediaInfo, TimeRange, VideoEngineError  # noqa: E402


def fake_media(path: str) -> MediaInfo:
    return MediaInfo(
        path=path,
        duration=10.0,
        format_name="mp4",
        format_long_name="MP4",
        start_time=0.0,
        size=1000,
        video_index=0,
        video_codec="h264",
        video_codec_long="H.264",
        profile="High",
        level=40,
        width=640,
        height=360,
        coded_width=640,
        coded_height=360,
        pix_fmt="yuv420p",
        bit_rate=1_000_000,
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        fps=30.0,
        time_base="1/15360",
        field_order="progressive",
        sample_aspect_ratio="1:1",
        display_aspect_ratio="16:9",
        color_range="tv",
        color_space="bt709",
        color_transfer="bt709",
        color_primaries="bt709",
        has_audio=False,
        audio_index=None,
        audio_codec="",
        audio_codec_long="",
        audio_bit_rate=0,
        sample_rate=0,
        channels=0,
        channel_layout="",
    )


def wait_until(app: QCoreApplication, predicate, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    raise TimeoutError("Job controller test timed out")


def main() -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    tools = FFmpegTools("ffmpeg", "ffprobe")
    controller = JobController(tools)
    original_probe = premium_jobs.probe_media
    original_export = premium_jobs.export_video
    try:
        loaded: list[tuple[int, str]] = []

        def fake_probe(_tools, path: str, cancel_event=None):
            loops = 45 if path == "slow.mp4" else 2
            for _ in range(loops):
                if cancel_event and cancel_event.is_set():
                    raise VideoEngineError("Operation cancelled.")
                time.sleep(0.005)
            return fake_media(path)

        premium_jobs.probe_media = fake_probe
        controller.sourceLoaded.connect(lambda token, media: loaded.append((token, media.path)))
        slow = controller.load_source("slow.mp4")
        fast = controller.load_source("fast.mp4")
        assert fast > slow
        wait_until(app, lambda: bool(loaded))
        assert loaded == [(fast, "fast.mp4")], loaded

        states: list[bool] = []
        failures: list[str] = []
        controller.exportStateChanged.connect(states.append)
        controller.exportFailed.connect(failures.append)

        def fake_export_video(*_args, progress=None, cancel_event=None, **_kwargs):
            for index in range(80):
                if cancel_event and cancel_event.is_set():
                    raise VideoEngineError("Operation cancelled.")
                if progress:
                    progress(index / 80, "testing")
                time.sleep(0.003)
            return ExportResult(
                output_path="out.mp4",
                requested_mode="Smart Auto",
                used_mode="Fast Copy",
                expected_duration=2.0,
                actual_duration=2.0,
                keyframes=2,
                output_size=1000,
                format_name="mp4",
                format_long_name="MP4",
                video_codec="h264",
                audio_codec="",
            )

        premium_jobs.export_video = fake_export_video
        snapshot = ExportJobSnapshot.create(
            fake_media("source.mp4"),
            [TimeRange(0, 2)],
            "out.mp4",
            "Smart Auto",
            [0.0, 2.0],
            "software",
        )
        assert controller.start_export(snapshot)
        assert not controller.start_export(snapshot), "A second export must not enter the active job"
        controller.cancel_export()
        wait_until(app, lambda: not controller.export_active)
        assert failures == ["Export cancelled"]
        assert states == [True, False]

        print("Premium job controller test passed")
        print("Stale source result rejection: passed")
        print("Single immutable export job + cancellation: passed")
    finally:
        premium_jobs.probe_media = original_probe
        premium_jobs.export_video = original_export


if __name__ == "__main__":
    main()

