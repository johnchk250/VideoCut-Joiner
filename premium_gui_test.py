from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["VCJ_TEST_HEADLESS"] = "1"
os.environ["VCJ_TEST_FAST"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from premium_app import PremiumMainWindow  # noqa: E402
from video_engine import FFmpegTools, TimeRange  # noqa: E402


def wait_until(app: QApplication, predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise TimeoutError("Premium UI async operation timed out")


def run(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)


def main() -> None:
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="vcj-premium-ui-") as temp_name:
        temp = Path(temp_name)
        source = temp / "premium sample.mp4"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=30:duration=18",
            "-f", "lavfi", "-i", "sine=frequency=550:sample_rate=48000:duration=18",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(source),
        ])

        window = PremiumMainWindow(tools)
        try:
            window.show()
            app.processEvents()
            assert window.width() >= 1120 and window.height() >= 700
            assert window.timeline.minimumHeight() == 0
            assert window.export_button.text() == "Export Video"
            assert window.seek_slider.isVisible()

            window.open_source(str(source))
            wait_until(app, lambda: window.media is not None and bool(window.keyframes))
            assert window.media and window.media.path == str(source.resolve())
            assert window.source_field.text() == str(source.resolve())
            assert window.range_table.rowCount() == 0
            assert "Smart" in window.plan_label.text() or "Fast Copy" in window.plan_label.text()
            visible_start, visible_end = window.timeline.visible_range()
            assert abs(visible_start) < 0.001
            assert abs(visible_end - window.media.duration) < 0.01

            # Verify rapid 5-second keyboard seeking (forward and reverse) and seeker slider sync
            window.seek_to(0.0)
            window.keyboard_seek(5.0)
            window.keyboard_seek(5.0)
            assert abs(window.current_position - 10.0) < 0.01
            assert window.seek_slider.value() > 5000
            window.keyboard_seek(-5.0)
            assert abs(window.current_position - 5.0) < 0.01
            window.seek_to(0.0)

            window._timeline_range_created(1.15, 2.45)
            window._timeline_range_created(4.10, 5.35)
            assert len(window.project.edl.ranges) == 2
            assert window.range_table.rowCount() == 2
            assert window.undo_stack
            window.undo()
            assert len(window.project.edl.ranges) == 1
            window.redo()
            assert len(window.project.edl.ranges) == 2

            window._timeline_boundary_changed(0, 1.0, 2.5)
            assert window.project.edl.ranges[0] == TimeRange(1.0, 2.5)
            window.timeline.zoom_to(6.0, center=3.0)
            assert window.timeline.visible_range()[1] - window.timeline.visible_range()[0] <= 6.01
            window.timeline.zoom_fit()
            assert abs(window.timeline.visible_range()[1] - window.media.duration) < 0.01

            window._request_timeline_assets()
            wait_until(app, lambda: not window.timeline.thumbnail.isNull())
            assert not window.timeline.thumbnail.isNull()
            assert not window.timeline.waveform.isNull()

            # Frame stepping routes through timestamp probing rather than a
            # nominal FPS increment.
            before = window.current_position
            window.frame_step(1)
            wait_until(app, lambda: window.current_position > before)

            # Accurate mode discloses rendered stream behavior and hardware
            # choices without hiding the automatic Smart mode.
            accurate_index = window.export_mode_combo.findData("Accurate Same-Format")
            window.export_mode_combo.setCurrentIndex(accurate_index)
            app.processEvents()
            assert "Accurate" in window.plan_label.text()
            assert window.stream_table.rowCount() >= 2

            # The smallest supported window must retain all primary editing
            # and export controls without collapsing them.
            window.resize(1120, 700)
            app.processEvents()
            for widget in (
                window.video_surface, window.seek_slider, window.timeline,
                window.set_in_button, window.set_out_button, window.range_table,
                window.export_button,
            ):
                assert widget.isVisible()
                assert widget.width() > 40 and widget.height() >= 24

            # Preserve the compact centered marking pad and symmetric 2x4 seek grid.
            primary = [window.set_in_button, window.play_button, window.set_out_button]
            assert len({widget.parentWidget() for widget in primary}) == 1
            assert [widget.x() for widget in primary] == sorted(widget.x() for widget in primary)
            assert window.play_button.width() < window.set_in_button.width()
            assert window.play_button.height() <= window.set_in_button.height()
            assert window.set_in_button.width() == window.set_out_button.width()

            row0 = [
                window.jump_10_back_button,
                window.jump_back_button,
                window.jump_forward_button,
                window.jump_10_forward_button,
            ]
            row1 = [
                window.jump_minute_back_button,
                window.jump_20_back_button,
                window.jump_20_forward_button,
                window.jump_minute_forward_button,
            ]
            assert [widget.x() for widget in row0] == sorted(widget.x() for widget in row0)
            assert [widget.x() for widget in row1] == sorted(widget.x() for widget in row1)
            assert len({w.width() for w in (*row0, *row1)}) == 1
            assert len({w.height() for w in (*row0, *row1)}) == 1
            assert len({w.y() for w in row0}) == 1
            assert len({w.y() for w in row1}) == 1
            assert row0[0].y() < row1[0].y()
            for top_btn, bot_btn in zip(row0, row1):
                assert top_btn.x() == bot_btn.x()

            preview = Path(__file__).resolve().parent / "premium_ui_preview.png"
            window.resize(1500, 920)
            app.processEvents()
            assert window.grab().save(str(preview))
            assert preview.stat().st_size > 20_000

            print("Premium Qt UI smoke test passed")
            print(f"Source loaded and indexed: {len(window.keyframes)} keyframes")
            print("Rapid 5s smooth keyboard seeker + seeker bar: passed")
            print("Zoomable timeline + thumbnail strip + waveform: passed")
            print("Range create/trim/undo/redo: passed")
            print("Timestamp frame stepping: passed")
            print("1120x700 minimum layout + 2x4 navigation grid: passed")
            print(f"UI preview: {preview}")
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()
