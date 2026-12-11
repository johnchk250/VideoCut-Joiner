"""UI regression test for live embedded playback behavior.

The test uses a deterministic in-memory player rather than requiring VLC or a
real media device. It validates the editor/player integration: live clock
updates, play/pause, In/Out capture, range addition, scrubbing and dropped-file
routing. Run it on a machine with a graphical desktop (or under Xvfb).
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from video_engine import MediaInfo
from video_cut_joiner import App


class FakePlayer:
    version = "test-player"

    def __init__(self) -> None:
        self.loaded = False
        self._playing = False
        self._position = 0.0
        self._started = time.monotonic()
        self._volume = 80
        self._ended = False

    def load(self, _path: str) -> None:
        self.loaded = True
        self._playing = False
        self._position = 0.0
        self._started = time.monotonic()

    def play(self) -> bool:
        if not self.loaded:
            return False
        if self._ended:
            return False
        if not self._playing:
            self._started = time.monotonic()
            self._playing = True
        return True

    def pause(self, paused: bool = True) -> None:
        if paused and self._playing:
            self._position = self.get_time()
            self._playing = False
        elif not paused and not self._playing:
            self._started = time.monotonic()
            self._playing = True

    def stop(self) -> None:
        self._playing = False
        self._position = 0.0
        self._ended = False

    def is_playing(self) -> bool:
        return self._playing

    def state(self) -> int:
        if self._ended:
            return 6
        return 3 if self._playing else 4

    def get_time(self) -> float:
        if self._playing:
            return self._position + (time.monotonic() - self._started)
        return self._position

    def seek(self, seconds: float) -> None:
        self._position = max(0.0, float(seconds))
        self._started = time.monotonic()

    def end(self) -> None:
        self._position = 6.0
        self._playing = False
        self._ended = True

    def set_volume(self, value: int) -> bool:
        self._volume = int(value)
        return True

    def close(self) -> None:
        self.loaded = False
        self._playing = False


def fake_media(path: str) -> MediaInfo:
    return MediaInfo(
        path=path,
        duration=6.0,
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        format_long_name="QuickTime / MOV",
        start_time=0.0,
        size=1024,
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
        has_audio=True,
        audio_index=1,
        audio_codec="aac",
        audio_codec_long="AAC",
        audio_bit_rate=128_000,
        sample_rate=48_000,
        channels=2,
        channel_layout="stereo",
    )


def main() -> None:
    # Disable environment discovery; this test injects its own player and does
    # not need FFmpeg, VLC or operating-system drag/drop hooks.
    App._resolve_tools = lambda self: None  # type: ignore[method-assign]
    App._initialize_embedded_player = lambda self: None  # type: ignore[method-assign]
    App._setup_drag_drop = lambda self: None  # type: ignore[method-assign]

    app = App()
    failure: list[BaseException] = []
    temp = tempfile.TemporaryDirectory(prefix="videocut-ui-test-")
    source = Path(temp.name) / "dropped sample.mp4"
    source.write_bytes(b"test")

    try:
        app.player = FakePlayer()  # type: ignore[assignment]
        app._video_loaded(fake_media(str(source)), None)
        app.auto_add_var.set(True)

        def start_playback() -> None:
            app.toggle_playback()
            assert app.player and app.player.is_playing()

        def capture_in() -> None:
            app.set_in()
            assert app.in_point > 0.02, "Live player clock did not update the In marker."

        def capture_out_and_range() -> None:
            app.set_out()
            assert app.out_point > app.in_point
            assert len(app.ranges) == 1, "Set Out did not complete the pending range."
            captured = list(app.ranges)
            app.undo_ranges()
            assert not app.ranges, "Range undo failed."
            app.redo_ranges()
            assert app.ranges == captured, "Range redo failed."
            app.toggle_playback()
            assert app.player and not app.player.is_playing()

        def test_scrub_and_drop() -> None:
            app.goto(2.25)
            assert app.player and abs(app.player.get_time() - 2.25) < 0.02
            opened: list[str] = []
            app.load_video = lambda path, project_ranges=None: opened.append(path)  # type: ignore[method-assign]
            app.ranges.clear()
            app._handle_dropped_files([str(source)])
            assert opened == [str(source)]
            assert app.player is not None
            app.player.end()  # type: ignore[attr-defined]
            app.goto(2.25)
            time.sleep(0.12)
            app.update()
            assert app.player.state() != 6, "Seeking after Ended must leave VLC's terminal state."
            app.toggle_playback()
            assert app.player.is_playing(), "Playback must resume after seeking away from Ended."
            print("Embedded playback UI integration test passed")
            print(f"Captured range: {app.in_point:.3f}s to {app.out_point:.3f}s")
            print("Dropped video routing: passed")
            print("End-of-media seek recovery: passed")
            app.after(10, app.on_close)

        def guarded(function) -> None:
            try:
                function()
            except BaseException as exc:  # keep traceback after mainloop exits
                failure.append(exc)
                app.after(10, app.on_close)

        app.after(180, lambda: guarded(start_playback))
        app.after(380, lambda: guarded(capture_in))
        app.after(620, lambda: guarded(capture_out_and_range))
        app.after(720, lambda: guarded(test_scrub_and_drop))
        app.after(3000, lambda: guarded(lambda: (_ for _ in ()).throw(TimeoutError("UI test timed out"))))
        app.mainloop()
        if failure:
            raise failure[0]
    finally:
        temp.cleanup()
        try:
            if app.winfo_exists():
                app.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    main()
