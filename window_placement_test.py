"""Regression test for persistent main-window placement."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import video_cut_joiner as vcj


def _disable_external_startup() -> None:
    vcj.App._resolve_tools = lambda self: None  # type: ignore[method-assign]
    vcj.App._initialize_embedded_player = lambda self: None  # type: ignore[method-assign]
    vcj.App._setup_drag_drop = lambda self: None  # type: ignore[method-assign]


def _settle_startup(app: vcj.App) -> None:
    time.sleep(0.26)
    app.update()


def main() -> None:
    _disable_external_startup()
    original_dir = vcj.CONFIG_DIR
    original_file = vcj.CONFIG_FILE

    with tempfile.TemporaryDirectory(prefix="videocut-window-test-") as temp_dir:
        vcj.CONFIG_DIR = Path(temp_dir)
        vcj.CONFIG_FILE = vcj.CONFIG_DIR / "config.json"
        try:
            first = vcj.App()
            try:
                first.geometry("1030x690+71+59")
                first.update()
                _settle_startup(first)
                first._save_config()
            finally:
                first.on_close()

            saved = json.loads(vcj.CONFIG_FILE.read_text(encoding="utf-8"))
            placement = saved["window"]
            assert placement["width"] == 1030
            assert placement["height"] == 690
            assert abs(placement["x"] - 71) <= 2
            assert abs(placement["y"] - 59) <= 2
            assert placement["maximized"] is False

            restored = vcj.App()
            try:
                restored.update()
                _settle_startup(restored)
                current = restored._window_placement_payload()
                assert current["width"] == placement["width"]
                assert current["height"] == placement["height"]
                assert abs(int(current["x"]) - int(placement["x"])) <= 2
                assert abs(int(current["y"]) - int(placement["y"])) <= 2
            finally:
                restored.on_close()

            saved["window"] = {
                "width": 1030,
                "height": 690,
                "x": 999999,
                "y": 999999,
                "maximized": False,
            }
            vcj.CONFIG_FILE.write_text(json.dumps(saved), encoding="utf-8")
            recovered = vcj.App()
            try:
                recovered.update()
                _settle_startup(recovered)
                current = recovered._window_placement_payload()
                assert recovered._window_placement_is_visible(
                    int(current["width"]),
                    int(current["height"]),
                    int(current["x"]),
                    int(current["y"]),
                )
            finally:
                recovered.on_close()
        finally:
            vcj.CONFIG_DIR = original_dir
            vcj.CONFIG_FILE = original_file

    print("Window placement persistence test passed")
    print("Normal position round-trip: passed")
    print("Off-screen recovery: passed")


if __name__ == "__main__":
    main()
