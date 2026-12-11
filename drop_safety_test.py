"""Checks that dropped files are deferred until after the native DnD callback."""
from __future__ import annotations

import sys
import types

fake_module = types.ModuleType("tkinterdnd2")
fake_module.DND_FILES = "DND_Files"
sys.modules["tkinterdnd2"] = fake_module

from file_drop import enable_file_drop  # noqa: E402


class FakeTk:
    @staticmethod
    def splitlist(value: str):
        return (r"C:\Video Files\sample one.mp4", r"C:\Video Files\sample two.mp4")


class FakeRoot:
    def __init__(self) -> None:
        self.tk = FakeTk()
        self.queued = []

    def after_idle(self, callback):
        self.queued.append(callback)


class FakeWidget:
    def __init__(self) -> None:
        self.callback = None

    def drop_target_register(self, _kind):
        pass

    def dnd_bind(self, _event, callback, add=None):
        self.callback = callback
        return "binding-id"

    def dnd_unbind(self, _event, _binding):
        pass

    def drop_target_unregister(self):
        pass


def main() -> None:
    root = FakeRoot()
    widget = FakeWidget()
    opened: list[list[str]] = []
    registration = enable_file_drop(root, (widget,), lambda paths: opened.append(paths))
    assert registration is not None and widget.callback is not None

    event = types.SimpleNamespace(data=r"{C:\Video Files\sample one.mp4} {C:\Video Files\sample two.mp4}")
    result = widget.callback(event)
    assert result == "copy"
    assert opened == [], "Drop callback performed media work before returning to Tk."
    assert len(root.queued) == 1
    root.queued[0]()
    assert opened == [[r"C:\Video Files\sample one.mp4", r"C:\Video Files\sample two.mp4"]]
    registration.close()
    print("Deferred drag-and-drop safety test passed")


if __name__ == "__main__":
    main()
