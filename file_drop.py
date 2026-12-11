from __future__ import annotations

from typing import Callable, Iterable

DropCallback = Callable[[list[str]], None]


class FileDropRegistration:
    def close(self) -> None:
        pass


class _TkinterDnDRegistration(FileDropRegistration):
    def __init__(self, root, widgets: Iterable[object], callback: DropCallback) -> None:
        from tkinterdnd2 import DND_FILES

        self._bindings: list[tuple[object, object]] = []
        self._closed = False

        def on_drop(event):
            # Queue the actual open/probe work until after the native OLE drop
            # callback has returned. This avoids Tcl/VLC re-entry crashes.
            try:
                paths = [str(path) for path in root.tk.splitlist(getattr(event, "data", "") or "")]
            except Exception:
                paths = []
            if paths:
                root.after_idle(lambda items=paths: callback(items))
            return "copy"

        seen: set[int] = set()
        for widget in widgets:
            if id(widget) in seen:
                continue
            seen.add(id(widget))
            try:
                widget.drop_target_register(DND_FILES)
                binding = widget.dnd_bind("<<Drop>>", on_drop, add="+")
                self._bindings.append((widget, binding))
            except Exception:
                continue
        if not self._bindings:
            raise RuntimeError("No TkDND drop target could be registered.")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for widget, binding in self._bindings:
            try:
                widget.dnd_unbind("<<Drop>>", binding)
            except Exception:
                pass
            try:
                widget.drop_target_unregister()
            except Exception:
                pass
        self._bindings.clear()


def enable_file_drop(root, widgets: Iterable[object], callback: DropCallback) -> FileDropRegistration | None:
    """Use TkDND only; the old low-level Windows WNDPROC fallback was unsafe."""
    try:
        return _TkinterDnDRegistration(root, widgets, callback)
    except Exception:
        return None
