from __future__ import annotations

import json
import hashlib
import os
import tempfile
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from embedded_player import EmbeddedPlayerError, LibVLCPlayer
from file_drop import FileDropRegistration, enable_file_drop

from video_engine import (
    FFmpegTools,
    MediaInfo,
    TimeRange,
    VideoEngineError,
    build_export_plan,
    complement_ranges,
    export_video,
    extract_preview_frame,
    format_time,
    normalize_ranges,
    parse_timecode,
    probe_media,
    scan_keyframes,
    total_duration,
)

APP_NAME = "VideoCut Joiner 1.3"
APP_DIR = Path(getattr(__import__("sys"), "_MEIPASS", Path(__file__).resolve().parent))
CONFIG_DIR = Path.home() / ".videocut_joiner"
CONFIG_FILE = CONFIG_DIR / "config.json"

BG = "#080c14"
SURFACE = "#101722"
SURFACE_2 = "#172132"
SURFACE_3 = "#202d42"
BORDER = "#29394f"
TEXT = "#f7f9fc"
MUTED = "#91a0b6"
ACCENT = "#5b8cff"
ACCENT_ACTIVE = "#78a3ff"
ACCENT_DARK = "#3f68dc"
GOOD = "#35d4a0"
DANGER = "#ff667a"
WARNING = "#ffbf5b"
VIDEO_BG = "#05070b"

BUTTON_PALETTES = {
    "primary": {
        "normal": ACCENT, "hover": ACCENT_ACTIVE, "pressed": ACCENT_DARK,
        "text": "#07101f", "border": ACCENT, "disabled": "#283a5c",
        "disabled_text": "#72829a",
    },
    "secondary": {
        "normal": SURFACE_3, "hover": "#2a3b55", "pressed": "#344864",
        "text": TEXT, "border": "#33455f", "disabled": "#182232",
        "disabled_text": "#66758a",
    },
    "quiet": {
        "normal": SURFACE_2, "hover": SURFACE_3, "pressed": "#2a3a53",
        "text": "#d9e2ef", "border": BORDER, "disabled": "#131c29",
        "disabled_text": "#627086",
    },
    "in": {
        "normal": "#126348", "hover": "#187b5a", "pressed": "#0e503b",
        "text": "#d9fff2", "border": "#238565", "disabled": "#19372f",
        "disabled_text": "#6b9185",
    },
    "out": {
        "normal": "#765817", "hover": "#907020", "pressed": "#604612",
        "text": "#fff4ca", "border": "#9b792c", "disabled": "#3a321f",
        "disabled_text": "#9a8d69",
    },
    "danger": {
        "normal": "#3b202b", "hover": "#542936", "pressed": "#642f3e",
        "text": "#ffafba", "border": "#62303e", "disabled": "#241923",
        "disabled_text": "#846b74",
    },
}


def _rounded_rectangle(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    **options,
) -> int:
    radius = max(0.0, min(radius, (x2 - x1) / 2, (y2 - y1) / 2))
    points = (
        x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
        x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
        x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1,
    )
    return canvas.create_polygon(points, smooth=True, splinesteps=24, **options)


class RoundedButton(tk.Canvas):
    """A keyboard-accessible canvas button with predictable rounded rendering."""

    def __init__(
        self,
        master,
        *,
        text: str,
        command=None,
        variant: str = "secondary",
        width: int = 112,
        height: int = 38,
        radius: int = 10,
        font=("Segoe UI", 10),
        canvas_bg: str = SURFACE,
        state: str = tk.NORMAL,
    ) -> None:
        super().__init__(
            master,
            width=width,
            height=height,
            bg=canvas_bg,
            highlightthickness=0,
            borderwidth=0,
            relief=tk.FLAT,
            takefocus=1,
            cursor="hand2" if state != tk.DISABLED else "arrow",
        )
        self._text = text
        self._command = command
        self._variant = variant
        self._font = font
        self._radius = radius
        self._state = str(state)
        self._hovered = False
        self._pressed = False
        self._focused = False
        self._base_width = width
        self._base_height = height
        self._base_font = font

        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", self._pointer_enter)
        self.bind("<Leave>", self._pointer_leave)
        self.bind("<ButtonPress-1>", self._pointer_press)
        self.bind("<ButtonRelease-1>", self._pointer_release)
        self.bind("<FocusIn>", self._focus_in)
        self.bind("<FocusOut>", self._focus_out)
        self.bind("<KeyPress-space>", self._key_press)
        self.bind("<KeyRelease-space>", self._key_release)
        self.bind("<KeyRelease-Return>", self._key_release)
        self.after_idle(self._draw)

    def _palette(self) -> dict[str, str]:
        return BUTTON_PALETTES.get(self._variant, BUTTON_PALETTES["secondary"])

    def _draw(self) -> None:
        if not self.winfo_exists():
            return
        self.delete("all")
        width = max(2, self.winfo_width())
        height = max(2, self.winfo_height())
        palette = self._palette()
        if self._state == tk.DISABLED:
            fill = palette["disabled"]
            text_color = palette["disabled_text"]
        elif self._pressed:
            fill = palette["pressed"]
            text_color = palette["text"]
        elif self._hovered:
            fill = palette["hover"]
            text_color = palette["text"]
        else:
            fill = palette["normal"]
            text_color = palette["text"]

        border = ACCENT_ACTIVE if self._focused and self._state != tk.DISABLED else palette["border"]
        _rounded_rectangle(
            self, 1, 1, width - 1, height - 1, self._radius,
            fill=border, outline="",
        )
        inset = 2 if self._focused else 1
        _rounded_rectangle(
            self, 1 + inset, 1 + inset, width - 1 - inset, height - 1 - inset,
            max(2, self._radius - inset), fill=fill, outline="",
        )
        self.create_text(
            width / 2, height / 2, text=self._text, fill=text_color,
            font=self._font, anchor="center",
        )

    def _pointer_enter(self, _event) -> None:
        self._hovered = True
        self._draw()

    def _pointer_leave(self, _event) -> None:
        self._hovered = False
        self._pressed = False
        self._draw()

    def _pointer_press(self, _event) -> None:
        if self._state == tk.DISABLED:
            return
        self.focus_set()
        self._pressed = True
        self._draw()

    def _pointer_release(self, event) -> None:
        if self._state == tk.DISABLED:
            return
        invoke = self._pressed and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        self._pressed = False
        self._draw()
        if invoke:
            self.invoke()

    def _focus_in(self, _event) -> None:
        self._focused = True
        self._draw()

    def _focus_out(self, _event) -> None:
        self._focused = False
        self._pressed = False
        self._draw()

    def _key_press(self, _event) -> str:
        if self._state != tk.DISABLED:
            self._pressed = True
            self._draw()
        return "break"

    def _key_release(self, _event) -> str:
        if self._state != tk.DISABLED:
            was_pressed = self._pressed
            self._pressed = False
            self._draw()
            if was_pressed or str(_event.keysym) == "Return":
                self.invoke()
        return "break"

    def invoke(self):
        if self._state != tk.DISABLED and self._command:
            return self._command()
        return None

    def set_density(self, scale: float) -> None:
        density = max(0.84, min(1.05, scale))
        font = self._base_font
        if isinstance(font, tuple) and len(font) >= 2 and isinstance(font[1], int):
            font = (font[0], max(8, round(font[1] * density)), *font[2:])
        self._font = font
        super().configure(
            width=max(30, round(self._base_width * density)),
            height=max(28, round(self._base_height * density)),
        )
        self._draw()

    def configure(self, cnf=None, **kwargs):
        options = {}
        if isinstance(cnf, dict):
            options.update(cnf)
        options.update(kwargs)
        redraw = False
        for name in ("text", "command", "state", "variant", "font", "radius"):
            if name not in options:
                continue
            value = options.pop(name)
            if name == "text":
                self._text = str(value)
            elif name == "command":
                self._command = value
            elif name == "state":
                self._state = str(value)
                super().configure(cursor="arrow" if self._state == tk.DISABLED else "hand2")
            elif name == "variant":
                self._variant = str(value)
            elif name == "font":
                self._font = value
                self._base_font = value
            elif name == "radius":
                self._radius = int(value)
            redraw = True
        result = super().configure(**options) if options else None
        if redraw:
            self._draw()
        return result

    config = configure

    def cget(self, key):
        if key == "text":
            return self._text
        if key == "state":
            return self._state
        if key == "command":
            return self._command
        return super().cget(key)

    def __getitem__(self, key):
        return self.cget(key)


class SegmentedControl(tk.Canvas):
    """Two-option selector that keeps the existing StringVar contract."""

    def __init__(
        self,
        master,
        *,
        variable: tk.StringVar,
        values: tuple[str, str],
        display_values: tuple[str, str] | None = None,
        command=None,
        canvas_bg: str = SURFACE_2,
        height: int = 40,
        width: int = 1,
    ) -> None:
        super().__init__(
            master, width=width, height=height, bg=canvas_bg, highlightthickness=0,
            borderwidth=0, takefocus=1, cursor="hand2",
        )
        self.variable = variable
        self.values = values
        self.display_values = display_values or values
        self.command = command
        self._focused = False
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._clicked)
        self.bind("<FocusIn>", self._focus_changed)
        self.bind("<FocusOut>", self._focus_changed)
        self.variable.trace_add("write", lambda *_args: self._draw())

    def _draw(self) -> None:
        self.delete("all")
        width = max(2, self.winfo_width())
        height = max(2, self.winfo_height())
        _rounded_rectangle(self, 1, 1, width - 1, height - 1, 10, fill=BORDER, outline="")
        _rounded_rectangle(self, 2, 2, width - 2, height - 2, 9, fill="#111a28", outline="")
        selected = 0 if self.variable.get() == self.values[0] else 1
        half = width / 2
        x1 = 4 if selected == 0 else half + 2
        x2 = half - 2 if selected == 0 else width - 4
        _rounded_rectangle(self, x1, 4, x2, height - 4, 8, fill="#294679", outline="")
        if self._focused:
            _rounded_rectangle(
                self, 1, 1, width - 1, height - 1, 10,
                fill="", outline=ACCENT_ACTIVE, width=2,
            )
        for index, value in enumerate(self.display_values):
            color = TEXT if index == selected else MUTED
            self.create_text(
                half * index + half / 2, height / 2, text=value,
                fill=color, font=("Segoe UI", 9, "bold" if index == selected else "normal"),
            )

    def _clicked(self, event) -> None:
        self.focus_set()
        self._select(0 if event.x < self.winfo_width() / 2 else 1)

    def _select(self, index: int) -> str:
        value = self.values[index]
        if self.variable.get() != value:
            self.variable.set(value)
            if self.command:
                self.command()
        self._draw()
        return "break"

    def _focus_changed(self, event) -> None:
        self._focused = event.type == tk.EventType.FocusIn
        self._draw()


class ModernScale(tk.Canvas):
    """A compact themed scale that preserves Tk variable/command semantics."""

    def __init__(
        self,
        master,
        *,
        from_: float,
        to: float,
        variable,
        command=None,
        orient=tk.HORIZONTAL,
        length: int = 120,
        canvas_bg: str = SURFACE,
        step: float | None = None,
    ) -> None:
        self._orient = str(orient)
        width, height = (length, 22) if self._orient == str(tk.HORIZONTAL) else (30, length)
        super().__init__(
            master, width=width, height=height, bg=canvas_bg,
            highlightthickness=0, borderwidth=0, takefocus=1, cursor="hand2",
        )
        self._from = float(from_)
        self._to = float(to)
        self._step = step
        self._variable = variable
        self._command = command
        self._focused = False
        self._dragging = False
        self._variable.trace_add("write", lambda *_args: self._draw())
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<ButtonPress-1>", self._pressed)
        self.bind("<B1-Motion>", self._dragged)
        self.bind("<ButtonRelease-1>", self._released)
        self.bind("<FocusIn>", self._focus_changed)
        self.bind("<FocusOut>", self._focus_changed)
        self.bind("<Up>", lambda _event: self._nudge(1))
        self.bind("<Down>", lambda _event: self._nudge(-1))

    def _fraction(self) -> float:
        span = self._to - self._from
        if abs(span) < 1e-12:
            return 0.0
        return min(1.0, max(0.0, (float(self._variable.get()) - self._from) / span))

    def _draw(self) -> None:
        self.delete("all")
        width = max(2, self.winfo_width())
        height = max(2, self.winfo_height())
        fraction = self._fraction()
        if self._orient == str(tk.HORIZONTAL):
            x1, x2, y = 10, max(10, width - 10), height / 2
            value_x = x1 + fraction * (x2 - x1)
            _rounded_rectangle(self, x1, y - 3, x2, y + 3, 3, fill="#29384e", outline="")
            if value_x > x1:
                _rounded_rectangle(self, x1, y - 3, value_x, y + 3, 3, fill=ACCENT, outline="")
            self.create_oval(
                value_x - 7, y - 7, value_x + 7, y + 7,
                fill=TEXT, outline=ACCENT_ACTIVE if self._focused else "#a9bad1",
                width=2,
            )
        else:
            x, y1, y2 = width / 2, 9, max(9, height - 9)
            value_y = y1 + fraction * (y2 - y1)
            _rounded_rectangle(self, x - 3, y1, x + 3, y2, 3, fill="#29384e", outline="")
            if value_y < y2:
                _rounded_rectangle(self, x - 3, value_y, x + 3, y2, 3, fill=ACCENT, outline="")
            self.create_oval(
                x - 7, value_y - 7, x + 7, value_y + 7,
                fill=TEXT, outline=ACCENT_ACTIVE if self._focused else "#a9bad1",
                width=2,
            )

    def _set_from_event(self, event) -> None:
        if self._orient == str(tk.HORIZONTAL):
            start, end = 10, max(11, self.winfo_width() - 10)
            fraction = (event.x - start) / (end - start)
        else:
            start, end = 9, max(10, self.winfo_height() - 9)
            fraction = (event.y - start) / (end - start)
        fraction = min(1.0, max(0.0, fraction))
        value = self._from + fraction * (self._to - self._from)
        self._variable.set(value)
        if self._command:
            self._command(str(value))

    def _pressed(self, event) -> None:
        self.focus_set()
        self._dragging = True
        self._set_from_event(event)

    def _dragged(self, event) -> None:
        if self._dragging:
            self._set_from_event(event)

    def _released(self, event) -> None:
        if self._dragging:
            self._set_from_event(event)
        self._dragging = False

    def _focus_changed(self, event) -> None:
        self._focused = event.type == tk.EventType.FocusIn
        self._draw()

    def _nudge(self, direction: int) -> str:
        step = float(self._step) if self._step is not None else max(abs(self._to - self._from) / 100, 1.0)
        current = float(self._variable.get())
        low, high = sorted((self._from, self._to))
        value = min(high, max(low, current + direction * step))
        self._variable.set(value)
        if self._command:
            self._command(str(value))
        return "break"

    def configure(self, cnf=None, **kwargs):
        options = {}
        if isinstance(cnf, dict):
            options.update(cnf)
        options.update(kwargs)
        redraw = False
        if "from_" in options:
            self._from = float(options.pop("from_"))
            redraw = True
        if "from" in options:
            self._from = float(options.pop("from"))
            redraw = True
        if "to" in options:
            self._to = float(options.pop("to"))
            redraw = True
        if "command" in options:
            self._command = options.pop("command")
        result = super().configure(**options) if options else None
        if redraw:
            self._draw()
        return result

    config = configure

    def cget(self, key):
        if key == "orient":
            return self._orient
        if key in {"from", "from_"}:
            return self._from
        if key == "to":
            return self._to
        return super().cget(key)


class ToggleSwitch(tk.Canvas):
    """Compact accessible switch bound to an existing BooleanVar."""

    def __init__(
        self,
        master,
        *,
        text: str,
        variable: tk.BooleanVar,
        canvas_bg: str = SURFACE_2,
        width: int = 154,
        height: int = 25,
    ) -> None:
        super().__init__(
            master, width=width, height=height, bg=canvas_bg,
            highlightthickness=0, borderwidth=0, takefocus=1, cursor="hand2",
        )
        self._text = text
        self._variable = variable
        self._focused = False
        self._variable.trace_add("write", lambda *_args: self._draw())
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._toggle)
        self.bind("<space>", self._toggle)
        self.bind("<Return>", self._toggle)
        self.bind("<FocusIn>", self._focus_changed)
        self.bind("<FocusOut>", self._focus_changed)

    def _draw(self) -> None:
        self.delete("all")
        selected = bool(self._variable.get())
        track = ACCENT_DARK if selected else "#29374b"
        outline = ACCENT_ACTIVE if self._focused else ("#557dcc" if selected else BORDER)
        _rounded_rectangle(self, 1, 4, 35, 21, 9, fill=outline, outline="")
        _rounded_rectangle(self, 2, 5, 34, 20, 8, fill=track, outline="")
        center = 26 if selected else 10
        self.create_oval(
            center - 6, 6, center + 6, 18,
            fill=TEXT if selected else "#91a0b6", outline="",
        )
        self.create_text(
            43, 12.5, text=self._text, anchor="w", fill=MUTED,
            font=("Segoe UI", 9),
        )

    def _toggle(self, _event=None) -> str:
        self.focus_set()
        self._variable.set(not bool(self._variable.get()))
        self._draw()
        return "break"

    def _focus_changed(self, event) -> None:
        self._focused = event.type == tk.EventType.FocusIn
        self._draw()

try:
    from tkinterdnd2 import TkinterDnD
    AppBase = TkinterDnD.Tk
except Exception:
    AppBase = tk.Tk


def format_file_size(size: int) -> str:
    value = float(max(0, size))
    units = ("B", "KB", "MB", "GB", "TB")
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


class ExportSummaryDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, result) -> None:
        super().__init__(parent)
        self.title("Export complete")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        container = ttk.Frame(self, style="Card.TFrame", padding=20)
        container.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        container.grid_columnconfigure(1, weight=1)

        ttk.Label(container, text="Export complete", style="CardTitle.TLabel",
                  font=("Segoe UI", 16, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(container, text="The edited video was created successfully.",
                  style="CardMuted.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 16))

        output = Path(result.output_path)
        audio = f" + {result.audio_codec.upper()}" if result.audio_codec else ""
        format_text = result.format_long_name or result.format_name or output.suffix.lstrip(".").upper()
        rows = [
            ("Output video", output.name),
            ("Location", str(output.parent)),
            ("Duration", format_time(result.actual_duration)),
            ("Format", f"{format_text} • {result.video_codec.upper()}{audio}"),
            ("Size", format_file_size(result.output_size)),
            ("Export mode", result.used_mode),
        ]
        for index, (label, value) in enumerate(rows, start=2):
            ttk.Label(container, text=label, style="CardMuted.TLabel").grid(
                row=index, column=0, sticky="nw", padx=(0, 18), pady=4
            )
            ttk.Label(container, text=value, style="Card.TLabel", wraplength=520, justify="left").grid(
                row=index, column=1, sticky="w", pady=4
            )

        if result.fallback_reason:
            ttk.Label(
                container,
                text="Smart rendering was not safe for this file, so Accurate Same-Format was used automatically.",
                style="Warning.TLabel", wraplength=620, justify="left",
            ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(12, 0))

        actions = ttk.Frame(container, style="Card.TFrame")
        actions.grid(row=9, column=0, columnspan=2, sticky="e", pady=(18, 0))
        RoundedButton(
            actions, text="Open folder", variant="secondary", width=116, height=38,
            canvas_bg=SURFACE, command=lambda: self._open_folder(output),
        ).pack(side=tk.LEFT, padx=(0, 8))
        RoundedButton(
            actions, text="Close", variant="primary", width=86, height=38,
            canvas_bg=SURFACE, font=("Segoe UI", 10, "bold"), command=self.destroy,
        ).pack(side=tk.LEFT)

        self.bind("<Escape>", lambda _event: self.destroy())
        self.update_idletasks()
        width = max(640, self.winfo_reqwidth())
        height = self.winfo_reqheight()
        x = parent.winfo_rootx() + max(0, (parent.winfo_width() - width) // 2)
        y = parent.winfo_rooty() + max(0, (parent.winfo_height() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.grab_set()
        self.focus_force()

    @staticmethod
    def _open_folder(output: Path) -> None:
        try:
            if os.name == "nt":
                os.startfile(str(output.parent))  # type: ignore[attr-defined]
            elif __import__("sys").platform == "darwin":
                __import__("subprocess").Popen(["open", str(output.parent)])
            else:
                __import__("subprocess").Popen(["xdg-open", str(output.parent)])
        except Exception:
            pass


class App(AppBase):
    def __init__(self) -> None:
        super().__init__()
        try:
            self.iconbitmap(str(APP_DIR / "assets" / "video_cut_joiner.ico"))
        except tk.TclError:
            # Some non-Windows Tk builds cannot load ICO files; the app remains usable.
            pass
        self.title(APP_NAME)
        self.configure(bg=BG)
        self.geometry("1240x800")
        self.minsize(900, 580)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._last_normal_geometry = (1240, 800, 0, 0)
        self._window_maximized = False
        self._restore_maximized = False

        self.tools: FFmpegTools | None = None
        self.media: MediaInfo | None = None
        self.keyframes: list[float] = []
        self.ranges: list[TimeRange] = []
        self.undo_stack: list[list[TimeRange]] = []
        self.redo_stack: list[list[TimeRange]] = []
        self.in_point = 0.0
        self.out_point = 0.0
        self.mark_in_active = False
        self.current_position = 0.0
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_request = 0
        self.temp_dir = tempfile.TemporaryDirectory(prefix="videocut-preview-")
        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.pending_output: str | None = None
        self.player: LibVLCPlayer | None = None
        self.player_error: str | None = None
        self.drop_registration: FileDropRegistration | None = None
        self.player_poll_id: str | None = None
        self.player_prime_token = 0
        self.player_recovery_token = 0
        self.player_recovery_pending = False
        self.player_recovery_autoplay = False
        self.slider_dragging = False
        self._updating_from_player = False
        self._scrub_after_id: str | None = None
        self._smooth_seek_after_id: str | None = None
        self._visual_position: float = 0.0
        self._last_seek_wallclock: float = 0.0
        self._last_tk_key_wallclock: float = 0.0
        self._win_key_down_since: dict[int, float] = {}
        self._win_key_last_step: dict[int, float] = {}
        self.analysis_token = 0
        self.analysis_cancel = threading.Event()
        self.timeline_drag: tuple[int, str] | None = None
        self.timeline_drag_origin: list[TimeRange] | None = None
        self._responsive_after_id: str | None = None
        self._density_scale = 1.0
        self._sidebar_split_initialized = False
        self._rounded_buttons: list[RoundedButton] = []
        self.export_active = False
        self.log_lines: list[str] = []

        self.source_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.position_var = tk.DoubleVar(value=0.0)
        self.position_text = tk.StringVar(value="00:00:00.000")
        self.in_text = tk.StringVar(value="00:00:00.000")
        self.out_text = tk.StringVar(value="00:00:00.000")
        self.edit_mode = tk.StringVar(value="Remove marked parts")
        self.export_mode = tk.StringVar(value="Smart Auto")
        self.plan_var = tk.StringVar(value="Open a video to begin.")
        self.status_var = tk.StringVar(value="Ready")
        self.metadata_var = tk.StringVar(value="No source loaded")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.volume_var = tk.IntVar(value=80)
        self.auto_add_var = tk.BooleanVar(value=True)

        self._configure_style()
        self._build_ui()
        self._bind_shortcuts()
        self.bind("<Configure>", self._window_resized, add="+")
        self._load_config()
        self.after(20, self._enable_dark_titlebar)
        self.after(100, self._resolve_tools)
        self.after(160, self._initialize_embedded_player)
        self.after(220, self._setup_drag_drop)
        self.player_poll_id = self.after(250, self._poll_player)

    def _button(
        self,
        master,
        *,
        text: str,
        command=None,
        variant: str = "secondary",
        width: int = 112,
        height: int = 38,
        radius: int = 10,
        font=("Segoe UI", 10),
        canvas_bg: str = SURFACE,
        state: str = tk.NORMAL,
    ) -> RoundedButton:
        button = RoundedButton(
            master,
            text=text,
            command=command,
            variant=variant,
            width=width,
            height=height,
            radius=radius,
            font=font,
            canvas_bg=canvas_bg,
            state=state,
        )
        self._rounded_buttons.append(button)
        return button

    def _enable_dark_titlebar(self) -> None:
        if os.name != "nt" or not self.winfo_exists():
            return
        try:
            import ctypes

            self.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id()) or self.winfo_id()
            value = ctypes.c_int(1)
            for attribute in (20, 19):
                result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value)
                )
                if result == 0:
                    break
        except (AttributeError, OSError):
            pass

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        default_font = ("Segoe UI", 10)
        self.option_add("*TCombobox*Listbox.background", SURFACE_2)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DARK)
        self.option_add("*TCombobox*Listbox.selectForeground", TEXT)
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=SURFACE_2, font=default_font)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=SURFACE)
        style.configure("Control.TFrame", background=SURFACE_2)
        style.configure("Info.TFrame", background="#0d1521")
        style.configure("Toolbar.TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Card.TLabel", background=SURFACE, foreground=TEXT)
        style.configure("CardMuted.TLabel", background=SURFACE, foreground=MUTED)
        style.configure("CardTitle.TLabel", background=SURFACE, foreground=TEXT)
        style.configure("Control.TLabel", background=SURFACE_2, foreground=TEXT)
        style.configure("ControlMuted.TLabel", background=SURFACE_2, foreground=MUTED)
        style.configure("Info.TLabel", background="#0d1521", foreground=TEXT)
        style.configure("InfoMuted.TLabel", background="#0d1521", foreground=MUTED)
        style.configure("Eyebrow.TLabel", background=SURFACE, foreground="#8292aa")
        style.configure("Warning.TLabel", background=SURFACE, foreground=WARNING)

        style.configure(
            "TButton", background=SURFACE_2, foreground=TEXT, padding=(11, 7),
            borderwidth=1, focusthickness=2, focuscolor=ACCENT,
        )
        style.map(
            "TButton",
            background=[("pressed", SURFACE_3), ("active", SURFACE_3), ("disabled", SURFACE)],
            bordercolor=[("focus", ACCENT), ("!focus", SURFACE_2)],
        )
        style.configure("Toolbar.TButton", background=SURFACE_2, foreground=TEXT, padding=(12, 8))
        style.map("Toolbar.TButton", background=[("pressed", SURFACE_3), ("active", SURFACE_3)])
        style.configure("Transport.TButton", background=SURFACE_2, foreground=TEXT, padding=(8, 7), font=("Segoe UI", 9))
        style.map("Transport.TButton", background=[("pressed", "#2b3a4c"), ("active", "#263445")])
        style.configure("Primary.TButton", background=ACCENT, foreground="#061421", padding=(13, 8), font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton", background=[("pressed", ACCENT_ACTIVE), ("active", ACCENT_ACTIVE), ("disabled", "#315b7d")])
        style.configure("Secondary.TButton", background=SURFACE_3, foreground=TEXT, padding=(12, 8))
        style.map("Secondary.TButton", background=[("pressed", "#304157"), ("active", "#2a394d")])
        style.configure("In.TButton", background="#183e34", foreground=GOOD, padding=(11, 8), font=("Segoe UI", 10, "bold"))
        style.map("In.TButton", background=[("active", "#205243")])
        style.configure("Out.TButton", background="#463b1d", foreground=WARNING, padding=(11, 8), font=("Segoe UI", 10, "bold"))
        style.map("Out.TButton", background=[("active", "#5a4b25")])
        style.configure(
            "InLarge.TButton", background="#155b46", foreground="#c8ffe9",
            padding=(12, 8), font=("Segoe UI", 10, "bold"), anchor="center",
        )
        style.map("InLarge.TButton", background=[("pressed", "#21765d"), ("active", "#1b6a52")])
        style.configure(
            "PlayLarge.TButton", background=ACCENT, foreground="#061421",
            padding=(7, 4), font=("Segoe UI Symbol", 16, "bold"), anchor="center",
        )
        style.map("PlayLarge.TButton", background=[("pressed", ACCENT_ACTIVE), ("active", ACCENT_ACTIVE)])
        style.configure(
            "OutLarge.TButton", background="#70561c", foreground="#fff2b8",
            padding=(12, 8), font=("Segoe UI", 10, "bold"), anchor="center",
        )
        style.map("OutLarge.TButton", background=[("pressed", "#927329"), ("active", "#826520")])
        style.configure(
            "JumpLarge.TButton", background=SURFACE_3, foreground=TEXT,
            padding=(7, 10), font=("Segoe UI", 10, "bold"), anchor="center",
        )
        style.map(
            "JumpLarge.TButton",
            background=[("pressed", "#36506d"), ("active", "#2b4058")],
            bordercolor=[("focus", ACCENT), ("!focus", SURFACE_3)],
        )
        style.configure("Danger.TButton", background="#4a242c", foreground="#ffb6bc", padding=(11, 7))
        style.map("Danger.TButton", background=[("active", "#63313b")])

        style.configure(
            "TEntry", fieldbackground="#0d1521", foreground=TEXT, insertcolor=TEXT,
            bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=8,
            relief=tk.FLAT,
        )
        style.map("TEntry", bordercolor=[("focus", ACCENT), ("!focus", BORDER)])
        style.configure(
            "TCombobox", fieldbackground="#0d1521", background=SURFACE_3,
            foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=7, relief=tk.FLAT,
        )
        style.map(
            "TCombobox",
            bordercolor=[("focus", ACCENT), ("!focus", BORDER)],
            fieldbackground=[("readonly", "#0d1521")],
            foreground=[("readonly", TEXT)],
        )
        style.configure(
            "Treeview", background="#0c131e", fieldbackground="#0c131e",
            foreground="#dce4ef", rowheight=31, borderwidth=0, relief=tk.FLAT,
        )
        style.configure(
            "Treeview.Heading", background="#1b2739", foreground="#9cabc0",
            padding=9, borderwidth=0, relief=tk.FLAT, font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Treeview",
            background=[("selected", "#294b7d")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "Horizontal.TProgressbar", background=ACCENT, troughcolor="#111a28",
            borderwidth=0, thickness=7,
        )
        style.configure(
            "Horizontal.TScale", background=SURFACE, troughcolor="#26364d",
            sliderlength=18, borderwidth=0,
        )
        style.configure(
            "Vertical.TScale", background=SURFACE_2, troughcolor="#26364d",
            sliderlength=18, borderwidth=0,
        )
        style.configure(
            "Control.TCheckbutton", background=SURFACE_2, foreground=MUTED,
            indicatorcolor="#0d1521", padding=2,
        )
        style.map(
            "Control.TCheckbutton",
            background=[("active", SURFACE_2)],
            foreground=[("active", TEXT)],
            indicatorcolor=[("selected", ACCENT), ("!selected", "#0d1521")],
        )
        style.configure(
            "Vertical.TScrollbar", background=SURFACE_3, troughcolor="#0c131e",
            bordercolor="#0c131e", arrowcolor=MUTED, gripcount=0,
        )
        style.map("Vertical.TScrollbar", background=[("active", "#30425d")])
        style.configure("TPanedwindow", background=BG, sashwidth=8)
        style.configure("Sash", sashthickness=8, gripcount=0)

    def _window_resized(self, event) -> None:
        if event.widget is not self:
            return
        try:
            window_state = self.state()
            if window_state == "normal":
                width = max(900, self.winfo_width())
                height = max(580, self.winfo_height())
                self._last_normal_geometry = (
                    width, height, self.winfo_x(), self.winfo_y()
                )
                self._window_maximized = False
            elif window_state == "zoomed":
                self._window_maximized = True
        except tk.TclError:
            pass
        if self._responsive_after_id:
            try:
                self.after_cancel(self._responsive_after_id)
            except tk.TclError:
                pass
        self._responsive_after_id = self.after(35, self._apply_responsive_layout)

    def _apply_responsive_layout(self) -> None:
        self._responsive_after_id = None
        if not self.winfo_exists():
            return
        width = max(self.winfo_width(), 1)
        height = max(self.winfo_height(), 1)
        scale = min(width / 1240.0, height / 800.0)
        scale = min(1.05, max(0.70, scale))
        if abs(scale - self._density_scale) < 0.025:
            return
        self._density_scale = scale

        style = ttk.Style(self)
        normal_font = ("Segoe UI", 10 if scale >= 0.88 else 9)
        transport_font = ("Segoe UI", 9 if scale >= 0.82 else 8)
        button_x = max(7, round(11 * scale))
        button_y = max(4, round(7 * scale))
        style.configure("TButton", padding=(button_x, button_y), font=normal_font)
        style.configure("Toolbar.TButton", padding=(max(8, round(12 * scale)), button_y), font=normal_font)
        style.configure(
            "Transport.TButton",
            padding=(max(3, round(6 * scale)), button_y),
            font=transport_font,
        )
        style.configure(
            "Primary.TButton",
            padding=(max(8, round(13 * scale)), max(5, round(8 * scale))),
            font=("Segoe UI", 10 if scale >= 0.82 else 9, "bold"),
        )
        style.configure("Secondary.TButton", padding=(button_x, button_y), font=normal_font)
        style.configure(
            "In.TButton", padding=(button_x, button_y),
            font=("Segoe UI", 10 if scale >= 0.82 else 9, "bold"),
        )
        style.configure(
            "Out.TButton", padding=(button_x, button_y),
            font=("Segoe UI", 10 if scale >= 0.82 else 9, "bold"),
        )
        large_font = ("Segoe UI", 10 if scale >= 0.88 else 9, "bold")
        large_y = max(7, round(8 * scale))
        style.configure("InLarge.TButton", padding=(max(8, round(12 * scale)), large_y), font=large_font)
        style.configure("OutLarge.TButton", padding=(max(8, round(12 * scale)), large_y), font=large_font)
        style.configure(
            "PlayLarge.TButton",
            padding=(max(5, round(7 * scale)), max(4, round(4 * scale))),
            font=("Segoe UI Symbol", 16 if scale >= 0.82 else 14, "bold"),
        )
        style.configure(
            "JumpLarge.TButton",
            padding=(max(4, round(7 * scale)), max(7, round(10 * scale))),
            font=("Segoe UI", 10 if scale >= 0.88 else 9, "bold"),
        )
        style.configure("Danger.TButton", padding=(button_x, button_y), font=normal_font)
        style.configure("Treeview", rowheight=max(22, round(30 * scale)), font=normal_font)
        style.configure("Treeview.Heading", padding=max(4, round(8 * scale)))
        style.configure("TEntry", padding=max(4, round(7 * scale)), font=normal_font)
        style.configure("TCombobox", padding=max(3, round(5 * scale)), font=normal_font)
        for button in self._rounded_buttons:
            button.set_density(scale)

        self.timeline_canvas.configure(height=max(36, round(54 * scale)))
        outer = max(8, round(14 * scale))
        self.content.grid_configure(padx=max(6, round(outer * 0.65)), pady=max(6, round(outer * 0.65)))
        self.left_panel.configure(padding=max(6, round(10 * scale)))
        self.right_panel.configure(padding=max(6, round(10 * scale)))
        self.control_deck.grid_configure(pady=(max(3, round(6 * scale)), 0))
        side_width = max(108, round(132 * scale))
        self.control_deck.grid_columnconfigure(0, minsize=side_width)
        self.control_deck.grid_columnconfigure(2, minsize=side_width)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        self.content = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        self.content.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self.left_panel = ttk.Frame(self.content, style="Card.TFrame", padding=8)
        self.right_panel = ttk.Frame(self.content, style="Card.TFrame", padding=10)
        self.content.add(self.left_panel, weight=7)
        self.content.add(self.right_panel, weight=4)
        left = self.left_panel
        right = self.right_panel

        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.video_panel = tk.Frame(
            left, bg=VIDEO_BG, highlightthickness=1,
            highlightbackground="#26344a", cursor="hand2",
        )
        self.video_panel.grid(row=0, column=0, sticky="nsew")
        self.video_panel.bind("<Button-1>", lambda _event: self.toggle_playback())
        self.preview_label = tk.Label(
            self.video_panel, bg=VIDEO_BG, fg="#8fa0b8",
            text="DROP A VIDEO HERE\nor choose Open video", anchor="center", justify="center",
            font=("Segoe UI", 11),
        )
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")

        self.timeline_canvas = tk.Canvas(
            left, height=54, bg="#0a1019", highlightthickness=1,
            highlightbackground=BORDER, cursor="hand2",
        )
        self.timeline_canvas.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.timeline_canvas.bind("<ButtonPress-1>", self._timeline_pressed)
        self.timeline_canvas.bind("<B1-Motion>", self._timeline_dragged)
        self.timeline_canvas.bind("<ButtonRelease-1>", self._timeline_released)
        self.timeline_canvas.bind("<Configure>", lambda _event: self._draw_timeline())

        self.position_scale = ModernScale(
            left, from_=0, to=1, variable=self.position_var,
            command=self._slider_changed, orient=tk.HORIZONTAL,
            canvas_bg=SURFACE, step=5.0,
        )
        self.position_scale.grid(row=2, column=0, sticky="ew", pady=(2, 0))
        self.position_scale.bind("<ButtonPress-1>", self._slider_pressed, add="+")
        self.position_scale.bind("<ButtonRelease-1>", self._slider_released, add="+")

        self.control_deck = ttk.Frame(left, style="Control.TFrame", padding=8)
        self.control_deck.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.control_deck.grid_columnconfigure(0, weight=0, minsize=132, uniform="side-decks")
        self.control_deck.grid_columnconfigure(1, weight=1)
        self.control_deck.grid_columnconfigure(2, weight=0, minsize=132, uniform="side-decks")

        self.left_controls = ttk.Frame(self.control_deck, style="Control.TFrame")
        self.left_controls.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.left_controls.grid_columnconfigure(0, weight=1)
        self.left_controls.grid_columnconfigure(1, weight=0, minsize=30)
        self.left_controls.grid_rowconfigure(3, weight=1)
        ttk.Label(
            self.left_controls, text="POSITION", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=0, sticky="w")
        position_entry = ttk.Entry(self.left_controls, textvariable=self.position_text, width=11)
        position_entry.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        position_entry.bind("<Return>", self._position_entry_commit)
        self.duration_label = ttk.Label(
            self.left_controls, text="/ 00:00:00.000", style="ControlMuted.TLabel",
            font=("Segoe UI", 8),
        )
        self.duration_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 0))
        ttk.Label(
            self.left_controls, text="VOL", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=1)
        self.volume_scale = ModernScale(
            self.left_controls, from_=100, to=0, orient=tk.VERTICAL,
            length=92, variable=self.volume_var, command=self._volume_changed,
            canvas_bg=SURFACE_2,
        )
        self.volume_scale.grid(row=1, column=1, rowspan=2, sticky="ns", pady=(4, 0))
        self.auto_add_toggle = ToggleSwitch(
            self.left_controls,
            text="Auto-add",
            variable=self.auto_add_var,
            canvas_bg=SURFACE_2,
            width=112,
        )
        self.auto_add_toggle.grid(row=3, column=0, columnspan=2, sticky="sw", pady=(8, 0))

        self.navigation_deck = ttk.Frame(self.control_deck, style="Control.TFrame")
        self.navigation_deck.grid(row=0, column=1, sticky="nsew")
        for column in range(4):
            self.navigation_deck.grid_columnconfigure(column, weight=1, uniform="nav")

        self.playback_row = ttk.Frame(self.navigation_deck, style="Control.TFrame")
        self.playback_row.grid(row=0, column=0, columnspan=4, sticky="ew")
        self.playback_row.grid_columnconfigure(0, weight=1, uniform="mark-actions")
        self.playback_row.grid_columnconfigure(1, weight=0, minsize=48)
        self.playback_row.grid_columnconfigure(2, weight=1, uniform="mark-actions")
        self.set_in_button = self._button(
            self.playback_row, text="SET IN  [I]", variant="in", width=144, height=54,
            canvas_bg=SURFACE_2, font=("Segoe UI", 10, "bold"), command=self.set_in,
        )
        self.set_in_button.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.play_button = self._button(
            self.playback_row, text="▶", variant="primary", width=52, height=44,
            radius=12, canvas_bg=SURFACE_2, font=("Segoe UI Symbol", 15, "bold"),
            command=self.toggle_playback,
        )
        self.play_button.grid(row=0, column=1, sticky="ew", padx=2, pady=5)
        self.set_out_button = self._button(
            self.playback_row, text="SET OUT  [O]", variant="out", width=144, height=54,
            canvas_bg=SURFACE_2, font=("Segoe UI", 10, "bold"), command=self.set_out,
        )
        self.set_out_button.grid(row=0, column=2, sticky="nsew", padx=(4, 0))

        self.jump_row = ttk.Frame(self.navigation_deck, style="Control.TFrame")
        self.jump_row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(9, 0))
        for column in range(4):
            self.jump_row.grid_columnconfigure(column, weight=1, uniform="jump-grid")
        for row in range(2):
            self.jump_row.grid_rowconfigure(row, weight=1, minsize=0)
        self._button(
            self.jump_row, text="−20 sec", variant="quiet", width=86, height=84,
            canvas_bg=SURFACE_2, font=("Segoe UI", 10, "bold"),
            command=lambda: self.seek(-20.0),
        ).grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 5))
        self._button(
            self.jump_row, text="−5 sec", variant="quiet", width=76, height=34,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(-5.0),
        ).grid(row=0, column=1, sticky="ew", padx=4, pady=(0, 4))
        self._button(
            self.jump_row, text="+5 sec", variant="quiet", width=76, height=34,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(5.0),
        ).grid(row=0, column=2, sticky="ew", padx=4, pady=(0, 4))
        self._button(
            self.jump_row, text="+20 sec", variant="quiet", width=86, height=84,
            canvas_bg=SURFACE_2, font=("Segoe UI", 10, "bold"),
            command=lambda: self.seek(20.0),
        ).grid(row=0, column=3, rowspan=2, sticky="nsew", padx=(5, 0))
        self._button(
            self.jump_row, text="−10 sec", variant="quiet", width=76, height=34,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(-10.0),
        ).grid(row=1, column=1, sticky="ew", padx=4, pady=(4, 0))
        self._button(
            self.jump_row, text="+10 sec", variant="quiet", width=76, height=34,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(10.0),
        ).grid(row=1, column=2, sticky="ew", padx=4, pady=(4, 0))

        self.minute_row = ttk.Frame(self.navigation_deck, style="Control.TFrame")
        self.minute_row.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(9, 0))
        for column in range(2):
            self.minute_row.grid_columnconfigure(column, weight=1, uniform="minute")
        self._button(
            self.minute_row, text="−1 min", variant="quiet", width=154, height=36,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(-60.0),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self._button(
            self.minute_row, text="+1 min", variant="quiet", width=154, height=36,
            canvas_bg=SURFACE_2, font=("Segoe UI", 9, "bold"),
            command=lambda: self.seek(60.0),
        ).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        self.mark_row = ttk.Frame(self.control_deck, style="Control.TFrame")
        self.mark_row.grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        self.mark_row.grid_columnconfigure(0, weight=1)
        ttk.Label(
            self.mark_row, text="IN TIME", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Entry(self.mark_row, textvariable=self.in_text, width=11).grid(
            row=1, column=0, sticky="ew", pady=(4, 9)
        )
        ttk.Label(
            self.mark_row, text="OUT TIME", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).grid(row=2, column=0, sticky="w")
        ttk.Entry(self.mark_row, textvariable=self.out_text, width=11).grid(
            row=3, column=0, sticky="ew", pady=(4, 9)
        )
        self._button(
            self.mark_row, text="Add Range  [A]", variant="secondary",
            width=128, height=34, canvas_bg=SURFACE_2,
            font=("Segoe UI", 9, "bold"), command=self.add_range,
        ).grid(row=4, column=0, sticky="ew")

        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        # The old top header used a large amount of vertical space. Keep its
        # source/project actions available in a compact right-side command
        # strip so the playback surface can start immediately below the
        # native Windows title bar.
        quick_actions = ttk.Frame(right, style="Control.TFrame", padding=(8, 7))
        quick_actions.grid(row=0, column=0, sticky="ew", pady=(0, 7))
        quick_actions.grid_columnconfigure(0, weight=1)
        quick_actions.grid_columnconfigure(1, weight=0)
        quick_actions.grid_columnconfigure(2, weight=0)
        quick_actions.grid_columnconfigure(3, weight=0)

        self.source_entry = ttk.Entry(quick_actions, textvariable=self.source_var, width=1)
        self.source_entry.grid(row=0, column=0, sticky="ew", padx=(0, 7))
        self.source_entry.bind("<Return>", self._source_entry_commit)

        self.open_action_button = self._button(
            quick_actions, text="\u2197", variant="primary", width=38, height=34,
            radius=9, canvas_bg=SURFACE_2, font=("Segoe UI Symbol", 14, "bold"),
            command=self.open_video,
        )
        self.open_action_button.grid(row=0, column=1, padx=(0, 4))
        self.load_action_button = self._button(
            quick_actions, text="\u2193", variant="quiet", width=38, height=34,
            radius=9, canvas_bg=SURFACE_2, font=("Segoe UI Symbol", 14, "bold"),
            command=self.load_project,
        )
        self.load_action_button.grid(row=0, column=2, padx=2)
        self.save_action_button = self._button(
            quick_actions, text="\u2191", variant="quiet", width=38, height=34,
            radius=9, canvas_bg=SURFACE_2, font=("Segoe UI Symbol", 14, "bold"),
            command=self.save_project,
        )
        self.save_action_button.grid(row=0, column=3, padx=(4, 0))

        details = ttk.Frame(quick_actions, style="Control.TFrame")
        details.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        details.grid_columnconfigure(0, weight=1)
        ttk.Label(
            details, textvariable=self.metadata_var, style="ControlMuted.TLabel",
            anchor="w", justify="left",
        ).grid(row=0, column=0, sticky="ew")
        ttk.Label(
            details, textvariable=self.plan_var, style="Control.TLabel",
            anchor="w", justify="left", wraplength=440,
        ).grid(row=1, column=0, sticky="ew", pady=(2, 0))

        mode_box = ttk.Frame(right, style="Control.TFrame", padding=8)
        mode_box.grid(row=1, column=0, sticky="ew")
        ttk.Label(
            mode_box, text="CUT BEHAVIOR", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        self.mode_selector = SegmentedControl(
            mode_box,
            variable=self.edit_mode,
            values=("Remove marked parts", "Keep marked parts"),
            display_values=("Remove", "Keep"),
            command=self._mode_changed,
            canvas_bg=SURFACE_2,
            height=36,
        )
        self.mode_selector.pack(fill="x", pady=(5, 0))

        table_header = ttk.Frame(right, style="Card.TFrame")
        table_header.grid(row=2, column=0, sticky="ew", pady=(6, 4))
        table_header.grid_columnconfigure(0, weight=1)
        ttk.Label(
            table_header, text="Marked ranges", style="CardTitle.TLabel",
            font=("Segoe UI", 12, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.range_summary = ttk.Label(table_header, text="0 ranges", style="CardMuted.TLabel")
        self.range_summary.grid(row=0, column=1, sticky="e")

        table_frame = tk.Frame(right, bg=BORDER, padx=1, pady=1)
        table_frame.grid(row=3, column=0, sticky="nsew")
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        columns = ("index", "start", "end", "duration")
        self.range_tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended", height=6)
        for column, title, width in [
            ("index", "#", 26), ("start", "Start", 72), ("end", "End", 72), ("duration", "Length", 66),
        ]:
            self.range_tree.heading(column, text=title)
            self.range_tree.column(column, width=width, anchor="center", stretch=(column != "index"))
        self.range_tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.range_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.range_tree.configure(yscrollcommand=scrollbar.set)
        self.range_tree.bind("<Configure>", self._resize_range_columns, add="+")
        self.range_tree.bind("<Double-1>", self._range_double_click)
        self.range_tree.bind("<<TreeviewSelect>>", lambda _event: self._draw_timeline())

        table_actions = ttk.Frame(right, style="Card.TFrame")
        table_actions.grid(row=4, column=0, sticky="ew", pady=(6, 8))
        for column in range(2):
            table_actions.grid_columnconfigure(column, weight=1)
        self._button(
            table_actions, text="Undo  [Ctrl+Z]", variant="quiet", width=120,
            height=32, canvas_bg=SURFACE, font=("Segoe UI", 9), command=self.undo_ranges,
        ).grid(
            row=0, column=0, sticky="ew", padx=(0, 3)
        )
        self._button(
            table_actions, text="Redo  [Ctrl+Y]", variant="quiet", width=120,
            height=32, canvas_bg=SURFACE, font=("Segoe UI", 9), command=self.redo_ranges,
        ).grid(
            row=0, column=1, sticky="ew", padx=(3, 0)
        )
        self._button(
            table_actions, text="Delete", variant="danger", width=120,
            height=32, canvas_bg=SURFACE, font=("Segoe UI", 9), command=self.delete_selected,
        ).grid(
            row=1, column=0, sticky="ew", padx=(0, 3), pady=(4, 0)
        )
        self._button(
            table_actions, text="Clear", variant="quiet", width=120,
            height=32, canvas_bg=SURFACE, font=("Segoe UI", 9), command=self.clear_ranges,
        ).grid(
            row=1, column=1, sticky="ew", padx=(3, 0), pady=(4, 0)
        )

        export_box = ttk.Frame(right, style="Control.TFrame", padding=8)
        export_box.grid(row=5, column=0, sticky="ew")
        export_box.grid_columnconfigure(1, weight=1, minsize=70)
        export_box.grid_columnconfigure(2, weight=0, minsize=66)
        ttk.Label(
            export_box, text="EXPORT", style="ControlMuted.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        ttk.Label(export_box, text="Mode", style="ControlMuted.TLabel").grid(row=1, column=0, sticky="w")
        self.export_mode_combo = ttk.Combobox(
            export_box, textvariable=self.export_mode, state="readonly",
            values=("Smart Auto", "Fast Copy (keyframes)", "Accurate Same-Format"),
        )
        self.export_mode_combo.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0))
        self.export_mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh_export_plan())
        ttk.Label(
            export_box, text="Output", style="ControlMuted.TLabel"
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.output_entry = ttk.Entry(export_box, textvariable=self.output_var, width=1)
        self.output_entry.grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=(5, 0))
        self._button(
            export_box, text="Browse", variant="quiet", width=70, height=32,
            canvas_bg=SURFACE_2, command=self.choose_output,
        ).grid(
            row=2, column=2, padx=(5, 0), pady=(5, 0)
        )
        self.export_button = self._button(
            export_box, text="Export Video", variant="primary", width=200, height=38,
            canvas_bg=SURFACE_2, font=("Segoe UI", 10, "bold"),
            command=self.start_export,
        )
        self.export_button.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        # Retained for existing busy-state logic; the visible cancel button is
        # placed beside the export progress bar below.
        self.cancel_button = ttk.Button(export_box, text="Cancel", command=self.cancel_work, state=tk.DISABLED)

        # Keep progress available during probing/export, but remove the idle
        # status strip so the editor can use the full height of the window.
        self.progress_frame = ttk.Frame(self, style="Card.TFrame", padding=(10, 8))
        self.progress_frame.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
        self.progress_frame.grid_columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(self.progress_frame, variable=self.progress_var, maximum=1.0)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.progress_cancel = self._button(
            self.progress_frame, text="Cancel", variant="danger", width=90, height=34,
            canvas_bg=SURFACE, command=self.cancel_work, state=tk.DISABLED,
        )
        self.progress_cancel.grid(row=0, column=1, padx=(8, 0))
        self.progress_frame.grid_remove()
        self.after_idle(self._balance_sidebar_split)

    def _balance_sidebar_split(self) -> None:
        """Give the right sidebar enough width for its list and fields."""
        if self._sidebar_split_initialized or not self.winfo_exists():
            return
        try:
            width = self.content.winfo_width()
            if width < 10:
                self.after_idle(self._balance_sidebar_split)
                return
            self.content.sashpos(0, round(width * 0.70))
            self._sidebar_split_initialized = True
        except tk.TclError:
            pass

    def _bind_shortcuts(self) -> None:
        self.bind_all("i", lambda event: self._editor_shortcut(event, self.set_in))
        self.bind_all("I", lambda event: self._editor_shortcut(event, self.set_in))
        self.bind_all("o", lambda event: self._editor_shortcut(event, self.set_out))
        self.bind_all("O", lambda event: self._editor_shortcut(event, self.set_out))
        self.bind_all("a", lambda event: self._editor_shortcut(event, self.add_range))
        self.bind_all("A", lambda event: self._editor_shortcut(event, self.add_range))
        self.bind_all("<Delete>", lambda event: self._editor_shortcut(event, self.delete_selected))
        self.bind_all("<Left>", lambda event: self._arrow_shortcut(event, -5.0))
        self.bind_all("<Right>", lambda event: self._arrow_shortcut(event, 5.0))
        self.bind_all("<Control-Left>", lambda event: self._arrow_shortcut(event, -10.0))
        self.bind_all("<Control-Right>", lambda event: self._arrow_shortcut(event, 10.0))
        self.bind_all("<Shift-Left>", lambda event: self._arrow_shortcut(event, -20.0))
        self.bind_all("<Shift-Right>", lambda event: self._arrow_shortcut(event, 20.0))
        self.bind_all("<Control-Shift-Left>", lambda event: self._arrow_shortcut(event, -60.0))
        self.bind_all("<Control-Shift-Right>", lambda event: self._arrow_shortcut(event, 60.0))
        self.bind_all("<Control-z>", lambda event: self._editor_shortcut(event, self.undo_ranges))
        self.bind_all("<Control-y>", lambda event: self._editor_shortcut(event, self.redo_ranges))
        self.bind_all("<space>", self._space_shortcut)

    def _arrow_shortcut(self, _event, seconds: float):
        focus = self.focus_get()
        if focus is getattr(self, "output_entry", None):
            return None
        now = time.monotonic()
        self._last_tk_key_wallclock = now
        self.video_panel.focus_set()
        self.seek(seconds, smooth=True)
        return "break"

    def _editor_shortcut(self, _event, action):
        focus = self.focus_get()
        if focus is getattr(self, "output_entry", None):
            return None
        if focus and focus.winfo_class() in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox"} and focus is not getattr(self, "source_entry", None):
            return None
        action()
        return "break"

    def _resolve_tools(self) -> None:
        try:
            self.tools = FFmpegTools.resolve(APP_DIR)
            self.log(f"FFmpeg: {self.tools.ffmpeg}")
            if self.media:
                self._start_auto_analysis()
        except VideoEngineError as exc:
            self.status_var.set(str(exc))
            messagebox.showwarning(APP_NAME, str(exc))

    def _initialize_embedded_player(self) -> None:
        if not self.winfo_exists():
            return
        try:
            self.update_idletasks()
            self.player = LibVLCPlayer(self.video_panel.winfo_id(), APP_DIR)
            self.player.set_volume(self.volume_var.get())
            self.player_error = None
            self.log(f"Embedded player: LibVLC {self.player.version}")
            if self.media:
                self._load_player_media(self.media.path)
        except (EmbeddedPlayerError, OSError, AttributeError) as exc:
            self.player = None
            self.player_error = str(exc)
            self.preview_label.configure(
                text="Embedded playback unavailable\nInstall VLC Media Player (64-bit)\n\n"
                     "Static frame scrubbing still works."
            )
            self.preview_label.place(relx=0.5, rely=0.5, anchor="center")
            self.log("Embedded playback unavailable: " + str(exc))

    def _setup_drag_drop(self) -> None:
        if not self.winfo_exists():
            return
        self.drop_registration = enable_file_drop(
            self,
            (self, self.video_panel, self.preview_label, self.source_entry),
            self._handle_dropped_files,
        )
        if self.drop_registration:
            self.log("Drag and drop: TkDND enabled")
        else:
            self.log("Drag and drop unavailable: install tkinterdnd2 or use Open video.")
            self.preview_label.configure(text="Drop support needs tkinterdnd2\nor click Open video")

    def _handle_dropped_files(self, paths: list[str]) -> None:
        project_extensions = (".vcj.json",)
        video_extensions = {
            ".mp4", ".mkv", ".ts", ".m2ts", ".mts", ".mov", ".avi",
            ".mpg", ".mpeg", ".webm", ".wmv", ".vob", ".m4v", ".flv",
        }
        cleaned = [Path(path.strip().strip('"')) for path in paths]
        project = next((path for path in cleaned if str(path).lower().endswith(project_extensions)), None)
        if project and project.is_file():
            self._load_project_path(project)
            return
        video = next((path for path in cleaned if path.is_file() and path.suffix.lower() in video_extensions), None)
        if not video:
            messagebox.showwarning(APP_NAME, "Drop a supported video file or a .vcj.json project.")
            return
        if self.media and self.ranges and Path(self.media.path) != video:
            if not messagebox.askyesno(
                APP_NAME,
                "Open the dropped video? The current unsaved marked ranges will be cleared.",
            ):
                return
        self.load_video(str(video))

    def _source_entry_commit(self, _event=None) -> None:
        path = self.source_var.get().strip().strip('"')
        if not path:
            return
        if not Path(path).is_file():
            messagebox.showerror(APP_NAME, "The entered video path does not exist.")
            return
        self.load_video(path)

    def _space_shortcut(self, _event=None):
        focus = self.focus_get()
        if focus and focus.winfo_class() in {"Entry", "TEntry", "Text", "TCombobox"}:
            return None
        self.toggle_playback()
        return "break"

    def _load_config(self) -> None:
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            self.export_mode.set(data.get("export_mode", "Smart Auto"))
            self.edit_mode.set(data.get("edit_mode", "Remove marked parts"))
            self.volume_var.set(int(data.get("volume", 80)))
            self.auto_add_var.set(bool(data.get("auto_add_on_out", True)))
            self._restore_window_placement(data.get("window"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    def _save_config(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(json.dumps({
                "export_mode": self.export_mode.get(),
                "edit_mode": self.edit_mode.get(),
                "volume": int(self.volume_var.get()),
                "auto_add_on_out": bool(self.auto_add_var.get()),
                "window": self._window_placement_payload(),
            }, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _virtual_screen_bounds(self) -> tuple[int, int, int, int]:
        if os.name == "nt":
            try:
                import ctypes

                user32 = ctypes.windll.user32
                x = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
                y = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
                width = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
                height = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
                if width > 0 and height > 0:
                    return x, y, width, height
            except (AttributeError, OSError):
                pass
        return 0, 0, max(1, self.winfo_screenwidth()), max(1, self.winfo_screenheight())

    def _window_placement_is_visible(
        self, width: int, height: int, x: int, y: int
    ) -> bool:
        screen_x, screen_y, screen_width, screen_height = self._virtual_screen_bounds()
        screen_right = screen_x + screen_width
        screen_bottom = screen_y + screen_height
        visible_width = max(0, min(x + width, screen_right) - max(x, screen_x))
        visible_height = max(0, min(y + height, screen_bottom) - max(y, screen_y))
        return visible_width >= 120 and visible_height >= 80

    def _restore_window_placement(self, placement) -> None:
        if not isinstance(placement, dict):
            return
        try:
            width = max(900, int(placement["width"]))
            height = max(580, int(placement["height"]))
            x = int(placement["x"])
            y = int(placement["y"])
        except (KeyError, TypeError, ValueError):
            return

        screen_x, screen_y, screen_width, screen_height = self._virtual_screen_bounds()
        width = min(width, max(900, screen_width))
        height = min(height, max(580, screen_height))
        if not self._window_placement_is_visible(width, height, x, y):
            x = screen_x + max(0, (screen_width - width) // 2)
            y = screen_y + max(0, (screen_height - height) // 2)

        self._last_normal_geometry = (width, height, x, y)
        self.geometry(f"{width}x{height}{x:+d}{y:+d}")
        self._restore_maximized = bool(placement.get("maximized", False))
        self._window_maximized = self._restore_maximized
        if self._restore_maximized:
            self.after_idle(self._apply_restored_window_state)

    def _apply_restored_window_state(self) -> None:
        if not self._restore_maximized or not self.winfo_exists():
            return
        self._restore_maximized = False
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

    def _window_placement_payload(self) -> dict[str, int | bool]:
        try:
            window_state = self.state()
            if window_state == "normal":
                self._last_normal_geometry = (
                    max(900, self.winfo_width()),
                    max(580, self.winfo_height()),
                    self.winfo_x(),
                    self.winfo_y(),
                )
                self._window_maximized = False
            elif window_state == "zoomed":
                self._window_maximized = True
        except tk.TclError:
            pass
        width, height, x, y = self._last_normal_geometry
        return {
            "width": int(width),
            "height": int(height),
            "x": int(x),
            "y": int(y),
            "maximized": bool(self._window_maximized),
        }

    def log(self, message: str) -> None:
        self.after(0, self._append_log, message)

    def _append_log(self, message: str) -> None:
        self.log_lines.append(message.rstrip())
        if len(self.log_lines) > 500:
            del self.log_lines[:100]

    def set_busy(self, busy: bool, status: str = "") -> None:
        self.export_button.configure(state=tk.DISABLED if busy else tk.NORMAL)
        self.cancel_button.configure(state=tk.NORMAL if busy else tk.DISABLED)
        self.progress_cancel.configure(state=tk.NORMAL if busy else tk.DISABLED)
        if status:
            self.status_var.set(status)
        if busy:
            self.progress_frame.grid()
        else:
            self.progress.stop()
            self.progress_cancel.configure(state=tk.DISABLED)
            if not self.export_active:
                self.after(450, self._hide_progress_if_idle)

    def _hide_progress_if_idle(self) -> None:
        if not self.export_active and not (self.worker and self.worker.is_alive()):
            self.progress_frame.grid_remove()

    def open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Open video",
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.ts *.m2ts *.mts *.mov *.avi *.mpg *.mpeg *.webm *.wmv *.vob"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str, project_ranges: list[TimeRange] | None = None) -> None:
        if not self.tools:
            messagebox.showerror(APP_NAME, "FFmpeg is not ready.")
            return
        self.player_prime_token += 1
        if self.player:
            self.player.stop()
        self.set_busy(True, "Probing source…")
        self.progress.configure(mode="indeterminate")
        self.progress.start(10)

        def work() -> None:
            try:
                media = probe_media(self.tools, path)
                self.after(0, self._video_loaded, media, project_ranges)
            except Exception as exc:
                self.after(0, self._work_failed, exc)

        threading.Thread(target=work, daemon=True).start()

    def _video_loaded(self, media: MediaInfo, project_ranges: list[TimeRange] | None) -> None:
        self.media = media
        self.keyframes = []
        self.ranges = normalize_ranges(project_ranges or [], media.duration)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.mark_in_active = False
        self.source_var.set(media.path)
        self.current_position = 0.0
        self.position_var.set(0.0)
        self.position_scale.configure(to=media.duration)
        self.position_text.set(format_time(0.0))
        self.in_point = 0.0
        self.out_point = media.duration
        self.in_text.set(format_time(self.in_point))
        self.out_text.set(format_time(self.out_point))
        self.duration_label.configure(text=f"/ {format_time(media.duration)}")
        size_mb = media.size / (1024 * 1024) if media.size else 0
        audio = f" + {media.audio_codec.upper()}" if media.has_audio else " / no audio"
        self.metadata_var.set(
            f"{media.video_codec.upper()}{audio}  •  {media.width}×{media.height}  •  "
            f"{media.fps:.3f} fps  •  {format_time(media.duration)}  •  {size_mb:.1f} MB"
        )
        source = Path(media.path)
        if self.pending_output:
            self.output_var.set(self.pending_output)
            self.pending_output = None
        else:
            self.output_var.set(str(source.with_name(source.stem + "_edited" + source.suffix)))
        self.plan_var.set("Smart Auto will analyze keyframes before export.")
        self._refresh_ranges()
        self.set_busy(False, "Source loaded")
        self.progress.configure(mode="determinate")
        self.progress_var.set(0.0)
        self._load_player_media(media.path)
        self._start_auto_analysis()

    def _keyframe_cache_path(self, media: MediaInfo) -> Path:
        identity = hashlib.sha256(media.path.casefold().encode("utf-8")).hexdigest()[:24]
        return CONFIG_DIR / "keyframes" / f"{identity}.json"

    def _load_keyframe_cache(self, media: MediaInfo) -> list[float]:
        try:
            source = Path(media.path)
            stat = source.stat()
            payload = json.loads(self._keyframe_cache_path(media).read_text(encoding="utf-8"))
            if (
                payload.get("path", "").casefold() != media.path.casefold()
                or int(payload.get("size", -1)) != stat.st_size
                or int(payload.get("mtime_ns", -1)) != stat.st_mtime_ns
            ):
                return []
            frames = [float(value) for value in payload.get("keyframes", [])]
            return frames if frames else []
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return []

    def _save_keyframe_cache(self, media: MediaInfo, frames: list[float]) -> None:
        try:
            source = Path(media.path)
            stat = source.stat()
            destination = self._keyframe_cache_path(media)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps({
                "path": media.path,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "keyframes": frames,
            }), encoding="utf-8")
        except OSError:
            pass

    def _start_auto_analysis(self) -> None:
        if not self.media or not self.tools:
            return
        self.analysis_token += 1
        token = self.analysis_token
        self.analysis_cancel.set()
        analysis_cancel = threading.Event()
        self.analysis_cancel = analysis_cancel
        media = self.media
        tools = self.tools
        cached = self._load_keyframe_cache(media)
        if cached:
            self.keyframes = cached
            self._refresh_export_plan()
            self.status_var.set("Source loaded — smart export ready")
            return
        self.keyframes = []
        self.plan_var.set("Analyzing keyframes in the background…")

        def work() -> None:
            try:
                frames = scan_keyframes(tools, media, cancel_event=analysis_cancel)
                self.after(0, self._auto_analysis_ready, token, media, frames)
            except VideoEngineError as exc:
                if "cancelled" not in str(exc).lower():
                    self.after(0, self._auto_analysis_failed, token, exc)

        threading.Thread(target=work, daemon=True, name="keyframe-analysis").start()

    def _auto_analysis_ready(self, token: int, media: MediaInfo, frames: list[float]) -> None:
        if token != self.analysis_token or not self.media or self.media.path != media.path:
            return
        self.keyframes = list(frames)
        self._save_keyframe_cache(media, self.keyframes)
        self._refresh_export_plan()
        self.status_var.set("Smart export ready")

    def _auto_analysis_failed(self, token: int, exc: Exception) -> None:
        if token != self.analysis_token:
            return
        self.plan_var.set("Keyframe analysis will retry when you export.")
        self.log("Background analysis failed: " + str(exc))

    def _load_player_media(self, path: str) -> None:
        self.player_prime_token += 1
        token = self.player_prime_token
        if not self.player:
            self.request_preview()
            return
        try:
            self.preview_label.place_forget()
            self.player.load(path)
            self.player.set_volume(0)
            if not self.player.play():
                raise EmbeddedPlayerError("VLC could not begin playback for this file.")
            self.play_button.configure(text="Loading…")
            self.after(80, self._prime_player, token, 0)
        except (EmbeddedPlayerError, OSError) as exc:
            self.player_error = str(exc)
            self.log("Embedded playback failed: " + str(exc))
            self.preview_label.configure(text="Embedded playback failed\nUsing static frame preview")
            self.preview_label.place(relx=0.5, rely=0.5, anchor="center")
            self.request_preview(force_static=True)

    def _prime_player(self, token: int, attempt: int) -> None:
        if token != self.player_prime_token or not self.player or not self.media:
            return
        current = self.player.get_time()
        state = self.player.state()
        # Opening and buffering can take a moment on large transport streams.
        if current < 0 and state in {0, 1, 2} and attempt < 40:
            self.after(75, self._prime_player, token, attempt + 1)
            return
        self.player.seek(self.current_position)
        self.player.pause(True)
        self.player.set_volume(self.volume_var.get())
        self.play_button.configure(text="▶")
        self.status_var.set("Source loaded — embedded playback ready")
        self.after(60, self.player.seek, self.current_position)

    def _volume_changed(self, value: str) -> None:
        try:
            volume = int(float(value))
        except (TypeError, ValueError):
            return
        if self.player:
            self.player.set_volume(volume)

    def _work_failed(self, exc: Exception) -> None:
        self.export_active = False
        self.worker = None
        self.set_busy(False, "Failed")
        self.progress.configure(mode="determinate")
        self.progress_var.set(0.0)
        messagebox.showerror(APP_NAME, str(exc))
        self.log("Error: " + str(exc))

    def _slider_changed(self, value: str) -> None:
        if not self.media:
            return
        self.current_position = min(max(float(value), 0.0), self.media.duration)
        self.position_text.set(format_time(self.current_position))
        self._draw_timeline()
        if not self._updating_from_player:
            self._schedule_scrub()

    def _slider_pressed(self, _event=None) -> None:
        self.slider_dragging = True

    def _slider_released(self, _event=None) -> None:
        self.slider_dragging = False
        self._commit_scrub()

    def _schedule_scrub(self) -> None:
        if self._scrub_after_id:
            try:
                self.after_cancel(self._scrub_after_id)
            except tk.TclError:
                pass
        self._scrub_after_id = self.after(35, self._commit_scrub)

    def _commit_scrub(self) -> None:
        self._scrub_after_id = None
        if not self.media:
            return
        if self.player and self.player.loaded:
            if self.player.state() == 6:
                self._recover_ended_player(self.current_position, autoplay=False)
            else:
                self.player.seek(self.current_position)
        else:
            self.request_preview(force_static=True)

    def _position_entry_commit(self, _event=None) -> None:
        if not self.media:
            return
        try:
            value = parse_timecode(self.position_text.get())
        except ValueError as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        self.goto(value)

    def goto(self, position: float, *, smooth: bool = False) -> None:
        if not self.media:
            return
        previous_visual = self._visual_position if self._smooth_seek_after_id else self.current_position
        self.current_position = min(max(position, 0.0), self.media.duration)
        self.position_text.set(format_time(self.current_position))
        if smooth and abs(self.current_position - previous_visual) > 0.02:
            self._visual_position = previous_visual
            self._updating_from_player = True
            self.position_var.set(self._visual_position)
            self._updating_from_player = False
            self._draw_timeline()
            if not self._smooth_seek_after_id:
                self._smooth_seek_after_id = self.after(16, self._tick_smooth_seek)
            self._schedule_scrub()
        else:
            if self._smooth_seek_after_id:
                try:
                    self.after_cancel(self._smooth_seek_after_id)
                except tk.TclError:
                    pass
                self._smooth_seek_after_id = None
            self._visual_position = self.current_position
            self._updating_from_player = True
            self.position_var.set(self.current_position)
            self._updating_from_player = False
            self._draw_timeline()
            if self.player and self.player.loaded:
                if self.player.state() == 6:
                    self._recover_ended_player(self.current_position, autoplay=False)
                else:
                    self.player.seek(self.current_position)
            else:
                self.request_preview(force_static=True)

    def _tick_smooth_seek(self) -> None:
        self._smooth_seek_after_id = None
        if not self.media or not self.winfo_exists():
            return
        diff = self.current_position - self._visual_position
        if abs(diff) <= 0.02:
            self._visual_position = self.current_position
            self._updating_from_player = True
            self.position_var.set(self.current_position)
            self._updating_from_player = False
            self._draw_timeline()
            return
        self._visual_position += diff * 0.38
        self._updating_from_player = True
        self.position_var.set(self._visual_position)
        self._updating_from_player = False
        self._draw_timeline()
        self._smooth_seek_after_id = self.after(16, self._tick_smooth_seek)

    def _recover_ended_player(self, position: float, *, autoplay: bool) -> bool:
        """Reset VLC's terminal Ended state before applying a new position."""
        if not self.player or not self.player.loaded:
            return False
        player = self.player
        self.player_recovery_token += 1
        token = self.player_recovery_token
        self.player_recovery_pending = True
        self.player_recovery_autoplay = autoplay
        try:
            player.stop()
            player.set_volume(self.volume_var.get())
            if not player.play():
                self.player_recovery_pending = False
                return False
        except (EmbeddedPlayerError, OSError):
            self.player_recovery_pending = False
            return False
        self.after(45, self._finish_player_recovery, player, position, token, autoplay)
        return True

    def _finish_player_recovery(
        self, player, position: float, token: int, autoplay: bool
    ) -> None:
        if (
            token != self.player_recovery_token
            or player is not self.player
            or not player.loaded
        ):
            return
        try:
            player.seek(position)
            if self.player_recovery_autoplay:
                if not player.is_playing():
                    player.play()
                self.player_recovery_pending = False
            else:
                self.after(45, self._pause_recovered_player, player, token)
        except (EmbeddedPlayerError, OSError):
            pass

    def _pause_recovered_player(self, player, token: int) -> None:
        if (
            token != self.player_recovery_token
            or player is not self.player
            or not player.loaded
        ):
            return
        if self.player_recovery_autoplay:
            self.player_recovery_pending = False
            return
        try:
            player.pause(True)
            self.player_recovery_pending = False
        except (EmbeddedPlayerError, OSError):
            pass

    def seek(self, amount, *, smooth: bool = True) -> None:
        if not self.media:
            return
        self._sync_position_from_player()
        self._last_seek_wallclock = time.monotonic()
        if amount == "frame-":
            delta = -self.media.frame_duration
            smooth = False
        elif amount == "frame+":
            delta = self.media.frame_duration
            smooth = False
        else:
            delta = float(amount)
        self.goto(self.current_position + delta, smooth=smooth)

    def request_preview(self, force_static: bool = False) -> None:
        if not self.media or not self.tools:
            return
        if self.player and self.player.loaded and not force_static:
            self.preview_label.place_forget()
            self.player.seek(self.current_position)
            return
        self.preview_request += 1
        request = self.preview_request
        destination = Path(self.temp_dir.name) / f"preview-{request}.png"
        media_path = self.media.path
        position = self.current_position
        self.preview_label.configure(text="Loading frame…", image="")
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")

        def work() -> None:
            try:
                extract_preview_frame(self.tools, media_path, position, str(destination))
                self.after(0, self._preview_ready, request, destination)
            except Exception as exc:
                self.after(0, self._preview_failed, request, exc)

        threading.Thread(target=work, daemon=True).start()

    def _preview_ready(self, request: int, path: Path) -> None:
        if request != self.preview_request or not path.exists():
            return
        try:
            self.preview_photo = tk.PhotoImage(file=str(path))
            self.preview_label.configure(image=self.preview_photo, text="")
            self.preview_label.place(relx=0.5, rely=0.5, anchor="center")
        except tk.TclError as exc:
            self.preview_label.configure(text=f"Preview unavailable: {exc}")

    def _preview_failed(self, request: int, exc: Exception) -> None:
        if request == self.preview_request:
            self.preview_label.configure(text=f"Preview unavailable\n{exc}")

    def _sync_position_from_player(self) -> None:
        if not self.player or not self.player.loaded or self.slider_dragging:
            return
        if (time.monotonic() - self._last_seek_wallclock) < 0.65:
            return
        if not self.player.is_playing():
            return
        value = self.player.get_time()
        if value < 0:
            return
        self._set_position_from_player(value)

    def _set_position_from_player(self, position: float) -> None:
        if not self.media:
            return
        self.current_position = min(max(float(position), 0.0), self.media.duration)
        self._updating_from_player = True
        self.position_var.set(self.current_position)
        self._updating_from_player = False
        self.position_text.set(format_time(self.current_position))
        self._draw_timeline()

    def toggle_playback(self) -> None:
        if not self.media:
            return
        if not self.player or not self.player.loaded:
            detail = self.player_error or (
                "Embedded playback is unavailable. Install VLC Media Player (64-bit), then restart the app."
            )
            messagebox.showinfo(APP_NAME, detail)
            return
        if self.player_recovery_pending and not self.player_recovery_autoplay:
            self.player_recovery_autoplay = True
            self.play_button.configure(text="\u23f8")
            return
        self.player_recovery_token += 1
        if self.player.is_playing():
            self.player.pause(True)
            self._sync_position_from_player()
            self.play_button.configure(text="▶")
            return

        if self.player.state() == 6:
            position = 0.0 if self.current_position >= self.media.duration - 0.02 else self.current_position
            self._set_position_from_player(position)
            self.player.set_volume(self.volume_var.get())
            if not self._recover_ended_player(position, autoplay=True):
                messagebox.showerror(APP_NAME, "VLC could not resume this video after reaching the end.")
                return
            self.play_button.configure(text="\u23f8")
            return

        if self.current_position >= self.media.duration - 0.02:
            self.goto(0.0)
        position = self.current_position
        self.player.set_volume(self.volume_var.get())
        if not self.player.play():
            messagebox.showerror(APP_NAME, "VLC could not play this video.")
            return
        self.after(40, self.player.seek, position)
        self.play_button.configure(text="Ⅱ")

    def stop_playback(self) -> None:
        if not self.media:
            return
        if self.player and self.player.loaded:
            state = self.player.state()
            if state in {5, 6, 7}:
                self._load_player_media(self.media.path)
            else:
                self.player.pause(True)
                self.goto(0.0)
        else:
            self.goto(0.0)
        self.play_button.configure(text="▶")

    def _poll_windows_arrow_keys(self) -> None:
        if os.name != "nt" or not self.media or self.export_active or not self.winfo_exists():
            return
        if self.focus_get() is getattr(self, "output_entry", None):
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            fg = int(user32.GetForegroundWindow() or 0)
            root_hwnd = int(user32.GetParent(self.winfo_id()) or self.winfo_id() or 0)
            if not fg or not root_hwnd:
                return
            if fg != root_hwnd and not user32.IsChild(ctypes.c_void_p(root_hwnd), ctypes.c_void_p(fg)):
                return
            now = time.monotonic()
            if now - self._last_tk_key_wallclock < 0.25:
                return
            for vk, step in ((0x25, -5.0), (0x27, 5.0)):
                state = user32.GetAsyncKeyState(vk)
                if state & 0x8000:
                    if vk not in self._win_key_down_since:
                        self._win_key_down_since[vk] = now
                        self._win_key_last_step[vk] = now
                        self.video_panel.focus_set()
                        self.seek(step, smooth=True)
                    elif (now - self._win_key_down_since[vk]) >= 0.30 and (now - self._win_key_last_step.get(vk, 0.0)) >= 0.06:
                        self._win_key_last_step[vk] = now
                        self.seek(step, smooth=True)
                else:
                    self._win_key_down_since.pop(vk, None)
                    self._win_key_last_step.pop(vk, None)
        except Exception:
            pass

    def _poll_player(self) -> None:
        self._poll_windows_arrow_keys()
        try:
            if self.player and self.media and self.player.loaded:
                if hasattr(self.player, "disable_child_hwnd_input"):
                    self.player.disable_child_hwnd_input()
                position = self.player.get_time()
                if (
                    position >= 0
                    and self.player.is_playing()
                    and not self.slider_dragging
                    and (time.monotonic() - self._last_seek_wallclock) >= 0.65
                ):
                    if abs(position - self.current_position) >= 0.015:
                        self._set_position_from_player(position)
                if self.player.is_playing():
                    self.play_button.configure(text="Ⅱ")
                elif self.player.state() != 1:
                    self.play_button.configure(text="▶")
        except (EmbeddedPlayerError, OSError):
            pass
        if self.winfo_exists():
            self.player_poll_id = self.after(40, self._poll_player)

    def set_in(self) -> None:
        if not self.media:
            return
        self._sync_position_from_player()
        self.in_point = self.current_position
        self.mark_in_active = True
        self.in_text.set(format_time(self.in_point))
        if self.out_point < self.in_point:
            self.out_point = self.in_point
            self.out_text.set(format_time(self.out_point))
        self._draw_timeline()

    def set_out(self) -> None:
        if not self.media:
            return
        self._sync_position_from_player()
        self.out_point = self.current_position
        self.out_text.set(format_time(self.out_point))
        if self.in_point > self.out_point:
            self.in_point = self.out_point
            self.in_text.set(format_time(self.in_point))
        self._draw_timeline()
        if self.mark_in_active and self.auto_add_var.get():
            self.add_range()

    def add_range(self) -> None:
        if not self.media:
            return
        try:
            start = parse_timecode(self.in_text.get())
            end = parse_timecode(self.out_text.get())
        except ValueError as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        item = TimeRange(start, end).clamped(self.media.duration)
        if item.duration < max(self.media.frame_duration * 0.5, 0.005):
            messagebox.showwarning(APP_NAME, "The marked range is too short.")
            return
        updated = normalize_ranges([*self.ranges, item], self.media.duration)
        if updated != self.ranges:
            self._remember_ranges()
            self.ranges = updated
            self.mark_in_active = False
            self.status_var.set(f"Range {len(self.ranges)} added — Ctrl+Z to undo")
        self._refresh_ranges()

    def delete_selected(self) -> None:
        selected = {int(iid) for iid in self.range_tree.selection()}
        if not selected:
            return
        self._remember_ranges()
        self.ranges = [item for index, item in enumerate(self.ranges) if index not in selected]
        self._refresh_ranges()

    def merge_ranges(self) -> None:
        if self.media:
            updated = normalize_ranges(self.ranges, self.media.duration)
            if updated != self.ranges:
                self._remember_ranges()
                self.ranges = updated
            self._refresh_ranges()

    def clear_ranges(self) -> None:
        if not self.ranges:
            return
        self._remember_ranges()
        self.ranges.clear()
        self._refresh_ranges()

    def _remember_ranges(self) -> None:
        self.undo_stack.append(list(self.ranges))
        if len(self.undo_stack) > 100:
            del self.undo_stack[:20]
        self.redo_stack.clear()

    def undo_ranges(self) -> None:
        if not self.undo_stack:
            return
        self.redo_stack.append(list(self.ranges))
        self.ranges = self.undo_stack.pop()
        self.mark_in_active = False
        self._refresh_ranges()
        self.status_var.set("Edit undone")

    def redo_ranges(self) -> None:
        if not self.redo_stack:
            return
        self.undo_stack.append(list(self.ranges))
        self.ranges = self.redo_stack.pop()
        self.mark_in_active = False
        self._refresh_ranges()
        self.status_var.set("Edit restored")

    def _range_double_click(self, _event=None) -> None:
        selected = self.range_tree.selection()
        if not selected:
            return
        item = self.ranges[int(selected[0])]
        self.in_point, self.out_point = item.start, item.end
        self.in_text.set(format_time(item.start))
        self.out_text.set(format_time(item.end))
        self.goto(item.start)

    def _mode_changed(self) -> None:
        self._refresh_ranges()

    def _resize_range_columns(self, _event=None) -> None:
        """Keep all range fields readable when the sidebar becomes narrow."""
        width = max(self.range_tree.winfo_width() - 18, 222)
        index_width = 26
        flexible = max(196, width - index_width)
        weights = (1.0, 1.0, 0.9)
        total_weight = sum(weights)
        widths = [round(flexible * weight / total_weight) for weight in weights]
        widths[-1] += flexible - sum(widths)
        for column, column_width in zip(("start", "end", "duration"), widths):
            self.range_tree.column(column, width=max(54, column_width))
        self.range_tree.column("index", width=index_width)

    def _refresh_ranges(self) -> None:
        self.range_tree.delete(*self.range_tree.get_children())
        for index, item in enumerate(self.ranges):
            self.range_tree.insert("", tk.END, iid=str(index), values=(
                index + 1, format_time(item.start), format_time(item.end), format_time(item.duration),
            ))
        if self.media:
            keep = self.get_keep_ranges()
            action = "removed" if self.edit_mode.get() == "Remove marked parts" else "kept"
            self.range_summary.configure(text=f"{len(self.ranges)} ranges • {format_time(total_duration(self.ranges))} {action}")
            self.plan_var.set(f"Final retained duration: {format_time(total_duration(keep))}")
        else:
            self.range_summary.configure(text="0 ranges")
        self._draw_timeline()
        self._refresh_export_plan()

    def _refresh_export_plan(self) -> None:
        if not self.media:
            return
        keep = self.get_keep_ranges()
        if not keep:
            self.plan_var.set("No video remains — adjust the marked ranges.")
            return
        if not self.keyframes:
            self.plan_var.set(
                f"Retained {format_time(total_duration(keep))} · analyzing smart export…"
            )
            return
        try:
            plan = build_export_plan(
                self.media, keep, self.export_mode.get(), self.keyframes, self.output_var.get()
            )
            detail = {
                "Fast Copy": "no video re-encoding",
                "GOP-Edge Smart Render": "only cut edges re-encoded",
                "Accurate Same-Format": "exact same-codec conversion",
            }.get(plan.selected_mode, plan.description)
            self.plan_var.set(
                f"{plan.selected_mode} · {detail} · {format_time(total_duration(plan.working_ranges))}"
            )
        except VideoEngineError as exc:
            self.plan_var.set(str(exc))

    def get_keep_ranges(self) -> list[TimeRange]:
        if not self.media:
            return []
        if self.edit_mode.get() == "Remove marked parts":
            return complement_ranges(self.ranges, self.media.duration)
        return normalize_ranges(self.ranges, self.media.duration)

    def _draw_timeline(self) -> None:
        canvas = self.timeline_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 2)
        height = max(canvas.winfo_height(), 2)
        _rounded_rectangle(
            canvas, 1, 8, width - 1, height - 8, 7,
            fill="#1b2636", outline="",
        )
        for fraction in (0.25, 0.5, 0.75):
            tick_x = width * fraction
            canvas.create_line(
                tick_x, 12, tick_x, height - 12,
                fill="#2b3a4f", width=1,
            )
        if not self.media:
            return
        duration = self.media.duration
        marked_color = DANGER if self.edit_mode.get() == "Remove marked parts" else GOOD
        selected = {int(iid) for iid in self.range_tree.selection()}
        for index, item in enumerate(self.ranges):
            x1 = item.start / duration * width
            x2 = item.end / duration * width
            outline = TEXT if index in selected else marked_color
            _rounded_rectangle(
                canvas, x1, 8, x2, height - 8, 6,
                fill=marked_color, outline=outline,
                width=2 if index in selected else 1,
            )
            canvas.create_line(x1, 5, x1, height - 5, fill=TEXT, width=2)
            canvas.create_line(x2, 5, x2, height - 5, fill=TEXT, width=2)
            if x2 - x1 >= 54:
                label = "REMOVE" if self.edit_mode.get() == "Remove marked parts" else "KEEP"
                canvas.create_text(
                    (x1 + x2) / 2, height / 2, text=label,
                    fill="#071015", font=("Segoe UI", 7, "bold"),
                )
        x_in = self.in_point / duration * width
        x_out = self.out_point / duration * width
        canvas.create_line(x_in, 2, x_in, height - 2, fill=GOOD, width=2)
        canvas.create_line(x_out, 2, x_out, height - 2, fill=WARNING, width=2)
        x = self.current_position / duration * width
        canvas.create_line(x, 0, x, height, fill=ACCENT, width=2)
        canvas.create_polygon(x - 5, 0, x + 5, 0, x, 7, fill=ACCENT, outline="")

    def _timeline_pressed(self, event) -> None:
        if not self.media:
            return
        width = max(self.timeline_canvas.winfo_width(), 1)
        boundary_hit: tuple[float, int, str] | None = None
        range_hit: int | None = None
        for index, item in enumerate(self.ranges):
            x1 = item.start / self.media.duration * width
            x2 = item.end / self.media.duration * width
            for x, edge in ((x1, "start"), (x2, "end")):
                distance = abs(event.x - x)
                if distance <= 8 and (boundary_hit is None or distance < boundary_hit[0]):
                    boundary_hit = (distance, index, edge)
            if x1 <= event.x <= x2:
                range_hit = index
        if boundary_hit:
            _, index, edge = boundary_hit
            self.timeline_drag = (index, edge)
            self.timeline_drag_origin = list(self.ranges)
            self.range_tree.selection_set(str(index))
            self._draw_timeline()
            return
        if range_hit is not None:
            self.range_tree.selection_set(str(range_hit))
            self._draw_timeline()
        else:
            self.range_tree.selection_remove(self.range_tree.selection())
        self.goto(event.x / width * self.media.duration)

    def _timeline_dragged(self, event) -> None:
        if not self.media or not self.timeline_drag:
            return
        index, edge = self.timeline_drag
        if index >= len(self.ranges):
            return
        width = max(self.timeline_canvas.winfo_width(), 1)
        position = min(max(event.x / width * self.media.duration, 0.0), self.media.duration)
        item = self.ranges[index]
        minimum = max(self.media.frame_duration * 0.5, 0.005)
        if edge == "start":
            item = TimeRange(min(position, item.end - minimum), item.end)
            self.in_point = item.start
            self.in_text.set(format_time(item.start))
        else:
            item = TimeRange(item.start, max(position, item.start + minimum))
            self.out_point = item.end
            self.out_text.set(format_time(item.end))
        self.ranges[index] = item
        self.current_position = position
        self._updating_from_player = True
        self.position_var.set(position)
        self._updating_from_player = False
        self.position_text.set(format_time(position))
        self._schedule_scrub()
        self._draw_timeline()

    def _timeline_released(self, _event) -> None:
        if not self.media or not self.timeline_drag:
            return
        original = self.timeline_drag_origin or []
        self.timeline_drag = None
        self.timeline_drag_origin = None
        updated = normalize_ranges(self.ranges, self.media.duration)
        if updated != original:
            self.undo_stack.append(original)
            if len(self.undo_stack) > 100:
                del self.undo_stack[:20]
            self.redo_stack.clear()
        self.ranges = updated
        self._refresh_ranges()
        self.status_var.set("Range boundary updated — Ctrl+Z to undo")

    def analyze_plan(self) -> None:
        if not self.media or not self.tools:
            return
        keep = self.get_keep_ranges()
        if not keep:
            messagebox.showwarning(APP_NAME, "No video remains in the current edit plan.")
            return
        self.cancel_event.clear()
        self.set_busy(True, "Scanning keyframes…")
        self.progress.configure(mode="indeterminate")
        self.progress.start(10)

        def work() -> None:
            try:
                frames = self.keyframes or scan_keyframes(self.tools, self.media, cancel_event=self.cancel_event)
                plan = build_export_plan(self.media, keep, self.export_mode.get(), frames, self.output_var.get())
                self.after(0, self._analysis_ready, frames, plan)
            except Exception as exc:
                self.after(0, self._work_failed, exc)

        threading.Thread(target=work, daemon=True).start()

    def _analysis_ready(self, frames, plan) -> None:
        self.keyframes = list(frames)
        text = f"{plan.selected_mode}: {plan.description}"
        if plan.warnings:
            text += "  " + " ".join(plan.warnings)
        self.plan_var.set(text)
        self.log(text)
        self.set_busy(False, "Analysis complete")
        self.progress.configure(mode="determinate")
        self.progress_var.set(0.0)

    def choose_output(self) -> None:
        if not self.media:
            return
        source = Path(self.media.path)
        path = filedialog.asksaveasfilename(
            title="Save edited video",
            initialdir=str(source.parent),
            initialfile=Path(self.output_var.get()).name,
            defaultextension=source.suffix,
            filetypes=[("Same container", f"*{source.suffix}"), ("All files", "*.*")],
        )
        if path:
            self.output_var.set(path)
            self._refresh_export_plan()

    def start_export(self) -> None:
        if not self.media or not self.tools:
            return
        keep = self.get_keep_ranges()
        if not keep:
            messagebox.showwarning(APP_NAME, "No video remains after applying the marked ranges.")
            return
        output = self.output_var.get().strip()
        if not output:
            self.choose_output()
            output = self.output_var.get().strip()
        if not output:
            return
        if Path(output).suffix.lower() != Path(self.media.path).suffix.lower():
            proceed = messagebox.askyesno(
                APP_NAME,
                "The output extension differs from the source. To preserve the same container, use "
                f"{Path(self.media.path).suffix}. Continue anyway?",
            )
            if not proceed:
                return
        if Path(output).exists() and not messagebox.askyesno(APP_NAME, "The output file exists. Replace it?"):
            return
        self.cancel_event.clear()
        self.export_active = True
        self.set_busy(True, "Preparing export…")
        self.progress.configure(mode="determinate")
        self.progress_var.set(0.0)
        requested_mode = self.export_mode.get()

        def update_progress(value: float, message: str) -> None:
            self.after(0, self._progress_update, value, message)

        def work() -> None:
            try:
                frames = self.keyframes or scan_keyframes(self.tools, self.media, cancel_event=self.cancel_event)
                self.keyframes = frames
                result = export_video(
                    self.tools, self.media, keep, output,
                    requested_mode=requested_mode,
                    keyframes=frames,
                    progress=update_progress,
                    log=self.log,
                    cancel_event=self.cancel_event,
                )
                self.after(0, self._export_complete, result)
            except Exception as exc:
                self.after(0, self._work_failed, exc)

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _progress_update(self, value: float, message: str) -> None:
        if value < 0:
            self.progress.configure(mode="indeterminate")
            self.progress.start(10)
        else:
            if str(self.progress.cget("mode")) != "determinate":
                self.progress.stop()
                self.progress.configure(mode="determinate")
            self.progress_var.set(max(0.0, min(1.0, value)))
        self.status_var.set(message)

    def _export_complete(self, result) -> None:
        self.export_active = False
        self.worker = None
        self.progress.configure(mode="determinate")
        self.progress_var.set(1.0)
        self.set_busy(False, "Export complete")
        ExportSummaryDialog(self, result)

    def cancel_work(self) -> None:
        self.cancel_event.set()
        self.status_var.set("Cancelling…")

    def save_project(self) -> None:
        if not self.media:
            return
        path = filedialog.asksaveasfilename(
            title="Save project",
            defaultextension=".vcj.json",
            filetypes=[("VideoCut project", "*.vcj.json"), ("JSON", "*.json")],
        )
        if not path:
            return
        payload = {
            "version": 1,
            "source": self.media.path,
            "edit_mode": self.edit_mode.get(),
            "export_mode": self.export_mode.get(),
            "output": self.output_var.get(),
            "ranges": [{"start": item.start, "end": item.end} for item in self.ranges],
        }
        try:
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.status_var.set("Project saved")
        except OSError as exc:
            messagebox.showerror(APP_NAME, str(exc))

    def load_project(self) -> None:
        path = filedialog.askopenfilename(
            title="Load project",
            filetypes=[("VideoCut project", "*.vcj.json *.json"), ("All files", "*.*")],
        )
        if not path:
            return
        self._load_project_path(Path(path))

    def _load_project_path(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            source = payload["source"]
            ranges = [TimeRange(float(item["start"]), float(item["end"])) for item in payload.get("ranges", [])]
            self.edit_mode.set(payload.get("edit_mode", "Remove marked parts"))
            self.export_mode.set(payload.get("export_mode", "Smart Auto"))
            self.pending_output = payload.get("output") or None
            self.load_video(source, ranges)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror(APP_NAME, f"Could not load project:\n{exc}")

    def on_close(self) -> None:
        self.cancel_event.set()
        self.analysis_cancel.set()
        self.analysis_token += 1
        self.player_prime_token += 1
        if self.player_poll_id:
            try:
                self.after_cancel(self.player_poll_id)
            except tk.TclError:
                pass
        if self._scrub_after_id:
            try:
                self.after_cancel(self._scrub_after_id)
            except tk.TclError:
                pass
        if self.drop_registration:
            self.drop_registration.close()
        if self.player:
            self.player.close()
        self._save_config()
        self.temp_dir.cleanup()
        self.destroy()


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()
