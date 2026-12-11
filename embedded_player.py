from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import sys
from pathlib import Path
from typing import Iterable


class EmbeddedPlayerError(RuntimeError):
    """Raised when the embedded LibVLC player cannot be initialized or used."""


def _windows_registry_vlc_dirs() -> list[Path]:
    if not sys.platform.startswith("win"):
        return []
    try:
        import winreg
    except ImportError:
        return []

    results: list[Path] = []
    access_modes = [winreg.KEY_READ]
    for flag_name in ("KEY_WOW64_64KEY", "KEY_WOW64_32KEY"):
        flag = getattr(winreg, flag_name, 0)
        if flag:
            access_modes.append(winreg.KEY_READ | flag)

    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for access in access_modes:
            try:
                with winreg.OpenKey(root, r"Software\VideoLAN\VLC", 0, access) as key:
                    value, _kind = winreg.QueryValueEx(key, "InstallDir")
                    if value:
                        results.append(Path(value))
            except OSError:
                continue
    return results


def find_vlc_directory(app_dir: Path | None = None) -> Path | None:
    """Find a VLC 3/4 runtime directory containing libvlc and its plugins."""
    app_dir = Path(app_dir or Path(__file__).resolve().parent)
    candidates: list[Path] = []

    for variable in ("VCJ_VLC_DIR", "VLC_HOME", "PYTHON_VLC_MODULE_PATH"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value))

    # Portable layouts supported by the app/build scripts.
    candidates.extend((app_dir / "vlc", app_dir))
    candidates.extend(_windows_registry_vlc_dirs())

    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(variable)
        if base:
            candidates.append(Path(base) / "VideoLAN" / "VLC")

    seen: set[str] = set()
    for candidate in candidates:
        try:
            normalized = str(candidate.expanduser().resolve())
        except OSError:
            normalized = str(candidate.expanduser())
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        folder = Path(normalized)
        if (folder / "libvlc.dll").is_file() and (folder / "plugins").is_dir():
            return folder
    return None


class LibVLCPlayer:
    """Small ctypes wrapper around the LibVLC functions needed by the editor.

    It avoids a Python-VLC package dependency while still using VLC's native
    audio/video engine. On Windows the video is rendered directly into a host
    widget through its HWND, so no secondary player window is created.
    """

    def __init__(self, window_handle: int, app_dir: Path | None = None) -> None:
        self.window_handle = int(window_handle)
        self.app_dir = Path(app_dir or Path(__file__).resolve().parent)
        self._dll_dir_handle = None
        self._lib = self._load_library()
        self._configure_api()
        self.version = self._read_version()
        self.major_version = self._parse_major(self.version)
        self._time_units_per_second = 1_000_000 if self.major_version >= 4 else 1_000
        self._configure_version_specific_api()

        options = [b"--no-video-title-show", b"--quiet", b"--no-keyboard-events", b"--no-mouse-events"]
        argv = (ctypes.c_char_p * len(options))(*options)
        self._instance = self._lib.libvlc_new(len(options), argv)
        if not self._instance:
            options = [b"--no-video-title-show", b"--quiet"]
            argv = (ctypes.c_char_p * len(options))(*options)
            self._instance = self._lib.libvlc_new(len(options), argv)
        if not self._instance:
            raise EmbeddedPlayerError(
                "LibVLC could not start. Check that the VLC plugins folder is present beside libvlc.dll."
            )
        self._player = self._lib.libvlc_media_player_new(self._instance)
        if not self._player:
            self._lib.libvlc_release(self._instance)
            self._instance = None
            raise EmbeddedPlayerError("LibVLC could not create a media player.")

        self._media = None
        self._loaded_path: str | None = None
        self.set_window(self.window_handle)
        self._disable_embedded_window_input()

    @staticmethod
    def _parse_major(version: str) -> int:
        try:
            return int(version.split(".", 1)[0])
        except (TypeError, ValueError):
            return 3

    def _load_library(self):
        if sys.platform.startswith("win"):
            folder = find_vlc_directory(self.app_dir)
            if folder is None:
                raise EmbeddedPlayerError(
                    "Embedded playback needs VLC Media Player (64-bit). Install VLC, or place its "
                    "libvlc.dll, libvlccore.dll and plugins folder inside a 'vlc' folder beside this app."
                )
            plugin_dir = folder / "plugins"
            os.environ["VLC_PLUGIN_PATH"] = str(plugin_dir)
            os.environ["PYTHON_VLC_MODULE_PATH"] = str(folder)
            try:
                if hasattr(os, "add_dll_directory"):
                    self._dll_dir_handle = os.add_dll_directory(str(folder))
                core = folder / "libvlccore.dll"
                if core.exists():
                    ctypes.CDLL(str(core))
                return ctypes.CDLL(str(folder / "libvlc.dll"))
            except OSError as exc:
                raise EmbeddedPlayerError(f"Could not load VLC from {folder}: {exc}") from exc

        if sys.platform.startswith("linux"):
            name = ctypes.util.find_library("vlc") or "libvlc.so.5"
            try:
                return ctypes.CDLL(name)
            except OSError as exc:
                raise EmbeddedPlayerError("LibVLC is not installed on this system.") from exc

        if sys.platform == "darwin":
            candidates = [
                Path("/Applications/VLC.app/Contents/MacOS/lib/libvlc.dylib"),
                Path("/opt/homebrew/lib/libvlc.dylib"),
                Path("/usr/local/lib/libvlc.dylib"),
            ]
            for path in candidates:
                if path.exists():
                    try:
                        return ctypes.CDLL(str(path))
                    except OSError:
                        continue
            raise EmbeddedPlayerError("LibVLC is not installed on this system.")

        raise EmbeddedPlayerError(f"Embedded playback is not supported on {platform.system()}.")

    def _set_signature(self, name: str, argtypes: Iterable[object], restype: object) -> bool:
        function = getattr(self._lib, name, None)
        if function is None:
            return False
        function.argtypes = list(argtypes)
        function.restype = restype
        return True

    def _configure_api(self) -> None:
        pointer = ctypes.c_void_p
        self._set_signature("libvlc_get_version", [], ctypes.c_char_p)
        self._set_signature("libvlc_new", [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)], pointer)
        self._set_signature("libvlc_release", [pointer], None)
        self._set_signature("libvlc_media_release", [pointer], None)
        self._set_signature("libvlc_media_player_new", [pointer], pointer)
        self._set_signature("libvlc_media_player_release", [pointer], None)
        self._set_signature("libvlc_media_player_set_media", [pointer, pointer], None)
        self._set_signature("libvlc_media_player_play", [pointer], ctypes.c_int)
        self._set_signature("libvlc_media_player_pause", [pointer], None)
        self._set_signature("libvlc_media_player_set_pause", [pointer, ctypes.c_int], None)
        self._set_signature("libvlc_media_player_is_playing", [pointer], ctypes.c_int)
        self._set_signature("libvlc_media_player_get_state", [pointer], ctypes.c_int)
        self._set_signature("libvlc_media_player_get_time", [pointer], ctypes.c_int64)
        self._set_signature("libvlc_media_player_set_time", [pointer, ctypes.c_int64], None)
        self._set_signature("libvlc_media_player_get_length", [pointer], ctypes.c_int64)
        self._set_signature("libvlc_audio_set_volume", [pointer, ctypes.c_int], ctypes.c_int)
        self._set_signature("libvlc_audio_get_volume", [pointer], ctypes.c_int)
        self._set_signature("libvlc_video_set_mouse_input", [pointer, ctypes.c_uint], None)
        self._set_signature("libvlc_video_set_key_input", [pointer, ctypes.c_uint], None)
        self._set_signature("libvlc_media_player_set_rate", [pointer, ctypes.c_float], ctypes.c_int)

        if sys.platform.startswith("win"):
            self._set_signature("libvlc_media_player_set_hwnd", [pointer, pointer], None)
        elif sys.platform.startswith("linux"):
            self._set_signature("libvlc_media_player_set_xwindow", [pointer, ctypes.c_uint32], None)
        elif sys.platform == "darwin":
            self._set_signature("libvlc_media_player_set_nsobject", [pointer, pointer], None)

        self._has_stop = self._set_signature("libvlc_media_player_stop", [pointer], None)
        self._has_stop_async = self._set_signature("libvlc_media_player_stop_async", [pointer], ctypes.c_int)

    def _read_version(self) -> str:
        raw = self._lib.libvlc_get_version()
        if not raw:
            return "3"
        return raw.decode("utf-8", errors="replace")

    def _configure_version_specific_api(self) -> None:
        pointer = ctypes.c_void_p
        if self.major_version >= 4:
            self._set_signature("libvlc_media_new_path", [ctypes.c_char_p], pointer)
            self._set_signature(
                "libvlc_media_player_set_time",
                [pointer, ctypes.c_int64, ctypes.c_bool],
                ctypes.c_int,
            )
        else:
            self._set_signature("libvlc_media_new_path", [pointer, ctypes.c_char_p], pointer)
            self._set_signature("libvlc_media_player_set_time", [pointer, ctypes.c_int64], None)

    @property
    def loaded(self) -> bool:
        return bool(self._media and self._loaded_path)

    @property
    def loaded_path(self) -> str | None:
        return self._loaded_path

    def set_window(self, window_handle: int) -> None:
        self.window_handle = int(window_handle)
        if not getattr(self, "_player", None):
            return
        if sys.platform.startswith("win"):
            self._lib.libvlc_media_player_set_hwnd(self._player, ctypes.c_void_p(self.window_handle))
        elif sys.platform.startswith("linux"):
            self._lib.libvlc_media_player_set_xwindow(self._player, ctypes.c_uint32(self.window_handle))
        elif sys.platform == "darwin":
            self._lib.libvlc_media_player_set_nsobject(self._player, ctypes.c_void_p(self.window_handle))

    def _disable_embedded_window_input(self) -> None:
        if not getattr(self, "_player", None):
            return
        if hasattr(self._lib, "libvlc_video_set_mouse_input"):
            self._lib.libvlc_video_set_mouse_input(self._player, 0)
        if hasattr(self._lib, "libvlc_video_set_key_input"):
            self._lib.libvlc_video_set_key_input(self._player, 0)
        if sys.platform.startswith("win") and self.window_handle:
            try:
                user32 = ctypes.windll.user32
                enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

                def _disable_child(child_hwnd, _lparam):
                    if child_hwnd and user32.IsWindowEnabled(child_hwnd):
                        user32.EnableWindow(child_hwnd, 0)
                    return True

                user32.EnumChildWindows(
                    ctypes.c_void_p(self.window_handle),
                    enum_proc_type(_disable_child),
                    0,
                )
                focused = user32.GetFocus()
                if focused and (focused == self.window_handle or user32.IsChild(ctypes.c_void_p(self.window_handle), ctypes.c_void_p(focused))):
                    root_hwnd = user32.GetAncestor(ctypes.c_void_p(self.window_handle), 2)
                    if root_hwnd:
                        user32.SetFocus(ctypes.c_void_p(root_hwnd))
            except Exception:
                pass

    def disable_child_hwnd_input(self) -> None:
        """Ensure LibVLC child HWNDs never capture mouse clicks or keyboard focus."""
        self._disable_embedded_window_input()

    def load(self, path: str) -> None:
        path = str(Path(path).resolve())
        self.stop()
        if self._media:
            self._lib.libvlc_media_release(self._media)
            self._media = None
        encoded = path.encode("utf-8")
        if self.major_version >= 4:
            media = self._lib.libvlc_media_new_path(encoded)
        else:
            media = self._lib.libvlc_media_new_path(self._instance, encoded)
        if not media:
            raise EmbeddedPlayerError(f"VLC could not open this media file: {path}")
        self._media = media
        self._loaded_path = path
        self._lib.libvlc_media_player_set_media(self._player, media)
        self.set_window(self.window_handle)
        self._disable_embedded_window_input()

    def play(self) -> bool:
        if not self.loaded:
            return False
        self.set_window(self.window_handle)
        ok = self._lib.libvlc_media_player_play(self._player) != -1
        self._disable_embedded_window_input()
        return ok

    def pause(self, paused: bool = True) -> None:
        if self.loaded:
            self._lib.libvlc_media_player_set_pause(self._player, 1 if paused else 0)
            self._disable_embedded_window_input()

    def toggle_pause(self) -> None:
        if self.loaded:
            self._lib.libvlc_media_player_pause(self._player)
            self._disable_embedded_window_input()

    def stop(self) -> None:
        if not getattr(self, "_player", None):
            return
        try:
            if self._has_stop:
                self._lib.libvlc_media_player_stop(self._player)
            elif self._has_stop_async:
                self._lib.libvlc_media_player_stop_async(self._player)
        except (OSError, AttributeError):
            pass

    def is_playing(self) -> bool:
        if not self.loaded:
            return False
        return bool(self._lib.libvlc_media_player_is_playing(self._player))

    def state(self) -> int:
        if not self.loaded:
            return 0
        return int(self._lib.libvlc_media_player_get_state(self._player))

    def get_time(self) -> float:
        if not self.loaded:
            return -1.0
        value = int(self._lib.libvlc_media_player_get_time(self._player))
        return value / self._time_units_per_second if value >= 0 else -1.0

    def get_length(self) -> float:
        if not self.loaded:
            return -1.0
        value = int(self._lib.libvlc_media_player_get_length(self._player))
        return value / self._time_units_per_second if value >= 0 else -1.0

    def seek(self, seconds: float) -> None:
        if self.loaded:
            value = int(max(0.0, seconds) * self._time_units_per_second)
            if self.major_version >= 4:
                self._lib.libvlc_media_player_set_time(self._player, value, False)
            else:
                self._lib.libvlc_media_player_set_time(self._player, value)
            self._disable_embedded_window_input()

    def set_volume(self, volume: int) -> bool:
        if not getattr(self, "_player", None):
            return False
        volume = max(0, min(125, int(volume)))
        return self._lib.libvlc_audio_set_volume(self._player, volume) == 0

    def get_volume(self) -> int:
        if not getattr(self, "_player", None):
            return -1
        return int(self._lib.libvlc_audio_get_volume(self._player))

    def set_rate(self, rate: float) -> bool:
        if not self.loaded or not hasattr(self._lib, "libvlc_media_player_set_rate"):
            return False
        return self._lib.libvlc_media_player_set_rate(self._player, ctypes.c_float(rate)) == 0

    def close(self) -> None:
        if not getattr(self, "_lib", None):
            return
        self.stop()
        if getattr(self, "_player", None):
            self._lib.libvlc_media_player_release(self._player)
            self._player = None
        if getattr(self, "_media", None):
            self._lib.libvlc_media_release(self._media)
            self._media = None
        if getattr(self, "_instance", None):
            self._lib.libvlc_release(self._instance)
            self._instance = None
        if self._dll_dir_handle is not None:
            try:
                self._dll_dir_handle.close()
            except Exception:
                pass
            self._dll_dir_handle = None
        self._loaded_path = None
