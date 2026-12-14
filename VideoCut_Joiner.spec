# Build on Windows with PyInstaller.
#
# Optional self-contained components:
# - Put ffmpeg.exe and ffprobe.exe beside this spec.
# - Set VCJ_BUNDLE_VLC=1 and VCJ_VLC_DIR to a VLC runtime directory, or run
#   build_windows_portable.bat. The VLC DLLs/plugins are then copied under
#   the application's "vlc" folder.
from pathlib import Path
import os
root = Path(SPECPATH)
binaries = []
datas = []
icon_path = root / "assets" / "video_cut_joiner.ico"
if not icon_path.is_file():
    raise SystemExit("Application icon is missing: " + str(icon_path))
datas.append((str(icon_path), "assets"))

configured_ffmpeg = os.environ.get("VCJ_FFMPEG_DIR", "").strip()
ffmpeg_root = Path(configured_ffmpeg) if configured_ffmpeg else root
for name in ("ffmpeg.exe", "ffprobe.exe"):
    candidate = ffmpeg_root / name
    if candidate.exists():
        binaries.append((str(candidate), "."))

bundle_vlc = os.environ.get("VCJ_BUNDLE_VLC", "").strip().lower() in {"1", "true", "yes", "on"}
if bundle_vlc:
    configured = os.environ.get("VCJ_VLC_DIR", "").strip()
    vlc_root = Path(configured) if configured else root / "vlc"
    if not (vlc_root / "libvlc.dll").is_file() or not (vlc_root / "plugins").is_dir():
        raise SystemExit(
            "Portable VLC build requested, but VCJ_VLC_DIR does not contain "
            "libvlc.dll and a plugins folder: " + str(vlc_root)
        )

    for source in vlc_root.rglob("*"):
        if not source.is_file():
            continue
        relative_parent = source.relative_to(vlc_root).parent
        destination = str(Path("vlc") / relative_parent)
        if source.suffix.lower() in {".dll", ".exe"}:
            binaries.append((str(source), destination))
        else:
            datas.append((str(source), destination))

a = Analysis(
    [str(root / "premium_app.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=['sherpa_onnx', 'numpy', 'keyword_scanner', 'sentence_segmenter', 'keyword_dialog', 'batch_keyword_dialog', 'auto_vcj'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

# Qt 6 on Windows intentionally imports the OS-provided icuuc.dll.  Build
# environments can put an unrelated ICU runtime on PATH (for example Poppler),
# which makes PyInstaller collect that foreign DLL beside the application.  It
# then shadows Windows' ICU at runtime and QtCore fails with
# "The specified procedure could not be found".  Keep PySide6-owned ICU files
# if Qt starts shipping them, but discard foreign ICU families discovered on
# PATH so Windows can resolve its own ICU implementation.
if os.name == "nt":
    foreign_icu_dirs = {
        str(Path(entry[1]).parent).lower()
        for entry in a.binaries
        if Path(entry[0]).name.lower() == "icuuc.dll"
        and "\\pyside6\\" not in str(entry[1]).lower()
    }
    if foreign_icu_dirs:
        kept_binaries = []
        for entry in a.binaries:
            source_dir = str(Path(entry[1]).parent).lower()
            destination_name = Path(entry[0]).name.lower()
            if (
                source_dir in foreign_icu_dirs
                and destination_name.startswith("icu")
                and destination_name.endswith(".dll")
            ):
                print("Excluding foreign ICU DLL from bundle:", entry[1])
                continue
            kept_binaries.append(entry)
        a.binaries = kept_binaries

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VideoCut Joiner Premium",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(icon_path),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VideoCut Joiner Premium",
)
