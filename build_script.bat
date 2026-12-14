@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================================
echo   VideoCut Joiner Premium - Ready-Made Local App Build Script
echo ============================================================================
echo.

:: 1. Resolve Python interpreter
set "PYTHON_CMD="
where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=py -3"
    )
)
if not defined PYTHON_CMD (
    echo [ERROR] Python 3.10 or newer was not found on PATH.
    echo Please install 64-bit Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [1/4] Using Python interpreter: %PYTHON_CMD%

:: 2. Locate FFmpeg and FFprobe (project folder, subfolders, PATH, or common locations)
set "VCJ_FFMPEG_DIR="
for %%D in (
    "%~dp0"
    "%~dp0ffmpeg\bin"
    "%~dp0bin"
    "C:\ffmpeg\bin"
    "%LOCALAPPDATA%\Microsoft\WinGet\Links"
    "%USERPROFILE%\scoop\shims"
    "C:\ProgramData\chocolatey\bin"
) do (
    if not defined VCJ_FFMPEG_DIR (
        if exist "%%~fD\ffmpeg.exe" if exist "%%~fD\ffprobe.exe" (
            set "VCJ_FFMPEG_DIR=%%~fD"
        )
    )
)
if not defined VCJ_FFMPEG_DIR (
    for /f "delims=" %%I in ('where ffmpeg.exe 2^>nul') do (
        if not defined VCJ_FFMPEG_DIR (
            if exist "%%~dpIffprobe.exe" set "VCJ_FFMPEG_DIR=%%~dpI"
        )
    )
)

if defined VCJ_FFMPEG_DIR (
    if "!VCJ_FFMPEG_DIR:~-1!"=="\" set "VCJ_FFMPEG_DIR=!VCJ_FFMPEG_DIR:~0,-1!"
    echo [2/4] Found FFmpeg + FFprobe in: "!VCJ_FFMPEG_DIR!"
) else (
    echo [2/4] WARNING: ffmpeg.exe / ffprobe.exe not found during build.
    echo       The app will still build, and will use FFmpeg from PATH or beside the EXE at runtime.
)

:: 3. Detect optional portable VLC runtime
set "VCJ_BUNDLE_VLC=0"
if exist "%~dp0vlc\libvlc.dll" if exist "%~dp0vlc\plugins" (
    set "VCJ_VLC_DIR=%~dp0vlc"
    set "VCJ_BUNDLE_VLC=1"
    echo       Bundling portable VLC runtime from: "%~dp0vlc"
)
if /i "%~1"=="--portable" (
    if not "!VCJ_BUNDLE_VLC!"=="1" (
        if defined ProgramFiles if exist "%ProgramFiles%\VideoLAN\VLC\libvlc.dll" (
            set "VCJ_VLC_DIR=%ProgramFiles%\VideoLAN\VLC"
            set "VCJ_BUNDLE_VLC=1"
            echo       Bundling system VLC runtime from: "!VCJ_VLC_DIR!"
        )
    )
)

:: 4. Install/verify build dependencies
echo [3/4] Installing / verifying PySide6 and PyInstaller...
%PYTHON_CMD% -m pip install --upgrade pip pyinstaller "PySide6>=6.8,<7" "numpy>=1.24" "sherpa-onnx>=1.10" tkinterdnd2
if errorlevel 1 (
    echo [ERROR] Failed to install required Python packages.
    pause
    exit /b 1
)

:: 5. Build executable with PyInstaller
set "SPEC_FILE=VideoCut_Joiner.spec"
if /i "%~1"=="--onefile" set "SPEC_FILE=VideoCut_Joiner_OneFile.spec"

echo [4/4] Building local application using %SPEC_FILE%...
%PYTHON_CMD% -m PyInstaller --noconfirm --clean "%SPEC_FILE%"
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo.
echo ============================================================================
if /i "%SPEC_FILE%"=="VideoCut_Joiner_OneFile.spec" (
    echo   BUILD SUCCESSFUL!
    echo   Executable: "%~dp0dist\VideoCut Joiner Premium.exe"
) else (
    echo   BUILD SUCCESSFUL!
    echo   Executable: "%~dp0dist\VideoCut Joiner Premium\VideoCut Joiner Premium.exe"
)
echo ============================================================================
pause
exit /b 0
