@echo off
setlocal
cd /d "%~dp0"

set "VCJ_FFMPEG_DIR="
if exist "%~dp0ffmpeg.exe" set "VCJ_FFMPEG_DIR=%~dp0"
if not defined VCJ_FFMPEG_DIR for /f "delims=" %%I in ('where ffmpeg.exe 2^>nul') do if not defined VCJ_FFMPEG_DIR set "VCJ_FFMPEG_DIR=%%~dpI"
if not defined VCJ_FFMPEG_DIR goto :ffmpeg_missing
if not exist "%VCJ_FFMPEG_DIR%\ffprobe.exe" goto :ffmpeg_missing
goto :ffmpeg_ready

:ffmpeg_missing
echo FFmpeg was not found. Put ffmpeg.exe and ffprobe.exe beside this script or add them to PATH.
exit /b 1

:ffmpeg_ready

set "VCJ_VLC_DIR=%~dp0vlc"
if exist "%VCJ_VLC_DIR%\libvlc.dll" if exist "%VCJ_VLC_DIR%\plugins" goto :vlc_found
if defined ProgramFiles if exist "%ProgramFiles%\VideoLAN\VLC\libvlc.dll" (
    set "VCJ_VLC_DIR=%ProgramFiles%\VideoLAN\VLC"
    goto :vlc_found
)

echo VLC runtime not found.
echo Install 64-bit VLC or copy its runtime into: %~dp0vlc
exit /b 1

:vlc_found
echo Bundling VLC runtime from: %VCJ_VLC_DIR%
set "VCJ_BUNDLE_VLC=1"
python -m pip install --upgrade pyinstaller "PySide6>=6.8,<7"
if errorlevel 1 exit /b 1
python -m PyInstaller --noconfirm --clean VideoCut_Joiner.spec
if errorlevel 1 exit /b 1
echo.
echo Portable build complete: dist\VideoCut Joiner Premium\VideoCut Joiner Premium.exe
echo FFmpeg, FFprobe and VLC are bundled under the application folder.
pause
