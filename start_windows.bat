@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install 64-bit Python 3.10 or newer.
    pause
    exit /b 1
)

python -c "import PySide6, numpy, sherpa_onnx" >nul 2>nul
if errorlevel 1 (
    echo Installing desktop and offline speech dependencies...
    python -m pip install --quiet -r requirements.txt
    if errorlevel 1 (
        echo Required Python packages could not be installed.
        pause
        exit /b 1
    )
)

where pythonw >nul 2>nul
if errorlevel 1 (
    python premium_app.py
) else (
    start "" pythonw premium_app.py
)
