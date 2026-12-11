@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install 64-bit Python 3.10 or newer.
    pause
    exit /b 1
)

python -c "import PySide6" >nul 2>nul
if errorlevel 1 (
    echo Installing the premium Qt desktop runtime...
    python -m pip install --quiet "PySide6>=6.8,<7"
    if errorlevel 1 (
        echo PySide6 could not be installed.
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
