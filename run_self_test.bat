@echo off
setlocal
cd /d "%~dp0"
python -m py_compile *.py
if errorlevel 1 exit /b 1
python self_test.py
if errorlevel 1 exit /b 1
python premium_job_test.py
if errorlevel 1 exit /b 1
python premium_gui_test.py
if errorlevel 1 exit /b 1
echo.
echo All VideoCut Joiner Premium 2.0 tests passed.
pause
