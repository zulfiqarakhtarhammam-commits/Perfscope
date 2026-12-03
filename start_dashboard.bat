@echo off
REM Opens the PerfScope dashboard in your browser. Keep this window open while you use it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo PerfScope is not set up yet, running the setup first.
    call setup_windows.bat
)
".venv\Scripts\python.exe" -m perfscope.app %*
pause
