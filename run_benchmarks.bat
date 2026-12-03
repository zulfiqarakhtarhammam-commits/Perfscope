@echo off
REM Runs every experiment (E1 to E7) and makes the charts. Plug in the charger and close other programs.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo PerfScope is not set up yet, running the setup first.
    call setup_windows.bat
)
".venv\Scripts\python.exe" -m perfscope.bench all %*
if errorlevel 1 (
    echo The benchmark stopped with an error; see above. Finished runs are kept, so run this file again to continue.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m perfscope.analyze
echo.
echo Results: results\summary.md and the charts in results\figures
pause
