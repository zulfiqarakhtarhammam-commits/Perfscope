@echo off
REM PerfScope setup for Windows. Double click this file. Running it again only does what is missing.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 install.py %*
) else (
    python install.py %*
)
if errorlevel 1 (
    echo.
    echo Setup did not finish. Read the message above, fix it, then double click setup_windows.bat again.
    echo If Python is missing: install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
pause
