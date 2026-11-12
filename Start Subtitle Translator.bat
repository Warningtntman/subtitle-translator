@echo off
rem Double-click to start the subtitle translator without a terminal window.
rem If it's already running, this just brings its window to the front.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo The .venv folder is missing, so the app isn't installed yet.
    echo See README.md, section "Setup".
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" run.py %*
