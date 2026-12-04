@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo [Error] Virtual environment .venv not found. Please run setup first.
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
start "" ".venv\Scripts\pythonw.exe" -m live_subtitle.main
