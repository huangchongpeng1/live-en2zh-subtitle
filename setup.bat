@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   Live EN-to-ZH Subtitle - First-Time Setup
echo ==================================================
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3.12"
    py -3.12 --version >nul 2>&1
    if not %errorlevel%==0 set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if not %errorlevel%==0 (
        echo [Error] Python 3.10-3.12 not found. Please install Python 3.12 first:
        echo         https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PY_CMD=python"
)

echo [1/3] Creating virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    %PY_CMD% -m venv .venv
    if not %errorlevel%==0 (
        echo [Error] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [2/3] Installing dependencies (PySide6, PyAudioWPatch, faster-whisper, CUDA runtime)...
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
if not %errorlevel%==0 (
    echo [Error] Dependency installation failed. Check network connection and retry.
    pause
    exit /b 1
)

echo [3/3] Setup complete!
echo.
echo You can now double-click "launcher.bat" to start Live EN-to-ZH Subtitle.
echo (On first launch, the Whisper model will download automatically.)
pause
