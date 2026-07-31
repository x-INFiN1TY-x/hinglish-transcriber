@echo off
REM ───────────────────────────────────────────────────────────────────────────
REM  Hinglish Transcriber — convenience launcher (Windows)
REM ───────────────────────────────────────────────────────────────────────────
REM  Usage:
REM    scripts\transcribe.bat                     (scan current dir for newest audio)
REM    scripts\transcribe.bat path\to\file.m4a
REM    scripts\transcribe.bat file.m4a --device cuda
REM ───────────────────────────────────────────────────────────────────────────
setlocal
set "REPO_DIR=%~dp0.."

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo ERROR: ffmpeg not found on PATH.
    echo   Install with:  winget install Gyan.FFmpeg   ^(or^)   choco install ffmpeg
    exit /b 1
)

python "%REPO_DIR%\transcribe.py" %*
endlocal
