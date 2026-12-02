@echo off
title BEN3 Background Removal
cd /d "%~dp0"
echo Starting BEN3... the browser will open automatically.
echo Close this window (or click "Quit app" in the page) to stop and free all VRAM.
".venv\Scripts\python.exe" app.py
pause
