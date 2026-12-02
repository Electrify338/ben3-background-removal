@echo off
rem Opens BEN3 in its own window without a console (same as "Start BEN3.vbs").
rem For troubleshooting with a visible console, run: .venv\Scripts\python.exe app.py
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" app.py
