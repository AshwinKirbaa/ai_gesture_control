@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Create .venv and install requirements first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" main_gesture.py --lite-window
pause
