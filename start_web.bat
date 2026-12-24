@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  echo Starting Ana ^& FormBharo Voice Studio (.venv) at http://127.0.0.1:8000 ...
  start "" http://127.0.0.1:8000/
  ".venv\Scripts\python.exe" web_app.py
) else (
  echo Starting Ana ^& FormBharo Voice Studio at http://127.0.0.1:8000 ...
  start "" http://127.0.0.1:8000/
  python web_app.py
)
pause
