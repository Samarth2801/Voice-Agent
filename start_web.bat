@echo off
cd /d "%~dp0"
echo Starting Ana Voice Agent Studio on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
python web_app.py
pause
