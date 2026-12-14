@echo off
REM Starts the web application.  Then open http://127.0.0.1:5000
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python app.py
