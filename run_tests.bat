@echo off
REM Runs the automated test-suite (needs MySQL running and a valid .env).
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m pytest tests -v
