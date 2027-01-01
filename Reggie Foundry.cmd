@echo off
setlocal
cd /d "%~dp0"
set "APP_PYTHON=.venv\Scripts\python.exe"
if not exist "%APP_PYTHON%" set "APP_PYTHON=python"
"%APP_PYTHON%" -X utf8 suite.py foundry
if errorlevel 1 pause
