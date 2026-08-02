@echo off
:: RSS Intelligence Platform — API Backend Launcher
:: Always uses the project venv so all dependencies (qdrant-client, etc.) are available.

set SCRIPT_DIR=%~dp0
set VENV_PYTHON=%SCRIPT_DIR%venv\Scripts\python.exe
set API_DIR=%SCRIPT_DIR%processing

echo Starting RSS Intelligence API with venv Python...
echo Venv: %VENV_PYTHON%
echo Working dir: %API_DIR%

cd /d "%API_DIR%"
"%VENV_PYTHON%" api_backend.py
