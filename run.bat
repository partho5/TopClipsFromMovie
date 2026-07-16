@echo off
cd /d "%~dp0"

if not exist "venv\" (
    echo ERROR: venv not found. Run once:
    echo   python -m venv venv ^&^& venv\Scripts\activate ^&^& pip install -r requirements.txt
    exit /b 1
)

call venv\Scripts\activate.bat
python download.py %*
