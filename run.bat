@echo off
rem Full pipeline: fmftp movie ID -> download -> extract clips -> schedule to Facebook
setlocal

cd /d "%~dp0"

if not exist ".venv\" (
    echo ERROR: .venv not found. Run once:
    echo   python -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
    exit /b 1
)

call .venv\Scripts\activate.bat

if "%~1"=="" (
    set /p MOVIE_ID="Enter fmftp movie ID: "
) else (
    set MOVIE_ID=%~1
)

python download.py %MOVIE_ID% %2 %3 %4 %5
