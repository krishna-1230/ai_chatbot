@echo off
cd /d "%~dp0"
IF NOT EXIST venv\Scripts\python.exe (
    echo Virtual environment not found. Run:
    echo     python -m venv venv
    echo     venv\Scripts\pip install -r requirements.txt
    echo     venv\Scripts\python nltk_download.py
    pause
    exit /b 1
)
venv\Scripts\python main.py
pause
