@echo off
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv || goto errore
)
.venv\Scripts\python -m pip install -q -r requirements.txt || goto errore
start "" http://localhost:8000
.venv\Scripts\python -m predittore.live
pause
exit /b
:errore
echo Serve Python 3.10 o superiore: https://www.python.org/downloads/
pause
