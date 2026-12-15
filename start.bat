@echo off
rem Opens lora-captioner. Double-click this file.
rem The first time, it sets up a Python environment in .venv (about a minute).
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo lora-captioner needs Python 3.11 or newer: https://www.python.org/downloads/
  pause
  exit /b 1
)

set "SETUP="
if not exist ".venv\Scripts\python.exe" set "SETUP=1"
if not defined SETUP (
  fc /b requirements.txt .venv\requirements.txt >nul 2>nul || set "SETUP=1"
)
if defined SETUP (
  echo Setting up lora-captioner ^(first time only^)...
  if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || goto :failed
  )
  ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt || goto :failed
  copy /y requirements.txt .venv\requirements.txt >nul
)

".venv\Scripts\python.exe" app.py %*
pause
exit /b 0

:failed
echo Setup failed. See the messages above.
pause
exit /b 1
