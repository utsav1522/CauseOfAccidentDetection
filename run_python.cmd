@echo off
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Virtual environment python not found: %PY%
  echo Create it with: py -3.10 -m venv .venv
  exit /b 1
)
"%PY%" %*
exit /b %ERRORLEVEL%
