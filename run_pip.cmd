@echo off
setlocal
set "ROOT=%~dp0"
set "PIP=%ROOT%.venv\Scripts\pip.exe"
if not exist "%PIP%" (
  echo [ERROR] Virtual environment pip not found: %PIP%
  echo Create it with: py -3.10 -m venv .venv
  exit /b 1
)
"%PIP%" %*
exit /b %ERRORLEVEL%
