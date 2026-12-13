@echo off
cd /d "%~dp0"
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 is required: https://www.python.org/downloads/
  exit /b 1
)
py -3.11 install_benchmarks.py %*
exit /b %errorlevel%
