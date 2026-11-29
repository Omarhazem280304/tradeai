@echo off
cd /d "%~dp0"
set "TRADEAI_PY=%LocalAppData%\Python\bin\python.exe"
if exist "%TRADEAI_PY%" (
  "%TRADEAI_PY%" -m tradeai.cli app
) else (
  py -3 -m tradeai.cli app
)
if errorlevel 1 pause
