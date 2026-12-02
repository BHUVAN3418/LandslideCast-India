@echo off
rem Opens the offline LandslideCast India dashboard in the default browser.
rem The dashboard is 1 self-contained HTML file. It needs no internet and no installation.
set "PAGE=%~dp0project\india\dashboard\LandslideCast_India.html"
if not exist "%PAGE%" (
  echo The dashboard file is missing: %PAGE%
  pause
  exit /b 1
)
start "" "%PAGE%"
