@echo off
setlocal
cd /d "%~dp0"
title ARC 500 - Multifamily Development Feasibility
 echo Starting ARC 500 dashboard...
if not exist "housing_dashboard.py" goto missing
if not exist "requirements.txt" goto missing
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto failed
)
if not exist ".venv\Scripts\python.exe" goto failed
if not exist ".venv\arc500_pdf_ready" (
    echo Installing required Python libraries. Internet is needed for first setup.
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    echo ready>".venv\arc500_pdf_ready"
)
 echo Keep this window open while using the dashboard.
".venv\Scripts\python.exe" -m streamlit run "housing_dashboard.py" --server.address localhost --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:missing
 echo Please extract the entire ZIP before running this launcher.
 pause
 exit /b 1
:failed
 echo Setup or launch failed. Make sure Python 3 is installed and internet is available for setup.
 echo If the environment was moved, delete the .venv folder and try again.
 pause
 exit /b 1
