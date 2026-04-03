@echo off
title TimesFM Forecaster
echo ============================================================
echo   TimesFM Forecaster - Browser GUI Setup
echo ============================================================
echo.

:: Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+ from python.org
    pause
    exit /b 1
)

:: Install dependencies
echo Installing dependencies...
pip install -r gui\requirements.txt -q
if errorlevel 1 (
    echo.
    echo WARNING: Some dependencies may have failed to install.
    echo Make sure you have Python 3.10+ and pip installed.
    echo.
)

:: Install timesfm package itself
echo Installing timesfm package...
pip install -e . -q

:: Launch the app
echo.
echo ============================================================
echo   Starting TimesFM Forecaster...
echo   The browser will open automatically at http://localhost:7860
echo   Press Ctrl+C to stop the server.
echo ============================================================
echo.
python gui\app.py

pause
