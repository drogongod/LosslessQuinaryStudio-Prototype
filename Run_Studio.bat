@echo off
setlocal
title LosslessQuinaryStudio Prototype
echo ====================================================================
echo   LosslessQuinaryStudio Prototype (Base-3 / Base-5, ^<=1 GB RAM)
echo   License: PolyForm Noncommercial License 1.0.0
echo ====================================================================
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found on PATH.
    echo Please install Python from https://www.python.org/downloads/
    pause
    exit /b 1
)
python "%~dp0studio_gui.py" %*
if errorlevel 1 (
    echo.
    echo Studio exited with error code %ERRORLEVEL%.
    pause
)
