@echo off
setlocal
title LosslessQuinaryStudio Prototype
echo ====================================================================
echo   LosslessQuinaryStudio Prototype (Base-3 / Base-5, ^<=1 GB RAM)
echo   License: PolyForm Noncommercial License 1.0.0
echo ====================================================================
call "%~dp0find_python.bat" "tkinter,numpy"
if not defined PYEXE (
    echo [ERROR] No Python 3.10+ with tkinter and numpy was found.
    echo Set STUDIO_PYTHON to the full path of a python.exe that has them.
    pause
    exit /b 1
)
echo Using %PYEXE%
if not exist "%~dp0native\studio_runtime_cpu.dll" echo [WARN] Processor runtime missing. Run build_native_dlls.bat first.
"%PYEXE%" -X utf8 "%~dp0studio_gui.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo Studio exited with error code %RC%.
    pause
)
exit /b %RC%
