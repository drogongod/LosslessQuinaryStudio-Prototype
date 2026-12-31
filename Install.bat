@echo off
setlocal
title LosslessQuinaryStudio - install
cd /d "%~dp0"
echo Setting up LosslessQuinaryStudio in this folder. Nothing outside it is changed.
echo.
set "PY="
for %%P in ("py -3" "python" "python3") do if not defined PY call :try %%P
if not defined PY (
    echo Python 3.10 or newer was not found.
    echo Get it from https://www.python.org/downloads/ , tick "Add python.exe to PATH", then run this again.
    pause
    exit /b 1
)
echo Using %PY%
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
if not exist "egypt\egypt_engine.dll" (
    echo.
    echo NOTE: the engine is not in this folder. Download the ready-to-run zip from the Releases page instead,
    echo or build it with egypt\build.bat ^(needs gcc^).
    pause
    exit /b 1
)
echo.
echo Checking the engine on this computer...
".venv\Scripts\python.exe" tests\test_quick.py || goto failed
echo.
echo Done. Double-click "Start Studio.bat" to begin.
pause
exit /b 0
:failed
echo.
echo Something went wrong. The lines above say what.
pause
exit /b 1
:try
%~1 -c "import sys,tkinter; sys.exit(0 if sys.version_info[:2]>=(3,10) else 1)" >nul 2>nul && set "PY=%~1"
exit /b 0
