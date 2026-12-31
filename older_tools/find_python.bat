@echo off
rem Sets PYEXE to a real Python that can import %1 (comma-separated modules).
rem Order: STUDIO_PYTHON, conda envs, py launcher, python on PATH.
set "PYEXE="
set "NEED=%~1"
if "%NEED%"=="" set "NEED=tkinter,numpy"
if defined STUDIO_PYTHON call :try "%STUDIO_PYTHON%"
if not defined PYEXE for /d %%D in ("%USERPROFILE%\.conda\envs\*" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniconda3\envs\*" "%USERPROFILE%\anaconda3" "%USERPROFILE%\anaconda3\envs\*") do if not defined PYEXE call :try "%%~D\python.exe"
if not defined PYEXE for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do if not defined PYEXE call :try "%%P"
if not defined PYEXE for /f "delims=" %%P in ('where python 2^>nul') do if not defined PYEXE call :try "%%P"
if defined PYEXE exit /b 0
exit /b 1
:try
if not exist "%~1" exit /b 1
"%~1" -c "import sys,%NEED%; sys.exit(0 if sys.version_info[:2]>=(3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PYEXE=%~1"
exit /b 0
