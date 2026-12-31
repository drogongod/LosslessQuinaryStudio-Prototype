@echo off
setlocal
rem Optional graphics card engine. Needs the NVIDIA CUDA toolkit (nvcc) and Visual Studio C++ build tools.
where nvcc >nul 2>nul || (echo nvcc not found: skipping the optional graphics card engine. & exit /b 0)
where cl >nul 2>nul && goto build
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
for /f "tokens=*" %%I in ('vswhere.exe -products * -property installationPath') do if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VC=%%I\VC\Auxiliary\Build\vcvars64.bat"
if not defined VC (echo Visual Studio C++ build tools not found: skipping the optional graphics card engine. & exit /b 0)
call "%VC%" >nul
:build
nvcc -O3 -std=c++17 -gencode arch=compute_75,code=compute_75 -gencode arch=compute_89,code=sm_89 --shared "%~dp0egypt_card.cu" -o "%~dp0egypt_card.dll" || (echo GRAPHICS CARD BUILD FAILED & exit /b 1)
echo BUILT GRAPHICS CARD ENGINE
del "%~dp0egypt_card.exp" "%~dp0egypt_card.lib" 2>nul
exit /b 0
