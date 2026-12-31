@echo off
rem Builds the engine. Needs gcc (MinGW-w64) on PATH. Then tries the optional graphics card engine.
where gcc >nul 2>nul || (echo gcc was not found. Install MinGW-w64, or download the ready-built zip from the Releases page. & exit /b 1)
gcc -O3 -mavx2 -mbmi2 -mpopcnt -fopenmp -Wall -Wextra -shared -static "%~dp0egypt_model.c" -o "%~dp0egypt_engine.dll" || exit /b 1
echo BUILT PROCESSOR ENGINE
call "%~dp0build_card.bat"
