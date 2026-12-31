@echo off
rem Needs gcc (MinGW-w64) on PATH.
gcc -O3 -mavx2 -fopenmp -Wall -Wextra -shared -static "%~dp0egypt5.c" -o "%~dp0egypt5.dll" && echo BUILT
gcc -O3 -mavx2 -fopenmp -Wall -Wextra -shared -static "%~dp0egypt5s.c" -o "%~dp0egypt5s.dll" && echo BUILT SPILLOVER
gcc -O3 -mavx2 -mbmi2 -mpopcnt -fopenmp -Wall -Wextra -shared -static "%~dp0egypt_model.c" -o "%~dp0egypt_model.dll" && echo BUILT WHOLE MODEL
set "BUILT=%ERRORLEVEL%"
call "%~dp0build_card.bat"
exit /b %BUILT%
