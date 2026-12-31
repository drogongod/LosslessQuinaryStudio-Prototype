@echo off
rem Builds the two early test engines that FINDINGS.md calls A and B. Needs gcc (MinGW-w64) on PATH.
gcc -O3 -mavx2 -fopenmp -Wall -Wextra -shared -static "%~dp0egypt5.c" -o "%~dp0egypt5.dll" && echo BUILT A
gcc -O3 -mavx2 -fopenmp -Wall -Wextra -shared -static "%~dp0egypt5s.c" -o "%~dp0egypt5s.dll" && echo BUILT B
