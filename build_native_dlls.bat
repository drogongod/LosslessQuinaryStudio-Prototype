@echo off
setlocal
echo ====================================================================
echo   Building LosslessQuinaryStudio Native DLLs (CPU + optional CUDA)
echo ====================================================================
if not exist "%~dp0native" mkdir "%~dp0native"

where gcc >nul 2>nul
if errorlevel 1 (
    echo [WARN] gcc not found on PATH. Install MinGW-w64 / MSYS2 to build studio_runtime_cpu.dll.
) else (
    echo [CPU] Compiling portable standalone native_src\studio_runtime_cpu.c [-O3 -fopenmp -static; runtime AVX2+FMA CPUID dispatch]...
    gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -static "%~dp0native_src\studio_runtime_cpu.c" -o "%~dp0native\studio_runtime_cpu.dll" -lm 2>nul || (
        gcc -O3 -Wall -Wextra -Werror -shared -static "%~dp0native_src\studio_runtime_cpu.c" -o "%~dp0native\studio_runtime_cpu.dll" -lm
    )
    if errorlevel 1 (
        echo [ERROR] CPU DLL build failed.
        exit /b 1
    )
    echo [CPU] Built native\studio_runtime_cpu.dll OK.
)

where nvcc >nul 2>nul
if errorlevel 1 (
    echo [CUDA] nvcc not found on PATH; skipping optional studio_runtime_cuda.dll.
) else (
    echo [CUDA] Compiling multi-arch sm_80/sm_86/sm_89 + PTX studio_runtime_cuda.dll...
    nvcc -O3 ^
      -gencode arch=compute_80,code=sm_80 ^
      -gencode arch=compute_86,code=sm_86 ^
      -gencode arch=compute_89,code=sm_89 ^
      -gencode arch=compute_89,code=compute_89 ^
      --shared -Xcompiler "/MD" ^
      "%~dp0native_src\studio_runtime_cuda.cu" ^
      -o "%~dp0native\studio_runtime_cuda.dll"
    if errorlevel 1 (
        echo [ERROR] CUDA DLL build failed.
        exit /b 1
    )
    echo [CUDA] Built native\studio_runtime_cuda.dll OK.
)

echo Done.
