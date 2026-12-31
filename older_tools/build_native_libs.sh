#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DIR/native"

if command -v gcc >/dev/null 2>&1; then
  echo "[CPU] Compiling portable native_src/studio_runtime_cpu.c (-O3 -fopenmp; runtime AVX2+FMA CPUID dispatch)..."
  gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -fPIC \
    "$DIR/native_src/studio_runtime_cpu.c" \
    -o "$DIR/native/libstudio_runtime_cpu.so" -lm 2>/dev/null || \
  gcc -O3 -Wall -Wextra -Werror -shared -fPIC \
    "$DIR/native_src/studio_runtime_cpu.c" \
    -o "$DIR/native/libstudio_runtime_cpu.so" -lm
  echo "[CPU] Built native/libstudio_runtime_cpu.so OK."
else
  echo "[WARN] gcc not found on PATH; skipping CPU shared library build."
fi

if command -v nvcc >/dev/null 2>&1; then
  echo "[CUDA] Compiling multi-arch sm_80/sm_86/sm_89 + PTX libstudio_runtime_cuda.so..."
  nvcc -O3 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_89,code=compute_89 \
    --shared -Xcompiler -fPIC \
    "$DIR/native_src/studio_runtime_cuda.cu" \
    -o "$DIR/native/libstudio_runtime_cuda.so"
  echo "[CUDA] Built native/libstudio_runtime_cuda.so OK."
else
  echo "[CUDA] nvcc not found on PATH; skipping optional CUDA shared library build."
fi
