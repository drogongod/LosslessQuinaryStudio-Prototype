#!/bin/sh
# Linux build of the processor engine. x86-64 with AVX2 only.
cd "$(dirname "$0")" || exit 1
gcc -O3 -mavx2 -mbmi2 -mpopcnt -fopenmp -Wall -Wextra -shared -fPIC egypt_model.c -o egypt_engine.so && echo "BUILT PROCESSOR ENGINE"
