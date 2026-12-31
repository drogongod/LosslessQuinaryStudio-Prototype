#!/bin/sh
# Linux build. Not tested yet; x86-64 with AVX2 only.
cd "$(dirname "$0")" || exit 1
for n in egypt5 egypt5s egypt_model; do gcc -O3 -mavx2 -mbmi2 -mpopcnt -fopenmp -Wall -Wextra -shared -fPIC $n.c -o $n.so && echo "BUILT $n"; done
