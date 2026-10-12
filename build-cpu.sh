#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Wpedantic -fopenmp -Iinclude \
    src/cpu/sequential.cpp src/cpu/openmp.cpp tests/cpu/check.cpp -o build/cpu-check
if [ -f src/cpu/timing.cpp ]; then
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Wpedantic -fopenmp -Iinclude \
        src/cpu/sequential.cpp src/cpu/openmp.cpp src/cpu/timing.cpp -o build/cpu-timing
fi
