#!/usr/bin/env sh
# Person C: CPU-only build for Linux/WSL/macOS-with-GCC.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
COMMON="-std=c++17 -O3 -Wall -Wextra -Wpedantic -fopenmp -ffp-contract=off -Iinclude src/cpu/sequential.cpp src/cpu/openmp.cpp"
"${CXX:-g++}" $COMMON tests/shared/check.cpp -o build/shared-check
"${CXX:-g++}" $COMMON benchmarks/runner.cpp -o build/benchmark
echo "Built build/shared-check and build/benchmark"
