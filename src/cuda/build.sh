#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build
for tool in check timing; do
    "${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_86}" -Iinclude \
        -Xcompiler=-Wall,-Wextra,-Wpedantic,-ffp-contract=off \
        src/cuda/matmul.cu src/cpu/sequential.cpp "src/cuda/$tool.cpp" -o "build/cuda-$tool"
done
