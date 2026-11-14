# Person C: build the shared validation suite and the CPU-only benchmark runner.
# Works on ANY Windows PC with MSYS2/MinGW GCC (g++ with OpenMP). No GPU needed.
#   .\benchmarks\build.ps1
param([string]$Compiler = 'g++')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    New-Item -ItemType Directory -Force -Path build | Out-Null
    $common = @('-std=c++17', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-fopenmp', '-ffp-contract=off',
                '-Iinclude', 'src/cpu/sequential.cpp', 'src/cpu/openmp.cpp')
    & $Compiler @common tests/shared/check.cpp -o build/shared-check.exe
    if ($LASTEXITCODE -ne 0) { throw 'shared-check build failed' }
    & $Compiler @common benchmarks/runner.cpp -o build/benchmark.exe
    if ($LASTEXITCODE -ne 0) { throw 'benchmark build failed' }
    Write-Host 'Built build\shared-check.exe and build\benchmark.exe'
} finally { Pop-Location }
