# Person C: build the benchmark runner WITH CUDA. Run this ONLY on the RTX 3060 machine.
# Open "x64 Native Tools Command Prompt for VS 2022" -> start powershell -> run this script,
# (or use the same shell setup Person B uses for src\cuda\build.ps1).
# This follows the exact flags documented in docs/person-b/integration-check.md.
#   .\benchmarks\build-cuda.ps1
param([string]$Nvcc = 'nvcc', [string]$Architecture = 'sm_86')
$ErrorActionPreference = 'Stop'
if ($Architecture -notmatch '^(sm|compute)_[0-9]+[a-z]?$') { throw 'Invalid CUDA architecture' }
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    New-Item -ItemType Directory -Force -Path build | Out-Null
    & $Nvcc -std=c++17 -O3 "-arch=$Architecture" -Iinclude -DPDC_WITH_CUDA `
        -Xcompiler '/W4,/openmp:llvm,/fp:strict' `
        src/cuda/matmul.cu src/cpu/sequential.cpp src/cpu/openmp.cpp benchmarks/runner.cpp `
        -o build/benchmark-cuda.exe
    if ($LASTEXITCODE -ne 0) { throw 'CUDA benchmark build failed' }
    Write-Host 'Built build\benchmark-cuda.exe'
    Write-Host 'If it fails to start, put MSVC''s libomp140.x86_64.dll folder on PATH (see docs/person-b/integration-check.md).'
} finally { Pop-Location }
