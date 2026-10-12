param([string]$Compiler = 'g++')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path build | Out-Null
    $common = @('-std=c++17', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-fopenmp', '-Iinclude', 'src/cpu/sequential.cpp', 'src/cpu/openmp.cpp')
    & $Compiler @common tests/cpu/check.cpp -o build/cpu-check.exe
    if ($LASTEXITCODE -ne 0) { throw 'CPU check build failed' }
    if (Test-Path src/cpu/timing.cpp) {
        & $Compiler @common src/cpu/timing.cpp -o build/cpu-timing.exe
        if ($LASTEXITCODE -ne 0) { throw 'CPU timing build failed' }
    }
} finally { Pop-Location }
