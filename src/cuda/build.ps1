param([string]$Nvcc = '', [string]$Architecture = 'sm_86')
$ErrorActionPreference = 'Stop'
if ($Architecture -notmatch '^(sm|compute)_[0-9]+[a-z]?$') { throw 'Invalid CUDA architecture' }
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (!$Nvcc) {
    $command = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($command) { $Nvcc = $command.Source }
    elseif ($env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { $Nvcc = "$env:CUDA_PATH\bin\nvcc.exe" }
    elseif (Test-Path "$root\build\cuda-toolkit\bin\nvcc.exe") { $Nvcc = "$root\build\cuda-toolkit\bin\nvcc.exe" }
    else { throw 'nvcc not found. Install CUDA Toolkit, set CUDA_PATH, or pass -Nvcc.' }
}
if (!(Get-Command cl -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (!(Test-Path $vswhere)) { throw 'MSVC not found. Run in an x64 Native Tools shell.' }
    $installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$installation) { throw 'Install Visual Studio C++ Build Tools and Windows SDK.' }
    $vcvars = Join-Path $installation 'VC\Auxiliary\Build\vcvars64.bat'
    New-Item -ItemType Directory -Force (Join-Path $root 'build') | Out-Null
    $environmentScript = Join-Path $root 'build\initialize-msvc.cmd'
    $environmentLog = Join-Path $root 'build\msvc-environment.log'
    @('@echo off', "call `"$vcvars`" >`"$environmentLog`" 2>&1", 'if errorlevel 1 exit /b 1', 'set') |
        Set-Content -LiteralPath $environmentScript -Encoding ascii
    $environment = & cmd.exe /d /c $environmentScript
    if ($LASTEXITCODE -ne 0) { throw "MSVC environment initialization failed; see $environmentLog" }
    foreach ($line in $environment) {
        if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
    }
}
# Prefer the optional repository-local SDK when it exists. Some Build Tools
# installations have MSVC but no usable SDK despite stale registry entries.
$sdkHeaders = Join-Path $root 'build\windows-sdk\microsoft.windows.sdk.cpp\c'
$sdkLibraries = Join-Path $root 'build\windows-sdk\microsoft.windows.sdk.cpp.x64\c'
if (Test-Path "$sdkHeaders\Include") {
    $sdkVersion = Get-ChildItem "$sdkHeaders\Include" -Directory | Sort-Object Name -Descending | Select-Object -First 1
    $sdkInclude = Join-Path $sdkHeaders "Include\$($sdkVersion.Name)"
    $sdkLib = $sdkLibraries
    if (!(Test-Path "$sdkInclude\ucrt\corecrt.h") -or !(Test-Path "$sdkLib\um\x64\kernel32.lib")) {
        throw 'Local Windows SDK is incomplete. Run .\src\cuda\setup-windows-sdk.ps1'
    }
    $env:INCLUDE = "$sdkInclude\ucrt;$sdkInclude\shared;$sdkInclude\um;$sdkInclude\winrt;" + $env:INCLUDE
    $env:LIB = "$sdkLib\ucrt\x64;$sdkLib\um\x64;" + $env:LIB
    $env:PATH = "$sdkHeaders\bin\$($sdkVersion.Name)\x64;" + $env:PATH
}
Push-Location $root
try {
    New-Item -ItemType Directory -Force build | Out-Null
    $common = @('-std=c++17', '-O3', "-arch=$Architecture", '-Iinclude', '-Xcompiler', '/W4,/fp:strict',
                'src/cuda/matmul.cu', 'src/cpu/sequential.cpp')
    & $Nvcc @common src/cuda/check.cpp -o build/cuda-check.exe
    if ($LASTEXITCODE -ne 0) { throw 'CUDA check build failed' }
    & $Nvcc @common src/cuda/timing.cpp -o build/cuda-timing.exe
    if ($LASTEXITCODE -ne 0) { throw 'CUDA timing build failed' }
} finally { Pop-Location }
