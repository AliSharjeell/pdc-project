# Run after build.ps1. Heavy sequential references (especially 4096) can take
# minutes. Each file contains raw samples and all six GPU configurations.
param([int[]]$Sizes = @(128,256,512,1024,2048,4096), [int]$Repeats = 3,
      [ValidateSet('random','mixed','pattern','small','large')][string]$InputKind = 'random',
      [uint32]$Seed = 2026)
$ErrorActionPreference = 'Stop'
if ($Repeats -le 0 -or !$Sizes -or ($Sizes | Where-Object { $_ -le 0 })) { throw 'Sizes and repeats must be positive' }
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$executable = Join-Path $root 'build\cuda-timing.exe'
if (!(Test-Path $executable)) { throw 'Build first with .\src\cuda\build.ps1' }
foreach ($n in $Sizes) {
    $log = Join-Path $root "docs\person-b\timings-$InputKind-$n-seed$Seed.txt"
    Write-Host "Running N=$n input=$InputKind seed=$Seed repeats=$Repeats"
    & $executable $n $Repeats "--input=$InputKind" "--seed=$Seed" 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "CUDA experiment failed; inspect $log" }
}
