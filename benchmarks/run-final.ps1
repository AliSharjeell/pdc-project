# Person C: the agreed final measurement protocol, one command.
# Run on the i5-10400 + RTX 3060 machine with build\benchmark-cuda.exe (or CPU-only exe for a dry run).
#   .\benchmarks\run-final.ps1 -Label "i5-10400+RTX3060" -Exe build\benchmark-cuda.exe -Cuda
# Time: the 4096 sequential baseline alone takes several minutes. Results are APPENDED to
# results\benchmark.csv, so you can stop and continue (delete the CSV to start from scratch).
param([Parameter(Mandatory)][string]$Label,
      [string]$Exe = 'build\benchmark.exe',
      [switch]$Cuda,
      [string]$Csv = 'results\benchmark.csv',
      [int]$Seed = 2026,
      [int]$CollapsedMaxN = 1024)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (!(Test-Path $Exe)) { throw "Build first: $Exe not found" }
    New-Item -ItemType Directory -Force -Path results | Out-Null
    $cudaArgs = @(); if ($Cuda) { $cudaArgs = @('--cuda') }
    function Run([string[]]$Arguments) {
        Write-Host "`n>>> $Exe $($Arguments -join ' ')" -ForegroundColor Cyan
        & $Exe @Arguments @cudaArgs "--csv=$Csv" "--label=$Label" "--collapsed-max-n=$CollapsedMaxN" 2>&1 |
            Tee-Object -FilePath results\run-log.txt -Append
        if ($LASTEXITCODE -ne 0) { throw "Run failed (exit $LASTEXITCODE); see results\run-log.txt" }
    }
    # 1. Main comparison: dense random in [-1,1]. Fewer sequential repeats for the heavy sizes.
    Run @('--sizes=128,256,512,1024', '--repeats=10', '--seq-repeats=10', "--seed=$Seed", '--cpu=full')
    Run @('--sizes=2048', '--repeats=5', '--seq-repeats=3', "--seed=$Seed", '--cpu=focused')
    Run @('--sizes=4096', '--repeats=5', '--seq-repeats=1', "--seed=$Seed", '--cpu=focused')
    # 2. Tile-edge check: N does not divide the tile size.
    Run @('--sizes=1025', '--input=mixed', '--repeats=5', '--seq-repeats=3', "--seed=$Seed", '--cpu=focused')
    Run @('--sizes=2051', '--input=random', '--repeats=3', '--seq-repeats=1', "--seed=$Seed", '--cpu=focused')
    # 3. Numerical stress: magnitudes 0.01 / 1 / 100 and cancellation.
    foreach ($kind in 'mixed', 'small', 'large') {
        Run @('--sizes=512', "--input=$kind", '--repeats=5', '--seq-repeats=5', "--seed=$Seed", '--cpu=focused')
    }
    New-Item -ItemType Directory -Force -Path results\final | Out-Null
    Copy-Item $Csv results\final\benchmark.csv -Force
    Write-Host "`nDone. Copy committed to results\final\benchmark.csv. Next: python benchmarks\plot.py --csv results\final\benchmark.csv --machine `"$Label`"" -ForegroundColor Green
} finally { Pop-Location }
