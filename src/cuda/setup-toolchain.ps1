# Optional local CUDA toolchain for Windows. No installer, administrator access,
# driver changes or persistent environment changes. Existing CUDA users do not
# need this script. Archives and extracted NVIDIA licenses stay under build/.
$Version = '13.0.2'
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$destination = Join-Path $root 'build\cuda-toolkit'
$archives = Join-Path $root 'build\cuda-archives'
New-Item -ItemType Directory -Force $destination,$archives | Out-Null
$base = 'https://developer.download.nvidia.com/compute/cuda/redist/'
$manifest = Invoke-RestMethod "${base}redistrib_$Version.json"
foreach ($package in @('cuda_nvcc','cuda_crt','cuda_cudart','cuda_cccl','libnvvm')) {
    $entry = $manifest.$package.'windows-x86_64'
    if (!$entry.relative_path -or !$entry.sha256) { throw "Missing Windows package: $package" }
    $archive = Join-Path $archives (Split-Path $entry.relative_path -Leaf)
    if (!(Test-Path $archive)) {
        Write-Host "Downloading $package ($($entry.size) bytes)"
        Invoke-WebRequest "${base}$($entry.relative_path)" -OutFile "$archive.partial" -TimeoutSec 300
        Move-Item -LiteralPath "$archive.partial" -Destination $archive -Force
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "SHA256 mismatch: $archive. Remove the damaged archive and retry."
    }
    $extract = Join-Path $archives $package
    if (!(Test-Path $extract)) { Expand-Archive -LiteralPath $archive -DestinationPath $extract }
    $packageRoot = Get-ChildItem -LiteralPath $extract -Directory | Select-Object -First 1
    if (!$packageRoot) { throw "Empty archive: $package" }
    foreach ($item in Get-ChildItem -LiteralPath $packageRoot.FullName) {
        if ($item.PSIsContainer) {
            $target = Join-Path $destination $item.Name
            New-Item -ItemType Directory -Force $target | Out-Null
            Copy-Item -Path (Join-Path $item.FullName '*') -Destination $target -Recurse -Force
        }
    }
}
$manifest | ConvertTo-Json -Depth 20 | Set-Content (Join-Path $archives "redistrib_$Version.json")
Write-Host "CUDA toolkit available at $destination. Build with .\src\cuda\build.ps1"
