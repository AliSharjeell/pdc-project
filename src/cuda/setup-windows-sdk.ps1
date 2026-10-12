# Optional local fallback when MSVC is installed without Windows SDK headers/libs.
# Microsoft NuGet packages remain under ignored build/; no system installation.
$Version = '10.0.26100.3916'
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$destination = Join-Path $root 'build\windows-sdk'
New-Item -ItemType Directory -Force $destination | Out-Null
foreach ($package in @('microsoft.windows.sdk.cpp','microsoft.windows.sdk.cpp.x64')) {
    $archive = Join-Path $destination "$package.$Version.zip"
    $extract = Join-Path $destination $package
    if (!(Test-Path $archive)) {
        Write-Host "Downloading Microsoft package $package $Version"
        Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$package/$Version/$package.$Version.nupkg" `
            -OutFile "$archive.partial" -TimeoutSec 300
        Move-Item -LiteralPath "$archive.partial" -Destination $archive -Force
    }
    if (!(Test-Path $extract)) { Expand-Archive -LiteralPath $archive -DestinationPath $extract }
}
Write-Host "Local SDK available under $destination. Run .\src\cuda\build.ps1"
