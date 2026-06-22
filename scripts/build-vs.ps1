# ===========================================================================
#  scripts/build-vs.ps1
# ===========================================================================
#  Build the Visual Studio solution from the command line with MSBuild. This is
#  the same thing that happens when you press Build in the IDE; handy for CI or
#  a quick check without opening Visual Studio.
#
#      pwsh -File scripts/build-vs.ps1                       # Release|x64
#      pwsh -File scripts/build-vs.ps1 -Configuration Debug
# ===========================================================================
param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$root  = Split-Path -Parent $PSScriptRoot
$sln   = Join-Path $root "vs\schonhage-strassen-cuda.sln"
$vcenv = Join-Path $PSScriptRoot "_vcenv.bat"

Write-Host "==> MSBuild $Configuration|x64 ..."
& $vcenv msbuild $sln /p:Configuration=$Configuration /p:Platform=x64 /m /v:minimal /nologo
if ($LASTEXITCODE -ne 0) { throw "msbuild failed" }
Write-Host "==> Built build\$Configuration\ssa_demo.exe"
