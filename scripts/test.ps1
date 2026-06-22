# ===========================================================================
#  scripts/test.ps1
# ===========================================================================
#  Build (if needed) and run the correctness test suite. Returns the test
#  program's exit code, so it works as a CI gate:
#
#      pwsh -File scripts/test.ps1
#      pwsh -File scripts/test.ps1 -Arch sm_86
# ===========================================================================
param(
    [string]$Arch = "sm_75"
)

$ErrorActionPreference = "Stop"
$root  = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"
$exe   = Join-Path $build "tests.exe"

# (Re)build everything to be safe, then run the test executable.
& (Join-Path $PSScriptRoot "build.ps1") -Arch $Arch

Write-Host "==> Running tests ..."
& $exe
$code = $LASTEXITCODE
if ($code -eq 0) { Write-Host "==> ALL TESTS PASSED" }
else             { Write-Host "==> TESTS FAILED (exit $code)" }
exit $code
