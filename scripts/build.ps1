# ===========================================================================
#  scripts/build.ps1
# ===========================================================================
#  Command-line build (no Visual Studio IDE needed). Compiles the demo and the
#  test suite with nvcc into the build/ directory. Run from anywhere:
#
#      pwsh -File scripts/build.ps1               # default arch sm_75 (RTX 2080)
#      pwsh -File scripts/build.ps1 -Arch sm_86   # e.g. for an Ampere card
#
#  The heavy lifting (finding Visual Studio's environment) is done by
#  scripts/_vcenv.bat, which is also portable across machines via vswhere.
# ===========================================================================
param(
    [string]$Arch = "sm_75"   # target GPU compute capability
)

$ErrorActionPreference = "Stop"
$root  = Split-Path -Parent $PSScriptRoot          # repository root
$inc   = Join-Path $root "include"
$build = Join-Path $root "build"
$vcenv = Join-Path $PSScriptRoot "_vcenv.bat"
New-Item -ItemType Directory -Force $build | Out-Null

# Shared compiler flags.
$flags = @("-arch=$Arch", "-O2", "-std=c++17", "-I", $inc)

# Source groups.
$lib = @(
    (Join-Path $root "src\ntt\ntt.cu"),
    (Join-Path $root "src\ntt\ntt_multiply.cu"),
    (Join-Path $root "src\ssa\ssa_multiply.cu"),
    (Join-Path $root "src\util\ssa_bigint.cpp")
)

Write-Host "==> Building demo (build\ssa_demo.exe) for $Arch ..."
& $vcenv nvcc @flags (Join-Path $root "demo\demo.cu") @lib -o (Join-Path $build "ssa_demo.exe")
if ($LASTEXITCODE -ne 0) { throw "demo build failed" }

Write-Host "==> Building tests (build\tests.exe) for $Arch ..."
& $vcenv nvcc @flags (Join-Path $root "tests\tests.cu") @lib -o (Join-Path $build "tests.exe")
if ($LASTEXITCODE -ne 0) { throw "tests build failed" }

Write-Host "==> Done. Executables are in $build"
