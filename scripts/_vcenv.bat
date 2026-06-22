@echo off
REM ===========================================================================
REM  scripts\_vcenv.bat
REM ===========================================================================
REM  Internal helper. Locates a Visual Studio installation that has the C++
REM  toolset, loads its x64 build environment (so nvcc can find cl.exe, the
REM  MSVC headers, and the Windows SDK), then runs whatever command is passed
REM  as arguments -- e.g.  _vcenv.bat nvcc ...   or   _vcenv.bat msbuild ...
REM
REM  Detection order:
REM    1. vswhere (the official VS locator) -> newest install with VC tools
REM    2. a hardcoded fallback path (this machine's VS 2026 Community)
REM
REM  Pass ABSOLUTE paths to the wrapped command, because vcvars64.bat may change
REM  the current working directory.
REM ===========================================================================
setlocal EnableDelayedExpansion

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSPATH="
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
)

set "VCVARS="
if defined VSPATH if exist "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=!VSPATH!\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist "!VCVARS!" (
    echo [_vcenv] ERROR: could not find vcvars64.bat. Edit the fallback path in scripts\_vcenv.bat. 1>&2
    exit /b 1
)

call "!VCVARS!" >nul 2>&1
%*
exit /b %errorlevel%
