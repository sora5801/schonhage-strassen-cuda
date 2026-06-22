# 04 — Build, run, and troubleshoot

Three independent ways to build the same three artifacts — `ssa_demo`,
`ssa_tests`, and the `ssa_core` it shares — plus the Windows/CUDA toolchain facts
a learner hits, and a troubleshooting list. The build files are
[`CMakeLists.txt`](../CMakeLists.txt),
[`vs/ssa_demo.vcxproj`](../vs/ssa_demo.vcxproj), and the PowerShell helpers in
[`scripts/`](../scripts/).

---

## 0. Verified environment

Everything below was built and tested on:

| Component | Version |
|-----------|---------|
| GPU | NVIDIA GeForce RTX 2080 SUPER — Turing, **sm_75**, 8 GB |
| CUDA Toolkit | **13.3** (`nvcc` V13.3.33) |
| Visual Studio | **2026 Community** — PlatformToolset **v145**, MSVC 14.51 |
| Windows SDK | **10.0.26100.0** |

The CUDA 13.3 "build customizations" were already registered with Visual Studio
(under `…\VC\v180\BuildCustomizations\CUDA 13.3.props/.targets`), which is what
lets the `.vcxproj` and CMake's VS generator drive `nvcc`.

## 1. nvcc scripts (no IDE)

The quickest path. From the repository root:

```powershell
pwsh -File scripts/build.ps1            # -> build/ssa_demo.exe and build/tests.exe
build/ssa_demo.exe                      # run the guided demo
pwsh -File scripts/test.ps1             # build + run the correctness suite (CI gate)
```

Target a different GPU with `-Arch`:

```powershell
pwsh -File scripts/build.ps1 -Arch sm_86      # e.g. an Ampere card
```

These scripts call [`scripts/_vcenv.bat`](../scripts/_vcenv.bat), which loads the
Visual Studio x64 build environment (see §4) and then runs `nvcc`. The compile
line is simply `nvcc -arch=sm_75 -O2 -std=c++17 -I include <sources> -o <exe>`.

## 2. Visual Studio

Open [`vs/schonhage-strassen-cuda.sln`](../vs/schonhage-strassen-cuda.sln),
choose **Release | x64**, and press **F5** (or Build → Build Solution). The
executable is written to `build/Release/ssa_demo.exe`.

Command-line equivalent (uses MSBuild):

```powershell
pwsh -File scripts/build-vs.ps1                       # Release|x64
pwsh -File scripts/build-vs.ps1 -Configuration Debug
```

Target a different GPU by editing `<CodeGeneration>compute_75,sm_75</CodeGeneration>`
in [`vs/ssa_demo.vcxproj`](../vs/ssa_demo.vcxproj). To open in a different VS/CUDA
version, change `<PlatformToolset>` and the two `CUDA 13.3.props/.targets` import
names to match your installed toolkit.

## 3. CMake + CTest (cross-platform)

```powershell
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cmake --config Release
ctest --test-dir build-cmake -C Release --output-on-failure
```

`CMAKE_CUDA_ARCHITECTURES` selects the GPU (`75` = RTX 2080). On Windows, run
these from a Visual Studio "x64 Native Tools" prompt (or wrap with
`scripts/_vcenv.bat`) so CMake finds `nvcc` and `cl.exe`. `CMakeLists.txt` builds
`ssa_core` as a static library and links it into both `ssa_demo` and `ssa_tests`,
and registers the tests with CTest.

## 4. Why builds must run inside the VS environment

`nvcc` is only the *device* compiler. For host code it drives the MSVC host
compiler `cl.exe`, and it needs the MSVC headers/libs and the Windows SDK on the
include/lib paths. Those are set up by `vcvars64.bat`. If you run `nvcc` from a
plain shell you get:

```
nvcc fatal : Cannot find compiler 'cl.exe' in PATH
```

[`scripts/_vcenv.bat`](../scripts/_vcenv.bat) handles this portably: it locates a
VS install with the C++ toolset via **vswhere** (`vswhere -latest -requires
Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`),
falls back to a hardcoded path, calls that install's `vcvars64.bat`, and then
runs whatever command you passed (`nvcc …` or `msbuild …`).

## 5. Troubleshooting

**`nvcc fatal : Cannot find compiler 'cl.exe' in PATH`**
You are not in a VS build environment. Use the provided scripts, or open an "x64
Native Tools Command Prompt for VS", or run `vcvars64.bat` first.

**Errors about `__int128` / `unsigned __int128`**
MSVC (the Windows host compiler) does not support `__int128`. This codebase is
deliberately `__int128`-free — all 64×64→128 multiplies go through `mul_wide`
(`_umul128` on host, `__umul64hi` on device). If you add code, do the same; do
not introduce `__int128` in code that compiles on the host.
(Background: [03-cuda-design.md §4](03-cuda-design.md#4-one-implementation-two-targets-host-__device__).)

**`no kernel image is available for execution on the device` (at run time)**
The binary was built for a different GPU architecture than yours. Rebuild with
the right `sm_XX` (`-Arch`, `-DCMAKE_CUDA_ARCHITECTURES`, or the `.vcxproj`
`CodeGeneration`). Note the project builds `compute_75` PTX as well as `sm_75`
SASS, so the binary can still run on **newer** GPUs via JIT — only *older* than
the target will fail.

**The MSBuild/CMake build can't find the CUDA customizations**
Your CUDA toolkit's VS integration is not registered for your VS version. Either
install the matching CUDA "Visual Studio Integration" component, or change the
`CUDA <ver>.props/.targets` import names in the `.vcxproj` to your version.

**Where do the outputs go?**
`build/` (nvcc scripts), `build/Release/` (Visual Studio / MSBuild),
`build-cmake/Release/` (CMake). All are git-ignored.

## 6. How to read the code

The sources are meant to be read top-to-bottom; each file opens with a long
header comment explaining its role and the reasoning. A good order:

1. [`include/ssa/ssa_modmath.cuh`](../include/ssa/ssa_modmath.cuh) — the field
   arithmetic (with [01-ntt-theory.md](01-ntt-theory.md) open alongside).
2. [`src/ntt/ntt.cu`](../src/ntt/ntt.cu) and
   [`src/ntt/ntt_multiply.cu`](../src/ntt/ntt_multiply.cu) — the NTT pipeline.
3. [`include/ssa/ssa_fermat.cuh`](../include/ssa/ssa_fermat.cuh) and
   [`src/ssa/ssa_multiply.cu`](../src/ssa/ssa_multiply.cu) — authentic SSA (with
   [02-schonhage-strassen-theory.md](02-schonhage-strassen-theory.md)).
4. [`tests/tests.cu`](../tests/tests.cu) and
   [`demo/demo.cu`](../demo/demo.cu) — how the APIs are exercised.
