# schonhage-strassen-cuda

Fast large-integer multiplication on the GPU, built as **CUDA C++ study
material**. It implements two closely-related fast-multiplication algorithms,
from the approachable to the authentic, with every file commented heavily and a
companion set of theory documents in [`docs/`](docs/).

| Layer | What it is | Where the speed comes from |
|-------|------------|----------------------------|
| **NTT multiply** | Big-integer multiply via a Number-Theoretic Transform over the 64-bit prime field GF(p), p = 2⁶⁴ − 2³² + 1 (the "Goldilocks" prime) | The Convolution Theorem turns an O(n²) multiply into O(n log n): transform, multiply pointwise, inverse-transform. Exact integer arithmetic, no rounding. |
| **Schönhage–Strassen** | The *authentic* algorithm: the transform runs in the **Fermat ring Z/(2ⁿ + 1)**, where the number 2 is a root of unity | Because 2 is a root of unity, every twiddle-factor multiplication is just a **bit shift** (plus a sign flip). No general multiplies inside the transform — that is Schönhage and Strassen's 1971 insight. |

Both run on the GPU, and both are verified bit-for-bit against an O(n²)
schoolbook reference (and against each other).

> **Why two algorithms?** The NTT layer is the clean, modern way to *realize*
> the FFT-multiplication idea and is easy to verify, so it is the on-ramp. The
> Fermat-ring layer is the genuine Schönhage–Strassen and shows *why* it is
> special (shift-based butterflies). Reading them side by side is the point.

---

## Quick start

**Requirements**

- An NVIDIA GPU (developed/tested on an **RTX 2080 SUPER**, compute capability
  **sm_75**).
- **CUDA Toolkit 13.x** (developed on 13.3).
- On Windows: **Visual Studio 2022/2026** with the C++ workload (provides the
  host compiler `cl.exe` that `nvcc` drives).

**Build & run the demo (three equivalent ways)**

```powershell
# 1) One-line nvcc script (no IDE needed)
pwsh -File scripts/build.ps1            # -> build/ssa_demo.exe, build/tests.exe
build/ssa_demo.exe

# 2) Visual Studio
#    open vs/schonhage-strassen-cuda.sln, pick Release|x64, press F5
#    (or from the command line:)
pwsh -File scripts/build-vs.ps1         # -> build/Release/ssa_demo.exe

# 3) CMake + CTest
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cmake --config Release
ctest --test-dir build-cmake -C Release
```

Run the test suite any time with `pwsh -File scripts/test.ps1`.

> Building for a different GPU? Pass the architecture through:
> `scripts/build.ps1 -Arch sm_86`, or `-DCMAKE_CUDA_ARCHITECTURES=86`, or edit
> `CodeGeneration` in `vs/ssa_demo.vcxproj`.

---

## What the demo shows

Sample run on an RTX 2080 SUPER (abridged):

```
Part 1  -  A tiny multiply you can check by eye
  123456789 * 987654321 = 121932631112635269   [NTT match] [SSA match]
  111111111 * 111111111 = 12345678987654321     (the digit "pyramid")

Part 2  -  Correctness on random operands (vs schoolbook + a mod-p checksum)
  128 / 1024 / 8192 / 65536 bits ............... all match

Part 3  -  Timing: schoolbook (CPU) vs NTT (GPU) vs SSA (GPU)
  bits      schoolbook(ms)  NTT-GPU(ms)  SSA-GPU(ms)
  4096      0.02            0.96         0.74
  65536     3.70            1.17         1.13     <- GPU overtakes schoolbook
  262144    (skipped)       2.37         3.37
  1048576   (skipped)       5.11         5.23

Part 4  -  A large multiply
  524288-bit x 524288-bit -> 1048576-bit product (~315652 digits) in ~4 ms
  NTT == SSA: yes,  checksum: ok
```

(Your numbers will vary with GPU and drivers.)

---

## Repository layout

```
include/ssa/            Public headers (heavily commented)
  ssa_common.cuh          error checks, timing, integer helpers
  ssa_modmath.cuh         GF(p) modular arithmetic (Montgomery), host+device
  ssa_bigint.hpp          host arbitrary-precision integer (parse/print/ref-mul)
  ssa_ntt.cuh             NTT + NTT-multiply public API
  ssa_fermat.cuh          Z/(2^n+1) ring arithmetic + SSA public API
src/
  ntt/ntt.cu              NTT kernels (bit-reversal, butterflies, pointwise)
  ntt/ntt_multiply.cu     pack -> transform -> pointwise -> inverse -> carry
  ssa/ssa_multiply.cu     SSA kernels (shift butterflies), GPU + CPU reference
  util/ssa_bigint.cpp     BigInt implementation (pure C++ ground truth)
demo/demo.cu            the guided, self-verifying showcase
tests/tests.cu          correctness suite (modmath, NTT, ring, SSA)
vs/                     Visual Studio solution + project
scripts/                nvcc / msbuild build + test helpers (PowerShell)
docs/                   the theory and design write-ups (start at 00)
CMakeLists.txt          cross-platform build
```

## A suggested learning path

1. [`docs/00-overview.md`](docs/00-overview.md) — the problem and the big idea.
2. [`include/ssa/ssa_modmath.cuh`](include/ssa/ssa_modmath.cuh) +
   [`docs/01-ntt-theory.md`](docs/01-ntt-theory.md) — modular arithmetic, roots
   of unity, the Convolution Theorem, Montgomery multiplication.
3. [`src/ntt/ntt.cu`](src/ntt/ntt.cu) — how the butterflies become CUDA kernels.
4. [`include/ssa/ssa_fermat.cuh`](include/ssa/ssa_fermat.cuh) +
   [`docs/02-schonhage-strassen-theory.md`](docs/02-schonhage-strassen-theory.md)
   — the Fermat ring and why shifts replace multiplies.
5. [`docs/03-cuda-design.md`](docs/03-cuda-design.md) — the GPU-engineering
   decisions (memory layout, the host/device shared-code trick, limitations).
6. [`docs/04-build-and-run.md`](docs/04-build-and-run.md) — build internals and
   troubleshooting.

## Correctness

Everything is checked against an independent O(n²) schoolbook multiply in
[`tests/tests.cu`](tests/tests.cu): Montgomery arithmetic (100k random
products), NTT round-trips, ring-arithmetic algebraic identities, and full
multiplies up to 10⁵ bits for both algorithms (GPU **and** the CPU reference).
The demo additionally cross-checks NTT against SSA and uses a modular checksum
for sizes too large to verify by schoolbook.

## Change log

Every push is accompanied by a short note describing what changed, under
[`docs/changelog/`](docs/changelog/) (indexed by
[`CHANGELOG.md`](CHANGELOG.md)).

## License

[MIT](LICENSE).
