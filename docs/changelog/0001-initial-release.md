# 0001 — Initial release

**Date:** 2026-06-21
**Scope:** First public version of `schonhage-strassen-cuda`.

This entry explains, in detail, everything that landed in the first push so the
repository can be read as a self-contained CUDA C++ study artifact.

---

## What was added

### Two GPU multiplication algorithms

1. **Prime-field NTT multiply** (`ssa::ntt_multiply`). Big integers are packed
   into base-2¹⁶ coefficients, transformed with an iterative Cooley–Tukey
   **Number-Theoretic Transform** over the 64-bit "Goldilocks" prime
   `p = 2⁶⁴ − 2³² + 1`, multiplied pointwise (the Convolution Theorem), inverse-
   transformed, and carry-propagated. All arithmetic is exact (no floating point)
   via **Montgomery multiplication**.

2. **Authentic Schönhage–Strassen** (`ssa::ssa_multiply`). The transform runs in
   the **Fermat ring `Z/(2ⁿ + 1)`**, where `2ⁿ ≡ −1` makes the number 2 a root of
   unity. Consequently every twiddle-factor multiplication `× 2^s` is a **bit
   shift** folded modulo `2ⁿ + 1` — the defining trick of the 1971 algorithm. A
   matching **CPU reference** (`ssa::ssa_multiply_reference`) runs the identical
   ring arithmetic on the host.

Both are validated bit-for-bit against an independent O(n²) schoolbook multiply
and against each other.

### Source files (all heavily commented)

| File | Role |
|------|------|
| [`include/ssa/ssa_common.cuh`](../../include/ssa/ssa_common.cuh) | `CUDA_CHECK` error handling, integer helpers (`ceil_div`, `next_pow2`, `bit_reverse`), `CudaTimer` (CUDA-event timing) |
| [`include/ssa/ssa_modmath.cuh`](../../include/ssa/ssa_modmath.cuh) | GF(p) arithmetic: portable `mul_wide`, Montgomery `mont_mul`/`mont_pow`, setup constants — host **and** device |
| [`include/ssa/ssa_bigint.hpp`](../../include/ssa/ssa_bigint.hpp) / [`src/util/ssa_bigint.cpp`](../../src/util/ssa_bigint.cpp) | Pure-C++ arbitrary-precision integer: decimal/hex parse + print, random, `mod_u32` checksum, schoolbook reference multiply |
| [`include/ssa/ssa_ntt.cuh`](../../include/ssa/ssa_ntt.cuh) / [`src/ntt/ntt.cu`](../../src/ntt/ntt.cu) / [`src/ntt/ntt_multiply.cu`](../../src/ntt/ntt_multiply.cu) | NTT plan, kernels (bit-reversal, butterfly, pointwise, scale), and the full multiply pipeline |
| [`include/ssa/ssa_fermat.cuh`](../../include/ssa/ssa_fermat.cuh) / [`src/ssa/ssa_multiply.cu`](../../src/ssa/ssa_multiply.cu) | `Z/(2ⁿ+1)` ring arithmetic (`fnt_add/sub/shl/mul`), parameter selection, shift-butterfly kernels, GPU + CPU SSA |
| [`demo/demo.cu`](../../demo/demo.cu) | Guided, self-verifying showcase (readable example, correctness gauntlet, timing table, large multiply) |
| [`tests/tests.cu`](../../tests/tests.cu) | Correctness suite |

### Three ways to build

- **nvcc scripts:** [`scripts/build.ps1`](../../scripts/build.ps1),
  [`scripts/test.ps1`](../../scripts/test.ps1) (and `build-vs.ps1`), with a
  portable VS-environment locator [`scripts/_vcenv.bat`](../../scripts/_vcenv.bat).
- **Visual Studio:** [`vs/schonhage-strassen-cuda.sln`](../../vs/) + `ssa_demo.vcxproj`.
- **CMake + CTest:** [`CMakeLists.txt`](../../CMakeLists.txt).

### Documentation

A full theory/design set under [`docs/`](../): `00-overview`, `01-ntt-theory`,
`02-schonhage-strassen-theory`, `03-cuda-design`, `04-build-and-run`, plus this
change log.

---

## Verified environment

Developed and tested on:

- **GPU:** NVIDIA GeForce RTX 2080 SUPER (Turing, compute capability **sm_75**), 8 GB.
- **CUDA Toolkit:** 13.3 (`nvcc` V13.3.33).
- **Visual Studio:** 2026 Community (PlatformToolset **v145**, MSVC 14.51).
- **Windows SDK:** 10.0.26100.0.

All three build systems compile and the test suite passes; the demo computes a
524288-bit × 524288-bit product (a ~1,048,576-bit, ~315k-digit result) in a few
milliseconds, with the NTT and SSA results agreeing.

---

## Engineering notes worth remembering (the didactic bits)

- **Montgomery near-2⁶⁴ overflow.** For a modulus close to 2⁶⁴ (Goldilocks is),
  the reduced high word of REDC can reach ~2p ≈ 2⁶⁵, so the textbook final
  `hi + mp_hi + carry` **overflows 64 bits**. The fix in `mont_mul` detects the
  overflow and subtracts `p` once. This bug passed a single hand-picked test and
  was caught only by 100k random products — a good lesson in why randomized
  testing matters.
- **No `__int128` on the MSVC host.** The Windows host compiler lacks
  `__int128`, so all 64×64→128 multiplication goes through `mul_wide`, which uses
  `_umul128` on the host and `__umul64hi` on the device. The whole codebase is
  `__int128`-free.
- **One implementation, two targets.** The hot arithmetic is `__host__
  __device__`, compiled into both the kernels and the CPU reference, so they can
  never silently disagree. (Corollary gotcha: helpers must *not* be hidden behind
  `#if !defined(__CUDA_ARCH__)`, or name lookup breaks in nvcc's device pass.)
- **Exactness by construction.** Transform lengths and the ring modulus are
  chosen so every convolution coefficient is strictly smaller than the modulus
  and is therefore recovered exactly — see `ntt_multiply` and `ssa_choose_params`.
