# 03 — CUDA design and engineering

The math is in [01-ntt-theory.md](01-ntt-theory.md) and
[02-schonhage-strassen-theory.md](02-schonhage-strassen-theory.md). This
document is about the *CUDA* — how the algorithms map onto the GPU, the memory
layout, the host/device shared-code trick, error handling/timing, and an honest
list of optimizations deliberately left as exercises. It refers to
[`ssa_common.cuh`](../include/ssa/ssa_common.cuh),
[`ssa_modmath.cuh`](../include/ssa/ssa_modmath.cuh),
[`ntt.cu`](../src/ntt/ntt.cu), and
[`ssa_multiply.cu`](../src/ssa/ssa_multiply.cu).

---

## 1. Why an NTT is a good fit for a GPU

Within a single transform stage, **every butterfly is independent**: butterfly
`t` reads and writes its own pair of array slots and no others. That is textbook
data parallelism — launch one thread per butterfly and the whole stage runs at
once. There are `N/2` butterflies per stage and `log₂N` stages, so the structure
is "a sequence of embarrassingly-parallel passes with a barrier between them."

The barrier between stages is the **kernel-launch boundary**: stage `s+1` reads
outputs of stage `s`, so they must be separate kernel launches (a grid-wide sync
is exactly what finishing a kernel and starting the next gives you). This repo
does one launch per stage — the simplest correct structure, and easy to read.

## 2. Thread → butterfly index mapping

In `k_butterfly` ([`ntt.cu`](../src/ntt/ntt.cu)) a linear thread id `t ∈ [0, N/2)`
is decoded into the two array slots it touches. With `half = len/2` for the
current stage:

```
j     = t & (half − 1)     // offset within the block (half is a power of two)
block = t / half           // which block of length len = 2·half
i0    = block·len + j      // "top" element
i1    = i0 + half          // "bottom" element
w     = roots[j · stride]  // twiddle, stride = N/len
```

`u = a[i0]; v = w·a[i1]; a[i0] = u+v; a[i1] = u−v` (mod p). The same decode is
used for the Schönhage–Strassen butterfly (`k_ssa_butterfly`), except the data
elements are `W`-limb coefficients and `w·v` is the `fnt_shl` shift.

The twiddle table `roots[]` lives in device global memory (one `cudaMalloc` per
plan in `ntt_plan_create`); the per-stage `stride` indexes it so a single
half-length table serves all stages. `k_pointwise` and `k_scale` are trivial
one-thread-per-element kernels.

## 3. Memory layout

- **NTT:** the working array is `N` contiguous `uint64_t` field elements. Forward
  on `A`, forward on `B`, pointwise `A ⊙ B`, inverse — all in place on device
  buffers. Coalesced, simple, scales to millions of elements.
- **Schönhage–Strassen:** the working array is `L` coefficients of `W` limbs
  each, laid out contiguously as `coef[j*W + limb]`. Each thread handles one
  whole coefficient (or one butterfly = two coefficients) and copies them into
  small **fixed-size local arrays** (`uint64_t u[SSA_MAXW]`, etc.) to work on
  them.

The consequence of those local arrays is the central GPU trade-off of the SSA
layer: per-thread **register/local-memory pressure** grows with `W`. That is why
`SSA_MAXW` is capped (at 64 → `n ≤ 4032` bits): big `W` would spill heavily and
hurt occupancy. In practice `n` grows only like `√(operand bits)` (see parameter
selection, [02 §5](02-schonhage-strassen-theory.md#5-parameter-selection-ssa_choose_params)),
so the cap still covers multi-million-bit operands — but it is why the SSA layer
is presented as "the authentic algorithm on moderate sizes," while the NTT layer
is the one that scales arbitrarily.

## 4. One implementation, two targets (`__host__ __device__`)

The most important engineering decision in the repo: the **hot arithmetic is
written once and compiled for both the CPU and the GPU.**

- `mont_mul`, `add_mod`, the `fnt_*` ring routines, and the integer helpers are
  all `__host__ __device__`. They are compiled into the kernels **and** into a
  pure-CPU reference (`ssa_multiply_reference`, the schoolbook checks). Because
  it is literally the same code, the reference cannot silently disagree with the
  GPU — if a kernel is wrong, the host runs the same wrong thing and the
  schoolbook comparison still catches it, and vice versa.

- The **one** place host and device genuinely differ is the 64×64→128 multiply,
  isolated in `mul_wide`:
  ```c
  #if defined(__CUDA_ARCH__)
      *hi = __umul64hi(a, b); return a * b;   // device intrinsic
  #else
      return _umul128(a, b, hi);              // MSVC host intrinsic
  #endif
  ```
  This matters because **MSVC has no `__int128`** — the entire codebase is
  `__int128`-free, routing every wide multiply through `mul_wide`.

- A subtle nvcc gotcha that shaped the headers: nvcc parses the *whole*
  translation unit during its **device-compilation pass**, including host
  functions. If a helper is hidden behind `#if !defined(__CUDA_ARCH__)`, it
  vanishes in that pass and **name lookup fails** for any host function that
  calls it. That is why the Montgomery setup helpers (`mont_pinv`, `mont_r2`,
  `to_mont`, …) are marked `__host__ __device__` rather than guarded out — even
  though we only ever call them on the host.

## 5. Error handling and timing (`ssa_common.cuh`)

- **`CUDA_CHECK(expr)`** wraps every runtime call: the CUDA runtime *returns*
  error codes (it does not throw), so an unchecked call fails silently. The macro
  prints file/line/function and the error string, then aborts.
- **`CUDA_CHECK_KERNEL()`** catches both launch-configuration errors
  (`cudaGetLastError`) and in-kernel faults (`cudaDeviceSynchronize`) after a
  launch.
- **`CudaTimer`** wraps CUDA **events**, which are timestamps recorded in the
  GPU command stream — so it measures real device time, not CPU wall time. The
  demo uses it for the large-multiply timing.

## 6. Performance, honestly

In the demo's timing table the GPU columns barely move from 4 K to 1 M bits,
while schoolbook explodes quadratically — the `O(n log n)` win is real and
visible. But at these moderate sizes the GPU time is **dominated by overhead**,
not arithmetic: each call does a fresh `cudaMalloc`, host↔device copies, and (for
the NTT) builds and uploads twiddle tables. The arithmetic itself is a small
fraction. That is fine for study; it would not be fine for a production library.

### Optimizations deliberately *not* done (good exercises)

- **Shared-memory, multi-stage butterflies.** Keep a tile of the array in shared
  memory and run several stages without round-tripping to global memory — the
  standard high-performance FFT structure. Here each stage is its own
  global-memory kernel for clarity.
- **Fused / radix-`2^r` stages** to cut the number of launches and global passes.
- **Persistent plans** (reuse twiddle tables across calls) and **pinned memory /
  streams** to overlap copies with compute.
- **Multi-prime NTT + CRT** to lift the single-prime size bound
  ([01 §4](01-ntt-theory.md#4-the-goldilocks-prime-p--264--232--1)).
- **On-GPU carry propagation** (it is currently host-side and sequential).
- **Shared-memory or warp-cooperative `W`-limb arithmetic** for the SSA layer to
  relieve the local-memory pressure of §3.

Each of these is a self-contained CUDA learning project on top of a correct,
readable baseline — which is exactly what this repository is meant to be.

---

### Where to go next

- Build, run, and troubleshoot on your machine:
  [04-build-and-run.md](04-build-and-run.md).
- The math these kernels implement: [01](01-ntt-theory.md) and
  [02](02-schonhage-strassen-theory.md).
