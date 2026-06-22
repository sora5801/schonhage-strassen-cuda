# 00 — Overview: the problem and the big idea

This is the entry point to the theory write-ups. It explains *why* fast
multiplication exists, the single idea that makes it possible, and how the two
layers of this repository fit together. Later docs go deep; this one builds
intuition.

---

## 1. The problem: multiplying enormous integers

Multiplying two numbers that fit in a CPU register is one instruction. But many
fields routinely multiply integers with **millions or billions of bits**:

- **Cryptography** — RSA, Diffie–Hellman, and elliptic-curve pairings multiply
  and exponentiate large integers.
- **Computer algebra** — exact rational arithmetic, polynomial GCDs, and
  factoring all bottom out in big-integer multiplication.
- **Number records** — computations of π, of large factorials, and of record
  primes are dominated by multiplication time.

So the cost of multiplying two `n`-bit integers is a foundational question.

## 2. Why the schoolbook method is too slow

The long multiplication you learned in school multiplies every digit of `A` by
every digit of `B`: for `n`-digit inputs that is `n²` digit multiplications.
Doubling the size **quadruples** the work. At a million digits that is `10¹²`
operations — far too slow.

**Karatsuba (1960)** was the first improvement: split each number in half and use
algebraic identities to do 3 half-size multiplications instead of 4, giving
`O(n^log₂3) ≈ O(n^1.585)`. Better, but still super-linear and still not enough
for the largest problems. The breakthrough needs a completely different lens.

## 3. The key idea: multiplication *is* convolution

Write a big integer in some base `B` (this project uses `B = 2¹⁶`). Its digits
`a₀, a₁, a₂, …` are exactly the coefficients of a polynomial evaluated at `B`:

```
A = a0 + a1·B + a2·B² + …      i.e.   A = A(B)  where  A(x) = a0 + a1·x + a2·x² + …
```

Then `A · B` as integers is the polynomial product `A(x)·B(x)` evaluated at
`x = B` (followed by "carrying" the digits). And the coefficients of a polynomial
product are the **convolution** of the two coefficient sequences:

```
c_k = Σ_{i+j=k} a_i · b_j
```

That is the whole reframing: **integer multiplication = convolution of digit
arrays + carrying.** Computing the convolution directly is still `O(n²)`. But
convolution has a magic property that plain multiplication does not.

## 4. The magic: the Convolution Theorem

A **transform** (the Discrete Fourier Transform, DFT) has the property that it
turns convolution into cheap, element-by-element multiplication:

```
transform(a ⊛ b) = transform(a) · transform(b)        (pointwise product)
```

So to convolve `a` and `b`:

1. transform `a` and `b`        — `O(n log n)` with a Fast Fourier Transform
2. multiply the results pointwise — `O(n)`
3. inverse-transform             — `O(n log n)`

Total: **`O(n log n)`**, a colossal win over `O(n²)`. This is the engine behind
every fast multiplication library, and it is what Schönhage and Strassen built
on.

### The catch with a classical FFT

A textbook FFT uses complex numbers and the roots of unity `e^{2πi/N}`. Floating
point introduces **rounding error**, and to guarantee the integer answer is
exact you must carefully bound that error — limiting how many bits you can pack
per coefficient. Two ways out, both used here:

- **Number-Theoretic Transform (NTT):** do the DFT in a **finite field** `GF(p)`
  instead of the complex numbers. The roots of unity become elements of the
  field, all arithmetic is exact integer arithmetic mod `p`, and there is *no
  rounding at all*. → [01-ntt-theory.md](01-ntt-theory.md)
- **Schönhage–Strassen's ring:** do the DFT in the ring `Z/(2ⁿ + 1)`, where the
  number `2` is a root of unity, so the transform needs only **bit shifts** —
  not even multiplications. → [02-schonhage-strassen-theory.md](02-schonhage-strassen-theory.md)

## 5. A little history (kept honest)

- **1971 — Schönhage & Strassen.** Using the Fermat ring `Z/(2ⁿ+1)` and `2` as a
  root of unity, they achieved `O(n log n log log n)` bit complexity. For
  decades this was *the* asymptotically fastest known method and the standard in
  libraries like GMP for very large operands.
- **2007 — Fürer.** Improved the bound to `n log n · 2^{O(log* n)}`.
- **2019 — Harvey & van der Hoeven.** Proved an `O(n log n)` algorithm, the
  conjectured optimum. These newer results are mostly of theoretical interest;
  Schönhage–Strassen and NTT-based methods remain the practical workhorses, and
  they are what you can actually learn from by reading code.

This repo implements the practical workhorses, on the GPU, for study.

## 6. Map of this repository

Two layers, same skeleton (pack → transform → pointwise multiply → inverse
transform → carry), different algebra inside the transform:

| Layer | Ring | Root of unity | Twiddle multiply costs | Doc |
|-------|------|---------------|------------------------|-----|
| **NTT** | prime field `GF(p)`, `p = 2⁶⁴−2³²+1` | `g^{(p−1)/N}` (an ordinary field element) | a Montgomery multiply | [01](01-ntt-theory.md) |
| **Schönhage–Strassen** | Fermat ring `Z/(2ⁿ+1)` | a **power of two** | a **bit shift** + sign flip | [02](02-schonhage-strassen-theory.md) |

The NTT is the clean, easy-to-verify on-ramp; the Fermat-ring layer is the
authentic Schönhage–Strassen and shows *why* it is special. The GPU engineering
shared by both — kernels, memory layout, the host/device shared-code trick — is
in [03-cuda-design.md](03-cuda-design.md), and how to build/run is in
[04-build-and-run.md](04-build-and-run.md).

## 7. Suggested reading path

1. **This document** — the big picture (you are here).
2. [`ssa_modmath.cuh`](../include/ssa/ssa_modmath.cuh) then
   [01-ntt-theory.md](01-ntt-theory.md) — finite-field arithmetic, roots of
   unity, the Convolution Theorem, Montgomery multiplication.
3. [`ntt.cu`](../src/ntt/ntt.cu) — the butterflies as CUDA kernels.
4. [`ssa_fermat.cuh`](../include/ssa/ssa_fermat.cuh) then
   [02-schonhage-strassen-theory.md](02-schonhage-strassen-theory.md) — the
   Fermat ring and shift-based butterflies.
5. [03-cuda-design.md](03-cuda-design.md) — the GPU engineering.
6. [04-build-and-run.md](04-build-and-run.md) — build, run, troubleshoot, and
   read the heavily-commented sources.

Then run the demo ([`demo/demo.cu`](../demo/demo.cu)) and watch the schoolbook
column in the timing table explode quadratically while the GPU columns barely
move — the whole point of the subject, made concrete.
