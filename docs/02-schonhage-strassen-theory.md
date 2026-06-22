# 02 — The authentic Schönhage–Strassen algorithm

This is the centerpiece. Where the prime-field NTT
([01-ntt-theory.md](01-ntt-theory.md)) is the clean modern *realization* of
FFT-multiplication, this layer is the genuine 1971 algorithm. It keeps the same
skeleton — pack → transform → pointwise multiply → inverse → carry — but runs the
transform in a ring chosen so that **the roots of unity are powers of two**, and
therefore the transform needs only **bit shifts**, not multiplications. The code
is [`ssa_fermat.cuh`](../include/ssa/ssa_fermat.cuh) (ring arithmetic, shared by
host and device) and [`ssa_multiply.cu`](../src/ssa/ssa_multiply.cu)
(parameter selection, kernels, orchestration, CPU reference).

---

## 1. The Fermat ring `Z/(2ⁿ + 1)` and the root of unity `2`

Work modulo `F = 2ⁿ + 1`. The single defining fact:

```
2ⁿ ≡ −1   (mod 2ⁿ + 1)        ⇒    2^{2n} ≡ 1   (mod 2ⁿ + 1)
```

So the multiplicative order of `2` is **exactly `2n`**: the powers
`2⁰, 2¹, …, 2^{2n−1}` are all distinct, and `2` is a primitive `(2n)`-th root of
unity. Consequently, for any power of two `L` dividing `2n`,

```
ω = 2^{2n/L}     is a primitive L-th root of unity in Z/(2ⁿ+1).
```

That is the property no prime field gives you for free: a root of unity that is
literally a power of two.

## 2. The punchline: twiddle multiplication is a bit shift

In a butterfly we multiply a ring element by `ω^j = 2^{(2n/L)·j}`. Multiplying by
a power of two is a **left shift**, and the shift is folded back into `n` bits
using `2ⁿ ≡ −1`. This is `fnt_shl` in
[`ssa_fermat.cuh`](../include/ssa/ssa_fermat.cuh):

```
x · 2^s  (mod 2ⁿ+1),  for s in [0, 2n):
  if s ≥ n:   x·2^s = x·2ⁿ·2^{s−n} ≡ −(x·2^{s−n})      // shift by s−n, then NEGATE
  shift x left by (the in-range) s bits into a 2W-limb buffer
  fold at bit n:   value = low_n − high     (because 2ⁿ ≡ −1)
```

The "fold at bit n" reduction is `fold_2w`: split the shifted value into its low
`n` bits (`lo`) and everything at bit `n` and above (`hi = value >> n`), and
return `lo − hi (mod F)`. Because `2ⁿ ≡ −1`, the high part comes back *subtracted*
— a **negacyclic** wrap. No general multiplication occurs anywhere in the
transform; only shifts, adds, and subtracts. **That is why Schönhage–Strassen is
fast.**

## 3. Representing a ring element

A residue mod `2ⁿ + 1` is stored as `W = n/64 + 1` little-endian 64-bit limbs,
with `n` forced to be a **multiple of 64** (`SSA_MAXW` caps `W`). Then:

- limbs `[0 … W−2]` hold the low `n` bits;
- limb `[W−1]` is the "+1" limb holding bit `n` — it is `0` or `1` in canonical
  form, and the only value with it set is `2ⁿ` (which represents `−1`).

Because `n` is a multiple of 64, the "fold at bit `n`" lands exactly on the
limb-`(W−1)` boundary, so the reduction needs **no bit-level shifting** — it just
reinterprets which limbs are `lo` and which are `hi`. Canonical values live in
`[0, 2ⁿ]`.

The ring operations (all `__host__ __device__`, all in `ssa_fermat.cuh`):

| Routine | What it does | Note |
|---------|--------------|------|
| `limbs_add` / `limbs_sub` | multi-precision add/sub of `W` limbs | return carry/borrow |
| `add_F_inplace` | add `F = 2ⁿ+1` to fix a negative intermediate | bit 0 and bit n |
| `fold_2w` | reduce a `2W`-limb value mod `F` via `lo − hi` | the `2ⁿ ≡ −1` fold |
| `fnt_add` / `fnt_sub` | `a ± b mod F` | one fold / one fixup |
| `fnt_negate` | `−a mod F` (`F − a`, or `0`) | the sign for `s ≥ n` shifts |
| `fnt_shl` | `a · 2^s mod F` | **the twiddle** |
| `fnt_mul` | `a · b mod F` (schoolbook + fold) | the pointwise product |

`fnt_mul` deserves a note: it accumulates `prod[i+j] + a[i]·b[j] + carry` as a
128-bit value and keeps a 64-bit running `carry`. A short bound argument (in the
code comment) shows the full 128-bit sum is `≤ 2¹²⁸ − 1`, so its high word — the
new carry — never exceeds `2⁶⁴ − 1` and no wider type is needed. That is exactly
why the same routine runs unchanged on host and device.

## 4. The multiply, end to end

To compute `A · B` (see `ssa_multiply` / `ssa_multiply_reference`):

1. **Chunk.** Cut `A` and `B` into base-`2^M` coefficients (`M` a multiple of
   64, so each chunk is a whole number of 64-bit limbs). Each coefficient is
   `< 2^M`.
2. **Zero-pad** both to length `L`. With `cA + cB − 1 ≤ L`, the cyclic
   convolution of length `L` equals the linear convolution we want (same reason
   as the NTT, [01 §2](01-ntt-theory.md)).
3. **Forward transform** both, with shift-butterflies (`ω = 2^{2n/L}`).
4. **Pointwise multiply** the transformed coefficients mod `F` (`fnt_mul`).
5. **Inverse transform**, then **scale by `L⁻¹`**.
6. **Carry-propagate.** Each recovered coefficient is the exact convolution
   value; coefficient `j` contributes at bit offset `M·j`. Since `M` is a
   multiple of 64, that is a clean limb offset of `M/64` — `assemble` just adds
   each coefficient's limbs into the result with carry. No bit shifting.

**Exactness.** Every convolution coefficient is `< L · (2^M)² = 2^{2M + k}`
(where `L = 2^k`). The parameters guarantee `n ≥ 2M + k`, so each coefficient is
`< 2ⁿ < F` and is recovered **exactly** modulo `2ⁿ + 1`.

## 5. Parameter selection (`ssa_choose_params`)

Choosing `L` (transform length), `M` (chunk bits), and `n` (ring modulus) is the
crux of a real implementation. The constraints, all enforced by the chooser:

- **`2^{k−1} | n`** so `ω = 2^{2n/L}` is a valid primitive `L`-th root
  (`L = 2^k`, need `L | 2n`).
- **`n ≥ 2M + k`** so coefficients are recovered exactly (§4).
- **`cA + cB − 1 ≤ L`** so cyclic = linear (§4).
- **`W = n/64 + 1 ≤ SSA_MAXW`** so it fits the fixed kernel scratch.

To satisfy the divisibility cleanly, the code uses an alignment unit
`U = max(64, 2^{k−1})`, makes `M` a multiple of `U`, and sets `n = 2M + U` (which
is then automatically a multiple of both 64 and `2^{k−1}`, and `≥ 2M + k`). It
**scans `k` and keeps the candidate with the smallest `n`.** Minimizing `n`
naturally **balances `L` against `M`** — the classic Schönhage–Strassen
trade-off, where the optimum sits near `M ≈ L ≈ √(operand bits)`. Picking the
smallest feasible `k` instead would give a degenerate "one giant chunk"
transform; minimizing `n` gives a genuine multi-point FFT.

## 6. Inverse transform and the `L⁻¹` scaling

The inverse uses the same butterfly skeleton with the inverse twiddle direction.
For block length `len` and offset `j`, the forward shift is `(2n/len)·j` (always
in `[0, n)`), and the inverse shift is `(2n − (2n/len)·j) mod 2n` — which lands in
`[n, 2n)` and so exercises the negate path of `fnt_shl`. Applying the inverse
butterflies to a forward transform yields `L` times the original sequence, so we
finish by multiplying every coefficient by `L⁻¹`. Beautifully, since `L = 2^k`
and `2^{2n} ≡ 1`,

```
L⁻¹ = 2^{−k} = 2^{2n − k}   (mod 2ⁿ + 1)        // also just a shift!
```

so the normalization is one more `fnt_shl` by `2n − k` (`k_ssa_scale`).

## 7. Relationship to the prime-field NTT — and to "full" SSA

**Same skeleton, different algebra.** Compare with [01-ntt-theory.md](01-ntt-theory.md):

| | NTT (doc 01) | Schönhage–Strassen (this doc) |
|---|---|---|
| ring | prime field `GF(p)` | Fermat ring `Z/(2ⁿ+1)` |
| element | one 64-bit word | `W` 64-bit limbs |
| root of unity | `g^{(p−1)/N}` | `2^{2n/L}` (a power of two) |
| twiddle multiply | Montgomery multiply | **bit shift** + fold |
| pointwise product | one Montgomery multiply | a `W`-limb `fnt_mul` |

**What a *fully recursive* SSA does.** The genuine asymptotic
`O(n log n log log n)` comes from the pointwise products being *themselves*
multiplications of `~n`-bit numbers mod `2ⁿ+1` — which you compute by **recursing**
with the same algorithm, plus the "`√2` trick" (using `√2 = 2^{3n/4} − 2^{n/4}` as
an extra root to double the usable transform length). This study implementation
**bottoms out** the pointwise step with a direct `fnt_mul` instead of recursing,
because the recursion adds substantial bookkeeping without changing the central
idea you came to learn — that powers of two are roots of unity and butterflies are
shifts. The size cap `SSA_MAXW` reflects this single-level design; the NTT path
([01](01-ntt-theory.md)) is what scales this repo to multi-million-bit operands.

---

### Where to go next

- How these shift-butterflies become CUDA kernels (thread-per-butterfly over
  `W`-limb coefficients, local-memory scratch, why `SSA_MAXW` is capped):
  [03-cuda-design.md](03-cuda-design.md).
- The verification strategy (algebraic ring identities + CPU/GPU vs schoolbook)
  is in [`tests.cu`](../tests/tests.cu).
