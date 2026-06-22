// ===========================================================================
//  include/ssa/ssa_fermat.cuh
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : The AUTHENTIC Schoenhage-Strassen layer. Where the NTT layer works
//            in a prime field GF(p), this layer works in the ring
//                      R = Z / (2^n + 1)              (a "Fermat ring")
//            because R has a property no prime field has: the number 2 is a
//            root of unity, so every twiddle-factor multiplication in the FFT
//            becomes a BIT SHIFT (plus a sign flip). That single idea is the
//            heart of Schoenhage and Strassen's 1971 algorithm.
//
//  WHY 2 IS A ROOT OF UNITY IN Z/(2^n + 1)
//  ---------------------------------------
//  Modulo 2^n + 1 we have 2^n == -1, hence 2^(2n) == 1. So the multiplicative
//  order of 2 is exactly 2n: the powers 2^0, 2^1, ..., 2^(2n-1) are all distinct
//  and 2 is a primitive (2n)-th root of unity. Therefore w = 2^(2n/L) is a
//  primitive L-th root of unity for any power of two L dividing 2n. Multiplying
//  a ring element x by w^j is multiplying by 2^((2n/L)*j) -- a left shift by
//  that many bits, folded back into n bits using 2^n == -1. No general
//  multiplications are needed for the transform itself; only shifts and
//  add/subtract. THAT is why Schoenhage-Strassen is fast.
//
//  WHAT WE COMPUTE
//  ---------------
//  To multiply integers A and B we cut them into L/... base-2^M chunks, treat
//  the chunks as polynomial coefficients, and compute their cyclic convolution
//  of length L with the transform above. We zero-pad so the cyclic convolution
//  equals the ordinary (linear) convolution. Each convolution coefficient is
//  recovered exactly because the ring modulus 2^n + 1 is chosen larger than the
//  largest possible coefficient. Finally we carry-propagate the coefficients in
//  base 2^M to assemble A*B.
//
//  REPRESENTATION OF A RING ELEMENT
//  --------------------------------
//  We store a residue mod 2^n + 1 as W = n/64 + 1 little-endian 64-bit limbs,
//  with n forced to be a multiple of 64. Then:
//      * limbs [0 .. W-2]  hold the low n bits,
//      * limb  [W-1]       holds bit n (the "+1" limb): it is 0 or 1 in
//                          canonical form, where the value 2^n (== -1) is the
//                          only case with that bit set.
//  Because n is a multiple of 64, the "fold at bit n" reduction lands exactly on
//  a limb boundary (limb W-1), which keeps the code free of bit-level shifting
//  in the reduction. Canonical values lie in [0, 2^n].
//
//  HOST + DEVICE
//  -------------
//  Every arithmetic routine here is __host__ __device__ so the very same code is
//  used by (a) the GPU kernels and (b) a CPU reference path. Sharing the code
//  means the reference cannot silently disagree with the kernels. The routines
//  use small fixed-size scratch arrays of length SSA_MAXW / 2*SSA_MAXW so they
//  need no dynamic allocation inside a kernel.
// ===========================================================================
#pragma once

#include <cstdint>
#include "ssa/ssa_modmath.cuh"   // for mul_wide (portable 64x64 -> 128 multiply)
#include "ssa/ssa_bigint.hpp"

namespace ssa {

// Maximum number of 64-bit limbs in a ring element. Caps n at 64*(SSA_MAXW-1)
// bits (= 4032 bits for SSA_MAXW = 64). The transform LENGTH L can still be
// large; only the per-coefficient ring modulus is bounded by this. Larger n
// would simply use more scratch; 64 keeps kernel local memory modest and covers
// multi-million-bit operands (n grows only like sqrt of the operand size).
static constexpr int SSA_MAXW = 64;

// ---------------------------------------------------------------------------
//  SsaParams: the parameter set chosen for one multiplication.
//    k  : log2 of the transform length
//    L  : transform length = 2^k (number of polynomial coefficients)
//    M  : chunk size in BITS (a multiple of 64); each coefficient is < 2^M
//    n  : ring modulus exponent; the ring is Z/(2^n + 1), n a multiple of 64
//    W  : limbs per ring element = n/64 + 1
//  Invariants enforced by ssa_choose_params:
//    * 2^(k-1) divides n        => w = 2^(2n/L) is a primitive L-th root
//    * n >= 2M + k              => every convolution coefficient (< L*2^(2M))
//                                  is < 2^n, hence recovered exactly mod 2^n+1
//    * cA + cB - 1 <= L         => cyclic convolution equals linear convolution
//    * W <= SSA_MAXW            => fits the fixed kernel scratch
// ---------------------------------------------------------------------------
struct SsaParams {
    uint32_t k = 0;
    uint64_t L = 0;
    uint64_t M = 0;
    uint64_t n = 0;
    int      W = 0;
};

// Choose parameters for multiplying numbers of the given bit lengths. Scans
// candidate transform lengths and returns the one with the smallest ring
// modulus n (which balances L against M, the classic Schoenhage-Strassen
// trade-off). Aborts via assert if the sizes exceed what SSA_MAXW allows.
SsaParams ssa_choose_params(uint64_t a_bits, uint64_t b_bits);

// The headline function: multiply two big integers with the GPU
// Schoenhage-Strassen transform. Returns a*b.
BigInt ssa_multiply(const BigInt& a, const BigInt& b);

// A CPU reference that runs the IDENTICAL ring arithmetic (the __host__
// __device__ routines below) on the host, used by tests/demo to confirm the
// algorithm and parameters independently of the GPU kernels.
BigInt ssa_multiply_reference(const BigInt& a, const BigInt& b);

// ===========================================================================
//  Limb-level building blocks (multi-precision add / sub on W 64-bit limbs).
//  Each returns the carry/borrow out of the top limb.
// ===========================================================================

// r = a + b (W limbs). Returns the carry out of the most-significant limb.
__host__ __device__ inline
uint64_t limbs_add(uint64_t* r, const uint64_t* a, const uint64_t* b, int W) {
    uint64_t carry = 0;
    for (int i = 0; i < W; ++i) {
        uint64_t s = a[i] + carry;        uint64_t c1 = (s < a[i]);
        s += b[i];                        uint64_t c2 = (s < b[i]);
        r[i] = s;                         carry = c1 + c2;
    }
    return carry;
}

// r = a - b (W limbs). Returns the borrow out of the most-significant limb
// (1 if a < b, else 0).
__host__ __device__ inline
uint64_t limbs_sub(uint64_t* r, const uint64_t* a, const uint64_t* b, int W) {
    uint64_t borrow = 0;
    for (int i = 0; i < W; ++i) {
        uint64_t ai = a[i];
        uint64_t d  = ai - b[i];          uint64_t b1 = (ai < b[i]);
        uint64_t d2 = d - borrow;         uint64_t b2 = (d < borrow);
        r[i] = d2;                        borrow = b1 + b2;
    }
    return borrow;
}

// Copy / zero helpers (small, explicit, kernel-safe).
__host__ __device__ inline void limbs_copy(uint64_t* r, const uint64_t* a, int W) {
    for (int i = 0; i < W; ++i) r[i] = a[i];
}
__host__ __device__ inline void limbs_zero(uint64_t* r, int W) {
    for (int i = 0; i < W; ++i) r[i] = 0;
}
__host__ __device__ inline bool limbs_is_zero(const uint64_t* a, int W) {
    for (int i = 0; i < W; ++i) if (a[i]) return false;
    return true;
}

// ===========================================================================
//  Ring arithmetic modulo F = 2^n + 1, with n = 64*(W-1).
//  All inputs/outputs are canonical W-limb residues in [0, 2^n].
// ===========================================================================

// Add the modulus F = 2^n + 1 into a W-limb value in place (used to fix up a
// negative intermediate). F has bit 0 set and bit n set; bit n is limb (W-1).
// We ignore the carry out (it represents a multiple of 2^(64W) that cancels).
__host__ __device__ inline void add_F_inplace(uint64_t* r, int W) {
    // add 1 at limb 0
    uint64_t carry = 1;
    for (int i = 0; i < W && carry; ++i) { r[i] += carry; carry = (r[i] < carry); }
    // add 1 at limb (W-1)  (this is the 2^n term)
    r[W - 1] += 1;   // cannot overflow the representation in our usage
}

// r = -a mod F  (the additive inverse / "negate"). 0 stays 0; otherwise F - a.
__host__ __device__ inline void fnt_negate(uint64_t* r, const uint64_t* a, int W) {
    if (limbs_is_zero(a, W)) { limbs_zero(r, W); return; }
    // Build F = 2^n + 1 as limbs and subtract a (a <= 2^n < F, so no borrow).
    uint64_t F[SSA_MAXW];
    limbs_zero(F, W);
    F[0]     = 1;        // + 1
    F[W - 1] = 1;        // + 2^n
    limbs_sub(r, F, a, W);
}

// Internal: fold a 2*W-limb non-negative value `t` (the bits above n) back into
// a canonical W-limb residue, using 2^n == -1  =>  value == low_n - high.
//   low_n = bits [0, n)   = limbs t[0 .. W-2]   (limb W-1 of low part is 0)
//   high  = bits [n, ...) = (t >> n) = limbs t[W-1 .. 2W-1]
// Both low_n and high fit in W limbs (high <= 2^n for our inputs), so a single
// subtract-and-fixup folds the value into [0, 2^n].
__host__ __device__ inline void fold_2w(uint64_t* r, const uint64_t* t, int W) {
    uint64_t lo[SSA_MAXW], hi[SSA_MAXW];
    // low n bits: limbs 0..W-2, with the top limb (the 2^n slot) zeroed.
    for (int i = 0; i < W - 1; ++i) lo[i] = t[i];
    lo[W - 1] = 0;
    // high part = t >> n = limbs starting at W-1.
    for (int i = 0; i < W; ++i) hi[i] = t[(W - 1) + i];
    uint64_t borrow = limbs_sub(r, lo, hi, W);   // r = lo - hi
    if (borrow) add_F_inplace(r, W);             // negative => add F
}

// r = a + b mod F. a,b in [0, 2^n] => sum < 2^(n+2), still W limbs; fold once.
__host__ __device__ inline void fnt_add(uint64_t* r, const uint64_t* a,
                                        const uint64_t* b, int W) {
    uint64_t s[2 * SSA_MAXW];
    limbs_zero(s, 2 * W);
    limbs_add(s, a, b, W);   // sum into the low W limbs (no carry beyond, fits)
    fold_2w(r, s, W);
}

// r = a - b mod F. Direct: subtract; if it went negative, add F.
__host__ __device__ inline void fnt_sub(uint64_t* r, const uint64_t* a,
                                        const uint64_t* b, int W) {
    uint64_t borrow = limbs_sub(r, a, b, W);
    if (borrow) add_F_inplace(r, W);
}

// r = a * 2^s mod F, for any shift s in [0, 2n).  THE twiddle operation.
//   * If s >= n, use 2^n == -1: a*2^s == -(a*2^(s-n)); shift by s-n then negate.
//   * For s in [0, n): shift a left by s bits into a 2W-limb buffer, then fold.
// This is the only place the "powers of two are roots of unity" magic is used.
__host__ __device__ inline void fnt_shl(uint64_t* r, const uint64_t* a,
                                        uint64_t s, int W) {
    const uint64_t n = (uint64_t)64 * (W - 1);
    bool negate = false;
    if (s >= n) { s -= n; negate = true; }   // fold the 2^n == -1 sign out front

    // Left-shift a (W limbs) by s bits into t (2W limbs).
    uint64_t t[2 * SSA_MAXW];
    limbs_zero(t, 2 * W);
    uint64_t limb_shift = s >> 6;             // s / 64  (whole-limb part)
    uint64_t bit_shift  = s & 63;             // s % 64  (sub-limb part)
    if (bit_shift == 0) {
        for (int i = 0; i < W; ++i) t[i + limb_shift] = a[i];
    } else {
        uint64_t carry = 0;
        for (int i = 0; i < W; ++i) {
            uint64_t v = a[i];
            t[i + limb_shift]     |= (v << bit_shift) | carry;
            carry                  = v >> (64 - bit_shift);
        }
        t[W + limb_shift] |= carry;           // spill of the final limb
    }

    fold_2w(r, t, W);                         // reduce the shifted value mod F
    if (negate) fnt_negate(r, r, W);          // apply the 2^n == -1 sign
}

// r = a * b mod F. Schoolbook multiply into a 2W-limb product, then fold.
// The inner step accumulates prod[i+j] + a[i]*b[j] + carry as a 128-bit value;
// the running `carry` provably stays < 2^64 (see comment), so no wider type is
// needed -- which is exactly why this works identically on host and device.
__host__ __device__ inline void fnt_mul(uint64_t* r, const uint64_t* a,
                                        const uint64_t* b, int W) {
    uint64_t prod[2 * SSA_MAXW];
    limbs_zero(prod, 2 * W);
    for (int i = 0; i < W; ++i) {
        uint64_t carry = 0;
        uint64_t ai = a[i];
        for (int j = 0; j < W; ++j) {
            uint64_t hi, lo = mul_wide(ai, b[j], &hi);
            uint64_t s  = prod[i + j] + lo;   uint64_t c0 = (s < lo);
            uint64_t s2 = s + carry;          uint64_t c1 = (s2 < carry);
            prod[i + j] = s2;
            // carry = hi + c0 + c1. Bound: the full 128-bit sum
            //   prod[i+j] + a[i]*b[j] + carry <= 2^128 - 1, so its high word
            // (this new carry) is <= 2^64 - 1 -- it never overflows.
            carry = hi + c0 + c1;
        }
        prod[i + W] = carry;                  // first time this slot is touched
    }
    fold_2w(r, prod, W);
}

}  // namespace ssa
