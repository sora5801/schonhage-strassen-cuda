// ===========================================================================
//  include/ssa/ssa_modmath.cuh
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Exact modular arithmetic in the finite field GF(p) for a single
//            64-bit prime p, implemented so the SAME code runs on the CPU host
//            and inside CUDA kernels. This is the arithmetic substrate of the
//            Number-Theoretic Transform (NTT).
//
//  WHY MODULAR ARITHMETIC INSTEAD OF FLOATING POINT?
//  -------------------------------------------------
//  A classical FFT works over the complex numbers and is plagued by rounding
//  error: to multiply big integers reliably you must bound the floating-point
//  error and that limits how many bits you can pack per coefficient. The
//  Number-Theoretic Transform replaces the complex roots of unity e^{2*pi*i/N}
//  with roots of unity in a finite field GF(p). All arithmetic is then EXACT
//  integer arithmetic mod p, so there is no rounding error at all -- the
//  convolution we compute is bit-for-bit correct. This is the discrete,
//  exact-arithmetic cousin of the floating FFT, and it is exactly the family of
//  ideas Schoenhage and Strassen pioneered (they used the ring Z/(2^n+1); we
//  use a prime field, which is cleaner to teach and trivially exact).
//
//  THE CHOICE OF PRIME: the "Goldilocks" prime  p = 2^64 - 2^32 + 1
//  ----------------------------------------------------------------
//    * It is just under 2^64, so a field element fits in one 64-bit word and a
//      product of two elements fits in a 128-bit intermediate.
//    * p - 1 = 2^32 * 3 * 5 * 17 * 257 * 65537. The factor 2^32 means the field
//      contains a primitive 2^k-th root of unity for every k <= 32, so we can
//      run NTTs of length up to 2^32 -- far more than we will ever need.
//    * It is a "Solinas"/generalized-Mersenne prime with a fast reduction, and
//      g = 7 is a primitive root (a generator of the multiplicative group).
//
//  HOW WE MULTIPLY MOD p: Montgomery multiplication
//  ------------------------------------------------
//  The expensive part of modular arithmetic is the reduction "x mod p" after a
//  multiply, because hardware division is slow. Montgomery multiplication
//  replaces division by cheap shifts/multiplies. We pick R = 2^64 and represent
//  each number a in "Montgomery form" a~ = a*R mod p. Then a single REDC step
//  turns a 128-bit product back into Montgomery form using only multiplies and
//  one conditional subtraction -- see mont_mul below. The transform is done
//  entirely in Montgomery form; we convert in once at the start and out once at
//  the end.
//
//  HOST/DEVICE PORTABILITY
//  -----------------------
//  Every routine is __host__ __device__ so the CPU reference and the GPU kernels
//  share one implementation (no chance of them disagreeing). The only piece
//  that differs between host and device is the 64x64 -> 128 widening multiply,
//  which we isolate in mul_wide(): MSVC has no __int128, so on the host we use
//  the _umul128 intrinsic, and on the device we use the __umul64hi intrinsic.
// ===========================================================================
#pragma once

#include <cstdint>
#if !defined(__CUDA_ARCH__)
  #include <intrin.h>   // MSVC host intrinsic _umul128
#endif

namespace ssa {

// ---------------------------------------------------------------------------
//  The modulus and its companion constants.
//  All constexpr so the compiler folds them into the code.
// ---------------------------------------------------------------------------
struct Modulus {
    // p = 2^64 - 2^32 + 1, the Goldilocks prime.
    static constexpr uint64_t P = 0xFFFFFFFF00000001ULL;
    // A primitive root (generator) of the multiplicative group GF(p)*.
    static constexpr uint64_t G = 7ULL;
    // The largest power of two dividing p-1; we can do NTTs up to length 2^32.
    static constexpr uint32_t TWO_ADICITY = 32;
};

// ---------------------------------------------------------------------------
//  mul_wide: full 64x64 -> 128 multiply.
//  Returns the low 64 bits; writes the high 64 bits to *hi.
//  This is the ONE primitive that needs different code on host vs device.
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t mul_wide(uint64_t a, uint64_t b, uint64_t* hi) {
#if defined(__CUDA_ARCH__)
    *hi = __umul64hi(a, b);   // device: hardware "multiply, keep high 64 bits"
    return a * b;             // device: low 64 bits (wraps mod 2^64, which is fine)
#else
    return _umul128(a, b, hi); // host (MSVC): returns low, writes high
#endif
}

// ---------------------------------------------------------------------------
//  Modular addition / subtraction in [0, p).
//  Inputs MUST already be in [0, p). These are written to be correct even when
//  p is close to 2^64 (our p is), where the naive "if (s >= p)" check fails
//  because the sum can wrap around 2^64.
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t add_mod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;                 // 64-bit sum, may wrap mod 2^64
    // If the add wrapped (s < a) the true sum was >= 2^64 > p, so we must
    // subtract p. If it did not wrap but s >= p we also subtract p. Either way
    // one subtraction lands us back in [0, p). (Proof: a,b in [0,p) => true sum
    // in [0, 2p), so at most one p needs removing; the wrap case is handled
    // because subtracting p after a 2^64 wrap differs from the true value by
    // exactly 2^64, which the unsigned arithmetic re-adds.)
    if (s < a || s >= p) s -= p;
    return s;
}

__host__ __device__ __forceinline__
uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t p) {
    // a - b mod p. If a >= b the difference is already in range; otherwise add p.
    uint64_t d = a - b;
    if (a < b) d += p;
    return d;
}

// ---------------------------------------------------------------------------
//  Montgomery reduction-based multiply.
//  Precondition: a, b are in Montgomery form (a~ = a*R mod p, R = 2^64) and in
//  [0, p). Result is (a*b)~ = a*b*R mod p, i.e. still Montgomery form.
//
//  pinv must equal -p^{-1} mod 2^64 (see mont_pinv on the host).
//
//  Derivation of REDC for a single 64-bit word:
//    Let T = a*b be the 128-bit product (T = hi*2^64 + lo).
//    Choose m = (lo * pinv) mod 2^64. Then T + m*p is divisible by 2^64 because
//    (T + m*p) mod 2^64 = (lo + (lo*pinv)*p) mod 2^64 = lo*(1 + pinv*p) = 0,
//    since pinv*p == -1 (mod 2^64). So (T + m*p) / 2^64 is an integer; that
//    division by 2^64 is just "take the high words". The result is < 2p.
//
//  CAREFUL: 65-bit intermediate when p is close to 2^64.
//    The reduced high word H = (T + m*p) / 2^64 is < 2p. For our Goldilocks
//    prime p ~ 2^64, that bound is ~2^65, so H does NOT fit in 64 bits -- the
//    naive `hi + mp_hi + carry` OVERFLOWS and silently drops the top bit.
//    We therefore detect the overflow explicitly. If it occurred, the true H is
//    (2^64 + t) where t is the wrapped 64-bit value; since H < 2p we need a
//    single subtraction of p, and in modular-2^64 arithmetic `t - p` yields
//    exactly H - p (it re-adds the lost 2^64). If no overflow, we do the usual
//    conditional subtraction. (For a prime below 2^63 the overflow branch is
//    never taken, so this is also correct for "ordinary" NTT primes.)
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t mont_mul(uint64_t a, uint64_t b, uint64_t p, uint64_t pinv) {
    uint64_t hi, lo = mul_wide(a, b, &hi);          // T = hi:lo = a*b
    uint64_t m = lo * pinv;                          // m = lo * (-p^{-1}) mod 2^64
    uint64_t mp_hi, mp_lo = mul_wide(m, p, &mp_hi);  // m*p = mp_hi:mp_lo
    // Low halves cancel to 0 mod 2^64 by construction; capture only their carry.
    uint64_t carry = (lo + mp_lo) < lo ? 1ULL : 0ULL;
    // High word = hi + mp_hi + carry, tracking any carry out of bit 63.
    uint64_t s    = hi + mp_hi;
    uint64_t over = (s < hi) ? 1ULL : 0ULL;          // overflow from hi + mp_hi
    uint64_t t    = s + carry;
    over |= (t < s) ? 1ULL : 0ULL;                   // overflow from + carry
    if (over)      t -= p;     // true value is t + 2^64; one subtraction lands in [0,p)
    else if (t>=p) t -= p;     // ordinary conditional subtraction
    return t;
}

// ---------------------------------------------------------------------------
//  Modular exponentiation by square-and-multiply, in Montgomery form.
//  `base_mont` is in Montgomery form; `one_mont` is the Montgomery
//  representation of 1 (= R mod p). Returns base^exp in Montgomery form.
//  Used to compute roots of unity (w = g^((p-1)/N)) and modular inverses
//  (a^{-1} = a^{p-2} by Fermat's little theorem).
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t mont_pow(uint64_t base_mont, uint64_t exp, uint64_t p, uint64_t pinv,
                  uint64_t one_mont) {
    uint64_t result = one_mont;     // multiplicative identity (in Montgomery form)
    uint64_t b = base_mont;
    while (exp) {
        if (exp & 1ULL) result = mont_mul(result, b, p, pinv);
        b = mont_mul(b, b, p, pinv);   // square the base
        exp >>= 1;
    }
    return result;
}

// ---------------------------------------------------------------------------
//  Helpers to compute the Montgomery setup constants. In practice these run
//  once on the CPU when building an NTT plan (they are not performance
//  critical). They are marked __host__ __device__ -- NOT because we call them
//  from kernels, but because nvcc parses the whole translation unit during its
//  device-compilation pass: a helper guarded out of that pass would break name
//  lookup in any host function (e.g. in a .cu test) that referenced it. They
//  use no host-only intrinsics (the only one, _umul128, is isolated inside
//  mul_wide), so compiling them in both passes is harmless.
// ---------------------------------------------------------------------------

// pinv = -p^{-1} mod 2^64, computed by Newton's iteration. Each step doubles
// the number of correct low bits, so 6 steps (covering 2^64 = 2^(2^6)) suffice.
__host__ __device__ inline uint64_t mont_pinv(uint64_t p) {
    uint64_t inv = 1;                       // inv == p^{-1} mod 2^(2^k), k grows
    for (int i = 0; i < 6; ++i) inv *= 2ULL - p * inv;
    return (uint64_t)0 - inv;               // negate to get -p^{-1} mod 2^64
}

// R mod p where R = 2^64. Since p < 2^64, 2^64 mod p = 2^64 - p = (0 - p).
// This is the Montgomery representation of 1 (because 1*R mod p = R mod p).
__host__ __device__ inline uint64_t mont_one(uint64_t p) { return (uint64_t)0 - p; }

// R^2 mod p, the constant used to push a plain integer INTO Montgomery form:
// to_mont(a) = mont_mul(a, R2). We compute it with a slow-but-obviously-correct
// double-and-add multiply so it cannot share a bug with mont_mul.
__host__ __device__ inline uint64_t mont_r2(uint64_t p) {
    uint64_t Rmodp = mont_one(p);           // = 2^64 mod p
    // Independent mulmod: (Rmodp * Rmodp) mod p via repeated doubling.
    uint64_t a = Rmodp % p, b = Rmodp % p, r = 0;
    while (b) {
        if (b & 1ULL) r = add_mod(r, a, p);
        a = add_mod(a, a, p);
        b >>= 1;
    }
    return r;
}

// Convert a plain residue (in [0, p)) into Montgomery form: a*R mod p.
__host__ __device__ inline uint64_t to_mont(uint64_t a, uint64_t p, uint64_t pinv, uint64_t r2) {
    return mont_mul(a, r2, p, pinv);
}

// Convert a Montgomery-form value back to a plain residue: multiply by 1
// (REDC by 1 strips one factor of R).
__host__ __device__ inline uint64_t from_mont(uint64_t a_mont, uint64_t p, uint64_t pinv) {
    return mont_mul(a_mont, 1ULL, p, pinv);
}

}  // namespace ssa
