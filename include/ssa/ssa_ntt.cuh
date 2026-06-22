// ===========================================================================
//  include/ssa/ssa_ntt.cuh
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Public interface for the GPU Number-Theoretic Transform (NTT) and
//            the NTT-based big-integer multiplier. Implementation lives in
//            src/ntt/ntt.cu and src/ntt/ntt_multiply.cu.
//
//  THE BIG PICTURE (why an NTT multiplies integers fast)
//  -----------------------------------------------------
//  Write each big integer in a base B (we use B = 2^16) as a polynomial:
//      A(x) = a0 + a1*x + a2*x^2 + ...   evaluated at x = B.
//  The product A*B as integers corresponds to the polynomial product
//  A(x)*B(x) evaluated at x = B, followed by carrying. The polynomial product's
//  coefficients are the CONVOLUTION of the two coefficient sequences:
//      c_k = sum_{i+j=k} a_i * b_j.
//  A direct convolution costs O(n^2). The Convolution Theorem says a transform
//  (DFT/NTT) turns convolution into cheap pointwise multiplication:
//      NTT(c) = NTT(a) .* NTT(b)     (elementwise product)
//  so  c = INTT( NTT(a) .* NTT(b) ). Each NTT costs O(n log n), giving an
//  O(n log n) multiply -- the engine behind Schoenhage-Strassen and its modern
//  relatives. We do the transforms with EXACT modular arithmetic mod the
//  Goldilocks prime, so the recovered c_k are exact integers (no rounding).
//
//  GPU ANGLE
//  ---------
//  The NTT is a sequence of "butterfly" stages; within a stage every butterfly
//  is independent, which maps perfectly onto thousands of CUDA threads. That is
//  what makes this a good CUDA study piece.
// ===========================================================================
#pragma once

#include <cstdint>
#include "ssa/ssa_bigint.hpp"

namespace ssa {

// ---------------------------------------------------------------------------
//  NttPlan: everything needed to run forward/inverse transforms of a fixed
//  length N. Built once (twiddle tables uploaded to the GPU), then reused. We
//  expose it (rather than hiding it) because the unit tests exercise the
//  transform directly, and because seeing the plan makes the algorithm concrete.
// ---------------------------------------------------------------------------
struct NttPlan {
    uint64_t  N        = 0;   // transform length (a power of two)
    uint32_t  logN     = 0;   // log2(N) = number of butterfly stages
    // Field + Montgomery constants (copies of ssa::Modulus values, kept here so
    // kernels receive them as plain arguments instead of reading globals).
    uint64_t  p        = 0;   // the prime modulus
    uint64_t  pinv     = 0;   // -p^{-1} mod 2^64 (for Montgomery reduction)
    uint64_t  one_mont = 0;   // 1 in Montgomery form (= R mod p)
    uint64_t  r2       = 0;   // R^2 mod p (to push values into Montgomery form)
    uint64_t  ninv_mont= 0;   // N^{-1} in Montgomery form (final inverse scaling)
    // Device-side twiddle-factor tables, each of length N/2, in Montgomery form.
    uint64_t* d_roots  = nullptr;  // powers of the forward N-th root of unity
    uint64_t* d_iroots = nullptr;  // powers of its inverse
};

// Build a plan for transform length N (must be a power of two, 1 < N <= 2^32).
// Allocates and fills the device twiddle tables.
NttPlan ntt_plan_create(uint64_t N);

// Free all device memory owned by a plan.
void ntt_plan_destroy(NttPlan& plan);

// In-place forward transform of a device array `d_data` of N elements that are
// ALREADY in Montgomery form. After return, `d_data` holds the transform.
void ntt_forward(const NttPlan& plan, uint64_t* d_data);

// In-place inverse transform, including the final multiply by N^{-1}. Input and
// output are in Montgomery form. INTT(NTT(x)) == x.
void ntt_inverse(const NttPlan& plan, uint64_t* d_data);

// Elementwise modular product: d_a[i] = d_a[i] * d_b[i] (Montgomery form).
void ntt_pointwise(const NttPlan& plan, uint64_t* d_a, const uint64_t* d_b);

// ---------------------------------------------------------------------------
//  The headline function: multiply two big integers on the GPU via the NTT.
//  Handles packing into base-2^16 coefficients, the transform pipeline, and
//  carry propagation back into a BigInt. Returns a*b.
// ---------------------------------------------------------------------------
BigInt ntt_multiply(const BigInt& a, const BigInt& b);

}  // namespace ssa
