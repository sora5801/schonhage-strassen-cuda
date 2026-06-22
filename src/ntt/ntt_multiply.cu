// ===========================================================================
//  src/ntt/ntt_multiply.cu
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Glue the NTT primitives (src/ntt/ntt.cu) into a full big-integer
//            multiply: pack -> transform -> pointwise -> inverse -> carry.
//
//  PIPELINE (for C = A * B)
//  ------------------------
//    1. PACK. Split A and B into base-2^16 coefficients (each 32-bit limb yields
//       two coefficients: low 16 bits, high 16 bits). Zero-pad both to a common
//       transform length N = next_pow2(lenA + lenB - 1) so the cyclic
//       convolution computed by the NTT equals the LINEAR convolution we want.
//    2. TO MONTGOMERY. Convert the coefficients into Montgomery form on the host
//       (they are tiny, < 2^16, so this is cheap) and upload.
//    3. TRANSFORM. Forward-NTT both sequences on the GPU.
//    4. POINTWISE. Multiply them elementwise (Convolution Theorem).
//    5. INVERSE. Inverse-NTT the product (includes the divide-by-N), download.
//    6. FROM MONTGOMERY + CARRY. Convert back to plain residues; each c_k is the
//       exact convolution coefficient (an integer < p). Propagate carries in
//       base 2^16 and repack into 32-bit limbs to form the BigInt result.
//
//  WHY THE COEFFICIENTS COME BACK EXACT
//  ------------------------------------
//  The largest convolution coefficient is at most N * (2^16 - 1)^2 < N * 2^32.
//  As long as that is < p = 2^64 - 2^32 + 1 (i.e. N < 2^32), the value never
//  wraps modulo p, so reducing mod p loses nothing and c_k is recovered exactly.
//  We assert this precondition. For inputs so large that N approaches 2^32 you
//  would switch to several smaller primes plus the Chinese Remainder Theorem;
//  that extension is described in the docs but not needed for any realistic size
//  here (even a 100-million-bit multiply only needs N around 2^23).
// ===========================================================================
#include "ssa/ssa_common.cuh"
#include "ssa/ssa_modmath.cuh"
#include "ssa/ssa_ntt.cuh"

#include <cassert>
#include <vector>

namespace ssa {

BigInt ntt_multiply(const BigInt& a, const BigInt& b) {
    // Multiplying by zero is a fast, exact special case (and avoids N == 1).
    if (a.is_zero() || b.is_zero()) return BigInt();

    // ----- 1. Determine coefficient counts and transform length -------------
    // Two base-2^16 coefficients per 32-bit limb.
    const uint64_t na = (uint64_t)a.limbs.size() * 2ULL;
    const uint64_t nb = (uint64_t)b.limbs.size() * 2ULL;
    // Linear convolution has na + nb - 1 coefficients; round up to a power of 2.
    const uint64_t need = na + nb - 1ULL;
    const uint64_t N = next_pow2(need);

    // Validate the exactness precondition (see the header comment).
    assert((double)N * 4294967296.0 < (double)Modulus::P &&
           "transform length too large for a single 64-bit prime; use CRT");

    // ----- 2. Build a plan and Montgomery-pack the inputs -------------------
    NttPlan plan = ntt_plan_create(N);

    std::vector<uint64_t> ha(N, 0), hb(N, 0);     // host coefficient buffers
    // Pack A: limb i contributes (low16) at index 2i and (high16) at index 2i+1.
    for (size_t i = 0; i < a.limbs.size(); ++i) {
        uint32_t limb = a.limbs[i];
        ha[2 * i + 0] = to_mont(limb & 0xFFFFu,        plan.p, plan.pinv, plan.r2);
        ha[2 * i + 1] = to_mont((limb >> 16) & 0xFFFFu, plan.p, plan.pinv, plan.r2);
    }
    for (size_t i = 0; i < b.limbs.size(); ++i) {
        uint32_t limb = b.limbs[i];
        hb[2 * i + 0] = to_mont(limb & 0xFFFFu,        plan.p, plan.pinv, plan.r2);
        hb[2 * i + 1] = to_mont((limb >> 16) & 0xFFFFu, plan.p, plan.pinv, plan.r2);
    }

    // ----- 3-5. Upload, transform, pointwise multiply, inverse --------------
    uint64_t *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_a, ha.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, hb.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));

    ntt_forward(plan, d_a);
    ntt_forward(plan, d_b);
    ntt_pointwise(plan, d_a, d_b);   // d_a <- d_a .* d_b (transform of convolution)
    ntt_inverse(plan, d_a);          // d_a <- convolution coefficients (Montgomery)

    // Surface any launch/runtime error from the pipeline before we trust output.
    CUDA_CHECK_KERNEL();

    std::vector<uint64_t> hc(N);
    CUDA_CHECK(cudaMemcpy(hc.data(), d_a, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    // ----- 6. From Montgomery + carry propagation in base 2^16 --------------
    // Each hc[k] is the exact coefficient c_k of the product polynomial. The
    // integer value is sum_k c_k * (2^16)^k, so we fold the c_k into base-2^16
    // digits with carry, then pack pairs of digits into 32-bit limbs.
    std::vector<uint16_t> digits16;
    digits16.reserve(N + 4);
    uint64_t carry = 0;
    for (uint64_t k = 0; k < N; ++k) {
        uint64_t ck = from_mont(hc[k], plan.p, plan.pinv);   // plain coefficient
        uint64_t cur = ck + carry;                            // add running carry
        digits16.push_back((uint16_t)(cur & 0xFFFFu));        // emit one base-2^16 digit
        carry = cur >> 16;                                    // keep the rest as carry
    }
    while (carry) {                                           // flush leftover carry
        digits16.push_back((uint16_t)(carry & 0xFFFFu));
        carry >>= 16;
    }

    // Pack two 16-bit digits into each 32-bit limb (low digit first).
    BigInt result;
    result.limbs.reserve((digits16.size() + 1) / 2);
    for (size_t i = 0; i < digits16.size(); i += 2) {
        uint32_t lo = digits16[i];
        uint32_t hi = (i + 1 < digits16.size()) ? digits16[i + 1] : 0u;
        result.limbs.push_back(lo | (hi << 16));
    }
    result.normalize();

    // ----- Cleanup ----------------------------------------------------------
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    ntt_plan_destroy(plan);
    return result;
}

}  // namespace ssa
