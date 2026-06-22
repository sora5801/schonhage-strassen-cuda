// ===========================================================================
//  src/ssa/ssa_multiply.cu
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Drive the authentic Schoenhage-Strassen multiply. Contains:
//              * parameter selection (ssa_choose_params)
//              * the CUDA kernels that realize the transform in Z/(2^n+1)
//                using shift-based butterflies
//              * the GPU multiply (ssa_multiply) and an identical CPU reference
//                (ssa_multiply_reference)
//
//  The ring arithmetic itself (add/sub/shift/mul mod 2^n+1) lives in
//  include/ssa/ssa_fermat.cuh as __host__ __device__ routines, so the CPU
//  reference and the GPU kernels run the exact same math.
//
//  TRANSFORM STRUCTURE (identical to the prime-field NTT, but twiddles=shifts)
//  ---------------------------------------------------------------------------
//    1. bit-reverse the L coefficients (each coefficient is W 64-bit limbs)
//    2. log2(L) butterfly stages; in stage with block length `len` the twiddle
//       at offset j is the shift  2^( (2n/len) * j )  for the forward transform
//       and  2^( 2n - (2n/len)*j )  for the inverse.
//    3. pointwise multiply the two transformed sequences (mod 2^n+1)
//    4. inverse transform, then scale by L^{-1} = 2^(2n-k) (also a shift)
//    5. carry-propagate the coefficients in base 2^M to assemble the product
// ===========================================================================
#include "ssa/ssa_common.cuh"
#include "ssa/ssa_fermat.cuh"

#include <cassert>
#include <vector>

namespace ssa {

static constexpr int TPB = 128;   // threads/block (butterflies are heavy, so modest)

// ===========================================================================
//  Parameter selection. We scan candidate transform lengths L = 2^k and keep
//  the one with the smallest ring modulus n -- which automatically balances L
//  against the chunk size M (the central Schoenhage-Strassen trade-off: bigger
//  L means more, smaller coefficients; bigger M means fewer, larger ones).
// ===========================================================================
SsaParams ssa_choose_params(uint64_t a_bits, uint64_t b_bits) {
    const uint64_t total = a_bits + b_bits;
    SsaParams best; bool found = false;

    for (uint32_t k = 1; k <= 30; ++k) {
        const uint64_t L  = 1ULL << k;
        // U = max(64, 2^(k-1)): the alignment unit. Making M and n multiples of
        // U guarantees both 64-bit limb alignment AND 2^(k-1) | n (so that
        // w = 2^(2n/L) is a primitive L-th root of unity).
        const uint64_t pk = 1ULL << (k - 1);
        const uint64_t U  = (pk < 64ULL) ? 64ULL : pk;

        // Pick the chunk size: roughly total/L bits, at least U, rounded up to U.
        uint64_t Mtarget = ceil_div(total, L);
        if (Mtarget < U) Mtarget = U;
        const uint64_t M = ((Mtarget + U - 1) / U) * U;

        const uint64_t cA = ceil_div(a_bits, M);     // chunks in A
        const uint64_t cB = ceil_div(b_bits, M);     // chunks in B
        if (cA + cB == 0) continue;
        if (cA + cB - 1 > L) continue;               // need cyclic length >= linear

        const uint64_t n = 2ULL * M + U;             // >= 2M+k, multiple of U
        const int W = (int)(n / 64 + 1);
        if (W > SSA_MAXW) continue;                  // too big for kernel scratch

        if (!found || n < best.n) {
            best = SsaParams{ k, L, M, n, W };
            found = true;
        }
    }
    assert(found && "operands too large for SSA_MAXW; raise it or use the NTT path");
    return best;
}

// Convert a BigInt (little-endian base-2^32 limbs) into little-endian 64-bit
// limbs, which is the natural unit for the ring arithmetic.
static std::vector<uint64_t> to_u64_limbs(const BigInt& x) {
    std::vector<uint64_t> out((x.limbs.size() + 1) / 2, 0);
    for (size_t i = 0; i < x.limbs.size(); ++i) {
        uint64_t v = x.limbs[i];
        if (i & 1) out[i / 2] |= v << 32;     // high half of the 64-bit limb
        else       out[i / 2] |= v;           // low half
    }
    return out;
}

// ---------------------------------------------------------------------------
//  Shared CPU transform (used by the reference and easy to read line-by-line).
//  `coef` holds L coefficients of W limbs each (coefficient j at coef[j*W..]).
//  `two_n` = 2n. `inverse` selects the inverse twiddle direction.
// ---------------------------------------------------------------------------
static void host_transform(std::vector<uint64_t>& coef, uint64_t L, int W,
                           uint64_t two_n, bool inverse) {
    const uint32_t logL = log2_pow2(L);
    // (1) bit-reversal permutation of whole coefficients.
    for (uint64_t i = 0; i < L; ++i) {
        unsigned r = bit_reverse((unsigned)i, logL);
        if (i < (uint64_t)r)
            for (int t = 0; t < W; ++t)
                std::swap(coef[i * W + t], coef[(uint64_t)r * W + t]);
    }
    // (2) butterfly stages.
    uint64_t tw[SSA_MAXW], nu[SSA_MAXW], nv[SSA_MAXW];
    for (uint64_t len = 2; len <= L; len <<= 1) {
        const uint64_t half = len >> 1;
        const uint64_t unit = two_n / len;            // 2n/len
        for (uint64_t blk = 0; blk < L; blk += len) {
            for (uint64_t j = 0; j < half; ++j) {
                uint64_t shift = inverse ? ((two_n - unit * j) % two_n) : (unit * j);
                uint64_t* u = &coef[(blk + j) * W];
                uint64_t* v = &coef[(blk + j + half) * W];
                fnt_shl(tw, v, shift, W);             // tw = w^j * v
                fnt_add(nu, u, tw, W);                // u + w^j v
                fnt_sub(nv, u, tw, W);                // u - w^j v
                limbs_copy(u, nu, W);
                limbs_copy(v, nv, W);
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  Carry-propagate the convolution coefficients into the final integer.
//  Coefficient j contributes its value shifted left by M*j bits; because M is a
//  multiple of 64, that is a clean offset of (M/64) limbs -- no bit shifting.
// ---------------------------------------------------------------------------
static BigInt assemble(const std::vector<uint64_t>& coef, const SsaParams& P) {
    const uint64_t mlimbs = P.M / 64;                 // 64-bit limbs per chunk
    const size_t res_len = (size_t)(mlimbs * (P.L - 1) + P.W + 2);
    std::vector<uint64_t> res(res_len, 0);

    for (uint64_t j = 0; j < P.L; ++j) {
        const size_t off = (size_t)(mlimbs * j);
        uint64_t carry = 0;
        // Add the W limbs of coefficient j into res at limb offset `off`.
        for (int i = 0; i < P.W; ++i) {
            uint64_t add = coef[j * P.W + i];
            uint64_t s  = res[off + i] + add;  uint64_t c0 = (s < add);
            uint64_t s2 = s + carry;           uint64_t c1 = (s2 < carry);
            res[off + i] = s2;                 carry = c0 + c1;
        }
        // Propagate the leftover carry into higher limbs.
        size_t p = off + P.W;
        while (carry) {
            uint64_t s = res[p] + carry; carry = (s < res[p]); res[p] = s; ++p;
        }
    }

    // Repack 64-bit limbs into the BigInt's 32-bit limbs.
    BigInt out;
    out.limbs.reserve(res.size() * 2);
    for (uint64_t v : res) {
        out.limbs.push_back((uint32_t)(v & 0xFFFFFFFFu));
        out.limbs.push_back((uint32_t)(v >> 32));
    }
    out.normalize();
    return out;
}

// Pack A's chunks into the L*W coefficient array (host buffer). Each coefficient
// gets M/64 limbs of A; the remaining (high) limbs stay zero.
static std::vector<uint64_t> pack_coeffs(const BigInt& x, const SsaParams& P) {
    std::vector<uint64_t> coef((size_t)(P.L * P.W), 0);
    std::vector<uint64_t> xu = to_u64_limbs(x);
    const uint64_t mlimbs = P.M / 64;
    for (uint64_t j = 0; j < P.L; ++j) {
        for (uint64_t t = 0; t < mlimbs; ++t) {
            uint64_t idx = j * mlimbs + t;
            if (idx < xu.size()) coef[j * P.W + t] = xu[idx];
        }
    }
    return coef;
}

// ===========================================================================
//  CPU reference: the whole algorithm on the host. Independent of any kernel.
// ===========================================================================
BigInt ssa_multiply_reference(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return BigInt();
    SsaParams P = ssa_choose_params(a.bit_length(), b.bit_length());
    const uint64_t two_n = 2ULL * P.n;

    std::vector<uint64_t> ca = pack_coeffs(a, P);
    std::vector<uint64_t> cb = pack_coeffs(b, P);

    host_transform(ca, P.L, P.W, two_n, /*inverse=*/false);  // forward A
    host_transform(cb, P.L, P.W, two_n, /*inverse=*/false);  // forward B

    // Pointwise product mod F.
    uint64_t prod[SSA_MAXW];
    for (uint64_t i = 0; i < P.L; ++i) {
        fnt_mul(prod, &ca[i * P.W], &cb[i * P.W], P.W);
        limbs_copy(&ca[i * P.W], prod, P.W);
    }

    host_transform(ca, P.L, P.W, two_n, /*inverse=*/true);   // inverse transform

    // Scale by L^{-1} = 2^(2n - k)  (a single shift).
    uint64_t scaled[SSA_MAXW];
    const uint64_t scale_shift = two_n - P.k;
    for (uint64_t i = 0; i < P.L; ++i) {
        fnt_shl(scaled, &ca[i * P.W], scale_shift, P.W);
        limbs_copy(&ca[i * P.W], scaled, P.W);
    }

    return assemble(ca, P);
}

// ===========================================================================
//  CUDA kernels: one thread per butterfly / per coefficient. They call the
//  shared __host__ __device__ ring routines, so they are short.
// ===========================================================================

// Bit-reversal permutation of whole W-limb coefficients.
__global__ void k_ssa_bitrev(uint64_t* coef, uint64_t L, uint32_t logL, int W) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    unsigned r = bit_reverse((unsigned)i, logL);
    if (i < (uint64_t)r)
        for (int t = 0; t < W; ++t) {
            uint64_t tmp = coef[i * W + t];
            coef[i * W + t] = coef[(uint64_t)r * W + t];
            coef[(uint64_t)r * W + t] = tmp;
        }
}

// One butterfly stage with shift-based twiddles.
__global__ void k_ssa_butterfly(uint64_t* coef, uint64_t L, uint64_t half,
                                uint64_t len, uint64_t two_n, int W, int inverse) {
    uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (L >> 1)) return;

    uint64_t j     = t & (half - 1);
    uint64_t block = t / half;
    uint64_t i0    = block * len + j;
    uint64_t i1    = i0 + half;
    uint64_t unit  = two_n / len;
    uint64_t shift = inverse ? ((two_n - unit * j) % two_n) : (unit * j);

    // Local copies of the two coefficients (avoids re-reading global memory).
    uint64_t u[SSA_MAXW], v[SSA_MAXW], tw[SSA_MAXW], nu[SSA_MAXW], nv[SSA_MAXW];
    for (int x = 0; x < W; ++x) { u[x] = coef[i0 * W + x]; v[x] = coef[i1 * W + x]; }

    fnt_shl(tw, v, shift, W);     // tw = w^j * v   (a shift mod 2^n+1)
    fnt_add(nu, u, tw, W);
    fnt_sub(nv, u, tw, W);

    for (int x = 0; x < W; ++x) { coef[i0 * W + x] = nu[x]; coef[i1 * W + x] = nv[x]; }
}

// Pointwise product: a[i] = a[i] * b[i] mod F.
__global__ void k_ssa_pointwise(uint64_t* a, const uint64_t* b, uint64_t L, int W) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    uint64_t av[SSA_MAXW], bv[SSA_MAXW], r[SSA_MAXW];
    for (int x = 0; x < W; ++x) { av[x] = a[i * W + x]; bv[x] = b[i * W + x]; }
    fnt_mul(r, av, bv, W);
    for (int x = 0; x < W; ++x) a[i * W + x] = r[x];
}

// Scale by a fixed shift (used for the L^{-1} normalization).
__global__ void k_ssa_scale(uint64_t* a, uint64_t L, uint64_t shift, int W) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    uint64_t av[SSA_MAXW], r[SSA_MAXW];
    for (int x = 0; x < W; ++x) av[x] = a[i * W + x];
    fnt_shl(r, av, shift, W);
    for (int x = 0; x < W; ++x) a[i * W + x] = r[x];
}

// Launch all stages of a transform on the device array `d_coef`.
static void device_transform(uint64_t* d_coef, const SsaParams& P,
                             uint64_t two_n, bool inverse) {
    const uint32_t logL = log2_pow2(P.L);
    k_ssa_bitrev<<<(int)ceil_div(P.L, TPB), TPB>>>(d_coef, P.L, logL, P.W);
    const int bf_blocks = (int)ceil_div(P.L >> 1, TPB);
    for (uint64_t len = 2; len <= P.L; len <<= 1) {
        uint64_t half = len >> 1;
        k_ssa_butterfly<<<bf_blocks, TPB>>>(d_coef, P.L, half, len, two_n,
                                            P.W, inverse ? 1 : 0);
    }
}

// ===========================================================================
//  GPU multiply: same pipeline as the reference, but the heavy per-coefficient
//  work (butterflies, pointwise products) runs across thousands of threads.
// ===========================================================================
BigInt ssa_multiply(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return BigInt();
    SsaParams P = ssa_choose_params(a.bit_length(), b.bit_length());
    const uint64_t two_n = 2ULL * P.n;
    const size_t bytes = (size_t)(P.L * P.W) * sizeof(uint64_t);

    std::vector<uint64_t> ca = pack_coeffs(a, P);
    std::vector<uint64_t> cb = pack_coeffs(b, P);

    uint64_t *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, ca.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, cb.data(), bytes, cudaMemcpyHostToDevice));

    device_transform(d_a, P, two_n, /*inverse=*/false);
    device_transform(d_b, P, two_n, /*inverse=*/false);
    k_ssa_pointwise<<<(int)ceil_div(P.L, TPB), TPB>>>(d_a, d_b, P.L, P.W);
    device_transform(d_a, P, two_n, /*inverse=*/true);
    k_ssa_scale<<<(int)ceil_div(P.L, TPB), TPB>>>(d_a, P.L, two_n - P.k, P.W);
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaMemcpy(ca.data(), d_a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));

    return assemble(ca, P);
}

}  // namespace ssa
