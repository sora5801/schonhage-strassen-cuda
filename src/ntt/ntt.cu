// ===========================================================================
//  src/ntt/ntt.cu
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : CUDA implementation of the iterative Number-Theoretic Transform:
//            the bit-reversal permutation, the butterfly stages, the inverse
//            scaling, and the elementwise product. Plus host-side plan creation
//            (computing and uploading twiddle-factor tables).
//
//  ALGORITHM: iterative, in-place, "decimation in time" (DIT) Cooley-Tukey.
//  ----------------------------------------------------------------------------
//  The transform is organized as log2(N) STAGES. In a stage with butterfly span
//  `half`, the array is divided into blocks of size `len = 2*half`; within each
//  block we apply `half` independent butterflies:
//
//      u = a[i0]
//      v = w * a[i1]              (w is a twiddle factor, a power of the root)
//      a[i0] = u + v   (mod p)
//      a[i1] = u - v   (mod p)
//
//  Every butterfly in a stage is INDEPENDENT, so we launch one CUDA thread per
//  butterfly (there are N/2 of them) and the whole stage runs in parallel. We
//  do one kernel launch per stage; between stages there is a global barrier
//  (the kernel boundary) because stage s+1 reads outputs of stage s.
//
//  TWIDDLE FACTORS
//  ---------------
//  We precompute a single table roots[k] = w_N^k for k = 0..N/2-1, where
//  w_N is a primitive N-th root of unity in the field. In a stage whose blocks
//  have length `len`, the twiddle used at offset j is w_N^{ j * (N/len) }, i.e.
//  roots[j * (N/len)]. So one table serves all stages via a per-stage stride.
//  The inverse transform uses iroots[k] = w_N^{-k} and a final divide by N.
//
//  Everything is in MONTGOMERY FORM (see ssa_modmath.cuh): addition/subtraction
//  pass through unchanged (the form is linear) and multiplication uses mont_mul.
// ===========================================================================
#include "ssa/ssa_common.cuh"
#include "ssa/ssa_modmath.cuh"
#include "ssa/ssa_ntt.cuh"

#include <vector>

namespace ssa {

// Threads per block for the elementwise/permutation kernels. 256 is a safe,
// occupancy-friendly default on every modern GPU including the RTX 2080 (sm_75).
static constexpr int TPB = 256;

// ---------------------------------------------------------------------------
//  KERNEL: bit-reversal permutation.
//  The iterative DIT transform expects its input in bit-reversed index order.
//  We realize the permutation in place: thread `i` swaps a[i] with a[rev(i)],
//  but only when i < rev(i) so each pair is swapped exactly once (and i==rev(i)
//  fixed points are left alone).
// ---------------------------------------------------------------------------
__global__ void k_bit_reverse(uint64_t* a, uint64_t N, uint32_t logN) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    unsigned r = bit_reverse((unsigned)i, logN);   // reverse the low logN bits
    if (i < (uint64_t)r) {                          // swap each pair once
        uint64_t tmp = a[i];
        a[i] = a[r];
        a[r] = tmp;
    }
}

// ---------------------------------------------------------------------------
//  KERNEL: one butterfly stage.
//  `half`   = butterfly span (= len/2 for this stage).
//  `stride` = N/len = the step into the roots table for consecutive offsets j.
//  Each thread handles one of the N/2 butterflies. We map the linear thread id
//  `t` to (block index, offset j) by:  block = t / half,  j = t % half, and the
//  two elements touched are i0 = block*len + j and i1 = i0 + half.
//  `roots` is whichever table (forward or inverse) we are transforming with.
// ---------------------------------------------------------------------------
__global__ void k_butterfly(uint64_t* a, uint64_t N, uint64_t half,
                            uint64_t stride, const uint64_t* roots,
                            uint64_t p, uint64_t pinv) {
    uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = N >> 1;             // number of butterflies in a stage
    if (t >= total) return;

    uint64_t j     = t & (half - 1);     // offset within the block (half is a power of 2)
    uint64_t block = t / half;           // which block of length len = 2*half
    uint64_t len   = half << 1;
    uint64_t i0    = block * len + j;    // "top" element of the butterfly
    uint64_t i1    = i0 + half;          // "bottom" element

    uint64_t w = roots[j * stride];      // twiddle factor for this offset
    uint64_t u = a[i0];
    uint64_t v = mont_mul(a[i1], w, p, pinv);
    a[i0] = add_mod(u, v, p);            // u + w*a[i1]
    a[i1] = sub_mod(u, v, p);            // u - w*a[i1]
}

// ---------------------------------------------------------------------------
//  KERNEL: elementwise scaling, a[i] *= s  (used to multiply by N^{-1}).
// ---------------------------------------------------------------------------
__global__ void k_scale(uint64_t* a, uint64_t N, uint64_t s,
                        uint64_t p, uint64_t pinv) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    a[i] = mont_mul(a[i], s, p, pinv);
}

// ---------------------------------------------------------------------------
//  KERNEL: elementwise product, a[i] *= b[i]  (the "pointwise" step that turns
//  two transformed sequences into the transform of their convolution).
// ---------------------------------------------------------------------------
__global__ void k_pointwise(uint64_t* a, const uint64_t* b, uint64_t N,
                            uint64_t p, uint64_t pinv) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    a[i] = mont_mul(a[i], b[i], p, pinv);
}

// ===========================================================================
//  Host side: plan creation. We compute the twiddle tables on the CPU (cheap,
//  O(N)) and upload them. All field constants come from ssa::Modulus.
// ===========================================================================
NttPlan ntt_plan_create(uint64_t N) {
    NttPlan plan;
    plan.N    = N;
    plan.logN = log2_pow2(N);
    plan.p    = Modulus::P;
    plan.pinv = mont_pinv(plan.p);
    plan.one_mont = mont_one(plan.p);
    plan.r2   = mont_r2(plan.p);

    // --- Compute the primitive N-th root of unity w_N in Montgomery form. -----
    // The multiplicative group has order p-1. g^((p-1)/N) has order exactly N,
    // i.e. it is a primitive N-th root of unity. This requires N | (p-1), which
    // holds for every power of two up to 2^32 because 2^32 | (p-1).
    uint64_t g_mont = to_mont(Modulus::G, plan.p, plan.pinv, plan.r2);
    uint64_t exponent = (plan.p - 1ULL) / N;                 // (p-1)/N
    uint64_t wN  = mont_pow(g_mont, exponent, plan.p, plan.pinv, plan.one_mont);
    // Inverse root: w_N^{-1} = w_N^{N-1} since w_N^N = 1.
    uint64_t wNi = mont_pow(wN, N - 1ULL, plan.p, plan.pinv, plan.one_mont);

    // --- N^{-1} in Montgomery form, via Fermat: N^{-1} = N^{p-2}. -------------
    uint64_t Nmod = N % plan.p;
    uint64_t N_mont = to_mont(Nmod, plan.p, plan.pinv, plan.r2);
    plan.ninv_mont = mont_pow(N_mont, plan.p - 2ULL, plan.p, plan.pinv, plan.one_mont);

    // --- Build the half-length tables of consecutive powers of the roots. -----
    const uint64_t half = N >> 1;
    std::vector<uint64_t> h_roots(half), h_iroots(half);
    uint64_t cur = plan.one_mont, curi = plan.one_mont;      // w^0 = 1
    for (uint64_t k = 0; k < half; ++k) {
        h_roots[k]  = cur;     cur  = mont_mul(cur,  wN,  plan.p, plan.pinv);
        h_iroots[k] = curi;    curi = mont_mul(curi, wNi, plan.p, plan.pinv);
    }

    // --- Upload the tables to the device. ------------------------------------
    CUDA_CHECK(cudaMalloc(&plan.d_roots,  half * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&plan.d_iroots, half * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(plan.d_roots,  h_roots.data(),  half * sizeof(uint64_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(plan.d_iroots, h_iroots.data(), half * sizeof(uint64_t),
                          cudaMemcpyHostToDevice));
    return plan;
}

void ntt_plan_destroy(NttPlan& plan) {
    if (plan.d_roots)  CUDA_CHECK(cudaFree(plan.d_roots));
    if (plan.d_iroots) CUDA_CHECK(cudaFree(plan.d_iroots));
    plan.d_roots = plan.d_iroots = nullptr;
}

// ---------------------------------------------------------------------------
//  Shared driver for forward/inverse: bit-reverse, then run logN butterfly
//  stages using the chosen roots table. `roots` selects forward vs inverse.
// ---------------------------------------------------------------------------
static void ntt_run(const NttPlan& plan, uint64_t* d_data, const uint64_t* roots) {
    const uint64_t N = plan.N;

    // Stage 0: put the data into bit-reversed order.
    {
        int blocks = (int)ceil_div(N, TPB);
        k_bit_reverse<<<blocks, TPB>>>(d_data, N, plan.logN);
    }

    // log2(N) butterfly stages: len = 2, 4, 8, ..., N.
    const uint64_t total_bf = N >> 1;                 // butterflies per stage
    int blocks = (int)ceil_div(total_bf, TPB);
    for (uint64_t len = 2; len <= N; len <<= 1) {
        uint64_t half   = len >> 1;
        uint64_t stride = N / len;                    // step into the roots table
        k_butterfly<<<blocks, TPB>>>(d_data, N, half, stride, roots,
                                     plan.p, plan.pinv);
    }
}

void ntt_forward(const NttPlan& plan, uint64_t* d_data) {
    ntt_run(plan, d_data, plan.d_roots);
}

void ntt_inverse(const NttPlan& plan, uint64_t* d_data) {
    ntt_run(plan, d_data, plan.d_iroots);
    // The matched inverse butterflies compute N times the original sequence, so
    // divide every element by N (multiply by the precomputed N^{-1}).
    int blocks = (int)ceil_div(plan.N, TPB);
    k_scale<<<blocks, TPB>>>(d_data, plan.N, plan.ninv_mont, plan.p, plan.pinv);
}

void ntt_pointwise(const NttPlan& plan, uint64_t* d_a, const uint64_t* d_b) {
    int blocks = (int)ceil_div(plan.N, TPB);
    k_pointwise<<<blocks, TPB>>>(d_a, d_b, plan.N, plan.p, plan.pinv);
}

}  // namespace ssa
