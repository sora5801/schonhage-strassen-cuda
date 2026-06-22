// ===========================================================================
//  include/ssa/ssa_common.cuh
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Small shared utilities used by every CUDA translation unit in the
//            project: error checking, host/device qualifiers, integer helpers
//            (ceil-div, next-power-of-two, integer log2), and a GPU timer.
//
//  WHY THIS FILE EXISTS
//  --------------------
//  Almost every CUDA program needs the same boilerplate: a macro that checks
//  the return code of every CUDA Runtime API call and aborts with a useful
//  message if something went wrong, plus a few integer utilities. Collecting
//  them in one header keeps the "interesting" files (the NTT and the
//  Schoenhage-Strassen transform) focused on mathematics rather than plumbing.
//
//  This header is included by .cu files (compiled by nvcc). It intentionally
//  does NOT depend on any other project header, so it sits at the bottom of the
//  include graph.
// ===========================================================================
#pragma once

#include <cuda_runtime.h>   // cudaError_t, cudaMalloc, cudaEvent_t, ...
#include <cstdio>           // std::fprintf
#include <cstdlib>          // std::abort
#include <cstdint>          // fixed-width integer types

// ---------------------------------------------------------------------------
//  CUDA_CHECK(expr)
// ---------------------------------------------------------------------------
//  Wrap every CUDA Runtime API call in this macro. The CUDA Runtime reports
//  failures by RETURNING an error code (it does not throw), so an unchecked
//  call fails silently and you end up debugging a "wrong answer" far from the
//  real cause. This macro evaluates the expression once, compares the result
//  against cudaSuccess, and if it differs prints file/line/function plus the
//  human-readable error string, then aborts.
//
//  The do { ... } while (0) idiom makes the macro behave like a single
//  statement so it is safe to use inside an if/else without braces.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr,                                               \
                "[CUDA ERROR] %s:%d in %s\n    call: %s\n    code: %d (%s)\n",  \
                __FILE__, __LINE__, __func__, #expr,                           \
                (int)_err, cudaGetErrorString(_err));                          \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
//  CUDA_CHECK_KERNEL()
// ---------------------------------------------------------------------------
//  Kernel launches do NOT return an error code from the "<<<>>>" expression.
//  Two kinds of failure can occur:
//    1. A launch-configuration error (bad grid/block dims, too much shared
//       memory). This is reported asynchronously by cudaGetLastError().
//    2. A runtime fault inside the kernel (illegal address, etc.). This is
//       reported by the next synchronizing call; cudaDeviceSynchronize() forces
//       it to surface immediately.
//  Call this macro right after a kernel launch (in debug / verification paths)
//  to catch both. In hot loops you may skip the synchronize for performance.
// ---------------------------------------------------------------------------
#define CUDA_CHECK_KERNEL()                                                    \
    do {                                                                       \
        CUDA_CHECK(cudaGetLastError());                                        \
        CUDA_CHECK(cudaDeviceSynchronize());                                   \
    } while (0)

// ---------------------------------------------------------------------------
//  Host/device integer helpers.
//  Marked __host__ __device__ so the SAME function can be called from ordinary
//  CPU code and from inside a kernel. They are tiny, so we also force-inline.
// ---------------------------------------------------------------------------
namespace ssa {

// Round (a / b) UP to the next integer. Used everywhere to compute a grid size
// that covers all N elements when each block handles `b` of them:
//     int blocks = ceil_div(N, threads_per_block);
__host__ __device__ __forceinline__
unsigned long long ceil_div(unsigned long long a, unsigned long long b) {
    return (a + b - 1ULL) / b;
}

// Smallest power of two that is >= x (with next_pow2(0) == 1). FFT/NTT lengths
// must be powers of two, so when we need a transform that holds at least `x`
// points we round up to the next power of two.
__host__ __device__ __forceinline__
unsigned long long next_pow2(unsigned long long x) {
    if (x <= 1ULL) return 1ULL;
    // Subtract one, smear the highest set bit down across all lower bits, then
    // add one. Classic bit-twiddling trick: turns e.g. 0b1001 -> 0b1111 -> 0b10000.
    x--;
    x |= x >> 1;  x |= x >> 2;  x |= x >> 4;
    x |= x >> 8;  x |= x >> 16; x |= x >> 32;
    return x + 1ULL;
}

// Integer base-2 logarithm of a power of two (i.e. the bit index of its single
// set bit). log2_pow2(1)=0, log2_pow2(2)=1, log2_pow2(8)=3. Behaviour is only
// defined for exact powers of two, which is all we ever pass it. We use it to
// turn a transform length N into the number of NTT "stages" (= log2 N).
__host__ __device__ __forceinline__
unsigned log2_pow2(unsigned long long n) {
    unsigned k = 0;
    while ((1ULL << k) < n) ++k;
    return k;
}

// Reverse the low `bits` bits of `x`. The iterative NTT visits array elements
// in "bit-reversed" order, so a permutation that swaps element i with element
// bitrev(i) puts the data into the layout the butterflies expect.
__host__ __device__ __forceinline__
unsigned bit_reverse(unsigned x, unsigned bits) {
    unsigned r = 0;
    for (unsigned i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

// ---------------------------------------------------------------------------
//  CudaTimer: a thin RAII-free wrapper around CUDA events for wall-clock GPU
//  timing. CUDA events are timestamps recorded in the GPU's command stream, so
//  elapsed time between two events measures actual device execution time
//  (including kernel + copy overlap on the default stream) rather than CPU
//  time. We use it in the demo to report throughput.
// ---------------------------------------------------------------------------
struct CudaTimer {
    cudaEvent_t start_ev;   // event recorded at start()
    cudaEvent_t stop_ev;    // event recorded at stop()

    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&start_ev));
        CUDA_CHECK(cudaEventCreate(&stop_ev));
    }
    ~CudaTimer() {
        // Best-effort cleanup; we deliberately do not CUDA_CHECK in a
        // destructor because aborting during stack unwinding is hostile.
        cudaEventDestroy(start_ev);
        cudaEventDestroy(stop_ev);
    }
    // Record the "start" timestamp into the (default) stream.
    void start() { CUDA_CHECK(cudaEventRecord(start_ev)); }
    // Record the "stop" timestamp and block the CPU until the GPU reaches it.
    // Returns the elapsed milliseconds between the two events.
    float stop_ms() {
        CUDA_CHECK(cudaEventRecord(stop_ev));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

}  // namespace ssa
