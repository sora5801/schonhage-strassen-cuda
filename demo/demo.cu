// ===========================================================================
//  demo/demo.cu
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : A guided, self-verifying showcase you can run after building. It
//            walks through, with commentary printed to the console:
//              1. A tiny human-readable multiply (decimal in, decimal out) so
//                 you can SEE the algorithms produce the right number.
//              2. A correctness gauntlet: random operands of growing size,
//                 each verified two independent ways (against schoolbook while
//                 that is feasible, and via a mod-m checksum always).
//              3. A timing table: schoolbook (CPU) vs NTT (GPU) vs
//                 Schoenhage-Strassen (GPU), showing the asymptotic win.
//              4. A grand finale: a multi-hundred-thousand-bit multiply on the
//                 GPU, with the result cross-checked by both fast algorithms.
//
//  Everything here calls the SAME public APIs documented in the headers:
//      ssa::ntt_multiply(a, b)              -- prime-field NTT multiply (GPU)
//      ssa::ssa_multiply(a, b)              -- Fermat-ring SSA multiply (GPU)
//      ssa::ssa_multiply_reference(a, b)    -- the CPU SSA reference
//      ssa::BigInt::mul_schoolbook(a, b)    -- O(n^2) ground truth (CPU)
// ===========================================================================
#include "ssa/ssa_common.cuh"
#include "ssa/ssa_bigint.hpp"
#include "ssa/ssa_ntt.cuh"
#include "ssa/ssa_fermat.cuh"

#include <chrono>
#include <cstdio>
#include <string>

using namespace ssa;
using Clock = std::chrono::high_resolution_clock;

// Wall-clock milliseconds for a CPU callable.
template <class F>
static double time_cpu_ms(F&& fn) {
    auto t0 = Clock::now();
    fn();
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Print a section header so the console output reads like a lab notebook.
static void section(const char* title) {
    std::printf("\n");
    std::printf("=====================================================================\n");
    std::printf("  %s\n", title);
    std::printf("=====================================================================\n");
}

// Multiplicative checksum: confirm (a*b) mod m == ((a%m)*(b%m)) mod m for a
// random prime m. Independent of the multiply algorithm, so it catches errors
// even for numbers far too large to verify by schoolbook.
static bool checksum_ok(const BigInt& a, const BigInt& b, const BigInt& prod) {
    const uint32_t m = 4294967291u;              // largest 32-bit prime
    uint64_t lhs = prod.mod_u32(m);
    uint64_t rhs = ((uint64_t)a.mod_u32(m) * (uint64_t)b.mod_u32(m)) % m;
    return lhs == rhs;
}

// ---------------------------------------------------------------------------
//  Part 1: a tiny, fully human-readable example.
// ---------------------------------------------------------------------------
static void demo_readable() {
    section("Part 1  -  A tiny multiply you can check by eye");
    BigInt a = BigInt::from_decimal("123456789");
    BigInt b = BigInt::from_decimal("987654321");
    std::printf("  a = %s\n", a.to_decimal().c_str());
    std::printf("  b = %s\n", b.to_decimal().c_str());

    BigInt ntt = ntt_multiply(a, b);
    BigInt ssa = ssa_multiply(a, b);
    BigInt ref = BigInt::mul_schoolbook(a, b);
    std::printf("  schoolbook a*b = %s\n", ref.to_decimal().c_str());
    std::printf("  NTT (GPU)  a*b = %s  [%s]\n", ntt.to_decimal().c_str(),
                ntt == ref ? "match" : "MISMATCH");
    std::printf("  SSA (GPU)  a*b = %s  [%s]\n", ssa.to_decimal().c_str(),
                ssa == ref ? "match" : "MISMATCH");

    // A second example whose answer has a memorable pattern: 11111 * 11111.
    BigInt r = ntt_multiply(BigInt::from_decimal("111111111"),
                            BigInt::from_decimal("111111111"));
    std::printf("\n  111111111 * 111111111 = %s\n", r.to_decimal().c_str());
    std::printf("  (note the 1,2,3,...,9,...,3,2,1 'pyramid' of digits)\n");
}

// ---------------------------------------------------------------------------
//  Part 2: correctness gauntlet over growing random sizes.
// ---------------------------------------------------------------------------
static void demo_correctness() {
    section("Part 2  -  Correctness on random operands (two independent checks)");
    std::printf("  %-10s %-26s %-26s %s\n", "bits", "NTT", "SSA", "checksum");
    std::printf("  ----------------------------------------------------------------------\n");
    uint64_t sizes[] = {128, 1024, 8192, 65536};
    for (uint64_t bits : sizes) {
        BigInt a = BigInt::random_bits(bits, bits * 31 + 1);
        BigInt b = BigInt::random_bits(bits, bits * 37 + 9);
        BigInt ref = BigInt::mul_schoolbook(a, b);      // feasible at these sizes
        BigInt ntt = ntt_multiply(a, b);
        BigInt ssa = ssa_multiply(a, b);
        std::printf("  %-10llu %-26s %-26s %s\n",
                    (unsigned long long)bits,
                    ntt == ref ? "match schoolbook" : "MISMATCH!",
                    ssa == ref ? "match schoolbook" : "MISMATCH!",
                    (checksum_ok(a, b, ntt) && checksum_ok(a, b, ssa)) ? "ok" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
//  Part 3: timing table. Schoolbook is only run while it stays under a second.
// ---------------------------------------------------------------------------
static void demo_timing() {
    section("Part 3  -  Timing: schoolbook (CPU) vs NTT (GPU) vs SSA (GPU)");
    std::printf("  %-12s %-16s %-16s %-16s\n", "bits", "schoolbook(ms)", "NTT-GPU(ms)", "SSA-GPU(ms)");
    std::printf("  --------------------------------------------------------------------\n");
    uint64_t sizes[] = {4096, 16384, 65536, 262144, 1048576};
    for (uint64_t bits : sizes) {
        BigInt a = BigInt::random_bits(bits, bits * 41 + 3);
        BigInt b = BigInt::random_bits(bits, bits * 43 + 7);

        // Schoolbook only when cheap enough to keep the demo snappy.
        double sb_ms = -1.0;
        if (bits <= 65536) { BigInt s; sb_ms = time_cpu_ms([&]{ s = BigInt::mul_schoolbook(a, b); }); }

        BigInt ntt, ssa;
        double ntt_ms = time_cpu_ms([&]{ ntt = ntt_multiply(a, b); });   // includes H2D/D2H + setup
        double ssa_ms = time_cpu_ms([&]{ ssa = ssa_multiply(a, b); });

        // Cross-check the two GPU algorithms against each other (independent).
        bool agree = (ntt == ssa) && checksum_ok(a, b, ntt);

        char sb[32];
        if (sb_ms < 0) snprintf(sb, sizeof sb, "%-16s", "(skipped)");
        else           snprintf(sb, sizeof sb, "%-16.2f", sb_ms);
        std::printf("  %-12llu %s %-16.2f %-16.2f  [%s]\n",
                    (unsigned long long)bits, sb, ntt_ms, ssa_ms,
                    agree ? "NTT==SSA" : "DISAGREE!");
    }
    std::printf("\n  Note: the GPU timings include host<->device copies and per-call plan\n"
                "  setup, so for these moderate sizes they are dominated by overhead, not\n"
                "  arithmetic. The asymptotic O(n log n) advantage shows as the schoolbook\n"
                "  column explodes quadratically while the GPU columns grow slowly.\n");
}

// ---------------------------------------------------------------------------
//  Part 4: a large multiply, verified by independent algorithms + checksum.
// ---------------------------------------------------------------------------
static void demo_finale() {
    section("Part 4  -  A large multiply (hundreds of thousands of bits)");
    const uint64_t bits = 1u << 19;     // 524288-bit operands -> ~1M-bit product
    std::printf("  Multiplying two %llu-bit random integers...\n",
                (unsigned long long)bits);
    BigInt a = BigInt::random_bits(bits, 123456789);
    BigInt b = BigInt::random_bits(bits, 987654321);

    CudaTimer timer;
    timer.start();
    BigInt ntt = ntt_multiply(a, b);
    float ntt_ms = timer.stop_ms();

    timer.start();
    BigInt ssa = ssa_multiply(a, b);
    float ssa_ms = timer.stop_ms();

    std::printf("  product bit length : %llu bits (~%llu decimal digits)\n",
                (unsigned long long)ntt.bit_length(),
                (unsigned long long)(ntt.bit_length() * 30103ull / 100000ull)); // *log10(2)
    std::printf("  NTT GPU time       : %.2f ms\n", ntt_ms);
    std::printf("  SSA GPU time       : %.2f ms\n", ssa_ms);
    std::printf("  NTT == SSA         : %s\n", ntt == ssa ? "yes" : "NO!");
    std::printf("  mod-p checksum     : %s\n", checksum_ok(a, b, ntt) ? "ok" : "FAIL");
    std::string hex = ntt.to_hex();
    std::printf("  product (first 34 hex chars) : %s...\n", hex.substr(0, 34).c_str());
    std::printf("  product (last 16 hex chars)  : ...%s\n",
                hex.substr(hex.size() - 16).c_str());
}

int main() {
    // Report the device we are running on, so the study log is self-contained.
    int dev = 0; cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("schonhage-strassen-cuda demo\n");
    std::printf("GPU: %s  (compute capability %d.%d, %zu MB)\n",
                prop.name, prop.major, prop.minor,
                (size_t)(prop.totalGlobalMem >> 20));

    demo_readable();
    demo_correctness();
    demo_timing();
    demo_finale();

    section("Done");
    std::printf("  All demonstrations completed. See docs/ for the theory and the\n"
                "  heavily-commented sources in include/ and src/ for the how.\n");
    return 0;
}
