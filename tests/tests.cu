// ===========================================================================
//  tests/tests.cu
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : Self-checking correctness tests for every layer of the project:
//              * modular arithmetic (Montgomery multiply vs an independent ref)
//              * the NTT round-trip (inverse undoes forward)
//              * the NTT big-integer multiply vs schoolbook ground truth
//              * the Schoenhage-Strassen multiply vs schoolbook ground truth
//
//  Each test prints PASS/FAIL and the program exits nonzero if anything failed,
//  so it doubles as a CI gate and as a worked example of how to drive the APIs.
// ===========================================================================
#include "ssa/ssa_common.cuh"
#include "ssa/ssa_modmath.cuh"
#include "ssa/ssa_bigint.hpp"
#include "ssa/ssa_ntt.cuh"
#ifndef SSA_SKIP_FERMAT
  #include "ssa/ssa_fermat.cuh"
#endif

#include <cstdio>
#include <random>
#include <vector>

using namespace ssa;

// Global pass/fail tally updated by the CHECK macro.
static int g_failures = 0;

// Lightweight assertion: print context on failure and bump the failure count,
// but keep running so we see ALL failures in one run rather than just the first.
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("  [FAIL] %s  (%s:%d)\n", (msg), __FILE__, __LINE__);   \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Independent, obviously-correct 64-bit modular multiply (double-and-add). Used
// only to validate Montgomery multiplication; deliberately not the same code.
static uint64_t mulmod_ref(uint64_t a, uint64_t b, uint64_t p) {
    a %= p; b %= p; uint64_t r = 0;
    while (b) { if (b & 1) r = add_mod(r, a, p); a = add_mod(a, a, p); b >>= 1; }
    return r;
}

// ---------------------------------------------------------------------------
//  Test 1: Montgomery multiply matches the reference on random inputs.
// ---------------------------------------------------------------------------
static void test_modmath() {
    std::printf("[test_modmath]\n");
    const uint64_t p = Modulus::P;
    const uint64_t pinv = mont_pinv(p);
    const uint64_t r2 = mont_r2(p);
    std::mt19937_64 rng(12345);
    for (int i = 0; i < 100000; ++i) {
        uint64_t a = rng() % p, b = rng() % p;
        uint64_t am = to_mont(a, p, pinv, r2);
        uint64_t bm = to_mont(b, p, pinv, r2);
        uint64_t cm = mont_mul(am, bm, p, pinv);
        uint64_t got = from_mont(cm, p, pinv);
        uint64_t want = mulmod_ref(a, b, p);
        if (got != want) { CHECK(false, "mont_mul mismatch"); break; }
    }
    std::printf("  100000 random products checked\n");
}

// ---------------------------------------------------------------------------
//  Test 2: NTT round-trip. For random data x, INTT(NTT(x)) == x.
// ---------------------------------------------------------------------------
static void test_ntt_roundtrip() {
    std::printf("[test_ntt_roundtrip]\n");
    const uint64_t p = Modulus::P;
    const uint64_t pinv = mont_pinv(p);
    const uint64_t r2 = mont_r2(p);
    for (uint64_t N = 2; N <= (1u << 12); N <<= 1) {
        NttPlan plan = ntt_plan_create(N);
        std::vector<uint64_t> h(N), orig(N);
        std::mt19937_64 rng(N * 7 + 1);
        for (uint64_t i = 0; i < N; ++i) {
            uint64_t v = rng() % p;
            orig[i] = v;
            h[i] = to_mont(v, p, pinv, r2);
        }
        uint64_t* d; CUDA_CHECK(cudaMalloc(&d, N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        ntt_forward(plan, d);
        ntt_inverse(plan, d);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(h.data(), d, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (uint64_t i = 0; i < N; ++i)
            if (from_mont(h[i], p, pinv) != orig[i]) { ok = false; break; }
        CHECK(ok, "NTT round-trip mismatch");
        cudaFree(d);
        ntt_plan_destroy(plan);
    }
    std::printf("  round-trip verified for N = 2..4096\n");
}

// Compare a GPU product against the schoolbook reference and report.
static bool check_product(const BigInt& a, const BigInt& b,
                          BigInt (*mul)(const BigInt&, const BigInt&),
                          const char* label) {
    BigInt got = mul(a, b);
    BigInt want = BigInt::mul_schoolbook(a, b);
    bool ok = (got == want);
    if (!ok) std::printf("  [FAIL] %s: product mismatch\n", label);
    return ok;
}

// ---------------------------------------------------------------------------
//  Test 3: NTT multiply vs schoolbook, on edge cases and random sizes.
// ---------------------------------------------------------------------------
static void test_ntt_multiply() {
    std::printf("[test_ntt_multiply]\n");
    // Small, hand-checkable cases.
    CHECK(ntt_multiply(BigInt(0), BigInt(123)) == BigInt(0), "0 * x");
    CHECK(ntt_multiply(BigInt(1), BigInt(123)) == BigInt(123), "1 * x");
    CHECK(ntt_multiply(BigInt(0xFFFFFFFFull), BigInt(0xFFFFFFFFull))
              == BigInt::mul_schoolbook(BigInt(0xFFFFFFFFull), BigInt(0xFFFFFFFFull)),
          "(2^32-1)^2");
    // Random sizes spanning several transform lengths.
    bool ok = true;
    uint64_t sizes[] = {64, 256, 1000, 4096, 20000, 100000};
    for (uint64_t bits : sizes) {
        BigInt a = BigInt::random_bits(bits, bits * 11 + 1);
        BigInt b = BigInt::random_bits(bits, bits * 13 + 7);
        ok &= check_product(a, b, ntt_multiply, "ntt_multiply random");
    }
    CHECK(ok, "ntt_multiply random sizes");
    std::printf("  edge cases + random sizes (up to 100000 bits) checked\n");
}

#ifndef SSA_SKIP_FERMAT
// ---------------------------------------------------------------------------
//  Test 4a: algebraic self-consistency of the ring arithmetic mod 2^n+1.
//  These identities pin down the add/sub/shift/mul routines WITHOUT needing an
//  external 128-bit reference (which MSVC lacks on the host).
// ---------------------------------------------------------------------------
static void fill_rand_ring(uint64_t* r, int W, std::mt19937_64& rng) {
    for (int i = 0; i < W; ++i) r[i] = 0;
    for (int i = 0; i < W - 1; ++i) r[i] = rng();   // value < 2^n (top limb = 0)
}
static bool ring_eq(const uint64_t* a, const uint64_t* b, int W) {
    for (int i = 0; i < W; ++i) if (a[i] != b[i]) return false;
    return true;
}
static void test_fnt_algebra() {
    std::printf("[test_fnt_algebra]\n");
    std::mt19937_64 rng(999);
    for (int W = 2; W <= 9; ++W) {                       // n = 64..512
        const uint64_t two_n = 2ULL * 64ULL * (W - 1);
        uint64_t a[SSA_MAXW], b[SSA_MAXW], c[SSA_MAXW];
        uint64_t t1[SSA_MAXW], t2[SSA_MAXW], t3[SSA_MAXW];
        uint64_t one[SSA_MAXW], two[SSA_MAXW];
        for (int it = 0; it < 2000; ++it) {
            fill_rand_ring(a, W, rng); fill_rand_ring(b, W, rng); fill_rand_ring(c, W, rng);
            limbs_zero(one, W); one[0] = 1;
            limbs_zero(two, W); two[0] = 2;

            // (a + b) - b == a
            fnt_add(t1, a, b, W); fnt_sub(t2, t1, b, W);
            CHECK(ring_eq(t2, a, W), "(a+b)-b == a");

            // shift by 0 is identity; shift by n is negation; double-negate is id
            fnt_shl(t1, a, 0, W);                CHECK(ring_eq(t1, a, W), "shl 0 == id");
            fnt_shl(t1, a, 64ULL*(W-1), W);      // shift by n
            fnt_negate(t2, a, W);                CHECK(ring_eq(t1, t2, W), "shl n == negate");
            fnt_negate(t1, a, W); fnt_negate(t2, t1, W);
            CHECK(ring_eq(t2, a, W), "negate twice == id");

            // multiply by 1 / by 2 ; commutativity ; distributivity
            fnt_mul(t1, a, one, W);              CHECK(ring_eq(t1, a, W), "a*1 == a");
            fnt_mul(t1, a, two, W); fnt_shl(t2, a, 1, W);
            CHECK(ring_eq(t1, t2, W), "a*2 == shl 1");
            fnt_mul(t1, a, b, W); fnt_mul(t2, b, a, W);
            CHECK(ring_eq(t1, t2, W), "a*b == b*a");
            fnt_add(t1, b, c, W); fnt_mul(t1, a, t1, W);      // a*(b+c)
            fnt_mul(t2, a, b, W); fnt_mul(t3, a, c, W); fnt_add(t2, t2, t3, W);
            CHECK(ring_eq(t1, t2, W), "a*(b+c) == a*b + a*c");

            // shift composition: shl(shl(a,s1),s2) == shl(a,(s1+s2) mod 2n)
            uint64_t s1 = rng() % two_n, s2 = rng() % two_n;
            fnt_shl(t1, a, s1, W); fnt_shl(t1, t1, s2, W);
            fnt_shl(t2, a, (s1 + s2) % two_n, W);
            CHECK(ring_eq(t1, t2, W), "shift composition");
        }
    }
    std::printf("  ring identities verified for n = 64..512\n");
}

// ---------------------------------------------------------------------------
//  Test 4b: Schoenhage-Strassen multiply vs schoolbook, plus GPU vs CPU ref.
// ---------------------------------------------------------------------------
static void test_ssa_multiply() {
    std::printf("[test_ssa_multiply]\n");
    CHECK(ssa_multiply(BigInt(0), BigInt(123)) == BigInt(0), "0 * x");
    CHECK(ssa_multiply(BigInt(1), BigInt(123)) == BigInt(123), "1 * x");
    bool ok = true;
    uint64_t sizes[] = {64, 256, 1000, 4096, 20000};
    for (uint64_t bits : sizes) {
        BigInt a = BigInt::random_bits(bits, bits * 17 + 3);
        BigInt b = BigInt::random_bits(bits, bits * 19 + 5);
        BigInt want = BigInt::mul_schoolbook(a, b);
        BigInt ref  = ssa_multiply_reference(a, b);   // CPU SSA
        BigInt gpu  = ssa_multiply(a, b);             // GPU SSA
        if (ref != want) { std::printf("  [FAIL] ssa ref vs schoolbook @%llu bits\n",
                                       (unsigned long long)bits); ok = false; }
        if (gpu != want) { std::printf("  [FAIL] ssa gpu vs schoolbook @%llu bits\n",
                                       (unsigned long long)bits); ok = false; }
    }
    CHECK(ok, "ssa_multiply (cpu+gpu) random sizes");
    std::printf("  edge cases + random sizes (up to 20000 bits) checked\n");
}
#endif  // !SSA_SKIP_FERMAT

int main() {
    std::printf("=== schonhage-strassen-cuda test suite ===\n");
    test_modmath();
    test_ntt_roundtrip();
    test_ntt_multiply();
#ifndef SSA_SKIP_FERMAT
    test_fnt_algebra();
    test_ssa_multiply();
#endif
    std::printf("==========================================\n");
    if (g_failures == 0) { std::printf("ALL TESTS PASSED\n"); return 0; }
    std::printf("%d CHECK(s) FAILED\n", g_failures);
    return 1;
}
