// ===========================================================================
//  include/ssa/ssa_bigint.hpp
// ===========================================================================
//  Project : schonhage-strassen-cuda
//  Purpose : A small, host-only arbitrary-precision unsigned integer used for
//            (a) feeding inputs to the GPU multipliers, (b) reading their
//            outputs back into a human-readable form, and (c) providing an
//            independent O(n^2) "schoolbook" multiply as GROUND TRUTH against
//            which the fast GPU algorithms are verified.
//
//  DESIGN
//  ------
//    * A BigInt is a little-endian vector of 32-bit "limbs": limbs[0] holds the
//      least-significant 32 bits, limbs[1] the next 32, and so on. The value is
//          sum_i limbs[i] * (2^32)^i.
//      Base 2^32 is convenient because a product of two limbs is a 64-bit value
//      and carries fit naturally in 64-bit accumulators.
//    * This type is PURE host C++ (no CUDA includes). That matters because the
//      reference multiply must be trustworthy on its own, and because keeping it
//      CUDA-free lets us compile it either with nvcc (inside a .cu) or with the
//      MSVC host compiler (inside a .cpp) without surprises.
//
//  This is intentionally NOT optimized: it exists to be obviously correct, so
//  that when the NTT or Schoenhage-Strassen result matches it, we can trust the
//  fast path. The fast multipliers live elsewhere.
// ===========================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ssa {

class BigInt {
public:
    // Little-endian base-2^32 limbs. Invariant after normalize(): no trailing
    // (most-significant) zero limbs, except that the value 0 is stored as an
    // empty vector.
    std::vector<uint32_t> limbs;

    // ----- Construction -----------------------------------------------------
    BigInt() = default;                       // value 0
    explicit BigInt(uint64_t v);              // from a 64-bit value

    // Parse a non-negative integer from a decimal ("12345") or hexadecimal
    // ("0x1abc" / "1abc") string. Throws std::invalid_argument on bad input.
    static BigInt from_decimal(const std::string& s);
    static BigInt from_hex(const std::string& s);

    // Deterministic pseudo-random value with exactly `bits` bits (the top bit
    // is forced set so the magnitude is predictable). `seed` makes it
    // reproducible across runs, which is important for regression testing.
    static BigInt random_bits(uint64_t bits, uint64_t seed);

    // ----- Queries ----------------------------------------------------------
    bool is_zero() const { return limbs.empty(); }
    size_t num_limbs() const { return limbs.size(); }
    uint64_t bit_length() const;              // position of the highest set bit + 1
    bool operator==(const BigInt& o) const { return limbs == o.limbs; }
    bool operator!=(const BigInt& o) const { return !(*this == o); }

    // ----- Conversion to text ----------------------------------------------
    std::string to_hex() const;               // "0x..." lowercase, no leading zeros
    std::string to_decimal() const;           // base-10, no leading zeros

    // Cheap residue: this value mod a small modulus m. Used as a fast
    // "checksum" to validate huge products where schoolbook is too slow:
    // (A*B) mod m must equal ((A mod m)*(B mod m)) mod m.
    uint32_t mod_u32(uint32_t m) const;

    // ----- Reference arithmetic (ground truth) ------------------------------
    // Schoolbook (long) multiplication: O(n*m) limb multiplies. This is the
    // reference the GPU algorithms are checked against.
    static BigInt mul_schoolbook(const BigInt& a, const BigInt& b);

    // Strip most-significant zero limbs to restore the canonical form.
    void normalize();
};

}  // namespace ssa
