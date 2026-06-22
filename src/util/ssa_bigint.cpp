// ===========================================================================
//  src/util/ssa_bigint.cpp
// ===========================================================================
//  Implementation of the host-only BigInt declared in include/ssa/ssa_bigint.hpp.
//  Every routine here is plain C++; no CUDA. See the header for the big-picture
//  rationale. The functions are written for clarity, not speed.
// ===========================================================================
#include "ssa/ssa_bigint.hpp"

#include <algorithm>     // std::reverse
#include <cctype>        // std::isdigit, std::isxdigit
#include <cstdint>
#include <random>        // std::mt19937_64
#include <stdexcept>     // std::invalid_argument

namespace ssa {

// ---------------------------------------------------------------------------
//  normalize: drop most-significant limbs that are zero so that, e.g., the
//  number 5 is stored as {5} and not {5,0,0}. The canonical form makes
//  operator== a simple vector compare and makes bit_length() correct.
// ---------------------------------------------------------------------------
void BigInt::normalize() {
    while (!limbs.empty() && limbs.back() == 0u) limbs.pop_back();
}

// ---------------------------------------------------------------------------
//  Construct from a 64-bit value: split into a low and (optional) high limb.
// ---------------------------------------------------------------------------
BigInt::BigInt(uint64_t v) {
    if (v != 0) {
        limbs.push_back((uint32_t)(v & 0xFFFFFFFFu));   // low 32 bits
        uint32_t hi = (uint32_t)(v >> 32);              // high 32 bits
        if (hi) limbs.push_back(hi);
    }
}

// ---------------------------------------------------------------------------
//  bit_length: 0 for zero; otherwise 32*(num_limbs-1) + bits in the top limb.
// ---------------------------------------------------------------------------
uint64_t BigInt::bit_length() const {
    if (limbs.empty()) return 0;
    uint32_t top = limbs.back();
    uint64_t bits = 0;
    while (top) { ++bits; top >>= 1; }                  // bits used by top limb
    return (uint64_t)(limbs.size() - 1) * 32ULL + bits;
}

// ---------------------------------------------------------------------------
//  Small helpers used by decimal parsing: multiply this magnitude by a small
//  value and add a small value, all in-place. "Small" means it fits in 32 bits.
//  These implement the standard "Horner" accumulation digit = digit*10 + d.
// ---------------------------------------------------------------------------
static void mul_add_small(std::vector<uint32_t>& limbs, uint32_t mul, uint32_t add) {
    uint64_t carry = add;                               // seed carry with the addend
    for (size_t i = 0; i < limbs.size(); ++i) {
        uint64_t cur = (uint64_t)limbs[i] * mul + carry; // up to ~2^64, fits
        limbs[i] = (uint32_t)(cur & 0xFFFFFFFFu);        // keep low 32 bits
        carry = cur >> 32;                               // propagate high 32 bits
    }
    while (carry) {                                      // flush remaining carry
        limbs.push_back((uint32_t)(carry & 0xFFFFFFFFu));
        carry >>= 32;
    }
}

// Divide a magnitude (little-endian limbs) by a small divisor in-place; return
// the remainder. Used by decimal printing (repeatedly divide by 1e9).
static uint32_t divmod_small(std::vector<uint32_t>& limbs, uint32_t div) {
    uint64_t rem = 0;
    for (size_t i = limbs.size(); i-- > 0;) {            // most-significant first
        uint64_t cur = (rem << 32) | limbs[i];           // bring down next limb
        limbs[i] = (uint32_t)(cur / div);
        rem = cur % div;
    }
    while (!limbs.empty() && limbs.back() == 0u) limbs.pop_back();
    return (uint32_t)rem;
}

// ---------------------------------------------------------------------------
//  from_decimal: Horner's method, processing one decimal digit at a time.
// ---------------------------------------------------------------------------
BigInt BigInt::from_decimal(const std::string& s) {
    BigInt r;
    size_t i = 0;
    if (i == s.size()) throw std::invalid_argument("empty decimal string");
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (!std::isdigit((unsigned char)c))
            throw std::invalid_argument("non-digit in decimal string");
        mul_add_small(r.limbs, 10u, (uint32_t)(c - '0'));  // r = r*10 + digit
    }
    r.normalize();
    return r;
}

// ---------------------------------------------------------------------------
//  from_hex: accepts an optional "0x" prefix. Four bits per hex digit, packed
//  into 32-bit limbs from least- to most-significant.
// ---------------------------------------------------------------------------
BigInt BigInt::from_hex(const std::string& s) {
    size_t start = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) start = 2;
    if (start == s.size()) throw std::invalid_argument("empty hex string");

    BigInt r;
    // Walk hex digits from least-significant (rightmost) to most-significant.
    uint32_t cur = 0;     // partial limb being assembled
    int shift = 0;        // how many bits already placed into `cur`
    for (size_t k = s.size(); k-- > start;) {
        char c = s[k];
        uint32_t nib;
        if (c >= '0' && c <= '9') nib = c - '0';
        else if (c >= 'a' && c <= 'f') nib = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') nib = 10 + (c - 'A');
        else throw std::invalid_argument("non-hex digit in hex string");
        cur |= nib << shift;
        shift += 4;
        if (shift == 32) { r.limbs.push_back(cur); cur = 0; shift = 0; }
    }
    if (shift > 0) r.limbs.push_back(cur);   // flush the final partial limb
    r.normalize();
    return r;
}

// ---------------------------------------------------------------------------
//  random_bits: build a value with exactly `bits` bits. We fill whole limbs
//  with a 64-bit Mersenne-Twister, mask the top limb down to the right width,
//  and force the most-significant bit so the result really has `bits` bits.
// ---------------------------------------------------------------------------
BigInt BigInt::random_bits(uint64_t bits, uint64_t seed) {
    BigInt r;
    if (bits == 0) return r;                       // value 0
    uint64_t nlimbs = (bits + 31) / 32;            // limbs needed to hold `bits`
    std::mt19937_64 rng(seed);
    r.limbs.resize(nlimbs);
    for (uint64_t i = 0; i < nlimbs; ++i)
        r.limbs[i] = (uint32_t)(rng() & 0xFFFFFFFFu);

    unsigned top_bits = (unsigned)(bits - (nlimbs - 1) * 32); // bits in top limb (1..32)
    // Mask off bits above the requested width in the top limb.
    if (top_bits < 32)
        r.limbs.back() &= (top_bits == 32) ? 0xFFFFFFFFu : ((1u << top_bits) - 1u);
    // Force the highest bit so bit_length() == bits exactly.
    r.limbs.back() |= (1u << (top_bits - 1));
    r.normalize();
    return r;
}

// ---------------------------------------------------------------------------
//  to_hex: print most-significant limb first; the top limb has no leading
//  zeros, all lower limbs are zero-padded to 8 hex digits.
// ---------------------------------------------------------------------------
std::string BigInt::to_hex() const {
    if (limbs.empty()) return "0x0";
    static const char* digits = "0123456789abcdef";
    std::string out = "0x";
    // Top limb without leading zeros.
    {
        uint32_t v = limbs.back();
        char buf[8]; int n = 0;
        if (v == 0) buf[n++] = '0';
        while (v) { buf[n++] = digits[v & 0xF]; v >>= 4; }
        for (int i = n - 1; i >= 0; --i) out.push_back(buf[i]);
    }
    // Remaining limbs, fully padded to 8 nibbles each.
    for (size_t i = limbs.size() - 1; i-- > 0;) {
        uint32_t v = limbs[i];
        for (int shift = 28; shift >= 0; shift -= 4)
            out.push_back(digits[(v >> shift) & 0xF]);
    }
    return out;
}

// ---------------------------------------------------------------------------
//  to_decimal: repeatedly divide a working copy by 1e9, collecting 9 decimal
//  digits per step (1e9 < 2^32 so it fits in divmod_small). Then stitch the
//  chunks together, most-significant chunk first with no leading zeros.
// ---------------------------------------------------------------------------
std::string BigInt::to_decimal() const {
    if (limbs.empty()) return "0";
    std::vector<uint32_t> work = limbs;          // mutable copy
    std::vector<uint32_t> chunks;                // base-1e9 digits, little-endian
    const uint32_t BILLION = 1000000000u;
    while (!work.empty()) chunks.push_back(divmod_small(work, BILLION));

    std::string out;
    // Most-significant chunk: no padding.
    out += std::to_string(chunks.back());
    // Lower chunks: pad each to 9 digits so place values line up.
    for (size_t i = chunks.size() - 1; i-- > 0;) {
        std::string c = std::to_string(chunks[i]);
        out.append(9 - c.size(), '0');
        out += c;
    }
    return out;
}

// ---------------------------------------------------------------------------
//  mod_u32: value mod m via Horner's rule over the base-2^32 limbs, from most-
//  to least-significant: r = (r * 2^32 + limb) mod m, all in 64-bit. O(limbs).
// ---------------------------------------------------------------------------
uint32_t BigInt::mod_u32(uint32_t m) const {
    uint64_t r = 0;
    for (size_t i = limbs.size(); i-- > 0;)
        r = ((r << 32) | limbs[i]) % m;
    return (uint32_t)r;
}

// ---------------------------------------------------------------------------
//  mul_schoolbook: the classic O(n*m) long multiplication. result[i+j] gets
//  a[i]*b[j] plus carries. We accumulate in 64-bit; because each partial sum is
//  (2^32-1)^2 + carry + existing-limb, it can momentarily exceed 2^64 if done
//  carelessly, so we propagate carry every step to keep each accumulator small.
//
//  This is the trusted reference: simple enough to audit by eye.
// ---------------------------------------------------------------------------
BigInt BigInt::mul_schoolbook(const BigInt& a, const BigInt& b) {
    BigInt r;
    if (a.is_zero() || b.is_zero()) return r;     // 0 * anything = 0
    r.limbs.assign(a.limbs.size() + b.limbs.size(), 0u);  // max possible width

    for (size_t i = 0; i < a.limbs.size(); ++i) {
        uint64_t carry = 0;
        uint64_t ai = a.limbs[i];
        for (size_t j = 0; j < b.limbs.size(); ++j) {
            // existing + ai*bj + carry. Max value:
            //   (2^32-1) + (2^32-1)^2 + (2^32-1) = 2^64 - 2^32 < 2^64, so this
            // never overflows a uint64_t. That bound is why we add the carry and
            // the existing limb in the SAME step.
            uint64_t cur = (uint64_t)r.limbs[i + j] + ai * (uint64_t)b.limbs[j] + carry;
            r.limbs[i + j] = (uint32_t)(cur & 0xFFFFFFFFu);
            carry = cur >> 32;
        }
        r.limbs[i + b.limbs.size()] += (uint32_t)carry;  // final carry of the row
    }
    r.normalize();
    return r;
}

}  // namespace ssa
