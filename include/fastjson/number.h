// number.h - JSON number parsing without std::from_chars for doubles
// (libstdc++ 9 lacks it).  Grammar is validated inline while accumulating up
// to 19 significant digits; integers that fit go to int64/uint64; doubles use
// the exact Clinger fast path (mantissa < 2^53, |exp10| <= 22) and otherwise
// fall back to strtod_l in the "C" locale on a NUL-terminated copy.
#pragma once
#include <cstdint>
#include <cstddef>
#include "common.h"

namespace fastjson {

enum class NumKind : uint8_t { I64, U64, F64 };

struct NumberResult {
    Error    err;
    NumKind  kind;
    const uint8_t* end;   // first byte after the number
    union { int64_t i; uint64_t u; double d; };
};

extern const double POW10_TABLE[23];

// Out-of-line slow path: strtod_l on [start,end).
double parse_double_slow(const uint8_t* start, const uint8_t* end, Error* err);

inline bool is_digit(uint8_t c) { return uint8_t(c - '0') <= 9; }

// Eight-digit SWAR helpers adapted from simdjson (Apache-2.0, Lemire & Langdale):
// test whether 8 consecutive bytes are all ASCII digits, and convert them to an
// integer with three multiplications instead of eight dependent multiply-adds.
inline uint64_t load8(const uint8_t* p) { uint64_t v; __builtin_memcpy(&v, p, 8); return v; }
inline bool is_eight_digits(uint64_t v) {
    return ((v & 0xF0F0F0F0F0F0F0F0ull) | (((v + 0x0606060606060606ull) & 0xF0F0F0F0F0F0F0F0ull) >> 4)) == 0x3333333333333333ull;
}
inline uint32_t parse_eight_digits(uint64_t v) {
    const uint64_t mask = 0x000000FF000000FFull, mul1 = 0x000F424000000064ull, mul2 = 0x0000271000000001ull;
    v -= 0x3030303030303030ull;
    v = (v * 10) + (v >> 8);
    v = (((v & mask) * mul1) + (((v >> 16) & mask) * mul2)) >> 32;
    return uint32_t(v);
}

inline NumberResult parse_number(const uint8_t* p, const uint8_t* limit) {
    NumberResult r; r.err = Error::OK; r.kind = NumKind::I64; r.i = 0;
    const uint8_t* start = p;
    bool neg = false;
    if (p < limit && *p == '-') { neg = true; ++p; }
    if (p >= limit || !is_digit(*p)) { r.err = Error::NUMBER_ERROR; r.end = p; return r; }

    uint64_t mant = 0;
    int sig = 0;          // significant digits accumulated into mant (<= 19)
    int exp10 = 0;        // decimal exponent to apply to mant
    bool dropped = false; // a non-zero digit was dropped (beyond 19 digits)
    bool is_float = false;

    if (*p == '0') {
        ++p;
        if (p < limit && is_digit(*p)) { r.err = Error::NUMBER_ERROR; r.end = p; return r; }  // leading zero
    } else {
        // First digit is non-zero here, so every digit is significant.
        while (p + 8 <= limit && sig + 8 <= 19) {
            uint64_t v = load8(p);
            if (!is_eight_digits(v)) break;
            mant = mant * 100000000ull + parse_eight_digits(v); sig += 8; p += 8;
        }
        while (p < limit && is_digit(*p)) {
            unsigned d = *p - '0';
            if (sig < 19) { mant = mant * 10 + d; sig += (mant != 0); }
            else if (sig == 19) {
                // A 20th digit may still fit in uint64 (up to 18446744073709551615).
                uint64_t nm;
                if (!__builtin_mul_overflow(mant, 10ull, &nm) && !__builtin_add_overflow(nm, uint64_t(d), &nm)) { mant = nm; sig++; }
                else { ++exp10; if (d) dropped = true; }
            }
            else { ++exp10; if (d) dropped = true; }
            ++p;
        }
    }
    if (p < limit && *p == '.') {
        is_float = true;
        ++p;
        if (p >= limit || !is_digit(*p)) { r.err = Error::NUMBER_ERROR; r.end = p; return r; }
        while (p + 8 <= limit && sig + 8 <= 19 && mant != 0) {   // mant != 0: no leading zeros to skip
            uint64_t v = load8(p);
            if (!is_eight_digits(v)) break;
            mant = mant * 100000000ull + parse_eight_digits(v); sig += 8; exp10 -= 8; p += 8;
        }
        while (p < limit && is_digit(*p)) {
            unsigned d = *p - '0';
            if (sig < 19) { mant = mant * 10 + d; sig += (mant != 0); --exp10; }
            else if (d) dropped = true;
            ++p;
        }
    }
    if (p < limit && (*p == 'e' || *p == 'E')) {
        is_float = true;
        ++p;
        bool eneg = false;
        if (p < limit && (*p == '+' || *p == '-')) { eneg = (*p == '-'); ++p; }
        if (p >= limit || !is_digit(*p)) { r.err = Error::NUMBER_ERROR; r.end = p; return r; }
        int e = 0;
        while (p < limit && is_digit(*p)) { if (e < 100000) e = e * 10 + (*p - '0'); ++p; }
        exp10 += eneg ? -e : e;
    }
    r.end = p;

    if (!is_float && !dropped && exp10 == 0) {
        // Pure integer whose digits all fit in the uint64 accumulator.
        if (neg) {
            if (mant == 0) { r.kind = NumKind::F64; r.d = -0.0; return r; }
            if (mant <= uint64_t(INT64_MAX)) { r.kind = NumKind::I64; r.i = -int64_t(mant); return r; }
            if (mant == uint64_t(INT64_MAX) + 1) { r.kind = NumKind::I64; r.i = INT64_MIN; return r; }
            r.kind = NumKind::F64; r.d = -double(mant); return r;
        }
        if (mant <= uint64_t(INT64_MAX)) { r.kind = NumKind::I64; r.i = int64_t(mant); return r; }
        r.kind = NumKind::U64; r.u = mant; return r;
    }

    r.kind = NumKind::F64;
    if (mant == 0 && !dropped) { r.d = neg ? -0.0 : 0.0; return r; }
    if (!dropped && sig <= 19 && mant < (1ull << 53) && exp10 >= -22 && exp10 <= 22) {
        double d = double(mant);
        d = exp10 < 0 ? d / POW10_TABLE[-exp10] : d * POW10_TABLE[exp10];
        r.d = neg ? -d : d;
        return r;
    }
    r.d = parse_double_slow(start, p, &r.err);
    return r;
}

} // namespace fastjson
