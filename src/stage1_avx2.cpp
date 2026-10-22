// stage1_avx2.cpp - 64-byte block structural indexer using AVX2 + PCLMULQDQ.
// The bitmask pipeline follows simdjson's stage 1 (Langdale & Lemire, 2019):
//   1. quote / backslash masks via byte compares,
//   2. odd-length backslash runs (carry trick) -> real quotes,
//   3. in-string mask via prefix-XOR (carry-less multiply),
//   4. whitespace / operator classification via two nibble lookups,
//   5. scalar-start detection, closing quotes removed, tail masked,
//   6. index extraction with tzcnt / blsr unrolled 8-wide.
// Unlike simdjson we do not require padded input: blocks are loaded directly
// while they lie inside the whole buffer, and only the final partial block is
// copied into a zeroed stack buffer.
#include "fastjson/stage1.h"
#include <immintrin.h>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2,pclmul,bmi,bmi2,popcnt")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,pclmul,bmi,bmi2,popcnt"))), apply_to = function)
#endif

namespace fastjson {

bool simd_available() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("pclmul") && __builtin_cpu_supports("bmi2");
}
const char* simd_kernel_name() { return simd_available() ? "avx2" : "none"; }

namespace {

constexpr uint64_t EVEN_BITS = 0x5555555555555555ull;
constexpr uint64_t ODD_BITS  = ~EVEN_BITS;

inline __attribute__((always_inline)) uint64_t mask64(__m256i lo, __m256i hi) {
    uint32_t a = uint32_t(_mm256_movemask_epi8(lo));
    uint32_t b = uint32_t(_mm256_movemask_epi8(hi));
    return uint64_t(a) | (uint64_t(b) << 32);
}
inline __attribute__((always_inline)) uint64_t eq_mask(__m256i lo, __m256i hi, char c) {
    __m256i v = _mm256_set1_epi8(c);
    return mask64(_mm256_cmpeq_epi8(lo, v), _mm256_cmpeq_epi8(hi, v));
}
inline __attribute__((always_inline)) uint64_t prefix_xor(uint64_t x) {
    __m128i all = _mm_set1_epi8(char(0xFF));
    __m128i r = _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)x), all, 0);
    return uint64_t(_mm_cvtsi128_si64(r));
}

struct Classifier {
    __m256i ws_table, op_table, x20;
    Classifier() {
        ws_table = _mm256_setr_epi8(' ', 100, 100, 100, 17, 100, 113, 2, 100, '\t', '\n', 112, 100, '\r', 100, 100,
                                    ' ', 100, 100, 100, 17, 100, 113, 2, 100, '\t', '\n', 112, 100, '\r', 100, 100);
        op_table = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ':', '{', ',', '}', 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ':', '{', ',', '}', 0, 0);
        x20 = _mm256_set1_epi8(0x20);
    }
    inline __attribute__((always_inline)) __m256i ws(__m256i in) const {
        return _mm256_cmpeq_epi8(in, _mm256_shuffle_epi8(ws_table, in));
    }
    inline __attribute__((always_inline)) __m256i op(__m256i in) const {
        __m256i c = _mm256_or_si256(in, x20);
        return _mm256_cmpeq_epi8(c, _mm256_shuffle_epi8(op_table, c));
    }
};

inline __attribute__((always_inline)) void extract(uint64_t bits, uint32_t base, uint32_t* out, uint32_t& n) {
    int cnt = __builtin_popcountll(bits);
    if (cnt == 0) return;
    uint32_t* o = out + n;
    // Unconditional 8-wide writes; junk beyond cnt is overwritten later (caller guarantees +64 slack).
    for (int k = 0; k < 8; k++) { o[k] = base + uint32_t(_tzcnt_u64(bits)); bits = _blsr_u64(bits); }
    if (cnt > 8) {
        for (int k = 8; k < 16; k++) { o[k] = base + uint32_t(_tzcnt_u64(bits)); bits = _blsr_u64(bits); }
        if (cnt > 16) {
            int k = 16;
            do { o[k] = base + uint32_t(_tzcnt_u64(bits)); bits = _blsr_u64(bits); k++; } while (bits);
        }
    }
    n += uint32_t(cnt);
}

} // namespace

Stage1Result stage1_avx2(const uint8_t* rec, size_t len, const uint8_t* buf_end, uint32_t* idx) {
    if (len > MAX_RECORD_BYTES) return Stage1Result{0, Error::CAPACITY};
    static const Classifier cls;
    uint32_t n = 0;
    uint64_t prev_in_string = 0;   // all-ones if the previous block ended inside a string
    uint64_t prev_odd_bs = 0;      // 1 if the previous block ended with an odd backslash run
    uint64_t prev_pred = 1;        // record start acts as a scalar predecessor
    alignas(32) uint8_t tmp[64];

    for (size_t b = 0; b < len; b += 64) {
        const uint8_t* src = rec + b;
        size_t rem = len - b;
        uint64_t tail = rem >= 64 ? ~0ull : ((1ull << rem) - 1);
        if (src + 64 > buf_end) {           // only possible for the final block of the whole buffer
            std::memset(tmp, 0, 64);
            std::memcpy(tmp, src, size_t(buf_end - src) < rem ? size_t(buf_end - src) : rem);
            src = tmp;
        }
        __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));

        uint64_t bs = eq_mask(lo, hi, '\\') & tail;
        uint64_t q  = eq_mask(lo, hi, '"') & tail;

        // --- odd-length backslash runs -> which quotes are escaped
        uint64_t start_edges = bs & ~(bs << 1);
        uint64_t even_start_mask = EVEN_BITS ^ prev_odd_bs;
        uint64_t even_starts = start_edges & even_start_mask;
        uint64_t odd_starts  = start_edges & ~even_start_mask;
        uint64_t even_carries = bs + even_starts;
        uint64_t odd_carries;
        bool ends_odd = __builtin_add_overflow(bs, odd_starts, &odd_carries);
        odd_carries |= prev_odd_bs;
        prev_odd_bs = ends_odd ? 1ull : 0ull;
        uint64_t even_carry_ends = even_carries & ~bs;
        uint64_t odd_carry_ends  = odd_carries & ~bs;
        uint64_t odd_ends = (even_carry_ends & ODD_BITS) | (odd_carry_ends & EVEN_BITS);
        uint64_t quote_bits = q & ~odd_ends;

        // --- in-string mask (open quote included, close quote excluded)
        uint64_t in_string = prefix_xor(quote_bits) ^ prev_in_string;
        prev_in_string = uint64_t(int64_t(in_string) >> 63);

        // --- classification
        uint64_t ws = mask64(cls.ws(lo), cls.ws(hi)) & tail;
        uint64_t op = mask64(cls.op(lo), cls.op(hi)) & tail;

        uint64_t structurals = (op & ~in_string) | quote_bits;
        uint64_t pseudo_pred = structurals | ws;
        uint64_t shifted = (pseudo_pred << 1) | prev_pred;
        prev_pred = pseudo_pred >> 63;
        structurals |= shifted & ~ws & ~in_string;     // scalar starts (and harmless duplicates)
        structurals &= ~(quote_bits & ~in_string);     // drop closing quotes
        structurals &= tail;

        extract(structurals, uint32_t(b), idx, n);
    }
    return Stage1Result{n, prev_in_string ? Error::UNCLOSED_STRING : Error::OK};
}

} // namespace fastjson

#if defined(__clang__)
#pragma clang attribute pop
#endif
