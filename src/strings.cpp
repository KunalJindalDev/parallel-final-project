#include "fastjson/strings.h"
#include <cstring>

namespace fastjson {

namespace {
struct Tables {
    uint8_t hex[256];
    uint8_t esc[256];
    Tables() {
        for (int i = 0; i < 256; i++) { hex[i] = 0xFF; esc[i] = 0; }
        for (int i = 0; i < 10; i++) hex['0' + i] = uint8_t(i);
        for (int i = 0; i < 6; i++) { hex['a' + i] = uint8_t(10 + i); hex['A' + i] = uint8_t(10 + i); }
        esc['"'] = '"'; esc['\\'] = '\\'; esc['/'] = '/'; esc['b'] = '\b';
        esc['f'] = '\f'; esc['n'] = '\n'; esc['r'] = '\r'; esc['t'] = '\t';
    }
};
const Tables T;

inline uint32_t hex4(const uint8_t* p) {
    uint32_t a = T.hex[p[0]], b = T.hex[p[1]], c = T.hex[p[2]], d = T.hex[p[3]];
    if ((a | b | c | d) & 0xF0) return 0xFFFFFFFFu;
    return (a << 12) | (b << 8) | (c << 4) | d;
}

inline uint8_t* put_utf8(uint8_t* d, uint32_t cp) {
    if (cp < 0x80) { *d++ = uint8_t(cp); }
    else if (cp < 0x800) { *d++ = uint8_t(0xC0 | (cp >> 6)); *d++ = uint8_t(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { *d++ = uint8_t(0xE0 | (cp >> 12)); *d++ = uint8_t(0x80 | ((cp >> 6) & 0x3F)); *d++ = uint8_t(0x80 | (cp & 0x3F)); }
    else { *d++ = uint8_t(0xF0 | (cp >> 18)); *d++ = uint8_t(0x80 | ((cp >> 12) & 0x3F)); *d++ = uint8_t(0x80 | ((cp >> 6) & 0x3F)); *d++ = uint8_t(0x80 | (cp & 0x3F)); }
    return d;
}
inline bool cont(uint8_t c) { return (c & 0xC0) == 0x80; }

// SWAR helpers (8 bytes at a time, portable scalar code).  has_zero/has_less
// may report false positives only in bytes ABOVE a genuine match, so the
// lowest set bit always identifies the first special byte correctly.
constexpr uint64_t ONES = 0x0101010101010101ull, HIGHS = 0x8080808080808080ull;
inline uint64_t has_zero(uint64_t v) { return (v - ONES) & ~v & HIGHS; }
inline uint64_t has_byte(uint64_t v, uint8_t b) { return has_zero(v ^ (ONES * b)); }
inline uint64_t has_less_0x20(uint64_t v) { return (v - ONES * 0x20) & ~v & HIGHS; }
} // namespace

const uint8_t* parse_string(const uint8_t* p, const uint8_t* limit, uint8_t* dst, uint8_t** dst_end, Error* err) {
    for (;;) {
        // Fast path: copy 8 plain ASCII bytes per step until a quote, backslash,
        // control byte or non-ASCII byte appears.  The 8-byte store may overrun
        // the useful output by up to 7 bytes; stage 2 reserves that slack.
        while (p + 8 <= limit) {
            uint64_t v; std::memcpy(&v, p, 8);
            uint64_t special = has_byte(v, '"') | has_byte(v, '\\') | has_less_0x20(v) | (v & HIGHS);
            std::memcpy(dst, p, 8);
            if (special) { unsigned k = unsigned(__builtin_ctzll(special)) >> 3; p += k; dst += k; break; }
            p += 8; dst += 8;
        }
        while (p < limit) {
            uint8_t c = *p;
            if (c == '"' || c == '\\' || c < 0x20 || c >= 0x80) break;
            *dst++ = c; ++p;
        }
        if (p >= limit) { *err = Error::UNCLOSED_STRING; return nullptr; }
        uint8_t c = *p;
        if (c == '"') { *dst_end = dst; return p + 1; }
        if (c == '\\') {
            if (p + 1 >= limit) { *err = Error::INVALID_ESCAPE; return nullptr; }
            uint8_t e = p[1];
            if (e == 'u') {
                if (p + 6 > limit) { *err = Error::INVALID_ESCAPE; return nullptr; }
                uint32_t cp = hex4(p + 2);
                if (cp == 0xFFFFFFFFu) { *err = Error::INVALID_ESCAPE; return nullptr; }
                p += 6;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (p + 6 > limit || p[0] != '\\' || p[1] != 'u') { *err = Error::INVALID_SURROGATE; return nullptr; }
                    uint32_t lo = hex4(p + 2);
                    if (lo == 0xFFFFFFFFu) { *err = Error::INVALID_ESCAPE; return nullptr; }
                    if (lo < 0xDC00 || lo > 0xDFFF) { *err = Error::INVALID_SURROGATE; return nullptr; }
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    *err = Error::INVALID_SURROGATE; return nullptr;
                }
                dst = put_utf8(dst, cp);
            } else {
                uint8_t m = T.esc[e];
                if (!m) { *err = Error::INVALID_ESCAPE; return nullptr; }
                *dst++ = m; p += 2;
            }
            continue;
        }
        if (c < 0x20) { *err = Error::CONTROL_CHAR; return nullptr; }
        // Multi-byte UTF-8 sequence: validate and copy.
        size_t need;
        uint8_t lo = 0x80, hi = 0xBF;
        if (c < 0xC2) { *err = Error::UTF8_ERROR; return nullptr; }
        else if (c < 0xE0) need = 1;
        else if (c < 0xF0) { need = 2; if (c == 0xE0) lo = 0xA0; else if (c == 0xED) hi = 0x9F; }
        else if (c < 0xF5) { need = 3; if (c == 0xF0) lo = 0x90; else if (c == 0xF4) hi = 0x8F; }
        else { *err = Error::UTF8_ERROR; return nullptr; }
        if (p + 1 + need > limit) { *err = Error::UTF8_ERROR; return nullptr; }
        if (p[1] < lo || p[1] > hi) { *err = Error::UTF8_ERROR; return nullptr; }
        for (size_t k = 2; k <= need; k++) if (!cont(p[k])) { *err = Error::UTF8_ERROR; return nullptr; }
        for (size_t k = 0; k <= need; k++) *dst++ = p[k];
        p += need + 1;
    }
}

} // namespace fastjson
