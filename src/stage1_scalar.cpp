// stage1_scalar.cpp - byte-at-a-time structural indexer (the serial baseline).
// Compiled WITHOUT -march=native so the compiler cannot auto-vectorize it into
// something that blurs the scalar-vs-SIMD comparison.
#include "fastjson/stage1.h"

namespace fastjson {

Stage1Result stage1_scalar(const uint8_t* rec, size_t len, const uint8_t* /*buf_end*/, uint32_t* idx) {
    if (len > MAX_RECORD_BYTES) return Stage1Result{0, Error::CAPACITY};
    uint32_t n = 0;
    bool in_string = false, escaped = false;
    bool prev_pred = true;   // record start counts as a predecessor boundary
    for (size_t i = 0; i < len; i++) {
        uint8_t c = rec[i];
        if (in_string) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') { in_string = false; prev_pred = true; }
            continue;
        }
        switch (BYTE_CLASS[c]) {
            case BC_QUOTE:  idx[n++] = uint32_t(i); in_string = true; escaped = false; prev_pred = true; break;
            case BC_STRUCT: idx[n++] = uint32_t(i); prev_pred = true; break;
            case BC_WS:     prev_pred = true; break;
            default:        if (prev_pred) { idx[n++] = uint32_t(i); prev_pred = false; } break;
        }
    }
    return Stage1Result{n, in_string ? Error::UNCLOSED_STRING : Error::OK};
}

} // namespace fastjson
