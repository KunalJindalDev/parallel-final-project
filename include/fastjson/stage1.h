// stage1.h - structural indexing.
//
// Both kernels take one record [rec, rec+len) and append to `idx` the
// record-relative positions of: every structural character { } [ ] : , outside
// strings, every OPENING quote, and the first byte of every non-string scalar
// (number / true / false / null).  Closing quotes and string contents are not
// indexed.  The two kernels must produce identical output; tests enforce it.
//
// `buf_end` is the end of the whole input buffer: the AVX2 kernel reads 64-byte
// blocks directly whenever they lie inside the buffer and only copies the final
// partial block, so NO padding of the input is required.
//
// `idx` must have capacity for at least len + 64 entries.
#pragma once
#include <cstdint>
#include <cstddef>
#include "common.h"

namespace fastjson {

struct Stage1Result {
    uint32_t n;      // number of indices written
    Error    err;    // OK, UNCLOSED_STRING or CAPACITY
};

typedef Stage1Result (*stage1_fn)(const uint8_t* rec, size_t len, const uint8_t* buf_end, uint32_t* idx);

Stage1Result stage1_scalar(const uint8_t* rec, size_t len, const uint8_t* buf_end, uint32_t* idx);
Stage1Result stage1_avx2  (const uint8_t* rec, size_t len, const uint8_t* buf_end, uint32_t* idx);

bool        simd_available();        // AVX2 + PCLMULQDQ present at runtime
const char* simd_kernel_name();      // "avx2" or "none"

} // namespace fastjson
