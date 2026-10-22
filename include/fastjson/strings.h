// strings.h - string unescaping and UTF-8 validation.
#pragma once
#include <cstdint>
#include <cstddef>
#include "common.h"

namespace fastjson {

// Parses a string body starting at `p` (the byte after the opening quote),
// writing the unescaped bytes to `dst`.  Output never exceeds input length.
// Returns the pointer just past the closing quote, or nullptr on error (with
// *err set).  *dst_end receives the end of the written bytes.
const uint8_t* parse_string(const uint8_t* p, const uint8_t* limit, uint8_t* dst, uint8_t** dst_end, Error* err);

} // namespace fastjson
