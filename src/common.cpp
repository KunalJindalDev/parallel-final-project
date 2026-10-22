#include "fastjson/common.h"

namespace fastjson {

// 0x0C and 0x1A are classified as structural on purpose: the SIMD nibble
// lookup (which ORs 0x20 into the byte before classifying, like simdjson)
// folds them onto ',' and ':'.  Classifying them identically here keeps the
// scalar and AVX2 indexes byte-for-byte equal; stage 2 rejects them anyway.
static constexpr uint8_t make_class(int c) {
    return (c == ' ' || c == '\t' || c == '\n' || c == '\r') ? BC_WS
         : (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',' || c == 0x0C || c == 0x1A) ? BC_STRUCT
         : (c == '"') ? BC_QUOTE
         : (c == '\\') ? BC_BACKSLASH
         : BC_OTHER;
}

#define C16(b) make_class(b+0),make_class(b+1),make_class(b+2),make_class(b+3),make_class(b+4),make_class(b+5),make_class(b+6),make_class(b+7), \
               make_class(b+8),make_class(b+9),make_class(b+10),make_class(b+11),make_class(b+12),make_class(b+13),make_class(b+14),make_class(b+15)
const uint8_t BYTE_CLASS[256] = {
    C16(0),C16(16),C16(32),C16(48),C16(64),C16(80),C16(96),C16(112),
    C16(128),C16(144),C16(160),C16(176),C16(192),C16(208),C16(224),C16(240)
};
#undef C16

const char* error_name(Error e) {
    static const char* names[] = {
        "OK", "EMPTY", "UNCLOSED_STRING", "TAPE_ERROR", "DEPTH_ERROR", "CONTROL_CHAR",
        "UTF8_ERROR", "INVALID_ESCAPE", "INVALID_SURROGATE", "NUMBER_ERROR",
        "NUMBER_OUT_OF_RANGE", "LITERAL_ERROR", "TRAILING_CONTENT", "UNEXPECTED_END",
        "CAPACITY", "UNSUPPORTED"
    };
    unsigned i = unsigned(e);
    return i < unsigned(Error::NUM_ERRORS) ? names[i] : "?";
}

} // namespace fastjson
