// common.h - shared types, error codes and limits for the fastjson parser.
#pragma once
#include <cstddef>
#include <cstdint>

namespace fastjson {

enum class Error : uint8_t {
    OK = 0,
    EMPTY,               // record is empty / whitespace only (not counted as a failure)
    UNCLOSED_STRING,     // stage 1: odd number of unescaped quotes
    TAPE_ERROR,          // stage 2: structural grammar violation
    DEPTH_ERROR,         // nesting deeper than MAX_DEPTH
    CONTROL_CHAR,        // raw byte < 0x20 inside a string
    UTF8_ERROR,          // malformed UTF-8 inside a string
    INVALID_ESCAPE,      // bad backslash escape
    INVALID_SURROGATE,   // lone or mis-ordered \uD8xx surrogate
    NUMBER_ERROR,        // bad number grammar
    NUMBER_OUT_OF_RANGE, // double overflow (e.g. 1e400)
    LITERAL_ERROR,       // bad true/false/null
    TRAILING_CONTENT,    // bytes after the root value
    UNEXPECTED_END,      // record ended mid-value
    CAPACITY,            // record larger than supported
    UNSUPPORTED,         // requested mode not available on this CPU
    NUM_ERRORS
};

const char* error_name(Error e);

constexpr uint32_t MAX_DEPTH = 1024;
constexpr size_t   DEFAULT_CHUNK_BYTES = 256 * 1024;
constexpr size_t   MIN_CHUNK_BYTES = 64 * 1024;
constexpr size_t   MAX_RECORD_BYTES = (1ull << 32) - 256;

// One parsed record inside a ChunkResult.  tape_begin/tape_end index the
// chunk's tape; byte_off is absolute within the input buffer.
struct RecordDesc {
    uint64_t byte_off;
    uint32_t byte_len;
    uint32_t tape_begin;
    uint32_t tape_end;
    Error    err;
};

// Byte classes used by both stage-1 kernels and stage 2.
enum ByteClass : uint8_t { BC_OTHER = 0, BC_WS = 1, BC_STRUCT = 2, BC_QUOTE = 3, BC_BACKSLASH = 4 };
extern const uint8_t BYTE_CLASS[256];

} // namespace fastjson
