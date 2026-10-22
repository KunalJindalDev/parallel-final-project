// tape.h - the parsed representation (simdjson-style tape).
//
// Each tape entry is a 64-bit word: the top 8 bits carry a type tag, the low
// 56 bits a payload.
//   'r'  root       payload at tape_begin = tape_end; at tape_end-1 = tape_begin
//   '{' '['         payload = (count << 32) | index_of_matching_close  (count saturates at 0xFFFFFF)
//   '}' ']'         payload = index of the matching open word
//   '"'             payload = byte offset into the chunk string buffer:
//                   [uint32 len][len bytes][0]
//   'l' 'u' 'd'     int64 / uint64 / double: payload unused, value is the NEXT word
//   't' 'f' 'n'     true / false / null
#pragma once
#include <cstdint>
#include <cstring>

namespace fastjson {

enum Tag : uint8_t {
    TAG_ROOT = 'r', TAG_START_OBJECT = '{', TAG_END_OBJECT = '}', TAG_START_ARRAY = '[',
    TAG_END_ARRAY = ']', TAG_STRING = '"', TAG_INT64 = 'l', TAG_UINT64 = 'u',
    TAG_DOUBLE = 'd', TAG_TRUE = 't', TAG_FALSE = 'f', TAG_NULL = 'n'
};

constexpr uint64_t PAYLOAD_MASK = (1ull << 56) - 1;
constexpr uint32_t COUNT_SATURATED = 0xFFFFFFu;

inline uint64_t make_word(Tag t, uint64_t payload) { return (uint64_t(t) << 56) | (payload & PAYLOAD_MASK); }
inline Tag      tag_of(uint64_t w) { return Tag(w >> 56); }
inline uint64_t payload_of(uint64_t w) { return w & PAYLOAD_MASK; }
inline uint32_t container_count(uint64_t w) { return uint32_t((w >> 32) & COUNT_SATURATED); }
inline uint32_t container_close(uint64_t w) { return uint32_t(w & 0xFFFFFFFFu); }
inline uint64_t make_container_word(Tag t, uint32_t count, uint32_t close_idx) {
    if (count > COUNT_SATURATED) count = COUNT_SATURATED;
    return make_word(t, (uint64_t(count) << 32) | close_idx);
}
inline double word_as_double(uint64_t w) { double d; std::memcpy(&d, &w, 8); return d; }
inline uint64_t double_as_word(double d) { uint64_t w; std::memcpy(&w, &d, 8); return w; }

// A string stored in the chunk string buffer.
struct StringRef {
    const char* data;
    uint32_t    len;
};
inline StringRef string_at(const uint8_t* strings, uint64_t off) {
    uint32_t len; std::memcpy(&len, strings + off, 4);
    return StringRef{reinterpret_cast<const char*>(strings + off + 4), len};
}

// Number of tape words a value starting at `i` occupies (for skipping).
inline uint32_t value_extent(const uint64_t* tape, uint32_t i) {
    uint64_t w = tape[i];
    switch (tag_of(w)) {
        case TAG_START_OBJECT: case TAG_START_ARRAY: return container_close(w) - i + 1;
        case TAG_INT64: case TAG_UINT64: case TAG_DOUBLE: return 2;
        default: return 1;
    }
}

} // namespace fastjson
