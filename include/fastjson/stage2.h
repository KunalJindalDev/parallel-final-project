// stage2.h - tape construction and validation from the structural index.
#pragma once
#include <cstdint>
#include <cstddef>
#include "common.h"
#include "arena.h"

namespace fastjson {

// Parses one record given its structural index and appends the tape words and
// strings to `a`.  On success returns OK and sets tape_begin/tape_end (indices
// into a.tape).  On error the arena is rewound to its state on entry.
Error stage2(const uint8_t* rec, uint32_t len, const uint32_t* idx, uint32_t n,
             Arena& a, uint32_t* tape_begin, uint32_t* tape_end);

} // namespace fastjson
