// ndjson.h - batch parsing of newline-delimited JSON, serial or OpenMP.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include "common.h"
#include "arena.h"
#include "tape.h"
#include "timer.h"

namespace fastjson {

enum class Kernel : uint8_t { SCALAR = 0, SIMD = 1 };

struct ParseOptions {
    Kernel kernel      = Kernel::SIMD;
    int    threads     = 1;      // <= 1: plain serial loop, no OpenMP region
    size_t chunk_bytes = 0;      // 0: automatic
    bool   stage_timers = false; // per-chunk split/stage1/stage2 timing
    bool   validate_only = false;// discard tape (keeps arenas tiny)
};

// Everything produced from one chunk of the input.
struct ChunkResult {
    Arena                   arena;
    std::vector<RecordDesc> recs;
    uint32_t                n_err = 0;
    uint32_t                empty_lines = 0;
    StageTimes              times;
};

struct RecordRef {
    const uint64_t* tape;      // tape words of this record [0, tape_len)
    uint32_t        tape_len;
    const uint8_t*  strings;   // chunk string buffer base
    uint64_t        byte_off;
    uint32_t        byte_len;
    Error           err;
};

struct Batch {
    std::vector<ChunkResult> chunks;
    std::vector<uint64_t>    first_rec;    // prefix sums: first global record index of each chunk (+ total at end)
    uint64_t n_records = 0;
    uint64_t n_errors = 0;
    uint64_t empty_lines = 0;
    uint64_t input_bytes = 0;
    StageTimes times;          // summed over chunks (CPU seconds)
    double wall_s = 0;

    RecordRef record(uint64_t i) const;
    // Keeps allocated capacity so repeated benchmark runs do not re-fault pages.
    void reset();
};

// Parses [data, data+len).  `batch` may be reused across calls.
void parse_ndjson(const uint8_t* data, size_t len, const ParseOptions& opt, Batch& batch);

// Convenience: parse one standalone document into a fresh single-chunk batch.
Error parse_document(const uint8_t* data, size_t len, Kernel k, Batch& batch);

// FNV-1a over all record tapes in record order (string payloads hashed by
// content, not offset) - used to check determinism across modes/threads.
uint64_t batch_hash(const Batch& b);

} // namespace fastjson
