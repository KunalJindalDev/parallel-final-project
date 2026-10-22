// ndjson.cpp - splits the input into chunks at newline boundaries and runs
// split -> stage 1 -> stage 2 per chunk, serially or over OpenMP threads.
// The serial path and the parallel path call the same chunk function; the
// only difference is the `omp parallel for` around the chunk loop.
#include "fastjson/ndjson.h"
#include "fastjson/stage1.h"
#include "fastjson/stage2.h"
#include <omp.h>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace fastjson {

namespace {

struct Scratch {
    Buf<uint32_t> idx;        // structural indices for every record of the chunk
    Buf<uint32_t> idx_off;    // per-record offset into idx
    Buf<uint32_t> idx_n;      // per-record index count
};

inline const uint8_t* next_newline(const uint8_t* p, const uint8_t* end) {
    const void* r = std::memchr(p, '\n', size_t(end - p));
    return r ? static_cast<const uint8_t*>(r) : end;
}

void process_chunk(const uint8_t* buf, size_t n, size_t cb, size_t k,
                   const ParseOptions& opt, stage1_fn s1, ChunkResult& out, Scratch& sc) {
    out.arena.clear(); out.recs.clear(); out.n_err = 0; out.empty_lines = 0; out.times = StageTimes{};
    const uint8_t* const end = buf + n;
    size_t b0 = k * cb, b1 = std::min((k + 1) * cb, n);
    const uint8_t* p;
    if (k == 0) p = buf;
    else {
        const void* nl = std::memchr(buf + b0 - 1, '\n', n - (b0 - 1));
        if (!nl) return;                       // no record starts in this chunk
        p = static_cast<const uint8_t*>(nl) + 1;
    }
    const uint8_t* const lim = buf + b1;       // records starting before lim belong to chunk k

    // ---- phase A: split into records
    double t0 = now_s();
    size_t chunk_bytes = 0;
    while (p < lim) {
        const uint8_t* nl = next_newline(p, end);
        RecordDesc d; d.byte_off = uint64_t(p - buf); d.byte_len = uint32_t(nl - p);
        d.tape_begin = d.tape_end = 0; d.err = Error::OK;
        out.recs.push_back(d);
        chunk_bytes += size_t(nl - p);
        p = (nl < end) ? nl + 1 : end;
    }
    const size_t nrec = out.recs.size();
    double t1 = now_s();

    // ---- phase B: structural index for every record
    sc.idx.reserve(chunk_bytes + 64 * nrec + 64);
    sc.idx_off.reserve(nrec); sc.idx_n.reserve(nrec);
    uint32_t used = 0;
    for (size_t r = 0; r < nrec; r++) {
        RecordDesc& d = out.recs[r];
        Stage1Result s = s1(buf + d.byte_off, d.byte_len, end, sc.idx.data + used);
        sc.idx_off.data[r] = used; sc.idx_n.data[r] = s.n; d.err = s.err;
        used += s.n;
    }
    double t2 = now_s();

    // ---- phase C: tape construction; blank lines are dropped here
    size_t w = 0;
    for (size_t r = 0; r < nrec; r++) {
        RecordDesc d = out.recs[r];
        if (d.err == Error::OK) {
            uint32_t ni = sc.idx_n.data[r];
            if (ni == 0) { out.empty_lines++; continue; }
            d.err = stage2(buf + d.byte_off, d.byte_len, sc.idx.data + sc.idx_off.data[r], ni,
                           out.arena, &d.tape_begin, &d.tape_end);
            if (d.err == Error::EMPTY) { out.empty_lines++; continue; }
            if (opt.validate_only) out.arena.clear();
        }
        if (d.err != Error::OK) { out.n_err++; d.tape_begin = d.tape_end = 0; }
        out.recs[w++] = d;
    }
    out.recs.resize(w);
    double t3 = now_s();
    out.times.split = t1 - t0; out.times.stage1 = t2 - t1; out.times.stage2 = t3 - t2;
}

stage1_fn pick_kernel(Kernel k) {
    if (k == Kernel::SIMD) {
        if (!simd_available()) throw std::runtime_error("SIMD kernel requested but AVX2/PCLMUL/BMI2 not available on this CPU");
        return stage1_avx2;
    }
    return stage1_scalar;
}

void finalize(Batch& b, size_t K) {
    b.first_rec.resize(K + 1);
    uint64_t acc = 0; b.n_errors = 0; b.empty_lines = 0; b.times = StageTimes{};
    for (size_t k = 0; k < K; k++) {
        b.first_rec[k] = acc;
        acc += b.chunks[k].recs.size();
        b.n_errors += b.chunks[k].n_err;
        b.empty_lines += b.chunks[k].empty_lines;
        b.times += b.chunks[k].times;
    }
    b.first_rec[K] = acc;
    b.n_records = acc;
}

} // namespace

void Batch::reset() {
    for (auto& c : chunks) { c.arena.clear(); c.recs.clear(); c.n_err = 0; c.empty_lines = 0; }
    n_records = n_errors = empty_lines = input_bytes = 0; times = StageTimes{}; wall_s = 0;
}

RecordRef Batch::record(uint64_t i) const {
    auto it = std::upper_bound(first_rec.begin(), first_rec.end(), i);
    size_t k = size_t(it - first_rec.begin()) - 1;
    const ChunkResult& c = chunks[k];
    const RecordDesc& d = c.recs[size_t(i - first_rec[k])];
    RecordRef r;
    r.tape = c.arena.tape.data + d.tape_begin;
    r.tape_len = d.tape_end - d.tape_begin;
    r.strings = c.arena.strings.data;
    r.byte_off = d.byte_off; r.byte_len = d.byte_len; r.err = d.err;
    return r;
}

void parse_ndjson(const uint8_t* data, size_t len, const ParseOptions& opt, Batch& batch) {
    double w0 = now_s();
    stage1_fn s1 = pick_kernel(opt.kernel);
    int T = opt.threads <= 0 ? omp_get_max_threads() : opt.threads;
    size_t cb = opt.chunk_bytes;
    if (cb == 0) {
        cb = len / (size_t(T) * 8);
        cb = std::max(cb, MIN_CHUNK_BYTES);
        cb = std::min(cb, DEFAULT_CHUNK_BYTES);
    }
    cb = (cb + 63) & ~size_t(63);
    size_t K = len ? (len + cb - 1) / cb : 0;
    batch.chunks.resize(K);
    batch.input_bytes = len;

    if (T <= 1 || K <= 1) {
        Scratch sc;
        for (size_t k = 0; k < K; k++) process_chunk(data, len, cb, k, opt, s1, batch.chunks[k], sc);
    } else {
        #pragma omp parallel num_threads(T)
        {
            Scratch sc;
            #pragma omp for schedule(dynamic, 1)
            for (size_t k = 0; k < K; k++) process_chunk(data, len, cb, k, opt, s1, batch.chunks[k], sc);
        }
    }
    finalize(batch, K);
    batch.wall_s = now_s() - w0;
}

Error parse_document(const uint8_t* data, size_t len, Kernel k, Batch& batch) {
    stage1_fn s1 = pick_kernel(k);
    batch.chunks.resize(1);
    batch.input_bytes = len;
    ChunkResult& c = batch.chunks[0];
    c.arena.clear(); c.recs.clear(); c.n_err = 0; c.empty_lines = 0;
    Buf<uint32_t> idx; idx.reserve(len + 64);
    RecordDesc d; d.byte_off = 0; d.byte_len = uint32_t(len); d.tape_begin = d.tape_end = 0;
    Stage1Result s = s1(data, len, data + len, idx.data);
    d.err = s.err;
    if (d.err == Error::OK) d.err = stage2(data, uint32_t(len), idx.data, s.n, c.arena, &d.tape_begin, &d.tape_end);
    if (d.err != Error::OK) { c.n_err = 1; d.tape_begin = d.tape_end = 0; }
    c.recs.push_back(d);
    finalize(batch, 1);
    return d.err;
}

uint64_t batch_hash(const Batch& b) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    for (uint64_t i = 0; i < b.n_records; i++) {
        RecordRef r = b.record(i);
        mix(uint64_t(r.err));
        for (uint32_t t = 0; t < r.tape_len; t++) {
            uint64_t w = r.tape[t];
            if (tag_of(w) == TAG_STRING) {
                StringRef s = string_at(r.strings, payload_of(w));
                mix(0x22ull); mix(s.len);
                for (uint32_t j = 0; j < s.len; j++) mix(uint8_t(s.data[j]));
            } else mix(w);
        }
    }
    return h;
}

} // namespace fastjson
