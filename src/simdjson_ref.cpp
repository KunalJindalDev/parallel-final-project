#include "fastjson/simdjson_ref.h"
#include "fastjson/tape.h"
#include "simdjson.h"
#include <omp.h>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

namespace fastjson {

const char* simdjson_version() { return SIMDJSON_VERSION; }
const char* simdjson_active_implementation() {
    static std::string s = std::string(simdjson::get_active_implementation()->name());
    return s.c_str();
}

namespace {

// Per-line DOM parse of [p, lim) record starts; returns (records, errors).
void dom_range(const uint8_t* buf, size_t n, const uint8_t* p, const uint8_t* lim,
               simdjson::dom::parser& parser, uint64_t& recs, uint64_t& errs) {
    const uint8_t* end = buf + n;
    while (p < lim) {
        const void* nlv = std::memchr(p, '\n', size_t(end - p));
        const uint8_t* nl = nlv ? static_cast<const uint8_t*>(nlv) : end;
        size_t len = size_t(nl - p);
        // skip blank lines like fastjson does
        bool blank = true;
        for (const uint8_t* q = p; q < nl; q++) if (*q != ' ' && *q != '\t' && *q != '\r') { blank = false; break; }
        if (!blank) {
            simdjson::dom::element e;
            auto err = parser.parse(p, len, false).get(e);   // no realloc: buffer is padded as a whole
            recs++;
            if (err) errs++;
        }
        p = nl < end ? nl + 1 : end;
    }
}

} // namespace

RefResult simdjson_dom_lines(const uint8_t* data, size_t len, int threads) {
    RefResult r;
    double t0 = now_s();
    int T = threads <= 0 ? omp_get_max_threads() : threads;
    if (T <= 1) {
        simdjson::dom::parser parser;
        dom_range(data, len, data, data + len, parser, r.records, r.errors);
    } else {
        size_t cb = std::max<size_t>(MIN_CHUNK_BYTES, std::min<size_t>(DEFAULT_CHUNK_BYTES, len / (size_t(T) * 8)));
        size_t K = (len + cb - 1) / cb;
        uint64_t recs = 0, errs = 0;
        #pragma omp parallel num_threads(T) reduction(+:recs,errs)
        {
            simdjson::dom::parser parser;
            #pragma omp for schedule(dynamic,1)
            for (size_t k = 0; k < K; k++) {
                size_t b0 = k * cb, b1 = std::min((k + 1) * cb, len);
                const uint8_t* p;
                if (k == 0) p = data;
                else {
                    const void* nl = std::memchr(data + b0 - 1, '\n', len - (b0 - 1));
                    if (!nl) continue;
                    p = static_cast<const uint8_t*>(nl) + 1;
                }
                dom_range(data, len, p, data + b1, parser, recs, errs);
            }
        }
        r.records = recs; r.errors = errs;
    }
    r.wall_s = now_s() - t0;
    return r;
}

RefResult simdjson_parse_many(const uint8_t* data, size_t len) {
    RefResult r;
    double t0 = now_s();
    simdjson::dom::parser parser;
    simdjson::dom::document_stream docs;
    auto err = parser.parse_many(data, len, std::min<size_t>(len + 1, 1u << 30)).get(docs);
    if (err) { r.errors = 1; r.wall_s = now_s() - t0; return r; }
    for (auto doc : docs) {
        r.records++;
        simdjson::dom::element e;
        if (doc.get(e)) r.errors++;
    }
    r.wall_s = now_s() - t0;
    return r;
}

namespace {

struct Cmp {
    const uint64_t* tape; const uint8_t* strings; uint32_t t; uint32_t tlen; std::string why;

    bool fail(const std::string& m) { if (why.empty()) why = m; return false; }

    bool num_equal(simdjson::dom::element e) {
        uint64_t w = tape[t];
        Tag tg = tag_of(w);
        if (tg != TAG_INT64 && tg != TAG_UINT64 && tg != TAG_DOUBLE) return fail("expected number tag");
        uint64_t raw = tape[t + 1];
        t += 2;
        int64_t i; uint64_t u; double d;
        if (!e.get_int64().get(i)) {
            if (tg == TAG_INT64) return int64_t(raw) == i || fail("int64 mismatch");
            if (tg == TAG_DOUBLE) return word_as_double(raw) == double(i) || fail("int vs double mismatch");
            return fail("int64 vs uint64");
        }
        if (!e.get_uint64().get(u)) {
            if (tg == TAG_UINT64) return raw == u || fail("uint64 mismatch");
            if (tg == TAG_DOUBLE) return word_as_double(raw) == double(u) || fail("uint vs double mismatch");
            return fail("uint64 vs int64");
        }
        if (!e.get_double().get(d)) {
            double ours = tg == TAG_DOUBLE ? word_as_double(raw) : tg == TAG_INT64 ? double(int64_t(raw)) : double(raw);
            if (ours == d) return true;
            return fail("double mismatch: ours=" + std::to_string(ours) + " simdjson=" + std::to_string(d));
        }
        return fail("simdjson number conversion failed");
    }

    bool value(simdjson::dom::element e) {
        if (t >= tlen) return fail("tape exhausted");
        uint64_t w = tape[t];
        switch (e.type()) {
        case simdjson::dom::element_type::ARRAY: {
            if (tag_of(w) != TAG_START_ARRAY) return fail("expected [");
            simdjson::dom::array a = e;
            uint32_t close = container_close(w); uint32_t cnt = container_count(w);
            t++;
            uint32_t n = 0;
            for (auto child : a) { if (!value(child)) return false; n++; }
            if (cnt != std::min<uint32_t>(n, COUNT_SATURATED)) return fail("array count mismatch");
            if (t != close || tag_of(tape[t]) != TAG_END_ARRAY) return fail("array close mismatch");
            t++;
            return true;
        }
        case simdjson::dom::element_type::OBJECT: {
            if (tag_of(w) != TAG_START_OBJECT) return fail("expected {");
            simdjson::dom::object o = e;
            uint32_t close = container_close(w); uint32_t cnt = container_count(w);
            t++;
            uint32_t n = 0;
            for (auto kv : o) {
                if (tag_of(tape[t]) != TAG_STRING) return fail("expected key");
                StringRef k = string_at(strings, payload_of(tape[t]));
                if (std::string_view(k.data, k.len) != kv.key) return fail("key mismatch");
                t++;
                if (!value(kv.value)) return false;
                n++;
            }
            if (cnt != std::min<uint32_t>(n, COUNT_SATURATED)) return fail("object count mismatch");
            if (t != close || tag_of(tape[t]) != TAG_END_OBJECT) return fail("object close mismatch");
            t++;
            return true;
        }
        case simdjson::dom::element_type::STRING: {
            if (tag_of(w) != TAG_STRING) return fail("expected string");
            StringRef s = string_at(strings, payload_of(w));
            std::string_view sv = e;
            t++;
            return std::string_view(s.data, s.len) == sv || fail("string mismatch");
        }
        case simdjson::dom::element_type::INT64:
        case simdjson::dom::element_type::UINT64:
        case simdjson::dom::element_type::DOUBLE:
            return num_equal(e);
        case simdjson::dom::element_type::BOOL: {
            bool b = e; t++;
            return tag_of(w) == (b ? TAG_TRUE : TAG_FALSE) || fail("bool mismatch");
        }
        case simdjson::dom::element_type::NULL_VALUE:
            t++;
            return tag_of(w) == TAG_NULL || fail("null mismatch");
        case simdjson::dom::element_type::BIGINT:
            return fail("unexpected BIGINT element");
        }
        return fail("unknown simdjson type");
    }

    bool document(simdjson::dom::element root) {
        t = 0;
        if (tlen < 2 || tag_of(tape[0]) != TAG_ROOT) return fail("missing root");
        t = 1;
        if (!value(root)) return false;
        if (t != tlen - 1 || tag_of(tape[t]) != TAG_ROOT) return fail("trailing tape words");
        return true;
    }
};

bool compare_record(simdjson::dom::parser& parser, const uint8_t* p, size_t len, const RecordRef& r, std::string* msg) {
    simdjson::dom::element e;
    auto err = parser.parse(p, len, false).get(e);
    if (err) {
        // Known difference: simdjson's DOM rejects integer literals that do not fit in
        // 64 bits (BIGINT_ERROR); fastjson, like JavaScript and most parsers, converts
        // them to double.  Accept either outcome for such records.
        if (err == simdjson::BIGINT_ERROR) return true;
        if (r.err == Error::OK) { *msg = std::string("simdjson rejected (") + simdjson::error_message(err) + ") but fastjson accepted"; return false; }
        return true;   // both rejected
    }
    if (r.err != Error::OK) { *msg = std::string("fastjson rejected (") + error_name(r.err) + ") but simdjson accepted"; return false; }
    Cmp c{r.tape, r.strings, 0, r.tape_len, {}};
    if (!c.document(e)) { *msg = c.why; return false; }
    return true;
}

} // namespace

uint64_t check_against_simdjson(const uint8_t* data, size_t len, const Batch& b, std::string* first_msg) {
    simdjson::dom::parser parser;
    uint64_t bad = 0;
    for (uint64_t i = 0; i < b.n_records; i++) {
        RecordRef r = b.record(i);
        std::string msg;
        if (!compare_record(parser, data + r.byte_off, r.byte_len, r, &msg)) {
            if (bad == 0 && first_msg) *first_msg = "record " + std::to_string(i) + ": " + msg;
            bad++;
        }
    }
    (void)len;
    return bad;
}

bool check_document_against_simdjson(const uint8_t* data, size_t len, const Batch& b, std::string* msg) {
    simdjson::dom::parser parser;
    simdjson::padded_string ps(reinterpret_cast<const char*>(data), len);
    RecordRef r = b.record(0);
    return compare_record(parser, reinterpret_cast<const uint8_t*>(ps.data()), len, r, msg);
}

} // namespace fastjson
