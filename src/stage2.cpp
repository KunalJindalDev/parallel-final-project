// stage2.cpp - walks the structural index, validates the grammar and emits the tape.
#include "fastjson/stage2.h"
#include "fastjson/tape.h"
#include "fastjson/number.h"
#include "fastjson/strings.h"
#include <cstring>

namespace fastjson {

namespace {
inline bool terminator_ok(const uint8_t* q, const uint8_t* end) {
    if (q >= end) return true;
    uint8_t cls = BYTE_CLASS[*q];
    return cls == BC_WS || cls == BC_STRUCT;
}
}

Error stage2(const uint8_t* rec, uint32_t len, const uint32_t* idx, uint32_t n,
             Arena& a, uint32_t* tape_begin, uint32_t* tape_end) {
    if (n == 0) return Error::EMPTY;
    const size_t tape0 = a.tape.size, str0 = a.strings.size;
    a.tape.reserve(tape0 + 2 * size_t(n) + 4);
    a.strings.reserve(str0 + size_t(len) + 5 * size_t(n) + 16);
    uint64_t* tape = a.tape.data + tape0;   // record-relative
    uint8_t*  sbase = a.strings.data;
    size_t t = 0, s = str0;

    uint32_t open_idx[MAX_DEPTH];
    uint32_t counts[MAX_DEPTH];
    uint8_t  is_obj[MAX_DEPTH];
    uint32_t depth = 0;
    const uint8_t* const end = rec + len;
    uint32_t i = 0;
    Error err = Error::OK;

    tape[t++] = 0; // root placeholder

#define FAIL(e) do { a.tape.size = tape0; a.strings.size = str0; return (e); } while (0)
#define EMIT_STRING(pp) do { \
        uint8_t* dend; const uint8_t* q = parse_string((pp) + 1, end, sbase + s + 4, &dend, &err); \
        if (!q) FAIL(err); \
        uint32_t slen = uint32_t(dend - (sbase + s + 4)); std::memcpy(sbase + s, &slen, 4); *dend = 0; \
        tape[t++] = make_word(TAG_STRING, s); s += 4 + size_t(slen) + 1; \
    } while (0)

value:
    if (i >= n) FAIL(Error::UNEXPECTED_END);
    {
        const uint8_t* p = rec + idx[i];
        switch (*p) {
        case '{': case '[': {
            if (depth >= MAX_DEPTH) FAIL(Error::DEPTH_ERROR);
            bool obj = (*p == '{');
            open_idx[depth] = uint32_t(t); counts[depth] = 0; is_obj[depth] = obj; depth++;
            tape[t++] = 0;
            i++;
            if (i >= n) FAIL(Error::UNEXPECTED_END);
            uint8_t c = rec[idx[i]];
            if (obj) { if (c == '}') goto close; goto key; }
            if (c == ']') goto close;
            goto value;
        }
        case '"':
            EMIT_STRING(p); i++; goto after;
        case 't':
            if (end - p >= 4 && std::memcmp(p, "true", 4) == 0 && terminator_ok(p + 4, end)) { tape[t++] = make_word(TAG_TRUE, 0); i++; goto after; }
            FAIL(Error::LITERAL_ERROR);
        case 'f':
            if (end - p >= 5 && std::memcmp(p, "false", 5) == 0 && terminator_ok(p + 5, end)) { tape[t++] = make_word(TAG_FALSE, 0); i++; goto after; }
            FAIL(Error::LITERAL_ERROR);
        case 'n':
            if (end - p >= 4 && std::memcmp(p, "null", 4) == 0 && terminator_ok(p + 4, end)) { tape[t++] = make_word(TAG_NULL, 0); i++; goto after; }
            FAIL(Error::LITERAL_ERROR);
        case '-': case '0': case '1': case '2': case '3': case '4':
        case '5': case '6': case '7': case '8': case '9': {
            const uint8_t* limit = (i + 1 < n) ? rec + idx[i + 1] : end;
            NumberResult r = parse_number(p, limit);
            if (r.err != Error::OK) FAIL(r.err);
            if (!terminator_ok(r.end, end)) FAIL(Error::NUMBER_ERROR);
            switch (r.kind) {
                case NumKind::I64: tape[t++] = make_word(TAG_INT64, 0);  tape[t++] = uint64_t(r.i); break;
                case NumKind::U64: tape[t++] = make_word(TAG_UINT64, 0); tape[t++] = r.u; break;
                default:           tape[t++] = make_word(TAG_DOUBLE, 0); tape[t++] = double_as_word(r.d); break;
            }
            i++; goto after;
        }
        default:
            FAIL(Error::TAPE_ERROR);
        }
    }
key:
    if (i >= n) FAIL(Error::UNEXPECTED_END);
    {
        const uint8_t* p = rec + idx[i];
        if (*p != '"') FAIL(Error::TAPE_ERROR);
        EMIT_STRING(p); i++;
        if (i >= n) FAIL(Error::UNEXPECTED_END);
        if (rec[idx[i]] != ':') FAIL(Error::TAPE_ERROR);
        i++;
        goto value;
    }
after:
    if (depth == 0) { if (i != n) FAIL(Error::TRAILING_CONTENT); goto done; }
    if (i >= n) FAIL(Error::UNEXPECTED_END);
    {
        uint8_t c = rec[idx[i]];
        counts[depth - 1]++;
        if (c == ',') { i++; if (is_obj[depth - 1]) goto key; goto value; }
        if (c == (is_obj[depth - 1] ? '}' : ']')) goto close;
        FAIL(Error::TAPE_ERROR);
    }
close:
    {
        depth--;
        uint32_t o = open_idx[depth], cl = uint32_t(t);
        bool obj = is_obj[depth];
        tape[t++] = make_word(obj ? TAG_END_OBJECT : TAG_END_ARRAY, o);
        tape[o] = make_container_word(obj ? TAG_START_OBJECT : TAG_START_ARRAY, counts[depth], cl);
        i++;
        goto after;
    }
done:
    tape[t] = make_word(TAG_ROOT, 0);
    t++;
    tape[0] = make_word(TAG_ROOT, t);
    a.tape.size = tape0 + t;
    a.strings.size = s;
    *tape_begin = uint32_t(tape0);
    *tape_end = uint32_t(tape0 + t);
    return Error::OK;
#undef FAIL
#undef EMIT_STRING
}

} // namespace fastjson
