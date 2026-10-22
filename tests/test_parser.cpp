// test_parser.cpp - assert-based unit tests for the fastjson core.
//   ./test_parser [--data DIR]   (DIR: generated .ndjson files for the equivalence sweep)
#include "fastjson/ndjson.h"
#include "fastjson/stage1.h"
#include "fastjson/stage2.h"
#include "fastjson/number.h"
#include "fastjson/simdjson_ref.h"
#include <dirent.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

using namespace fastjson;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...) do { if (cond) g_pass++; else { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
static std::vector<std::string> list_dir(const std::string& d, const char* suffix) {
    std::vector<std::string> out; DIR* dir = opendir(d.c_str()); if (!dir) return out;
    while (dirent* e = readdir(dir)) { std::string n = e->d_name; if (n.size() > strlen(suffix) && n.compare(n.size() - strlen(suffix), strlen(suffix), suffix) == 0) out.push_back(d + "/" + n); }
    closedir(dir); std::sort(out.begin(), out.end()); return out;
}

// Runs both kernels on one record (inside a larger buffer so direct 64-byte loads are exercised)
// and returns whether they agree.
static bool kernels_agree(const std::string& rec, std::string* why, Stage1Result* out = nullptr) {
    std::string buf = rec;                      // no padding: the kernel must cope with the buffer end
    std::vector<uint32_t> a(rec.size() + 64), b(rec.size() + 64);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf.data());
    Stage1Result ra = stage1_scalar(p, rec.size(), p + buf.size(), a.data());
    Stage1Result rb = stage1_avx2(p, rec.size(), p + buf.size(), b.data());
    if (out) *out = ra;
    if (ra.err != rb.err || ra.n != rb.n || !std::equal(a.begin(), a.begin() + ra.n, b.begin())) {
        char tmp[256]; snprintf(tmp, sizeof tmp, "scalar n=%u err=%s vs avx2 n=%u err=%s", ra.n, error_name(ra.err), rb.n, error_name(rb.err));
        *why = tmp; return false;
    }
    // Also run with the record embedded mid-buffer (trailing bytes belong to a following record).
    std::string buf2 = rec + std::string(100, '"') + "\n{\"x\":\\\\";
    p = reinterpret_cast<const uint8_t*>(buf2.data());
    Stage1Result rc = stage1_avx2(p, rec.size(), p + buf2.size(), b.data());
    if (rc.err != ra.err || rc.n != ra.n || !std::equal(a.begin(), a.begin() + ra.n, b.begin())) { *why = "avx2 differs when record is followed by other bytes"; return false; }
    return true;
}

static Error parse_doc(const std::string& s, Kernel k, Batch& b) {
    return parse_document(reinterpret_cast<const uint8_t*>(s.data()), s.size(), k, b);
}

static void test_classification_exhaustive() {
    printf("[classification] every byte value in several contexts\n");
    for (int c = 0; c < 256; c++) {
        std::string ch(1, char(c));
        const std::string ctx[] = { ch, "1" + ch, " " + ch + " ", "\"" + ch + "\"", "\"\\" + ch + "\"", "[" + ch + "]", "{\"k\":" + ch + "}", ch + ch + ch };
        for (const auto& r : ctx) {
            std::string why;
            CHECK(kernels_agree(r, &why), "byte 0x%02x in context %zu: %s", c, &r - ctx, why.c_str());
        }
    }
}

static void test_block_boundaries() {
    printf("[boundaries] features placed at 64-byte block edges\n");
    struct Case { const char* name; std::string feature; bool in_string; };
    std::vector<std::pair<std::string, bool>> features = {
        {"\\\"", true}, {"\\\\", true}, {"\\\\\\\"", true}, {"\\\\\\\\", true}, {"\\\\\\\\\\\"", true},
        {"\\u00e9", true}, {"\\ud83d\\ude00", true}, {"\"", false},
        {"},{", false}, {"],[", false}, {"true", false}, {"false", false}, {"null", false}, {"-12.5e3", false},
    };
    for (size_t pos = 55; pos <= 70; pos++) {
        for (auto& f : features) {
            std::string rec;
            if (f.second) {           // inside a string: {"k":"<pad>FEATURE<pad>"}
                std::string pre = "{\"k\":\"";
                size_t padn = pos > pre.size() ? pos - pre.size() : 0;
                rec = pre + std::string(padn, 'a') + f.first + std::string(70, 'b') + "\"}";
            } else {                  // outside strings: [<spaces>FEATURE...]
                std::string pre = "[1,";
                size_t padn = pos > pre.size() ? pos - pre.size() : 0;
                if (f.first == "\"") rec = pre + std::string(padn, ' ') + "\"s\"" + std::string(70, ' ') + "]";
                else if (f.first == "},{") rec = "[{\"a\":" + std::string(padn > 6 ? padn - 6 : 0, ' ') + "1},{\"b\":2}]";
                else if (f.first == "],[") rec = "[[" + std::string(padn > 2 ? padn - 2 : 0, ' ') + "1],[2]]";
                else rec = pre + std::string(padn, ' ') + f.first + std::string(70, ' ') + "]";
            }
            std::string why; Stage1Result r;
            CHECK(kernels_agree(rec, &why, &r), "pos %zu feature %s: %s", pos, f.first.c_str(), why.c_str());
            Batch b; Error e = parse_doc(rec, Kernel::SIMD, b);
            CHECK(e == Error::OK, "pos %zu feature %s should parse: %s", pos, f.first.c_str(), error_name(e));
        }
    }
    // exact block sizes and tiny records
    for (size_t n : {1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 191u, 192u, 193u}) {
        std::string rec = "\"" + std::string(n >= 2 ? n - 2 : 0, 'x') + "\"";
        if (n == 1) rec = "1";
        std::string why; CHECK(kernels_agree(rec, &why), "record of %zu bytes: %s", n, why.c_str());
        Batch b; CHECK(parse_doc(rec, Kernel::SIMD, b) == Error::OK, "record of %zu bytes should parse", n);
    }
    // a string crossing three blocks, unclosed string, backslash run ending exactly at a block edge
    std::string s3 = "\"" + std::string(150, 'q') + "\""; std::string why;
    CHECK(kernels_agree(s3, &why), "3-block string: %s", why.c_str());
    std::string uncl = "\"" + std::string(70, 'q'); Stage1Result r;
    CHECK(kernels_agree(uncl, &why, &r) && r.err == Error::UNCLOSED_STRING, "unclosed string detection: %s", why.c_str());
    for (int k = 1; k <= 5; k++) {
        std::string rec = "{\"k\":\"" + std::string(64 - 6 - k, 'a') + std::string(k, '\\') + "\"" + std::string(10, 'z') + "\"}";
        CHECK(kernels_agree(rec, &why), "%d backslashes ending at block edge: %s", k, why.c_str());
    }
}

static void test_corpus() {
    printf("[corpus] tests/corpus/pass and tests/corpus/fail\n");
    for (const auto& f : list_dir("tests/corpus/pass", ".json")) {
        std::string s = read_file(f);
        for (Kernel k : {Kernel::SCALAR, Kernel::SIMD}) {
            Batch b; Error e = parse_doc(s, k, b);
            CHECK(e == Error::OK, "%s should parse (%s kernel): %s", f.c_str(), k == Kernel::SIMD ? "simd" : "scalar", error_name(e));
            if (e == Error::OK) {
                std::string msg;
                CHECK(check_document_against_simdjson(reinterpret_cast<const uint8_t*>(s.data()), s.size(), b, &msg), "%s differs from simdjson: %s", f.c_str(), msg.c_str());
            }
        }
        std::string why; CHECK(kernels_agree(s, &why), "%s kernels: %s", f.c_str(), why.c_str());
    }
    for (const auto& f : list_dir("tests/corpus/fail", ".json")) {
        std::string s = read_file(f);
        for (Kernel k : {Kernel::SCALAR, Kernel::SIMD}) {
            Batch b; Error e = parse_doc(s, k, b);
            CHECK(e != Error::OK, "%s should be rejected (%s kernel)", f.c_str(), k == Kernel::SIMD ? "simd" : "scalar");
            if (e != Error::OK) {   // simdjson must agree that it is invalid
                std::string msg;
                CHECK(check_document_against_simdjson(reinterpret_cast<const uint8_t*>(s.data()), s.size(), b, &msg), "%s: %s", f.c_str(), msg.c_str());
            }
        }
        std::string why; CHECK(kernels_agree(s, &why), "%s kernels: %s", f.c_str(), why.c_str());
    }
}

static void test_tape_structure() {
    printf("[tape] structure of a nested document\n");
    std::string s = "{\"a\":[1,2.5,\"x\",true,null],\"b\":{},\"c\":-7,\"d\":18446744073709551615}";
    Batch b; CHECK(parse_doc(s, Kernel::SIMD, b) == Error::OK, "parse");
    RecordRef r = b.record(0);
    CHECK(tag_of(r.tape[0]) == TAG_ROOT && payload_of(r.tape[0]) == r.tape_len, "root word");
    CHECK(tag_of(r.tape[1]) == TAG_START_OBJECT && container_count(r.tape[1]) == 4, "object count 4, got %u", container_count(r.tape[1]));
    CHECK(tag_of(r.tape[2]) == TAG_STRING, "key a");
    StringRef ka = string_at(r.strings, payload_of(r.tape[2]));
    CHECK(ka.len == 1 && ka.data[0] == 'a' && ka.data[1] == 0, "key a content + NUL");
    CHECK(tag_of(r.tape[3]) == TAG_START_ARRAY && container_count(r.tape[3]) == 5, "array count 5");
    CHECK(tag_of(r.tape[4]) == TAG_INT64 && int64_t(r.tape[5]) == 1, "int 1");
    CHECK(tag_of(r.tape[6]) == TAG_DOUBLE && word_as_double(r.tape[7]) == 2.5, "double 2.5");
    CHECK(tag_of(r.tape[8]) == TAG_STRING, "string x");
    CHECK(tag_of(r.tape[9]) == TAG_TRUE && tag_of(r.tape[10]) == TAG_NULL, "true null");
    CHECK(tag_of(r.tape[11]) == TAG_END_ARRAY && payload_of(r.tape[11]) == 3 && container_close(r.tape[3]) == 11, "array close links");
    uint32_t t = 12;
    CHECK(tag_of(r.tape[t]) == TAG_STRING, "key b"); t++;
    CHECK(tag_of(r.tape[t]) == TAG_START_OBJECT && container_count(r.tape[t]) == 0 && container_close(r.tape[t]) == t + 1, "empty object"); t += 2;
    t++; CHECK(tag_of(r.tape[t]) == TAG_INT64 && int64_t(r.tape[t + 1]) == -7, "int -7"); t += 2;
    t++; CHECK(tag_of(r.tape[t]) == TAG_UINT64 && r.tape[t + 1] == 18446744073709551615ull, "uint64 max"); t += 2;
    CHECK(tag_of(r.tape[t]) == TAG_END_OBJECT, "object close"); t++;
    CHECK(tag_of(r.tape[t]) == TAG_ROOT && t + 1 == r.tape_len, "final root word");
    CHECK(value_extent(r.tape, 1) == r.tape_len - 2, "value_extent of root object");
}

static void test_numbers() {
    printf("[numbers] grammar and conversion\n");
    struct C { const char* s; NumKind k; double d; int64_t i; uint64_t u; };
    std::vector<C> ok = {
        {"0", NumKind::I64, 0, 0, 0}, {"-0", NumKind::F64, -0.0, 0, 0}, {"1", NumKind::I64, 0, 1, 0}, {"-1", NumKind::I64, 0, -1, 0},
        {"9223372036854775807", NumKind::I64, 0, INT64_MAX, 0}, {"-9223372036854775808", NumKind::I64, 0, INT64_MIN, 0},
        {"9223372036854775808", NumKind::U64, 0, 0, 9223372036854775808ull}, {"18446744073709551615", NumKind::U64, 0, 0, UINT64_MAX},
        {"18446744073709551616", NumKind::F64, 18446744073709551616.0, 0, 0}, {"-9223372036854775809", NumKind::F64, -9223372036854775809.0, 0, 0},
        {"1e5", NumKind::F64, 1e5, 0, 0}, {"1.5E-3", NumKind::F64, 1.5e-3, 0, 0}, {"0.1", NumKind::F64, 0.1, 0, 0}, {"1e22", NumKind::F64, 1e22, 0, 0},
        {"1e23", NumKind::F64, 1e23, 0, 0}, {"2.2250738585072011e-308", NumKind::F64, 2.2250738585072011e-308, 0, 0},
        {"1.7976931348623157e308", NumKind::F64, 1.7976931348623157e308, 0, 0}, {"4.9e-324", NumKind::F64, 4.9e-324, 0, 0},
        {"123456789012345678901", NumKind::F64, 123456789012345678901.0, 0, 0}, {"0.000001", NumKind::F64, 0.000001, 0, 0},
        {"1e-400", NumKind::F64, 0.0, 0, 0}, {"3.14159265358979", NumKind::F64, 3.14159265358979, 0, 0},
        {"-123456.789", NumKind::F64, -123456.789, 0, 0}, {"1E+2", NumKind::F64, 100.0, 0, 0}, {"0e0", NumKind::F64, 0.0, 0, 0},
        {"1.23456789012345678", NumKind::F64, 1.23456789012345678, 0, 0}, {"100000000000000000000000", NumKind::F64, 1e23, 0, 0},
    };
    for (auto& c : ok) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(c.s);
        NumberResult r = parse_number(p, p + strlen(c.s));
        CHECK(r.err == Error::OK && r.end == p + strlen(c.s), "%s should parse fully (%s)", c.s, error_name(r.err));
        CHECK(r.kind == c.k, "%s kind", c.s);
        if (r.kind == NumKind::I64) CHECK(r.i == c.i, "%s int64 value %lld", c.s, (long long)r.i);
        else if (r.kind == NumKind::U64) CHECK(r.u == c.u, "%s uint64 value", c.s);
        else { CHECK(r.d == c.d && std::signbit(r.d) == std::signbit(c.d), "%s double value %.17g vs %.17g", c.s, r.d, c.d); }
    }
    const char* bad[] = {"01", "+1", ".5", "1.", "1e", "1e+", "-", "0x1", "NaN", "Infinity", "1e400", "-1e400", "--1", "1.2.3", "1ee5"};
    for (const char* s : bad) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(s);
        NumberResult r = parse_number(p, p + strlen(s));
        bool rejected = r.err != Error::OK || r.end != p + strlen(s);
        CHECK(rejected, "%s should be rejected", s);
    }
    // Through the full parser the terminator check must catch junk after a number.
    for (const char* s : {"[1x]", "[1.5.2]", "1 2", "[01]", "{\"a\":-}"}) { Batch b; CHECK(parse_doc(s, Kernel::SIMD, b) != Error::OK, "%s should fail", s); }
}

static void test_strings() {
    printf("[strings] unescape and UTF-8\n");
    struct C { const char* in; std::string out; };
    std::vector<C> ok = {
        {"\"\"", ""}, {"\"a\"", "a"}, {"\"\\\"\"", "\""}, {"\"\\\\\"", "\\"}, {"\"\\/\"", "/"}, {"\"\\b\\f\\n\\r\\t\"", "\b\f\n\r\t"},
        {"\"\\u0041\"", "A"}, {"\"\\u00e9\"", "\xc3\xa9"}, {"\"\\u20ac\"", "\xe2\x82\xac"}, {"\"\\ud83d\\ude00\"", "\xf0\x9f\x98\x80"},
        {"\"\\u0000\"", std::string("\0", 1)}, {"\"caf\xc3\xa9\"", "caf\xc3\xa9"}, {"\"\xf0\x9f\x98\x80\"", "\xf0\x9f\x98\x80"},
        {"\"a\\u0000b\"", std::string("a\0b", 3)},
    };
    for (auto& c : ok) {
        Batch b; Error e = parse_doc(c.in, Kernel::SIMD, b);
        CHECK(e == Error::OK, "%s should parse: %s", c.in, error_name(e));
        if (e != Error::OK) continue;
        RecordRef r = b.record(0);
        StringRef s = string_at(r.strings, payload_of(r.tape[1]));
        CHECK(std::string(s.data, s.len) == c.out && s.data[s.len] == 0, "%s content", c.in);
    }
    struct B { const char* in; Error e; };
    B bad[] = { {"\"\\x\"", Error::INVALID_ESCAPE}, {"\"\\u12\"", Error::INVALID_ESCAPE}, {"\"\\ud83d\"", Error::INVALID_SURROGATE},
                {"\"\\ude00\"", Error::INVALID_SURROGATE}, {"\"\\ud83d\\u0041\"", Error::INVALID_SURROGATE}, {"\"a\x01\"", Error::CONTROL_CHAR},
                {"\"\xc0\x80\"", Error::UTF8_ERROR}, {"\"\xed\xa0\x80\"", Error::UTF8_ERROR}, {"\"\xf4\x90\x80\x80\"", Error::UTF8_ERROR},
                {"\"\xe2\x82\"", Error::UTF8_ERROR}, {"\"abc", Error::UNCLOSED_STRING} };
    for (auto& c : bad) { Batch b; Error e = parse_doc(c.in, Kernel::SIMD, b); CHECK(e == c.e, "%s expected %s got %s", c.in, error_name(c.e), error_name(e)); }
}

static void test_ndjson() {
    printf("[ndjson] blank lines, CRLF, errors, chunking, determinism\n");
    std::string buf = "{\"a\":1}\n\n{\"a\":2}\r\n   \n[1,2,3]\n{\"bad\":}\n\"str\"\n{\"a\":[1,2,]}\n42\n{\"last\":true}";  // no trailing newline
    for (Kernel k : {Kernel::SCALAR, Kernel::SIMD}) {
        for (int T : {1, 3}) {
            for (size_t cb : {size_t(0), size_t(64), size_t(130)}) {
                ParseOptions o; o.kernel = k; o.threads = T; o.chunk_bytes = cb;
                Batch b; parse_ndjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), o, b);
                CHECK(b.n_records == 8, "records=%llu (k=%d T=%d cb=%zu)", (unsigned long long)b.n_records, int(k), T, cb);
                CHECK(b.n_errors == 2, "errors=%llu", (unsigned long long)b.n_errors);
                CHECK(b.empty_lines == 2, "empty=%llu", (unsigned long long)b.empty_lines);
                if (b.n_records == 8) {
                    CHECK(b.record(3).err == Error::TAPE_ERROR || b.record(3).err == Error::UNEXPECTED_END, "record 3 error=%s", error_name(b.record(3).err));
                    CHECK(b.record(5).err != Error::OK && b.record(5).tape_len == 0, "record 5 error");
                    CHECK(b.record(7).err == Error::OK && b.record(7).byte_off == buf.size() - 13, "last record offset");
                    CHECK(b.record(1).byte_len == 8, "CRLF record keeps the \\r (len %u)", b.record(1).byte_len);
                }
                std::string msg; uint64_t bad = check_against_simdjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), b, &msg);
                CHECK(bad == 0, "simdjson disagreement: %s", msg.c_str());
            }
        }
    }
    ParseOptions o1; o1.kernel = Kernel::SCALAR; o1.threads = 1;
    ParseOptions o2; o2.kernel = Kernel::SIMD; o2.threads = 4; o2.chunk_bytes = 64;
    Batch b1, b2;
    parse_ndjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), o1, b1);
    parse_ndjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), o2, b2);
    CHECK(batch_hash(b1) == batch_hash(b2), "hash identical across kernel/threads/chunking");
    // reuse of a batch
    parse_ndjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), o2, b2);
    CHECK(batch_hash(b1) == batch_hash(b2) && b2.n_records == 8, "batch reuse");
    // validate-only
    ParseOptions ov = o2; ov.validate_only = true; Batch bv;
    parse_ndjson(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), ov, bv);
    CHECK(bv.n_records == 8 && bv.n_errors == 2, "validate-only counts");
    // empty input and a lone newline
    Batch be; parse_ndjson(nullptr, 0, o1, be); CHECK(be.n_records == 0 && be.n_errors == 0, "empty input");
    std::string nl = "\n"; parse_ndjson(reinterpret_cast<const uint8_t*>(nl.data()), 1, o2, be); CHECK(be.n_records == 0 && be.empty_lines == 1, "lone newline");
    // depth limit through NDJSON
    std::string deep = std::string(1024, '[') + std::string(1024, ']') + "\n" + std::string(1025, '[') + std::string(1025, ']') + "\n";
    parse_ndjson(reinterpret_cast<const uint8_t*>(deep.data()), deep.size(), o1, be);
    CHECK(be.n_records == 2 && be.record(0).err == Error::OK && be.record(1).err == Error::DEPTH_ERROR, "depth 1024 ok, 1025 rejected");
}

static void test_generated(const std::string& dir) {
    printf("[generated] equivalence sweep over %s\n", dir.c_str());
    auto files = list_dir(dir, ".ndjson");
    if (files.empty()) { printf("  (no .ndjson files found, skipped)\n"); return; }
    for (const auto& f : files) {
        std::string s = read_file(f);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
        uint64_t h = 0; uint64_t recs = 0; bool first = true;
        for (Kernel k : {Kernel::SCALAR, Kernel::SIMD}) for (int T : {1, 4}) {
            ParseOptions o; o.kernel = k; o.threads = T; o.chunk_bytes = T > 1 ? 4096 : 0;
            Batch b; parse_ndjson(p, s.size(), o, b);
            CHECK(b.n_errors == 0, "%s: %llu errors (k=%d T=%d)", f.c_str(), (unsigned long long)b.n_errors, int(k), T);
            uint64_t hh = batch_hash(b);
            if (first) { h = hh; recs = b.n_records; first = false;
                std::string msg; uint64_t bad = check_against_simdjson(p, s.size(), b, &msg);
                CHECK(bad == 0, "%s vs simdjson: %s", f.c_str(), msg.c_str());
            } else { CHECK(hh == h && b.n_records == recs, "%s: hash/record mismatch (k=%d T=%d)", f.c_str(), int(k), T); }
        }
        printf("  %s: %llu records OK\n", f.c_str(), (unsigned long long)recs);
    }
}

int main(int argc, char** argv) {
    std::string data_dir;
    for (int i = 1; i < argc; i++) if (std::string(argv[i]) == "--data" && i + 1 < argc) data_dir = argv[++i];
    printf("fastjson tests (simd kernel: %s, simdjson %s/%s)\n", simd_kernel_name(), simdjson_version(), simdjson_active_implementation());
    if (!simd_available()) { printf("AVX2 not available; cannot run kernel equivalence tests\n"); return 1; }
    test_classification_exhaustive();
    test_block_boundaries();
    test_corpus();
    test_tape_structure();
    test_numbers();
    test_strings();
    test_ndjson();
    if (!data_dir.empty()) test_generated(data_dir);
    printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
