// main_bench.cpp - benchmark harness for NDJSON parsing.
//
//   ./bench_ndjson --file data/small-64mb.ndjson --mode omp-simd --threads 4 --repeats 5 --csv
//
// Modes: serial-scalar serial-simd omp-scalar omp-simd simdjson-dom simdjson-dom-omp simdjson-stream
// Prints one CSV row per timed run (plus the cold warm-up run with warm=0).
// Each row ends with PASS/FAIL: PASS requires zero parse errors, the expected
// record count (if --expect-records given) and, with --check, agreement with
// simdjson's DOM on every record.
#include "fastjson/ndjson.h"
#include "fastjson/stage1.h"
#include "fastjson/simdjson_ref.h"
#include "simdjson.h"
#include <omp.h>
#include <sys/resource.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

using namespace fastjson;

static const char* CSV_HEADER =
    "mode,kernel,workload,file,bytes,records,threads,chunk_kib,repeat,warm,"
    "t_total_s,t_read_s,t_split_s,t_stage1_s,t_stage2_s,throughput_gbs,ns_per_record,"
    "errors,empty_lines,hash,peak_rss_kb,verdict";

struct Args {
    std::string file, mode = "serial-simd", workload;
    int threads = 1, repeats = 3, warmup = 1;
    size_t chunk_kib = 0, limit_bytes = 0;
    long expect_records = -1;
    bool check = false, csv = false, csv_header = false, validate_only = false;
};

static void usage() {
    fprintf(stderr, "usage: bench_ndjson --file F [--mode M] [--threads T] [--repeats R] [--warmup W]\n"
                    "       [--chunk-kib K] [--limit-bytes B] [--expect-records N] [--workload NAME]\n"
                    "       [--check] [--validate-only] [--csv] [--csv-header]\n");
}

static long peak_rss_kb() { struct rusage ru; getrusage(RUSAGE_SELF, &ru); return ru.ru_maxrss; }

static std::string base_name(const std::string& p) {
    size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&](const char* name) -> const char* { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", name); exit(2); } return argv[++i]; };
        if (k == "--file") a.file = val("--file");
        else if (k == "--mode") a.mode = val("--mode");
        else if (k == "--workload") a.workload = val("--workload");
        else if (k == "--threads") a.threads = atoi(val("--threads"));
        else if (k == "--repeats") a.repeats = atoi(val("--repeats"));
        else if (k == "--warmup") a.warmup = atoi(val("--warmup"));
        else if (k == "--chunk-kib") a.chunk_kib = strtoull(val("--chunk-kib"), nullptr, 10);
        else if (k == "--limit-bytes") a.limit_bytes = strtoull(val("--limit-bytes"), nullptr, 10);
        else if (k == "--expect-records") a.expect_records = atol(val("--expect-records"));
        else if (k == "--check") a.check = true;
        else if (k == "--validate-only") a.validate_only = true;
        else if (k == "--csv") a.csv = true;
        else if (k == "--csv-header") a.csv_header = true;
        else if (k == "--help" || k == "-h") { usage(); return 0; }
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); usage(); return 2; }
    }
    if (a.csv_header) { puts(CSV_HEADER); if (a.file.empty()) return 0; }
    if (a.file.empty()) { usage(); return 2; }
    if (a.workload.empty()) { a.workload = base_name(a.file); size_t d = a.workload.find('-'); if (d != std::string::npos) a.workload = a.workload.substr(0, d); }

    // ---- read input (timed separately; never part of the parse time)
    double r0 = now_s();
    FILE* f = fopen(a.file.c_str(), "rb");
    if (!f) { perror("fopen"); return 1; }
    fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t want = size_t(fsz);
    if (a.limit_bytes && a.limit_bytes < want) want = a.limit_bytes;
    // simdjson needs SIMDJSON_PADDING readable bytes after the data; our parser does not,
    // but we use one buffer for both so every mode sees identical bytes.
    simdjson::padded_string buf(want);
    size_t got = fread(buf.data(), 1, want, f);
    fclose(f);
    if (got != want) { fprintf(stderr, "short read\n"); return 1; }
    size_t len = got;
    if (a.limit_bytes && a.limit_bytes < size_t(fsz)) {      // cut at the last newline so the prefix is valid NDJSON
        while (len > 0 && buf.data()[len - 1] != '\n') len--;
    }
    double t_read = now_s() - r0;
    const uint8_t* data = reinterpret_cast<const uint8_t*>(buf.data());

    bool is_omp = a.mode.rfind("omp-", 0) == 0;
    bool is_simdjson = a.mode.rfind("simdjson", 0) == 0;
    ParseOptions opt;
    opt.kernel = (a.mode == "serial-simd" || a.mode == "omp-simd") ? Kernel::SIMD : Kernel::SCALAR;
    opt.threads = is_omp ? a.threads : 1;
    opt.chunk_bytes = a.chunk_kib * 1024;
    opt.validate_only = a.validate_only;
    if (!is_omp && !is_simdjson && a.mode != "serial-scalar" && a.mode != "serial-simd") { fprintf(stderr, "unknown mode %s\n", a.mode.c_str()); return 2; }
    if (!is_simdjson && opt.kernel == Kernel::SIMD && !simd_available()) { fprintf(stderr, "SIMD kernel unavailable on this CPU\n"); return 3; }
    int threads_used = is_omp || a.mode == "simdjson-dom-omp" ? a.threads : 1;
    const char* kernel_name = is_simdjson ? simdjson_active_implementation() : (opt.kernel == Kernel::SIMD ? simd_kernel_name() : "scalar");
    size_t chunk_kib_used = a.chunk_kib ? a.chunk_kib : std::max(MIN_CHUNK_BYTES, std::min(DEFAULT_CHUNK_BYTES, len / (size_t(std::max(1, threads_used)) * 8))) / 1024;

    Batch batch;
    std::vector<double> times;
    int total = a.warmup + a.repeats;
    bool all_pass = true;
    for (int rep = 0; rep < total; rep++) {
        bool warm = rep >= a.warmup;
        double t, split = 0, s1 = 0, s2 = 0; uint64_t records = 0, errors = 0, empty = 0, hash = 0;
        if (is_simdjson) {
            RefResult r;
            if (a.mode == "simdjson-dom") r = simdjson_dom_lines(data, len, 1);
            else if (a.mode == "simdjson-dom-omp") r = simdjson_dom_lines(data, len, a.threads);
            else if (a.mode == "simdjson-stream") r = simdjson_parse_many(data, len);
            else { fprintf(stderr, "unknown mode %s\n", a.mode.c_str()); return 2; }
            t = r.wall_s; records = r.records; errors = r.errors;
        } else {
            batch.reset();
            parse_ndjson(data, len, opt, batch);
            t = batch.wall_s; records = batch.n_records; errors = batch.n_errors; empty = batch.empty_lines;
            split = batch.times.split; s1 = batch.times.stage1; s2 = batch.times.stage2;
            if (!a.validate_only) hash = batch_hash(batch);
        }
        bool pass = errors == 0 && (a.expect_records < 0 || long(records) == a.expect_records);
        std::string why;
        if (pass && a.check && !is_simdjson && !a.validate_only && rep == total - 1) {
            uint64_t bad = check_against_simdjson(data, len, batch, &why);
            if (bad) { pass = false; why = std::to_string(bad) + " mismatches; first: " + why; }
        }
        if (!pass) all_pass = false;
        if (warm) times.push_back(t);
        double gbs = double(len) / t / 1e9;
        double nsr = records ? t * 1e9 / double(records) : 0;
        if (a.csv) {
            printf("%s,%s,%s,%s,%zu,%llu,%d,%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.1f,%llu,%llu,%016llx,%ld,%s\n",
                   a.mode.c_str(), kernel_name, a.workload.c_str(), base_name(a.file).c_str(), len,
                   (unsigned long long)records, threads_used, chunk_kib_used, warm ? rep - a.warmup : -1, warm ? 1 : 0,
                   t, t_read, split, s1, s2, gbs, nsr, (unsigned long long)errors, (unsigned long long)empty,
                   (unsigned long long)hash, peak_rss_kb(), pass ? "PASS" : "FAIL");
        } else {
            printf("%-16s %-14s %8.3f ms  %7.3f GB/s  %8.1f ns/rec  records=%llu errors=%llu empty=%llu%s %s%s%s\n",
                   a.mode.c_str(), a.workload.c_str(), t * 1e3, gbs, nsr, (unsigned long long)records,
                   (unsigned long long)errors, (unsigned long long)empty, warm ? "" : " (warm-up)", pass ? "PASS" : "FAIL",
                   why.empty() ? "" : " : ", why.c_str());
        }
        if (!why.empty() && a.csv) fprintf(stderr, "%s\n", why.c_str());
        fflush(stdout);
    }
    if (!a.csv && !times.empty()) {
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        printf("median %.3f ms = %.3f GB/s (%d runs, %d threads, kernel=%s, chunk=%zu KiB)%s\n",
               med * 1e3, double(len) / med / 1e9, int(times.size()), threads_used, kernel_name, chunk_kib_used,
               (!is_simdjson && opt.threads > 1) ? "  [stage times are CPU-seconds summed over threads]" : "");
        if (!is_simdjson) printf("stage split/stage1/stage2 (last run): %.3f / %.3f / %.3f ms\n", batch.times.split * 1e3, batch.times.stage1 * 1e3, batch.times.stage2 * 1e3);
    }
    return all_pass ? 0 : 1;
}
