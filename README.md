# fastjson — Accelerating JSON Parsing: From Scalar Execution to SIMD and Multicore

NCSU Parallel Systems final project (Shreyas Raviprasad, Kunal Jindal). A newline-delimited
JSON (NDJSON) parser written in C++17 with three levels of acceleration and a Python binding:

| Level | What it does | Where |
|---|---|---|
| Serial baseline | Byte-at-a-time structural scan + scalar tape builder | `src/stage1_scalar.cpp`, `src/stage2.cpp` |
| SIMD | AVX2 + PCLMULQDQ structural indexing on 64-byte blocks (simdjson's bitmask method) | `src/stage1_avx2.cpp` |
| Multicore | OpenMP across independent records, chunked at newline boundaries | `src/ndjson.cpp` |
| Python | `pybind11` module that releases the GIL; validate / typed numpy columns / full dicts | `src/py_fastjson.cpp` |

[simdjson](https://github.com/simdjson/simdjson) is the technical reference and the comparison
point. Its single-header amalgamation lives in `third_party/` (Apache-2.0, see
`third_party/LICENSE-simdjson`, version pinned in `third_party/VERSION`); it is used only by the
benchmark/test binaries, never by the parser itself.

## Layout

```
include/fastjson/   headers: tape format, arenas, stage-1/2 interfaces, number & string parsing, NDJSON batch API
src/                parser sources, benchmark harness (main_bench.cpp), simdjson reference (simdjson_ref.cpp), pybind11 module
tests/              C++ unit tests + JSON corpus (pass/ and fail/), pytest suite for the Python module
tools/              gen_ndjson.py (seeded dataset generator), stream.c (bandwidth probe), fetch_simdjson.sh
scripts/            benchmark.py (C++ campaign), bench_python.py, analyze.py, build_report.py, run_local.sh, arc_job.sh
results/            one directory per campaign: measurements.csv, metadata.json, cpu.txt, build.log, plots/
```

## Build and test

Requirements: g++ ≥ 9 (C++17, OpenMP), an x86-64 CPU with AVX2 + PCLMULQDQ + BMI2 for the SIMD
kernel (the scalar kernel runs anywhere), Python ≥ 3.8 with `pip install -r requirements.txt`.

```sh
make                 # bench_ndjson, test_parser, stream
make tests           # C++ unit tests (3400+ checks; add SAN=1 for ASan/UBSan)
make data SIZE_MB=64 # datasets into data/ (8 workloads)
make python          # builds fastjson.*.so in place
make python-test     # pytest
scripts/run_local.sh --quick   # everything above + a short benchmark campaign + plots
```

`make` follows the course convention: `-O3`, `-fopenmp` only on the files that need it, and
`-march=native` **only** on `stage1_avx2.cpp`, so the scalar baseline cannot be silently
auto-vectorized. The Python extension is compiled entirely with `-march=native` (setuptools
cannot do per-file flags), so the controlled scalar-vs-SIMD comparison is the C++ harness.

## Using the parser

C++:

```cpp
#include "fastjson/ndjson.h"
fastjson::ParseOptions opt;            // kernel = SIMD, threads = 1 by default
opt.threads = 8; opt.kernel = fastjson::Kernel::SIMD;
fastjson::Batch batch;
fastjson::parse_ndjson(data, len, opt, batch);   // data need not be padded
for (uint64_t i = 0; i < batch.n_records; i++) {
    fastjson::RecordRef r = batch.record(i);     // r.tape, r.tape_len, r.strings, r.err
}
```

Python:

```python
import fastjson
b = fastjson.parse_ndjson(open('logs.ndjson', 'rb').read(), threads=0)   # GIL released; threads=0 -> all cores
len(b), b.error_count, b.errors()          # per-record error codes, blank lines are skipped
status = b.column('status', 'int64')       # numpy array, extracted in parallel without the GIL
lat    = b.column('latency_ms', 'float64') # missing/null -> NaN (or default=...)
rows   = b.to_pylist()                     # list of dicts, like [json.loads(l) for l in lines]
ok, bad = fastjson.validate_ndjson(data)   # count only, nothing materialized
fastjson.loads(b'{"a": [1, 2.5]}')         # single document
```

## How it works

**Stage 1 — structural index.** For each record the kernel emits the positions of `{ } [ ] : ,`
outside strings, each opening quote, and the first byte of every number/literal. The AVX2 kernel
processes 64 bytes per iteration: byte-compare masks for quotes and backslashes, the
carry-propagation trick for odd-length backslash runs, a carry-less multiply (`PCLMULQDQ`) for the
prefix-XOR that yields the inside-string mask, two `PSHUFB` nibble lookups to classify whitespace
and operators, then `tzcnt`/`blsr` to extract indices. Unlike simdjson, the input needs no padding:
blocks are loaded directly while they lie inside the buffer and only the final partial block is
copied. The scalar kernel is a table-driven byte loop that emits an identical index (tests enforce
byte-for-byte equality on an exhaustive 256-byte classification sweep, block-edge cases, the
corpus and generated data).

**Stage 2 — tape.** A scalar walker over the index validates the grammar and writes a simdjson-style
tape (64-bit words, 8-bit tag + 56-bit payload; containers link to their closing word and carry
their element count; strings are unescaped into a length-prefixed buffer; numbers are int64,
uint64 or double). Numbers use an 8-digit SWAR fast path, an exact Clinger fast path for doubles,
and fall back to `strtod_l` (libstdc++ 9 has no floating `from_chars`). Strings use an 8-byte SWAR
copy loop, full escape handling including surrogate pairs, and UTF-8 validation. Stage 2 is the
same code in every mode so the SIMD comparison isolates stage 1.

**Parallelism.** The input is cut into chunks (64–256 KiB, snapped to newline boundaries); each
chunk is split into records, indexed, and tape-built by one thread into its own arena. The serial
path runs the identical chunk function in a plain loop, so "serial" means no OpenMP runtime at all.
Record ids are a prefix sum over chunk counts. Per-chunk stage timers cost two `clock_gettime`
calls per chunk and are always on.

**Python.** Input goes through the buffer protocol (no copy); parsing runs under
`gil_scoped_release`. `column()` fills a pre-allocated numpy array from the tapes in an OpenMP
loop without the GIL. `to_pylist()` builds objects with the CPython C API directly and interns
dictionary keys through a per-call cache, the same trick the standard `json` decoder uses.

## Benchmarks

```sh
python3 scripts/benchmark.py quick|full [--threads 1,2,4] [--size-mb 256] [--repeats 5]
python3 scripts/bench_python.py --out results/<run>
python3 scripts/analyze.py --run results/<run>      # medians, speedups, efficiency -> summary.md
python3 scripts/build_report.py --run results/<run> # SVG/PNG plots + tables into REPORT-DRAFT.md
python3 scripts/md2pdf.py REPORT.md REPORT.pdf        # render the report to PDF (reportlab)
sbatch scripts/arc_job.sh                           # NCSU ARC, rome partition, 16 cores
```

`bench_ndjson` is the measurement binary (`--csv` rows end in PASS/FAIL; `--check` compares every
record's tape with simdjson's DOM). Modes: `serial-scalar`, `serial-simd`, `omp-scalar`, `omp-simd`,
`simdjson-dom`, `simdjson-dom-omp` (per-thread simdjson parsers over the same chunks),
`simdjson-stream` (simdjson's own `parse_many`). Workloads come from `tools/gen_ndjson.py`
(seeded, reproducible): `small` (~150 B web-log records), `medium` (~750 B nested), `large`
(~6.6 KB), `strings-ascii` (`\uXXXX` escapes), `strings-utf8` (raw multibyte), `numbers`,
`float17` (17-significant-digit floats that force the `strtod` fallback) and `deep` (48 levels).

Results and plots: `results/arc-318558/` (ARC full run: 2 GB inputs, threads 1-16, 7 repeats),
`results/arc-318557/` (ARC quick run) and `results/local_full/` (local C++ and Python runs). The
final report is `REPORT.md` / `REPORT.pdf` (`python3 scripts/md2pdf.py REPORT.md REPORT.pdf`);
`REPORT-DRAFT.md` is the auto-generated table/figure dump that `build_report.py` refreshes.

## Known differences from other parsers

* Integers that do not fit in 64 bits become doubles (JavaScript behaviour); simdjson's DOM rejects
  them, Python's `json` keeps them exact. The correctness oracle tolerates this one difference.
* A UTF-8 byte-order mark is rejected (simdjson skips it).
* Lone UTF-16 surrogates in `\u` escapes are rejected (as in simdjson); Python's `json` accepts them.
* Bytes 0x0C and 0x1A outside strings are classified as structural by both kernels (a property of
  the nibble lookup); they are rejected by stage 2 either way.

## Attribution

The stage-1 bitmask pipeline, the odd-backslash carry trick, the tape layout and the eight-digit
SWAR number helpers follow simdjson (Geoff Langdale and Daniel Lemire, *Parsing Gigabytes of JSON
per Second*, VLDB Journal 2019; Apache-2.0). All code in `include/` and `src/` was written for this
project; `third_party/` is simdjson's unmodified amalgamation.
