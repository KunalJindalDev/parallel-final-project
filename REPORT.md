# Accelerating JSON Parsing: From Scalar Execution to SIMD and Multicore

Shreyas Raviprasad and Kunal Jindal. CSC 548 Parallel Systems, NC State University, Fall 2026.

## Abstract

We built **fastjson**, a newline-delimited JSON (NDJSON) parser in C++17 with three levels of
acceleration layered on one code base: a scalar two-stage baseline, an AVX2 structural-index
kernel for stage 1, and OpenMP parallelism across records. A pybind11 module exposes the parser to
Python with the GIL released. On the NCSU ARC cluster (AMD EPYC 7302P, 16 cores) the SIMD kernel
speeds stage 1 up by 2.2x to 7.9x, but because the scalar tape builder (stage 2) is 70 to 93 percent
of single-thread time the end-to-end single-thread gain is 1.26x to 1.91x. OpenMP scales almost
linearly to 16 cores (81 to 97 percent parallel efficiency), and SIMD plus multicore together reach
16.8x to 25.5x over the scalar baseline, up to 7.4 GB/s on 2 GB inputs. simdjson, the reference
library, remains 1.4x to 2.5x faster per thread because its stage 2 is far more tuned, and it
scales equally well, so the gap is preserved at 16 threads. From Python, fastjson's validate and
typed-column paths run 4x to 26x faster than the standard `json` module and scale with threads;
building Python dicts is bounded by CPython object construction at about 2.5x to 4x.

## 1. Introduction and motivation

JSON is the lingua franca of logs, HTTP APIs and data-exchange pipelines, and parsing it is a
surprisingly large share of the CPU time in such pipelines: a byte-at-a-time parser with a branch
per character runs at a few hundred megabytes per second on a modern core while the memory system
can deliver tens of gigabytes per second. Langdale and Lemire's simdjson showed that the
structural scan can be reformulated as branch-free bit manipulation on 64-byte SIMD blocks and
reach gigabytes per second per core; Snowflake reported roughly a 2x gain in their ingest path
from the same ideas.

Our proposal was to reproduce this progression end to end and quantify each step on real
hardware: (1) write a correct scalar parser, (2) replace its stage 1 with an AVX2 kernel, (3) add
OpenMP parallelism across the independent records of an NDJSON stream, and (4) expose the result to
Python without holding the GIL, so that a data-science user gets the speedup without leaving Python.
The research questions were: how much of the single-thread time can SIMD actually remove, how well
does record-level parallelism scale on a 16-core node, where is the remaining gap to simdjson, and
how much of the C++ speed survives the Python boundary.

## 2. Design

### 2.1 Two-stage architecture and the scalar baseline

Following simdjson, parsing is split into two passes over each record. **Stage 1** produces the
structural index: the byte positions of `{ } [ ] : ,` outside strings, each opening quote, and the
first byte of every number or literal. **Stage 2** walks that index, validates the grammar and
writes a tape: a flat array of 64-bit words, each an 8-bit tag plus a 56-bit payload. Containers
link to their closing word and carry an element count, strings are unescaped into a
length-prefixed side buffer, and numbers are stored as int64, uint64 or double.

The scalar stage 1 is a table-driven byte loop with an explicit in-string / escape state. Numbers
use an eight-digit SWAR fast path and an exact Clinger fast path for doubles, falling back to
`strtod_l` for the remaining cases. Strings use an eight-byte SWAR copy loop with full escape and
surrogate-pair handling and UTF-8 validation. Stage 2 is the same code in every mode, so comparing
the scalar and SIMD builds isolates the effect of the stage-1 kernel.

### 2.2 SIMD stage 1

The AVX2 kernel processes 64 bytes per iteration using simdjson's bitmask method: two 32-byte
compares produce 64-bit masks of quotes and backslashes; the odd-length backslash-run carry trick
identifies escaped quotes; a carry-less multiply (`PCLMULQDQ`) computes the prefix-XOR of the quote
mask, which is exactly the inside-string mask; two `PSHUFB` nibble lookups classify whitespace and
operators; and `tzcnt` / `blsr` extract set bits into the index. One deviation from simdjson is that
the input needs no padding: full blocks are loaded directly while they lie inside the buffer, and
only the final partial block is copied to a scratch area. Tests enforce byte-for-byte equality of
the scalar and SIMD indices on an exhaustive 256-byte classification sweep, block-edge cases, the
corpus and generated data.

### 2.3 OpenMP across records

NDJSON records are independent, so the input is cut into chunks of 64 to 256 KiB snapped to newline
boundaries. An OpenMP loop with `schedule(dynamic,1)` hands each chunk to a thread, which splits it
into records, runs stage 1 and stage 2, and appends tapes to its own arena. Record ids are a prefix
sum over per-chunk counts, so output order is deterministic regardless of thread count. The serial
path runs the identical chunk function in a plain loop, so "serial" means no OpenMP runtime at all.
Per-chunk stage timers (two `clock_gettime` calls per chunk) are always on and sum CPU time per
stage across threads.

### 2.4 Python binding

The pybind11 module takes any buffer-protocol object without copying, releases the GIL for the
whole parse, and offers three output modes with decreasing speed: `validate_ndjson` counts good and
bad records and materializes nothing; `column(name, dtype)` fills a pre-allocated numpy array from
the tapes in an OpenMP loop with the GIL still released; and `to_pylist()` builds dicts with the
CPython C API, interning dictionary keys through a per-call cache as the standard `json` decoder
does. The last mode is necessarily serial and GIL-held.

### 2.5 Correctness

Correctness is checked at four levels: 3,370 C++ unit checks (classification sweep, block edges,
numbers, strings, UTF-8, NDJSON edge cases); a 117-file pass/fail corpus; a pytest suite of 28 tests
for the Python module; and, in every benchmark campaign, a record-by-record comparison of our tape
against simdjson's DOM for every workload, plus a determinism hash that must agree across kernels,
thread counts and chunk sizes. Every one of the 2,076 C++ benchmark rows reported here carries a PASS
verdict. Known deliberate differences from other parsers (integers beyond 64 bits become doubles,
no BOM skipping, lone surrogates rejected) are documented in the README.

## 3. Methodology

**Machines.**

| | Local dev container | NCSU ARC, `rome` partition |
|---|---|---|
| CPU | AMD EPYC 7763 (VM slice), 2 cores x 2 SMT | AMD EPYC 7302P, 16 cores x 2 SMT, 4 NUMA domains |
| Compiler | g++ 9.4 | g++ 12.4.0 (`gnu12/12.4.0`) |
| STREAM triad, 1 / all threads | 27 / 37 GB/s | 22 / 99 GB/s |
| Datasets | 256 MB per workload | 2 GB per workload |
| Repeats | 1 warm-up + 5 timed | 1 warm-up + 7 timed |
| Threads | 1, 2, 4 | 1, 2, 4, 8, 16 |

The local machine has only two physical cores, so it can show SMT behaviour but not a scaling curve;
all C++ scaling results below are from ARC job 318558 (an exclusive node, one thread per physical
core, `OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE`). The Python benchmark needs numpy
and pybind11, which the ARC system Python lacks, so Python results are from the local machine.

**Workloads.** Eight seeded, reproducible NDJSON generators: `small` (about 150-byte web-log
records), `medium` (about 750-byte nested documents), `large` (about 6.6 KB), `strings-ascii`
(`\uXXXX` escapes), `strings-utf8` (raw multibyte text), `numbers`, `float17` (17-significant-digit
floats that force the `strtod` fallback) and `deep` (48 nesting levels).

**Modes.** `serial-scalar` and `serial-simd` are our parser with no OpenMP runtime; `omp-scalar`
and `omp-simd` add the chunked OpenMP loop; `simdjson-dom` is simdjson's DOM parser on each record;
`simdjson-dom-omp` runs one simdjson parser per thread over the same chunks; `simdjson-stream` is
simdjson's own `parse_many`.

**Metrics.** Throughput in GB/s of input and nanoseconds per record, from the median of the timed
repeats. Speedup is relative to `serial-scalar` on one thread of the same machine. Parallel
efficiency is relative to the same mode's own one-thread time. Weak scaling fixes 134 MB per thread
and reports time, which ideally stays flat.

## 4. Results

### 4.1 Single thread: scalar, SIMD and simdjson

![Single-thread throughput by workload](results/arc-318558/plots/simd_vs_scalar.png)

| workload | serial-scalar | serial-simd | simdjson-dom | simdjson-stream | SIMD / scalar | simdjson-dom / SIMD |
|---|---|---|---|---|---|---|
| small | 0.308 | 0.501 | 0.550 | 0.855 | 1.63x | 1.10x |
| medium | 0.254 | 0.399 | 0.615 | 0.658 | 1.57x | 1.54x |
| large | 0.301 | 0.456 | 0.732 | 0.719 | 1.52x | 1.61x |
| strings-ascii | 0.290 | 0.555 | 0.894 | 0.939 | 1.91x | 1.61x |
| strings-utf8 | 0.267 | 0.421 | 1.064 | 1.284 | 1.57x | 2.53x |
| numbers | 0.254 | 0.359 | 0.562 | 0.572 | 1.41x | 1.57x |
| float17 | 0.166 | 0.209 | 0.618 | 0.636 | 1.26x | 2.96x |
| deep | 0.264 | 0.333 | 0.456 | 0.491 | 1.26x | 1.37x |

Table 1. Single-thread throughput in GB/s on ARC, 2 GB inputs, median of 7 repeats.

The scalar baseline parses 0.17 to 0.31 GB/s, about what a branchy byte loop should do at 3 GHz.
Swapping in the AVX2 stage 1 raises that to 0.21 to 0.56 GB/s, a 1.26x to 1.91x end-to-end gain.
The gain is largest on `strings-ascii` and `strings-utf8`, whose records are long runs of string
bytes with few structural characters, and smallest on `deep` and `float17`, where almost all the
time is spent in stage 2 anyway. simdjson's DOM parser is 1.1x to 3.0x faster than our SIMD build,
with the widest gap on exactly the stage-2-heavy workloads.

### 4.2 Where the time goes

![Stage breakdown, single thread](results/arc-318558/plots/stage_breakdown.png)

| workload | stage 1 scalar (ms) | stage 1 SIMD (ms) | stage 1 speedup | stage 2 (ms) | stage 2 share of SIMD total |
|---|---|---|---|---|---|
| small | 3798 | 1076 | 3.5x | 2989 | 70% |
| medium | 4253 | 1230 | 3.5x | 3982 | 74% |
| large | 3444 | 1051 | 3.3x | 3526 | 75% |
| strings-ascii | 4032 | 510 | 7.9x | 3204 | 83% |
| strings-utf8 | 3524 | 606 | 5.8x | 4322 | 85% |
| numbers | 3188 | 756 | 4.2x | 5077 | 85% |
| float17 | 3316 | 599 | 5.5x | 9535 | 93% |
| deep | 3160 | 1454 | 2.2x | 4829 | 75% |

Table 2. Single-thread stage times on ARC (2 GB inputs). Stage 2 is identical code in both builds
and its time is unchanged within noise.

The AVX2 kernel does what it is supposed to: stage 1 alone runs 2.2x to 7.9x faster, reaching
3.5 to 4.2 GB/s on the string workloads, which is the regime simdjson reports for its stage 1. But
stage 2 does not shrink, and after the SIMD swap it is 70 to 93 percent of the total. This is
Amdahl's law inside a single record. For `medium`, stage 1 is 50 percent of scalar time and speeds
up 3.46x, which predicts an end-to-end gain of 1.56x; the measured value is 1.57x. The `deep`
workload has the lowest stage-1 speedup because its index is dense (48 nesting levels of short
arrays), so the per-index extraction loop (`tzcnt` / `blsr`, one iteration per set bit) dominates
the block-level work; `float17` has the lowest end-to-end gain because 93 percent of its
time is the `strtod` fallback. Our stage 2 processes `medium` at about 0.54 GB/s, which is slower
than simdjson's complete pipeline on the same data (0.62 GB/s), so that is where the remaining gap
lives (section 4.6).

### 4.3 Strong scaling on 16 cores

![Strong scaling, medium workload](results/arc-318558/plots/strong_scaling_medium.png)

![Strong scaling, small workload](results/arc-318558/plots/strong_scaling_small.png)

| workload | omp-scalar, 16 thr | omp-simd, 16 thr | simdjson-dom-omp, 16 thr | omp-simd GB/s at 16 | efficiency scalar / SIMD / simdjson |
|---|---|---|---|---|---|
| small | 15.4x | 21.2x | 28.5x | 6.53 | 94% / 81% / 100% |
| medium | 14.9x | 22.8x | 38.4x | 5.79 | 92% / 91% / 99% |
| large | 14.8x | 19.1x | 38.6x | 5.75 | n/a |
| strings-ascii | 15.2x | 25.5x | 48.9x | 7.40 | n/a |
| strings-utf8 | 15.5x | 23.8x | 63.2x | 6.36 | 97% / 94% / 99% |
| numbers | 14.0x | 20.6x | 35.1x | 5.24 | 89% / 92% / 99% |
| float17 | 15.8x | 19.9x | 59.2x | 3.29 | n/a |
| deep | 14.4x | 16.8x | 27.6x | 4.43 | n/a |

Table 3. Speedup over single-thread `serial-scalar` at 16 threads on ARC, and parallel efficiency
relative to each mode's own single-thread time. The four workloads with the full 1-16 curve have
efficiencies; the others were measured only at 1 and 16 threads.

Record-level parallelism is close to ideal. `omp-scalar` reaches 14.0x to 15.8x on 16 cores, and
`omp-simd` 16.8x to 25.5x over the scalar baseline, which is the product of the SIMD gain and
near-linear thread scaling (81 to 94 percent efficiency). The chunks are independent, there is no
shared mutable state during the parse, the per-thread arenas avoid false sharing, and dynamic
scheduling of about 8,000 chunks per 2 GB input balances the load. The one visible loss is
`omp-simd` on `small` between 8 and 16 threads (86 to 81 percent): at 6.5 GB/s the per-chunk
overhead of splitting 150-byte records and the serial prefix sum start to show. In absolute terms
fastjson parses 2 GB of `strings-ascii` in 0.29 s on 16 cores, 7.4 GB/s.

simdjson scales at 99 to 100 percent efficiency on the same chunked loop, so its single-thread
advantage carries straight through to 16 threads (8.8 to 16.9 GB/s).

### 4.4 Weak scaling and the memory-bandwidth ceiling

![Weak scaling](results/arc-318558/plots/weak_scaling.png)

| mode, workload | 1 | 2 | 4 | 8 | 16 | efficiency at 16 |
|---|---|---|---|---|---|---|
| omp-scalar, medium | 524 | 546 | 549 | 559 | 549 | 96% |
| omp-simd, medium | 336 | 350 | 355 | 364 | 439 | 77% |
| omp-scalar, small | 421 | 438 | 439 | 477 | 477 | 88% |
| omp-simd, small | 268 | 277 | 286 | 275 | 322 | 83% |

Table 4. Weak scaling on ARC: time in ms with 134 MB of input per thread.

With the work per thread held constant, time stays flat to 8 threads and rises by 5 to 30 percent
at 16. The aggregate throughput at 16 threads, 4.9 to 6.7 GB/s, is 5 to 7 percent of the node's
measured STREAM triad bandwidth of 99 GB/s, so the parser is not bandwidth bound. The per-stage CPU
timers point instead at locality: from 8 to 16 threads the summed CPU time of the record-splitting
pass, a pure memory-streaming `memchr` over the input, grows by 60 to 70 percent per byte in both the
strong and weak runs, and in the weak runs stage 2 inflates by 20 to 27 percent as well, while
stage 1 stays flat. The EPYC 7302P node runs in
a four-NUMA-domain configuration with a 16 MB L3 per four-core chiplet, the input is read and
first-touched by the main thread on one domain, and 16 threads span all four domains, so the
memory-streaming passes pay for remote accesses that 8 threads on two domains mostly avoid. The
SIMD build is hit harder simply because its stage 1 is faster, leaving less compute to hide the
latency behind. A NUMA-aware read that first-touches each chunk on the thread that will parse it is
the obvious fix and is listed as future work.

### 4.5 Chunk size sensitivity

![Chunk size sensitivity](results/arc-318558/plots/chunk_sensitivity.png)

Throughput of `omp-simd` on `small` at 16 threads is within 15 percent of its best for every
chunk size from 16 KiB to 512 KiB (6.1 to 7.1 GB/s), so the default of 256 KiB sits in a wide, flat
optimum. At 1 MiB and 4 MiB the median drops to 5.3 to 5.9 GB/s: with only 500 to 2,000 chunks per
input the dynamic schedule has less to balance with, and the last chunks finish unevenly.

### 4.6 Comparison with simdjson

The gap to simdjson is almost entirely in stage 2 and is explained by three things we did not do.
First, simdjson copies and unescapes string contents 32 bytes at a time with SIMD and only falls
into a byte loop when a backslash is found; our SWAR copy moves 8 bytes per iteration with a
per-word escape check. The string workloads show the largest absolute gap. Second, simdjson
validates UTF-8 in stage 1 with a branch-free SIMD algorithm, while we validate it per string in
stage 2; `strings-utf8` is where simdjson's lead is widest (2.5x single thread). Third, simdjson's
number parser handles the full 17-digit double case with its own exact fast path (Eisel-Lemire),
whereas our Clinger fast path covers only short mantissas and otherwise calls `strtod_l`, which is
why `float17` runs at 0.21 GB/s against simdjson's 0.62. Where the workload avoids those three
paths, on `small`, the two parsers are within 10 percent on one thread. The `simdjson-stream` mode
(simdjson's `parse_many`) adds a second thread for stage 1 internally, which is why it exceeds the
DOM mode on `small` and `strings-utf8`.

### 4.7 Python

![Python validate throughput](results/local_full/plots/python_validate.png)

| task | library | medium | numbers | small | strings-utf8 |
|---|---|---|---|---|---|
| validate | fastjson, 1 thread | 6.1x | 4.7x | 12.4x | 7.1x |
| validate | fastjson, 4 threads | 13.8x | 10.3x | 25.9x | 14.1x |
| validate | orjson | 2.3x | 3.6x | 4.3x | 3.5x |
| column | fastjson, 1 thread | 4.2x | 3.9x | 7.4x | 5.0x |
| column | fastjson, 4 threads | 10.6x | 9.4x | 20.4x | 12.7x |
| column | orjson | 2.4x | 3.5x | 3.6x | 3.0x |
| dicts | fastjson, 1 thread | 2.3x | 2.5x | 3.7x | 2.6x |
| dicts | fastjson, 4 threads | 2.5x | 3.2x | 4.3x | 3.0x |
| dicts | orjson | 1.5x | 2.1x | 3.4x | 2.0x |
| dicts | json + multiprocessing, 4 | 0.7x | 0.8x | 0.6x | 0.8x |

Table 5. Python-facing speedup over `json.loads` per line, local machine (2 cores + SMT), 256 MB
inputs. `json` on one thread is 31 to 84 MB/s.

![fastjson dicts: parse versus materialize](results/local_full/plots/python_split.png)

The C++ speed survives the Python boundary as long as the result does not have to become Python
objects. `validate_ndjson` and `column()` release the GIL and run the OpenMP loop, so they are
4x to 12x faster than `json` on one thread and 9x to 26x on four, and with four threads they are
3x to 6x faster than orjson.
`to_pylist()` is a different story: the parse itself drops from 180 ms to 90 ms with two threads,
but building the dicts with the CPython API takes 280 to 790 ms and holds the GIL, so the
total improves only 2.3x to 4.3x over `json` and stops improving after two threads. Parsing with
`json` under `multiprocessing` is slower than serial `json` on every workload (0.6x to 0.8x)
because pickling the result dicts back to the parent costs more than parsing them. The lesson for
Python users is the same as in Arrow or pandas: keep the data in typed buffers and only
materialize objects at the edge.

### 4.8 Measurement variance

Medians of 7 repeats are reported throughout. In a few ARC cells the first timed repeat was a
large outlier (for example 4.15 s against a median of 1.39 s for `omp-scalar` on `strings-utf8` at
8 threads, and up to 3.9 s against 0.30 s in the 512 KiB chunk cell). Those transients are absorbed
by the median, but they widen the min-to-max range in `summary.csv`, and the 72 percent efficiency
reported for that 8-thread cell is a median effect: its fastest repeat (1.01 s) is 99 percent
efficient. All other cells have a min-to-max spread under 5 percent of the median.

## 5. Discussion

Three conclusions follow from the data. First, SIMD structural indexing works exactly as
advertised, but by itself it only buys 1.3x to 1.9x because the tape-building stage was never the
part that vectorizes; simdjson's headline numbers come from optimizing both stages together. A
project that stops at "SIMD stage 1" gets a modest gain. Second, NDJSON is an ideal target for
multicore: the records are independent, so a chunked OpenMP loop with per-thread arenas gives 14x
to 16x on 16 cores with no algorithmic cleverness, and the two levels compose almost perfectly
(up to 25x combined). Third, what limits scaling at 16 cores is locality rather than bandwidth:
the parser uses a few percent of the node's STREAM bandwidth, and the losses that appear at 16
threads coincide with spanning all four NUMA domains.

On the Python side the binding design matters more than the parser speed. Releasing the GIL and
returning numpy columns preserves nearly all of the C++ throughput; returning dicts throws most of
it away, and no parser can fix that, as orjson's numbers confirm.

## 6. Related work and attribution

The stage-1 bitmask pipeline, the odd-backslash carry trick, the tape layout and the eight-digit
SWAR number helpers follow simdjson (Geoff Langdale and Daniel Lemire, *Parsing Gigabytes of JSON
per Second*, VLDB Journal 2019; Apache-2.0). simdjson's unmodified single-header amalgamation
(v5.0.5) is used as the correctness oracle and comparison point only; all parser code in `include/`
and `src/` was written for this project. The Python binding uses pybind11. orjson is used as a
second Python comparison point.

## 7. Conclusions and future work

fastjson meets the goals of the proposal: a correct scalar parser, an AVX2 stage 1 that is
2.2x to 7.9x faster than the scalar one, OpenMP record-level parallelism at 81 to 97 percent
efficiency on 16 cores, and a Python module that delivers 10x to 26x over the standard library for
validation and column extraction. The remaining gap to simdjson is fully accounted for by stage 2.
The next steps, in order of expected payoff, are: a 32-byte SIMD string copy with a backslash
mask in stage 2; an Eisel-Lemire exact double parser to remove the `strtod` fallback; moving UTF-8
validation into stage 1; NUMA-aware first-touch of the input so that each chunk is parsed on the
domain that read it; and an on-demand (lazy) API and Arrow output so that Python users never pay
for objects they do not look at.

## Appendix: reproducing the results

```
make && make tests && make data SIZE_MB=256 && make python && make python-test
python3 scripts/benchmark.py full --threads 1,2,4      # local C++ campaign -> results/<ts>/
python3 scripts/bench_python.py --out results/<ts>
sbatch scripts/arc_job.sh                               # ARC: 2 GB inputs, threads 1..16
python3 scripts/analyze.py --run results/arc-318558     # summary.csv / summary.md
python3 scripts/build_report.py --run results/arc-318558 # plots + tables -> REPORT-DRAFT.md
python3 scripts/md2pdf.py REPORT.md REPORT.pdf
```

Raw data: `results/arc-318558/` (ARC full run, 1,064 rows), `results/arc-318557/` (ARC quick
run, 404 rows), `results/local_full/` (local C++ run, 608 rows, and Python run, 420 rows). Each
directory contains `measurements.csv`, `metadata.json` (arguments, host, CPU, dataset sizes and
source hashes), `cpu.txt`, `build.log`, `stream.txt` and the derived `summary.md`.
