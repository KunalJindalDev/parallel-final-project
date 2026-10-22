## Single-thread throughput (GB/s, median)

| workload      |   serial-scalar |   serial-simd |   simdjson-dom |   simdjson-stream |   simd/scalar |
|:--------------|----------------:|--------------:|---------------:|------------------:|--------------:|
| deep          |           0.261 |         0.331 |          0.462 |             0.492 |         1.265 |
| float17       |           0.166 |         0.21  |          0.619 |             0.629 |         1.263 |
| large         |           0.305 |         0.455 |          0.732 |             0.706 |         1.49  |
| medium        |           0.26  |         0.397 |          0.608 |             0.661 |         1.524 |
| numbers       |           0.259 |         0.365 |          0.566 |             0.565 |         1.41  |
| small         |           0.305 |         0.501 |          0.595 |             0.846 |         1.645 |
| strings-ascii |           0.291 |         0.556 |          0.902 |             0.92  |         1.912 |
| strings-utf8  |           0.267 |         0.423 |          1.1   |             1.248 |         1.583 |

## Stage breakdown, single thread (ms, median)

| workload | mode | split_med | stage1_med | stage2_med | t_med |
|---|---|---|---|---|---|
| deep | serial-scalar | 1.3 | 25.3 | 37.6 | 64.2 |
| float17 | serial-scalar | 1.0 | 26.0 | 73.9 | 100.9 |
| large | serial-scalar | 1.0 | 26.5 | 27.8 | 55.3 |
| medium | serial-scalar | 1.2 | 32.1 | 31.1 | 64.5 |
| numbers | serial-scalar | 1.1 | 25.0 | 38.9 | 64.9 |
| small | serial-scalar | 1.7 | 29.6 | 23.8 | 55.1 |
| strings-ascii | serial-scalar | 1.2 | 31.4 | 25.2 | 57.8 |
| strings-utf8 | serial-scalar | 1.3 | 27.6 | 33.9 | 62.8 |
| deep | serial-simd | 1.3 | 11.4 | 38.0 | 50.7 |
| float17 | serial-simd | 1.0 | 4.8 | 74.1 | 79.9 |
| large | serial-simd | 1.0 | 8.3 | 27.8 | 37.1 |
| medium | serial-simd | 1.2 | 9.7 | 31.3 | 42.3 |
| numbers | serial-simd | 1.1 | 6.0 | 39.0 | 46.1 |
| small | serial-simd | 1.7 | 8.4 | 23.4 | 33.5 |
| strings-ascii | serial-simd | 1.2 | 4.0 | 25.0 | 30.2 |
| strings-utf8 | serial-simd | 1.3 | 4.7 | 33.6 | 39.7 |

## Strong scaling (speedup vs serial-scalar / efficiency vs own T=1)


**deep**

| mode             | 16     |
|:-----------------|:-------|
| omp-scalar       | 12.15x |
| omp-simd         | 14.85x |
| simdjson-dom-omp | 28.17x |

**float17**

| mode             | 16     |
|:-----------------|:-------|
| omp-scalar       | 13.53x |
| omp-simd         | 16.23x |
| simdjson-dom-omp | 58.95x |

**large**

| mode             | 16     |
|:-----------------|:-------|
| omp-scalar       | 11.31x |
| omp-simd         | 15.05x |
| simdjson-dom-omp | 35.17x |

**medium**

| mode             | 1            | 2           | 4            | 8            | 16           |
|:-----------------|:-------------|:------------|:-------------|:-------------|:-------------|
| omp-scalar       | 1.00x / 100% | 1.98x / 99% | 3.90x / 97%  | 7.09x / 88%  | 11.58x / 72% |
| omp-simd         | 1.54x / 100% | 3.00x / 98% | 6.08x / 99%  | 10.27x / 84% | 16.18x / 66% |
| simdjson-dom-omp | 2.35x / 100% | 4.65x / 99% | 9.36x / 100% | 18.23x / 97% | 36.75x / 98% |

**numbers**

| mode             | 1            | 2           | 4           | 8            | 16           |
|:-----------------|:-------------|:------------|:------------|:-------------|:-------------|
| omp-scalar       | 0.99x / 100% | 1.91x / 96% | 3.65x / 92% | 6.60x / 83%  | 11.85x / 75% |
| omp-simd         | 1.42x / 100% | 2.75x / 97% | 5.22x / 92% | 8.94x / 79%  | 15.33x / 68% |
| simdjson-dom-omp | 2.18x / 100% | 4.30x / 99% | 8.65x / 99% | 16.94x / 97% | 34.40x / 99% |

**small**

| mode             | 1            | 2           | 4            | 8            | 16           |
|:-----------------|:-------------|:------------|:-------------|:-------------|:-------------|
| omp-scalar       | 1.02x / 100% | 2.03x / 99% | 4.12x / 101% | 6.87x / 84%  | 11.91x / 73% |
| omp-simd         | 1.63x / 100% | 3.19x / 98% | 6.31x / 97%  | 10.42x / 80% | 16.16x / 62% |
| simdjson-dom-omp | 1.96x / 100% | 3.88x / 99% | 7.82x / 100% | 15.21x / 97% | 30.90x / 99% |

**strings-ascii**

| mode             | 16     |
|:-----------------|:-------|
| omp-scalar       | 12.17x |
| omp-simd         | 19.18x |
| simdjson-dom-omp | 48.85x |

**strings-utf8**

| mode             | 1            | 2            | 4            | 8            | 16           |
|:-----------------|:-------------|:-------------|:-------------|:-------------|:-------------|
| omp-scalar       | 1.00x / 100% | 2.00x / 100% | 3.82x / 96%  | 6.76x / 84%  | 12.22x / 76% |
| omp-simd         | 1.59x / 100% | 3.09x / 97%  | 5.87x / 92%  | 9.95x / 78%  | 16.95x / 67% |
| simdjson-dom-omp | 4.13x / 100% | 8.20x / 99%  | 16.14x / 98% | 31.88x / 96% | 64.20x / 97% |

## Weak scaling (time in ms; ideal is flat)

|                          |   1 |   2 |   4 |   8 |   16 |
|:-------------------------|----:|----:|----:|----:|-----:|
| ('medium', 'omp-scalar') | 4   | 4.1 | 5.3 | 6   |  5.4 |
| ('medium', 'omp-simd')   | 2.6 | 2.6 | 3.7 | 4.1 |  3.9 |
| ('small', 'omp-scalar')  | 3.3 | 3.4 | 4.5 | 4.9 |  4.7 |
| ('small', 'omp-simd')    | 2.1 | 2.1 | 3.1 | 3.7 |  3.5 |

## Chunk size sensitivity (omp-simd, max threads)

| chunk_kib | gbs_med | ns_rec_med | cv_pct |
|---|---|---|---|
| 16 | 5.397 | 27.2 | 1.0 |
| 32 | 5.324 | 27.6 | 2.2 |
| 64 | 5.197 | 28.3 | 2.4 |
| 128 | 4.838 | 30.4 | 0.8 |
| 256 | 4.301 | 34.2 | 0.0 |
| 512 | 3.728 | 39.5 | 3.7 |
| 1024 | 2.717 | 54.2 | 3.4 |
| 4096 | 1.600 | 92.0 | 0.1 |
