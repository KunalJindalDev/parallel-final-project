## Single-thread throughput (GB/s, median)

| workload      |   serial-scalar |   serial-simd |   simdjson-dom |   simdjson-stream |   simd/scalar |
|:--------------|----------------:|--------------:|---------------:|------------------:|--------------:|
| deep          |           0.297 |         0.351 |          0.53  |             0.344 |         1.18  |
| float17       |           0.204 |         0.276 |          0.688 |             0.554 |         1.357 |
| large         |           0.279 |         0.393 |          0.578 |             0.492 |         1.408 |
| medium        |           0.307 |         0.423 |          0.704 |             0.468 |         1.379 |
| numbers       |           0.271 |         0.415 |          0.61  |             0.503 |         1.53  |
| small         |           0.378 |         0.528 |          0.738 |             0.536 |         1.398 |
| strings-ascii |           0.409 |         0.61  |          0.873 |             0.888 |         1.492 |
| strings-utf8  |           0.346 |         0.491 |          1.166 |             1.104 |         1.418 |

## Stage breakdown, single thread (ms, median)

| workload | mode | split_med | stage1_med | stage2_med | t_med |
|---|---|---|---|---|---|
| deep | serial-scalar | 16.3 | 294.2 | 593.2 | 903.4 |
| float17 | serial-scalar | 13.8 | 418.4 | 886.4 | 1318.6 |
| large | serial-scalar | 13.6 | 392.6 | 554.6 | 961.1 |
| medium | serial-scalar | 15.6 | 383.1 | 475.5 | 874.4 |
| numbers | serial-scalar | 14.9 | 432.3 | 542.4 | 989.8 |
| small | serial-scalar | 23.3 | 320.9 | 366.5 | 710.6 |
| strings-ascii | serial-scalar | 16.8 | 288.7 | 350.0 | 656.3 |
| strings-utf8 | serial-scalar | 17.4 | 283.7 | 473.6 | 774.6 |
| deep | serial-simd | 15.9 | 172.4 | 577.4 | 765.8 |
| float17 | serial-simd | 14.0 | 68.2 | 889.3 | 971.5 |
| large | serial-simd | 12.7 | 136.2 | 544.1 | 682.8 |
| medium | serial-simd | 15.6 | 148.6 | 469.9 | 634.2 |
| numbers | serial-simd | 14.8 | 89.3 | 542.8 | 647.0 |
| small | serial-simd | 23.3 | 124.2 | 360.8 | 508.3 |
| strings-ascii | serial-simd | 16.9 | 60.6 | 362.3 | 439.9 |
| strings-utf8 | serial-simd | 17.2 | 69.1 | 460.1 | 546.4 |

## Strong scaling (speedup vs serial-scalar / efficiency vs own T=1)


**deep**

| mode             | 4     |
|:-----------------|:------|
| omp-scalar       | 1.86x |
| omp-simd         | 2.66x |
| simdjson-dom-omp | 4.23x |

**float17**

| mode             | 4     |
|:-----------------|:------|
| omp-scalar       | 2.05x |
| omp-simd         | 3.08x |
| simdjson-dom-omp | 7.29x |

**large**

| mode             | 4     |
|:-----------------|:------|
| omp-scalar       | 2.83x |
| omp-simd         | 4.12x |
| simdjson-dom-omp | 6.36x |

**medium**

| mode             | 1            | 2            | 4           |
|:-----------------|:-------------|:-------------|:------------|
| omp-scalar       | 1.00x / 100% | 2.03x / 101% | 2.31x / 58% |
| omp-simd         | 1.36x / 100% | 1.95x / 71%  | 3.38x / 62% |
| simdjson-dom-omp | 2.27x / 100% | 4.41x / 97%  | 5.69x / 63% |

**numbers**

| mode             | 1            | 2           | 4           |
|:-----------------|:-------------|:------------|:------------|
| omp-scalar       | 0.99x / 100% | 1.88x / 94% | 2.06x / 52% |
| omp-simd         | 1.54x / 100% | 2.87x / 93% | 3.45x / 56% |
| simdjson-dom-omp | 2.32x / 100% | 4.31x / 93% | 5.47x / 59% |

**small**

| mode             | 1            | 2           | 4           |
|:-----------------|:-------------|:------------|:------------|
| omp-scalar       | 1.04x / 100% | 1.90x / 92% | 2.20x / 53% |
| omp-simd         | 1.45x / 100% | 2.74x / 95% | 3.19x / 55% |
| simdjson-dom-omp | 1.96x / 100% | 3.75x / 96% | 4.75x / 61% |

**strings-ascii**

| mode             | 4     |
|:-----------------|:------|
| omp-scalar       | 2.50x |
| omp-simd         | 3.92x |
| simdjson-dom-omp | 5.98x |

**strings-utf8**

| mode             | 1            | 2           | 4           |
|:-----------------|:-------------|:------------|:------------|
| omp-scalar       | 1.00x / 100% | 1.90x / 95% | 2.43x / 61% |
| omp-simd         | 1.41x / 100% | 2.76x / 98% | 3.56x / 63% |
| simdjson-dom-omp | 3.29x / 100% | 6.51x / 99% | 9.62x / 73% |

## Weak scaling (time in ms; ideal is flat)

|                          |     1 |     2 |     4 |
|:-------------------------|------:|------:|------:|
| ('medium', 'omp-scalar') | 206.5 | 213.3 | 391.9 |
| ('medium', 'omp-simd')   | 149.3 | 164.7 | 258.4 |
| ('small', 'omp-scalar')  | 166.3 | 190.7 | 319.7 |
| ('small', 'omp-simd')    | 124.1 | 141.8 | 218.1 |

## Chunk size sensitivity (omp-simd, max threads)

| chunk_kib | gbs_med | ns_rec_med | cv_pct |
|---|---|---|---|
| 16 | 1.124 | 130.8 | 9.6 |
| 32 | 1.191 | 123.5 | 4.6 |
| 64 | 1.230 | 119.6 | 4.8 |
| 128 | 1.226 | 120.0 | 10.1 |
| 256 | 1.234 | 119.2 | 4.2 |
| 512 | 1.233 | 119.3 | 5.1 |
| 1024 | 1.176 | 125.1 | 12.0 |
| 4096 | 1.167 | 126.0 | 5.1 |

## Python: throughput (MB/s, median) and speedup vs json


**validate**

| label                    |   medium |   numbers |   small |   strings-utf8 |
|:-------------------------|---------:|----------:|--------:|---------------:|
| fastjson T=1             |    374.6 |     399   |   383.8 |          428.5 |
| fastjson T=2             |    722.2 |     735.4 |   697.5 |          810.9 |
| fastjson T=4             |    850.6 |     865.6 |   800   |          854.9 |
| json T=1                 |     61.8 |      84.3 |    30.9 |           60.5 |
| json+multiprocessing T=2 |     60   |      74   |    34   |           65.5 |
| json+multiprocessing T=4 |     63.4 |      81   |    34.9 |           72.9 |
| orjson T=1               |    145   |     301   |   131.2 |          211.4 |

**column**

| label                    |   medium |   numbers |   small |   strings-utf8 |
|:-------------------------|---------:|----------:|--------:|---------------:|
| fastjson T=1             |    251   |     322.8 |   242.5 |          328.1 |
| fastjson T=2             |    496.6 |     668   |   513.7 |          690.4 |
| fastjson T=4             |    624.7 |     769.7 |   663.3 |          839   |
| json T=1                 |     59.1 |      82.1 |    32.6 |           66.2 |
| json+multiprocessing T=2 |     57.4 |      71.1 |    32.1 |           64.4 |
| json+multiprocessing T=4 |     61.3 |      78.1 |    33.7 |           70.7 |
| orjson T=1               |    141.7 |     290.4 |   116.2 |          197.5 |

**dicts**

| label                    |   medium |   numbers |   small |   strings-utf8 |
|:-------------------------|---------:|----------:|--------:|---------------:|
| fastjson T=1             |     70.4 |     144   |   106.8 |          120.3 |
| fastjson T=2             |     74.5 |     180.2 |   120.3 |          143.9 |
| fastjson T=4             |     75.4 |     183.6 |   126.1 |          138   |
| json T=1                 |     30   |      57   |    29.1 |           45.7 |
| json+multiprocessing T=2 |     21.5 |      48.2 |    17   |           34.8 |
| json+multiprocessing T=4 |     21.7 |      47.5 |    17.1 |           35.3 |
| orjson T=1               |     46.5 |     120.9 |    99.8 |           92.7 |

**fastjson dicts: parse vs materialize (ms)**

| workload | threads | t_parse_med | t_mat_med | t_med |
|---|---|---|---|---|
| medium | 1 | 186.9 | 769.8 | 953.3 |
| medium | 2 | 117.0 | 781.6 | 900.3 |
| medium | 4 | 103.5 | 786.8 | 890.5 |
| numbers | 1 | 172.3 | 290.7 | 465.9 |
| numbers | 2 | 89.4 | 276.5 | 372.4 |
| numbers | 4 | 78.7 | 286.7 | 365.4 |
| small | 1 | 175.8 | 439.1 | 628.6 |
| small | 2 | 93.7 | 462.3 | 558.0 |
| small | 4 | 94.4 | 438.0 | 532.3 |
| strings-utf8 | 1 | 176.6 | 377.0 | 557.9 |
| strings-utf8 | 2 | 90.1 | 376.3 | 466.4 |
| strings-utf8 | 4 | 87.3 | 399.0 | 486.4 |
