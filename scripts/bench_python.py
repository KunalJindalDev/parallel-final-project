#!/usr/bin/env python3
"""Python-facing benchmark: fastjson vs the standard json module (and orjson if installed).

    python3 scripts/bench_python.py --out results/<run>   # default: newest results/ dir

Three tasks, each timed end to end from an in-memory bytes object (input
handling such as splitlines() counts against the library that needs it):

  validate   count records that parse          json.loads/line | json + multiprocessing | fastjson.validate_ndjson
  column     one top-level field -> numpy       json.loads/line + np.fromiter | multiprocessing | fastjson Batch.column
  dicts      full materialization               [json.loads(l)] | multiprocessing (pickled back) | fastjson Batch.to_pylist

fastjson rows record parse time and materialization time separately.
"""
import argparse
import csv
import datetime
import gc
import glob
import json
import multiprocessing as mp
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fastjson  # noqa: E402

try:
    import orjson
except ImportError:
    orjson = None

COLUMN = {'small': ('status', 'int64'), 'medium': ('score', 'float64'), 'large': ('batch', 'int64'),
          'strings-ascii': ('id', 'int64'), 'strings-utf8': ('id', 'int64'), 'numbers': ('neg', 'int64'),
          'float17': ('id', 'int64'), 'deep': ('id', 'int64')}
FIELDS = ['experiment', 'timestamp', 'host', 'library', 'mode', 'workload', 'bytes', 'records', 'threads', 'repeat',
          't_parse_s', 't_materialize_s', 't_total_s', 'throughput_mbs', 'verdict']


# ---- multiprocessing workers (module level so they pickle)
def _mp_count(chunk):
    n = 0
    for l in chunk.splitlines():
        if l.strip():
            json.loads(l); n += 1
    return n


def _mp_column(args):
    chunk, key = args
    return [json.loads(l)[key] for l in chunk.splitlines() if l.strip()]


def _mp_dicts(chunk):
    return [json.loads(l) for l in chunk.splitlines() if l.strip()]


def split_chunks(data, n):
    """Split bytes into n pieces at newline boundaries."""
    out, start, size = [], 0, len(data)
    for i in range(1, n):
        cut = data.find(b'\n', size * i // n)
        if cut < 0 or cut <= start:
            continue
        out.append(data[start:cut + 1]); start = cut + 1
    out.append(data[start:])
    return out


class Runner:
    def __init__(self, data, workload, pool_cache):
        self.data, self.workload, self.pools = data, workload, pool_cache
        self.key, self.dtype = COLUMN[workload]
        self.npdtype = np.int64 if self.dtype == 'int64' else np.float64

    def pool(self, t):
        if t not in self.pools:
            self.pools[t] = mp.Pool(t)
        return self.pools[t]

    # each method returns (result, t_parse, t_materialize)
    def validate_json(self, t):
        t0 = time.perf_counter(); n = _mp_count(self.data); return n, time.perf_counter() - t0, 0.0

    def validate_orjson(self, t):
        t0 = time.perf_counter(); n = 0
        for l in self.data.splitlines():
            if l.strip():
                orjson.loads(l); n += 1
        return n, time.perf_counter() - t0, 0.0

    def validate_mp(self, t):
        t0 = time.perf_counter(); n = sum(self.pool(t).map(_mp_count, split_chunks(self.data, t * 4))); return n, time.perf_counter() - t0, 0.0

    def validate_fastjson(self, t):
        t0 = time.perf_counter(); ok, bad = fastjson.validate_ndjson(self.data, threads=t); return ok, time.perf_counter() - t0, 0.0

    def column_json(self, t):
        t0 = time.perf_counter(); key = self.key
        arr = np.fromiter((json.loads(l)[key] for l in self.data.splitlines() if l.strip()), dtype=self.npdtype)
        return arr, time.perf_counter() - t0, 0.0

    def column_orjson(self, t):
        t0 = time.perf_counter(); key = self.key
        arr = np.fromiter((orjson.loads(l)[key] for l in self.data.splitlines() if l.strip()), dtype=self.npdtype)
        return arr, time.perf_counter() - t0, 0.0

    def column_mp(self, t):
        t0 = time.perf_counter()
        parts = self.pool(t).map(_mp_column, [(c, self.key) for c in split_chunks(self.data, t * 4)])
        arr = np.fromiter((x for p in parts for x in p), dtype=self.npdtype)
        return arr, time.perf_counter() - t0, 0.0

    def column_fastjson(self, t):
        t0 = time.perf_counter(); b = fastjson.parse_ndjson(self.data, threads=t); t1 = time.perf_counter()
        arr = b.column(self.key, self.dtype, threads=t); t2 = time.perf_counter()
        return arr, t1 - t0, t2 - t1

    def dicts_json(self, t):
        t0 = time.perf_counter(); r = _mp_dicts(self.data); return r, time.perf_counter() - t0, 0.0

    def dicts_orjson(self, t):
        t0 = time.perf_counter(); r = [orjson.loads(l) for l in self.data.splitlines() if l.strip()]; return r, time.perf_counter() - t0, 0.0

    def dicts_mp(self, t):
        t0 = time.perf_counter(); parts = self.pool(t).map(_mp_dicts, split_chunks(self.data, t * 4))
        r = [x for p in parts for x in p]; return r, time.perf_counter() - t0, 0.0

    def dicts_fastjson(self, t):
        t0 = time.perf_counter(); b = fastjson.parse_ndjson(self.data, threads=t); t1 = time.perf_counter()
        r = b.to_pylist(); t2 = time.perf_counter()
        return r, t1 - t0, t2 - t1


def equal(exp, kind, a, b):
    if kind == 'column':
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--size-mb', type=int, default=256, help='dataset files to read (<workload>-<size>mb.ndjson)')
    ap.add_argument('--validate-mb', type=int, default=256, help='bytes used for validate/column tasks')
    ap.add_argument('--dicts-mb', type=int, default=64, help='bytes used for full materialization (memory bound)')
    ap.add_argument('--threads', default=None)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--workloads', default='small,medium,strings-utf8,numbers')
    ap.add_argument('--quick', action='store_true', help='16 MB inputs, 2 repeats')
    a = ap.parse_args()
    if a.quick:
        a.size_mb, a.validate_mb, a.dicts_mb, a.repeats = 16, 16, 16, 2
    nproc = os.cpu_count() or 1
    threads = [int(t) for t in a.threads.split(',')] if a.threads else sorted(set([t for t in (1, 2, 4, 8, 16) if t <= nproc] + [nproc]))
    out = a.out
    if not out:
        runs = sorted(glob.glob(os.path.join(ROOT, 'results', '*', 'measurements.csv')))
        out = os.path.dirname(runs[-1]) if runs else os.path.join(ROOT, 'results', 'python_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'python_measurements.csv')
    print('results ->', path, flush=True)
    f = open(path, 'w', newline='')
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
    pools = {}
    host = platform.node()
    counts = {'PASS': 0, 'FAIL': 0}
    print('python {} numpy {} fastjson {} (simd={}) orjson {}'.format(platform.python_version(), np.__version__, fastjson.__version__, fastjson.simd_kernel_name(), getattr(orjson, '__version__', 'n/a')), flush=True)

    for wl in a.workloads.split(','):
        fn = os.path.join(a.data, '{}-{}mb.ndjson'.format(wl, a.size_mb))
        if not os.path.exists(fn):
            print('missing', fn, '(run scripts/benchmark.py or tools/gen_ndjson.py first)'); continue
        with open(fn, 'rb') as fh:
            full = fh.read()
        for task, mb in (('validate', a.validate_mb), ('column', a.validate_mb), ('dicts', a.dicts_mb)):
            data = full[:mb << 20]
            data = data[:data.rfind(b'\n') + 1]
            r = Runner(data, wl, pools)
            records = fastjson.validate_ndjson(data)[0]
            ref, _, _ = getattr(r, task + '_json')(1)       # reference result from the json module
            libs = [('json', 'json', [1]), ('json', 'json+multiprocessing', [t for t in threads if t > 1]), ('fastjson', 'fastjson', threads)]
            if orjson:
                libs.append(('orjson', 'orjson', [1]))
            for lib, mode, tlist in libs:
                meth = {'json': task + '_json', 'json+multiprocessing': task + '_mp', 'fastjson': task + '_fastjson', 'orjson': task + '_orjson'}[mode]
                for t in tlist:
                    for rep in range(-1, a.repeats):   # rep -1 = warm-up, not recorded
                        gc.collect()
                        res, tp, tm = getattr(r, meth)(t)
                        ok = equal(task, task, res, ref)
                        del res
                        if rep < 0:
                            continue
                        total = tp + tm
                        row = dict(experiment=task, timestamp=datetime.datetime.now().isoformat(), host=host, library=lib, mode=mode,
                                   workload=wl, bytes=len(data), records=records, threads=t, repeat=rep, t_parse_s='%.6f' % tp,
                                   t_materialize_s='%.6f' % tm, t_total_s='%.6f' % total, throughput_mbs='%.2f' % (len(data) / total / 1e6),
                                   verdict='PASS' if ok else 'FAIL')
                        w.writerow(row); f.flush(); counts[row['verdict']] += 1
                    print('  {:<9} {:<22} {:<13} T={:<3} {:>8.1f} MB/s  {}'.format(task, mode, wl, t, len(data) / total / 1e6, row['verdict']), flush=True)
            del ref, r, data
            gc.collect()
    for p in pools.values():
        p.close(); p.join()
    f.close()
    print('done: {} PASS, {} FAIL'.format(counts['PASS'], counts['FAIL']))
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
