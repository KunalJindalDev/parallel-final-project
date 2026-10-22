#!/usr/bin/env python3
"""Seeded synthetic NDJSON generator for the fastjson benchmark suite.

Workloads (average record size, character):
  small          ~120 B  flat web-log record: ints, one float, short strings
  medium         ~1 KB   nested user profile with tag array and event objects
  large          ~10 KB  100-element array of small objects + 64-float array
  strings-ascii  ~1 KB   string heavy, ensure_ascii=True (\\uXXXX escapes incl. surrogate pairs)
  strings-utf8   ~1 KB   same content, ensure_ascii=False (raw multibyte UTF-8)
  numbers        ~1 KB   64 floats rounded to 6 decimals + 32 ints (fast-path doubles)
  float17        ~1 KB   same shape, repr() floats (17 significant digits -> strtod fallback)
  deep           ~1 KB   nesting depth 48, tiny containers

Each output file is accompanied by <name>.meta.json describing it.  The
generator is deterministic for a given (workload, seed, size), and parallel
generation with --workers splits the seed space per part.
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

WORKLOADS = ['small', 'medium', 'large', 'strings-ascii', 'strings-utf8', 'numbers', 'float17', 'deep']
GENERATOR_VERSION = 1

WORDS = ('alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike '
         'november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu').split()
PATHS = ['/api/v1/users', '/api/v1/orders', '/static/app.js', '/login', '/health', '/search', '/cart/checkout']
METHODS = ['GET', 'POST', 'PUT', 'DELETE']
UNICODE_SNIPPETS = ['naïve café', 'Ünïcödé', '日本語テキスト', 'Привет мир', 'emoji 😀🚀🎉', '中文 测试',
                    'tab\tand "quotes" and \\ backslash', 'newline\nhere', 'Ελληνικά', 'مرحبا بالعالم']


def rec_small(r):
    return {
        'ts': r.randint(1_600_000_000, 1_700_000_000),
        'method': r.choice(METHODS),
        'path': r.choice(PATHS),
        'status': r.choice([200, 200, 200, 301, 404, 500]),
        'bytes': r.randint(0, 100000),
        'latency_ms': round(r.uniform(0.1, 999.9), 3),
        'ip': f'{r.randint(1,255)}.{r.randint(0,255)}.{r.randint(0,255)}.{r.randint(1,254)}',
        'ua': r.choice(WORDS),
        'ok': r.random() < 0.9,
    }


def rec_medium(r):
    return {
        'id': r.randint(1, 10**9),
        'user': {
            'name': ' '.join(r.choice(WORDS) for _ in range(2)),
            'email': f'{r.choice(WORDS)}{r.randint(1,999)}@example.com',
            'age': r.randint(18, 90),
            'verified': r.random() < 0.5,
            'address': {'city': r.choice(WORDS).title(), 'zip': f'{r.randint(10000,99999)}', 'geo': [round(r.uniform(-90, 90), 5), round(r.uniform(-180, 180), 5)]},
        },
        'tags': [r.choice(WORDS) for _ in range(8)],
        'score': round(r.uniform(0, 100), 2),
        'events': [{'t': r.randint(0, 10**6), 'kind': r.choice(WORDS), 'v': r.randint(-1000, 1000), 'f': r.random() < 0.3} for _ in range(10)],
        'notes': None,
    }


def rec_large(r):
    return {
        'batch': r.randint(1, 10**6),
        'items': [{'sku': f'SKU-{r.randint(0, 99999):05d}', 'qty': r.randint(1, 50), 'price': round(r.uniform(0.5, 500), 2), 'in_stock': r.random() < 0.8}
                  for _ in range(100)],
        'weights': [round(r.uniform(0, 1), 6) for _ in range(64)],
        'label': r.choice(WORDS),
    }


def rec_strings(r):
    return {
        'id': r.randint(1, 10**9),
        'title': ' '.join(r.choice(WORDS) for _ in range(6)),
        'body': ' '.join(r.choice(UNICODE_SNIPPETS) for _ in range(12)),
        'quote': 'He said "' + ' '.join(r.choice(WORDS) for _ in range(5)) + '" \\ end',
        'path': 'C:\\Users\\' + r.choice(WORDS) + '\\file.txt',
        'tags': [r.choice(UNICODE_SNIPPETS) for _ in range(6)],
        'lang': r.choice(['en', 'de', 'ja', 'ru', 'el', 'ar']),
    }


def rec_numbers(r):
    return {
        'id': r.randint(1, 10**9),
        'ints': [r.randint(-10**9, 10**9) for _ in range(32)],
        'floats': [round(r.uniform(-1e6, 1e6), 6) for _ in range(64)],
        'neg': -r.randint(0, 1000),
        'exp': float(f'{r.uniform(1, 9):.4f}e{r.randint(-10, 10)}'),
    }


def rec_float17(r):
    return {
        'id': r.randint(1, 10**9),
        'ints': [r.randint(-10**9, 10**9) for _ in range(32)],
        'floats': [r.uniform(-1e6, 1e6) for _ in range(64)],   # repr -> 17 significant digits
        'tiny': r.random() * 1e-300,
    }


def rec_deep(r, depth=48):
    node = {'leaf': r.randint(0, 1000), 'name': r.choice(WORDS)}
    for d in range(depth):
        node = {'d': d, 'child': node} if d % 2 == 0 else [node, d]
    return {'id': r.randint(1, 10**9), 'tree': node}


FACTORIES = {
    'small': (rec_small, True), 'medium': (rec_medium, True), 'large': (rec_large, True),
    'strings-ascii': (rec_strings, True), 'strings-utf8': (rec_strings, False),
    'numbers': (rec_numbers, True), 'float17': (rec_float17, True), 'deep': (rec_deep, True),
}


def gen_part(args):
    workload, seed, target_bytes, path = args
    fn, ascii_only = FACTORIES[workload]
    r = random.Random(seed)
    n = 0
    written = 0
    with open(path, 'wb') as f:
        buf = []
        bufbytes = 0
        while written + bufbytes < target_bytes:
            line = json.dumps(fn(r), ensure_ascii=ascii_only, separators=(',', ':')).encode('utf-8') + b'\n'
            buf.append(line)
            bufbytes += len(line)
            n += 1
            if bufbytes > 4 << 20:
                f.write(b''.join(buf)); written += bufbytes; buf = []; bufbytes = 0
        f.write(b''.join(buf)); written += bufbytes
    return n, written


def generate(workload, size_mb, seed, out_dir, workers):
    os.makedirs(out_dir, exist_ok=True)
    name = f'{workload}-{size_mb}mb'
    final = os.path.join(out_dir, name + '.ndjson')
    target = size_mb * 1024 * 1024
    parts = max(1, workers)
    jobs = [(workload, seed * 1000 + i, target // parts, final + f'.part{i}') for i in range(parts)]
    t0 = time.time()
    if parts == 1:
        results = [gen_part(jobs[0])]
    else:
        with Pool(parts) as pool:
            results = pool.map(gen_part, jobs)
    with open(final, 'wb') as out:
        for _, _, _, p in jobs:
            with open(p, 'rb') as f:
                while True:
                    b = f.read(16 << 20)
                    if not b: break
                    out.write(b)
            os.remove(p)
    records = sum(n for n, _ in results)
    nbytes = sum(b for _, b in results)
    meta = {'workload': workload, 'seed': seed, 'size_mb': size_mb, 'bytes': nbytes, 'records': records,
            'avg_record_bytes': round(nbytes / max(records, 1), 1), 'generator_version': GENERATOR_VERSION,
            'workers': parts, 'file': os.path.basename(final)}
    with open(os.path.join(out_dir, name + '.meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'{final}: {records} records, {nbytes/1e6:.1f} MB, avg {meta["avg_record_bytes"]} B, {time.time()-t0:.1f}s', flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workload', choices=WORKLOADS, action='append', help='workload(s) to generate')
    ap.add_argument('--all', action='store_true', help='generate every workload')
    ap.add_argument('--size-mb', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='data')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    wl = WORKLOADS if a.all else (a.workload or ['small'])
    for w in wl:
        generate(w, a.size_mb, a.seed, a.out, a.workers)


if __name__ == '__main__':
    main()
