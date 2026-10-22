#!/usr/bin/env python3
"""C++ benchmark driver for fastjson (kept Python-3.6 compatible for ARC).

    python3 scripts/benchmark.py quick                 # 16 MB files, 2 repeats
    python3 scripts/benchmark.py full --threads 1,2,4  # 256 MB files, 5 repeats
    python3 scripts/benchmark.py full --size-mb 2048 --threads 1,2,4,8,16 --repeats 7   # ARC

Writes results/<mode>_<timestamp>/ with measurements.csv (one row per timed
run, PASS/FAIL verdict per row), metadata.json, cpu.txt, compiler.txt,
build.log and stream.txt.  Datasets missing from --data are generated.

Experiments
  E1 single   serial-scalar, serial-simd, simdjson-dom, simdjson-stream x all workloads (1 thread)
              (per-chunk stage timers are always on, so E1 also provides the stage breakdown)
  E3 strong   omp-scalar, omp-simd, simdjson-dom-omp x strong-scaling workloads x threads, fixed input
  E4 weak     omp-scalar, omp-simd x {small, medium} x threads, input = base x threads
  E5 chunk    omp-simd, small, max threads, chunk size sweep
  E6 stream   memory bandwidth ceiling (tools/stream.c) at 1 and max threads
  E7 check    every workload, omp-simd at max threads, --check against simdjson DOM
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKLOADS = ['small', 'medium', 'large', 'strings-ascii', 'strings-utf8', 'numbers', 'float17', 'deep']
STRONG = ['small', 'medium', 'numbers', 'strings-utf8']
WEAK = ['small', 'medium']
PRESETS = {
    'smoke': dict(size_mb=8, repeats=1, workloads=['small', 'medium'], strong=['small'], weak=['small'], chunk=False),
    'quick': dict(size_mb=16, repeats=2, workloads=WORKLOADS, strong=STRONG, weak=WEAK, chunk=True),
    'full':  dict(size_mb=256, repeats=5, workloads=WORKLOADS, strong=STRONG, weak=WEAK, chunk=True),
}
CSV_FIELDS = ['experiment', 'timestamp', 'host', 'mode', 'kernel', 'workload', 'file', 'bytes', 'records', 'threads',
              'chunk_kib', 'repeat', 'warm', 't_total_s', 't_read_s', 't_split_s', 't_stage1_s', 't_stage2_s',
              'throughput_gbs', 'ns_per_record', 'errors', 'empty_lines', 'hash', 'peak_rss_kb', 'verdict']


def sh(cmd, log=None, env=None, check=True):
    text = '$ ' + ' '.join(shlex.quote(c) for c in cmd) + '\n'
    p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if log:
        with open(log, 'a') as f:
            f.write(text + p.stdout)
    if check and p.returncode:
        raise RuntimeError('command failed ({}): {}\n{}'.format(p.returncode, text, p.stdout[-2000:]))
    return p.stdout


def lscpu_info():
    try:
        out = sh(['lscpu'], check=False)
    except OSError:
        return {}
    info = {}
    for line in out.splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            info[k.strip()] = v.strip()
    return info


def ensure_data(data_dir, workloads, size_mb, workers, log):
    missing = [w for w in workloads if not os.path.exists(os.path.join(data_dir, '{}-{}mb.ndjson'.format(w, size_mb)))]
    if missing:
        cmd = [sys.executable, os.path.join(ROOT, 'tools', 'gen_ndjson.py'), '--size-mb', str(size_mb), '--out', data_dir, '--workers', str(workers)]
        for w in missing:
            cmd += ['--workload', w]
        print('generating', ', '.join(missing), flush=True)
        sh(cmd, log)
    metas = {}
    for w in workloads:
        with open(os.path.join(data_dir, '{}-{}mb.meta.json'.format(w, size_mb))) as f:
            metas[w] = json.load(f)
    return metas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('preset', choices=sorted(PRESETS))
    ap.add_argument('--data', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--out', default=None, help='results directory (default results/<preset>_<timestamp>)')
    ap.add_argument('--threads', default=None, help='comma list, default 1,2,...,nproc')
    ap.add_argument('--repeats', type=int, default=None)
    ap.add_argument('--size-mb', type=int, default=None)
    ap.add_argument('--workloads', default=None, help='comma list override')
    ap.add_argument('--gen-workers', type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--omp-places', default=None, help='cores or threads (default: threads if SMT is on, else cores)')
    args = ap.parse_args()
    pre = PRESETS[args.preset]
    size_mb = args.size_mb or pre['size_mb']
    repeats = args.repeats or pre['repeats']
    workloads = args.workloads.split(',') if args.workloads else pre['workloads']
    nproc = os.cpu_count() or 1
    if args.threads:
        threads = [int(t) for t in args.threads.split(',')]
    else:
        threads = sorted(set([t for t in (1, 2, 4, 8, 16, 32, 64) if t <= nproc] + [nproc]))
    tmax = max(threads)
    cpu = lscpu_info()
    smt = cpu.get('Thread(s) per core', '1') != '1'
    # OMP_PLACES=cores: with 'threads' + close binding, T=2 lands on two SMT siblings of one core.
    places = args.omp_places or 'cores'

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = args.out or os.path.join(ROOT, 'results', '{}_{}'.format(args.preset, ts))
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, 'build.log')
    print('results ->', out, flush=True)

    env = dict(os.environ, OMP_DYNAMIC='FALSE', OMP_PLACES=places, OMP_PROC_BIND='close')
    with open(os.path.join(out, 'cpu.txt'), 'w') as f:
        f.write(sh(['lscpu'], check=False))
        f.write('\nnproc: {}\n'.format(nproc))
    with open(os.path.join(out, 'compiler.txt'), 'w') as f:
        f.write(sh(['g++', '--version'], check=False))
    if not args.skip_build:
        sh(['make', '-B', 'bench_ndjson', 'stream'], log, env)
    metas = ensure_data(args.data, workloads, size_mb, args.gen_workers, log)
    try:
        commit = sh(['git', 'rev-parse', 'HEAD'], check=False).strip()
    except Exception:
        commit = ''
    meta = {
        'preset': args.preset, 'arguments': vars(args), 'size_mb': size_mb, 'repeats': repeats, 'threads': threads,
        'host': platform.node(), 'commit': commit, 'omp_env': {k: v for k, v in env.items() if k.startswith(('OMP_', 'SLURM_'))},
        'cpu': {k: cpu.get(k) for k in ('Model name', 'CPU(s)', 'Thread(s) per core', 'Core(s) per socket', 'Socket(s)', 'L2 cache', 'L3 cache', 'Flags') if k in cpu},
        'datasets': metas,
        'sha256': {f: hashlib.sha256(open(os.path.join(ROOT, 'src', f), 'rb').read()).hexdigest() for f in sorted(os.listdir(os.path.join(ROOT, 'src'))) if f.endswith('.cpp')},
    }
    with open(os.path.join(out, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    csv_path = os.path.join(out, 'measurements.csv')
    csvf = open(csv_path, 'w', newline='')
    writer = csv.DictWriter(csvf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    header = sh(['./bench_ndjson', '--csv-header']).strip().split(',')
    counts = {'PASS': 0, 'FAIL': 0}

    def run(experiment, mode, workload, nthreads, reps=None, chunk_kib=0, limit_bytes=0, check=False, warmup=1):
        f = os.path.join(args.data, '{}-{}mb.ndjson'.format(workload, size_mb))
        cmd = ['./bench_ndjson', '--file', f, '--mode', mode, '--threads', str(nthreads), '--repeats', str(reps or repeats),
               '--warmup', str(warmup), '--workload', workload, '--csv']
        if chunk_kib:
            cmd += ['--chunk-kib', str(chunk_kib)]
        if limit_bytes:
            cmd += ['--limit-bytes', str(limit_bytes)]
        else:
            cmd += ['--expect-records', str(metas[workload]['records'])]
        if check:
            cmd.append('--check')
        e = dict(env, OMP_NUM_THREADS=str(nthreads))
        p = subprocess.run(cmd, cwd=ROOT, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if p.returncode not in (0, 1) or not p.stdout.strip():
            print('  !! {} failed: {}'.format(' '.join(cmd), p.stderr.strip()[-500:]), flush=True)
            writer.writerow({'experiment': experiment, 'timestamp': datetime.datetime.now().isoformat(), 'host': meta['host'],
                             'mode': mode, 'workload': workload, 'threads': nthreads, 'verdict': 'FAIL'})
            counts['FAIL'] += 1
            return
        last = None
        for line in p.stdout.strip().splitlines():
            row = dict(zip(header, line.split(',')))
            row.update(experiment=experiment, timestamp=datetime.datetime.now().isoformat(), host=meta['host'])
            writer.writerow(row)
            counts[row['verdict']] += 1
            if row['warm'] == '1':
                last = row
        csvf.flush()
        if last:
            print('  {:<8} {:<17} {:<14} T={:<3} {:>8} GB/s  {:>7} ns/rec  {}'.format(experiment, mode, workload, nthreads, last['throughput_gbs'], last['ns_per_record'], last['verdict']), flush=True)
        if p.stderr.strip():
            print('     ' + p.stderr.strip().splitlines()[0][:200], flush=True)

    print('== E7 correctness check (omp-simd, {} threads)'.format(tmax), flush=True)
    for w in workloads:
        run('check', 'omp-simd', w, tmax, reps=1, check=True, warmup=0)
    print('== E1 single-thread modes', flush=True)
    for w in workloads:
        for mode in ('serial-scalar', 'serial-simd', 'simdjson-dom', 'simdjson-stream'):
            run('single', mode, w, 1)
    print('== E3 strong scaling', flush=True)
    for w in pre['strong'] if not args.workloads else [x for x in workloads if x in STRONG] or workloads[:1]:
        for mode in ('omp-scalar', 'omp-simd', 'simdjson-dom-omp'):
            for t in threads:
                run('strong', mode, w, t)
    # all workloads at max threads for the workload-sensitivity table
    for w in workloads:
        if w not in pre['strong']:
            for mode in ('omp-scalar', 'omp-simd', 'simdjson-dom-omp'):
                run('strong', mode, w, tmax)
    print('== E4 weak scaling', flush=True)
    for w in pre['weak'] if not args.workloads else [x for x in workloads if x in WEAK] or workloads[:1]:
        base = metas[w]['bytes'] // tmax
        for mode in ('omp-scalar', 'omp-simd'):
            for t in threads:
                run('weak', mode, w, t, limit_bytes=base * t)
    if pre['chunk']:
        print('== E5 chunk size sensitivity', flush=True)
        for kib in (16, 32, 64, 128, 256, 512, 1024, 4096):
            run('chunk', 'omp-simd', workloads[0], tmax, chunk_kib=kib)
    print('== E6 memory bandwidth', flush=True)
    with open(os.path.join(out, 'stream.txt'), 'w') as f:
        for t in sorted(set([1, tmax])):
            f.write(sh(['./stream'], env=dict(env, OMP_NUM_THREADS=str(t)), check=False))
    csvf.close()
    print('done: {} PASS, {} FAIL -> {}'.format(counts['PASS'], counts['FAIL'], csv_path), flush=True)
    with open(os.path.join(out, 'COMPLETE'), 'w') as f:
        f.write(datetime.datetime.now().isoformat() + '\n')
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
