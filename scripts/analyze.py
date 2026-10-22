#!/usr/bin/env python3
"""Summarize a benchmark run: medians, speedups and efficiencies.

    python3 scripts/analyze.py [--run results/<dir>]      # default: newest run

Reads measurements.csv (+ python_measurements.csv if present) and writes
summary.csv, python_summary.csv and summary.md next to them.
"""
import argparse
import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def newest_run():
    runs = sorted(glob.glob(os.path.join(ROOT, 'results', '*', 'measurements.csv')), key=os.path.getmtime)
    if not runs:
        sys.exit('no results/*/measurements.csv found; run scripts/benchmark.py first')
    return os.path.dirname(runs[-1])


def load_cpp(run):
    df = pd.read_csv(os.path.join(run, 'measurements.csv'))
    df = df[(df['warm'] == 1) & (df['verdict'] == 'PASS')].copy()
    for c in ('bytes', 'records', 'threads', 'chunk_kib', 't_total_s', 't_split_s', 't_stage1_s', 't_stage2_s', 'throughput_gbs', 'ns_per_record'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def summarize_cpp(df):
    keys = ['experiment', 'mode', 'workload', 'threads', 'chunk_kib']
    g = df.groupby(keys)
    s = g.agg(bytes=('bytes', 'first'), records=('records', 'first'), runs=('t_total_s', 'size'),
              t_med=('t_total_s', 'median'), t_min=('t_total_s', 'min'), t_max=('t_total_s', 'max'),
              gbs_med=('throughput_gbs', 'median'), ns_rec_med=('ns_per_record', 'median'),
              split_med=('t_split_s', 'median'), stage1_med=('t_stage1_s', 'median'), stage2_med=('t_stage2_s', 'median')).reset_index()
    s['cv_pct'] = 100 * (s['t_max'] - s['t_min']) / s['t_med'] / 2
    # baseline: serial-scalar single thread on the same workload (and same byte count for weak scaling)
    base = s[(s['mode'] == 'serial-scalar') & (s['experiment'] == 'single')].set_index('workload')['t_med']
    s['speedup_vs_serial_scalar'] = s.apply(lambda r: base.get(r['workload'], float('nan')) / r['t_med'] if r['experiment'] != 'weak' else float('nan'), axis=1)
    own1 = s[(s['threads'] == 1) & (s['experiment'].isin(['strong', 'weak']))].set_index(['experiment', 'mode', 'workload'])['t_med']
    def own(r):
        k = (r['experiment'], r['mode'], r['workload'])
        return own1.get(k, float('nan')) / r['t_med'] if r['experiment'] in ('strong', 'weak') else float('nan')
    s['speedup_vs_own_T1'] = s.apply(own, axis=1)
    s['efficiency'] = s['speedup_vs_own_T1'] / s['threads']
    # weak scaling: ideal is flat time, efficiency = T1 time / Tn time
    weak = s['experiment'] == 'weak'
    s.loc[weak, 'efficiency'] = s.loc[weak, 'speedup_vs_own_T1']
    return s


def summarize_py(run):
    p = os.path.join(run, 'python_measurements.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    df = df[df['verdict'] == 'PASS']
    g = df.groupby(['experiment', 'library', 'mode', 'workload', 'threads'])
    s = g.agg(bytes=('bytes', 'first'), records=('records', 'first'), runs=('t_total_s', 'size'),
              t_parse_med=('t_parse_s', 'median'), t_mat_med=('t_materialize_s', 'median'), t_med=('t_total_s', 'median'),
              mbs_med=('throughput_mbs', 'median')).reset_index()
    base = s[s['mode'] == 'json'].set_index(['experiment', 'workload'])['t_med']
    s['speedup_vs_json'] = s.apply(lambda r: base.get((r['experiment'], r['workload']), float('nan')) / r['t_med'], axis=1)
    return s


def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append('{:.3g}'.format(v))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def write_markdown(run, s, py):
    out = []
    out.append('## Single-thread throughput (GB/s, median)\n')
    piv = s[s['experiment'] == 'single'].pivot_table(index='workload', columns='mode', values='gbs_med')
    piv = piv.reindex(columns=[c for c in ('serial-scalar', 'serial-simd', 'simdjson-dom', 'simdjson-stream') if c in piv.columns])
    if 'serial-scalar' in piv and 'serial-simd' in piv:
        piv['simd/scalar'] = piv['serial-simd'] / piv['serial-scalar']
    out.append(piv.round(3).to_markdown())
    out.append('\n## Stage breakdown, single thread (ms, median)\n')
    st = s[s['experiment'] == 'single'][s['mode'].isin(['serial-scalar', 'serial-simd'])][['workload', 'mode', 'split_med', 'stage1_med', 'stage2_med', 't_med']].copy()
    for c in ('split_med', 'stage1_med', 'stage2_med', 't_med'):
        st[c] = st[c] * 1e3
    out.append(md_table(st, ['workload', 'mode', 'split_med', 'stage1_med', 'stage2_med', 't_med'], {c: '{:.1f}' for c in ('split_med', 'stage1_med', 'stage2_med', 't_med')}))
    out.append('\n## Strong scaling (speedup vs serial-scalar / efficiency vs own T=1)\n')
    stg = s[s['experiment'] == 'strong'].copy()
    stg['cell'] = stg.apply(lambda r: '{:.2f}x / {:.0f}%'.format(r['speedup_vs_serial_scalar'], 100 * r['efficiency']) if r['efficiency'] == r['efficiency'] else '{:.2f}x'.format(r['speedup_vs_serial_scalar']), axis=1)
    for wl in stg['workload'].unique():
        sub = stg[stg['workload'] == wl].pivot_table(index='mode', columns='threads', values='cell', aggfunc='first')
        out.append('\n**{}**\n\n'.format(wl) + sub.to_markdown())
    out.append('\n## Weak scaling (time in ms; ideal is flat)\n')
    wk = s[s['experiment'] == 'weak'].copy()
    if len(wk):
        wk['ms'] = (wk['t_med'] * 1e3).round(1)
        out.append(wk.pivot_table(index=['workload', 'mode'], columns='threads', values='ms').to_markdown())
    ch = s[s['experiment'] == 'chunk']
    if len(ch):
        out.append('\n## Chunk size sensitivity (omp-simd, max threads)\n')
        out.append(md_table(ch.sort_values('chunk_kib'), ['chunk_kib', 'gbs_med', 'ns_rec_med', 'cv_pct'], {'gbs_med': '{:.3f}', 'ns_rec_med': '{:.1f}', 'cv_pct': '{:.1f}'}))
    if py is not None:
        out.append('\n## Python: throughput (MB/s, median) and speedup vs json\n')
        for task in ('validate', 'column', 'dicts'):
            sub = py[py['experiment'] == task].copy()
            if not len(sub):
                continue
            sub['label'] = sub['mode'] + ' T=' + sub['threads'].astype(str)
            piv = sub.pivot_table(index='label', columns='workload', values='mbs_med')
            out.append('\n**{}**\n\n'.format(task) + piv.round(1).to_markdown())
        fj = py[(py['library'] == 'fastjson') & (py['experiment'] == 'dicts')]
        if len(fj):
            out.append('\n**fastjson dicts: parse vs materialize (ms)**\n')
            t = fj[['workload', 'threads', 't_parse_med', 't_mat_med', 't_med']].copy()
            for c in ('t_parse_med', 't_mat_med', 't_med'):
                t[c] = t[c] * 1e3
            out.append(md_table(t, ['workload', 'threads', 't_parse_med', 't_mat_med', 't_med'], {c: '{:.1f}' for c in ('t_parse_med', 't_mat_med', 't_med')}))
    text = '\n'.join(out) + '\n'
    with open(os.path.join(run, 'summary.md'), 'w') as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=None)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    run = a.run or newest_run()
    df = load_cpp(run)
    s = summarize_cpp(df)
    s.to_csv(os.path.join(run, 'summary.csv'), index=False)
    py = summarize_py(run)
    if py is not None:
        py.to_csv(os.path.join(run, 'python_summary.csv'), index=False)
    text = write_markdown(run, s, py)
    if not a.quiet:
        print(text)
    print('wrote', os.path.join(run, 'summary.csv'), 'and summary.md')


if __name__ == '__main__':
    main()
