#!/usr/bin/env python3
"""Render the benchmark figures (SVG + PNG) and insert summary tables into REPORT-DRAFT.md.

    python3 scripts/build_report.py [--run results/<dir>]     # default: newest run

Figures (written to <run>/plots/):
  simd_vs_scalar       single-thread GB/s per workload and mode
  stage_breakdown      split / stage 1 / stage 2 time per record, scalar vs SIMD
  strong_scaling_<wl>  time and speedup vs threads (ideal line), per workload
  weak_scaling         time vs threads with input proportional to threads
  chunk_sensitivity    GB/s vs chunk size
  python_<task>        Python-facing MB/s per library / thread count
  python_split         fastjson parse vs materialize time for the dicts task
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402

# Categorical palette (validated default from the dataviz method; fixed slot order, never cycled).
SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
# Each mode keeps one color everywhere so the reader can follow it across figures.
MODE_COLOR = {
    'serial-scalar': SLOTS[0], 'omp-scalar': SLOTS[0],
    'serial-simd': SLOTS[1], 'omp-simd': SLOTS[1],
    'simdjson-dom': SLOTS[2], 'simdjson-dom-omp': SLOTS[2], 'simdjson-stream': SLOTS[3],
    'json': SLOTS[0], 'json+multiprocessing': SLOTS[3], 'fastjson': SLOTS[1], 'orjson': SLOTS[2],
}
STAGE_COLOR = {'split': '#9ec5f4', 'stage1': '#3987e5', 'stage2': '#104281'}   # one-hue ordinal ramp
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
WORKLOAD_ORDER = ['small', 'medium', 'large', 'strings-ascii', 'strings-utf8', 'numbers', 'float17', 'deep']

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'svg.fonttype': 'none',
})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + '.svg'))
    fig.savefig(os.path.join(out, name + '.png'), dpi=160)
    plt.close(fig)
    print('  wrote', name)


def grouped_bars(ax, cats, series, values, ylabel, fmt='{:.2f}'):
    """series: list of names; values: dict name -> list aligned with cats."""
    n = len(series)
    x = np.arange(len(cats))
    width = min(0.8 / n, 0.3)
    for i, s in enumerate(series):
        v = np.array(values[s], dtype=float)
        bars = ax.bar(x + (i - (n - 1) / 2) * width, v, width * 0.9, color=MODE_COLOR.get(s, SLOTS[i % 8]), label=s, linewidth=0)
        top = np.nanmax(v) if np.isfinite(v).any() else 0
        for b, val in zip(bars, v):
            if np.isfinite(val) and val > 0:
                ax.text(b.get_x() + b.get_width() / 2, val, fmt.format(val), ha='center', va='bottom', fontsize=6.5, color=INK2, rotation=90 if n > 2 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha='right')
    ax.set_ylabel(ylabel)
    ax.grid(axis='x', visible=False)
    ax.legend(ncol=min(n, 4), loc='upper left', bbox_to_anchor=(0, 1.15))


def fig_simd_vs_scalar(s, out):
    d = s[s['experiment'] == 'single']
    modes = [m for m in ('serial-scalar', 'serial-simd', 'simdjson-dom', 'simdjson-stream') if m in set(d['mode'])]
    cats = [w for w in WORKLOAD_ORDER if w in set(d['workload'])]
    if not modes or not cats:
        return
    piv = d.pivot_table(index='workload', columns='mode', values='gbs_med').reindex(cats)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    grouped_bars(ax, cats, modes, {m: piv[m].tolist() for m in modes}, 'throughput (GB/s), 1 thread')
    ax.set_title('Single-thread throughput by workload (median of repeats)', loc='left', color=INK, pad=26)
    save(fig, out, 'simd_vs_scalar')


def fig_stage_breakdown(s, out):
    d = s[(s['experiment'] == 'single') & (s['mode'].isin(['serial-scalar', 'serial-simd']))]
    cats = [w for w in WORKLOAD_ORDER if w in set(d['workload'])]
    if not cats:
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(cats)); width = 0.36
    for i, mode in enumerate(('serial-scalar', 'serial-simd')):
        sub = d[d['mode'] == mode].set_index('workload').reindex(cats)
        bottom = np.zeros(len(cats))
        for stage in ('split', 'stage1', 'stage2'):
            v = (sub[stage + '_med'] / sub['bytes'] * 1e9).to_numpy(dtype=float)   # ms per MB
            v = np.nan_to_num(v)
            ax.bar(x + (i - 0.5) * width, v, width * 0.92, bottom=bottom, color=STAGE_COLOR[stage],
                   label=stage if i == 0 else None, linewidth=0, edgecolor='white')
            bottom += v
        for xi, tot in zip(x + (i - 0.5) * width, bottom):
            ax.text(xi, tot, ('scalar' if i == 0 else 'simd') + '\n{:.1f}'.format(tot), ha='center', va='bottom', fontsize=6.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=20, ha='right')
    ax.set_ylabel('ms per MB of input (1 thread)')
    ax.grid(axis='x', visible=False)
    ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, 1.15))
    ax.set_title('Where the time goes: record split, stage 1 (structural index), stage 2 (tape)', loc='left', color=INK, pad=26)
    save(fig, out, 'stage_breakdown')


def fig_strong(s, out):
    d = s[s['experiment'] == 'strong']
    for wl in [w for w in WORKLOAD_ORDER if w in set(d['workload'])]:
        sub = d[d['workload'] == wl]
        if sub['threads'].nunique() < 2:
            continue
        modes = [m for m in ('omp-scalar', 'omp-simd', 'simdjson-dom-omp') if m in set(sub['mode'])]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.4))
        threads = sorted(sub['threads'].unique())
        for m in modes:
            r = sub[sub['mode'] == m].sort_values('threads')
            a1.plot(r['threads'], r['t_med'] * 1e3, marker='o', ms=4, lw=2, color=MODE_COLOR[m], label=m)
            a2.plot(r['threads'], r['speedup_vs_serial_scalar'], marker='o', ms=4, lw=2, color=MODE_COLOR[m], label=m)
            last = r.iloc[-1]
            a2.annotate('{:.1f}x'.format(last['speedup_vs_serial_scalar']), (last['threads'], last['speedup_vs_serial_scalar']),
                        textcoords='offset points', xytext=(4, 0), fontsize=7, color=INK2, va='center')
        base = s[(s['experiment'] == 'single') & (s['mode'] == 'serial-scalar') & (s['workload'] == wl)]
        if len(base):
            a1.axhline(base['t_med'].iloc[0] * 1e3, color=INK2, lw=1, ls=':', label='serial-scalar')
        # ideal: SIMD T=1 speedup scaled by threads
        r1 = sub[(sub['mode'] == 'omp-simd') & (sub['threads'] == 1)]
        if len(r1):
            a2.plot(threads, [r1['speedup_vs_serial_scalar'].iloc[0] * t for t in threads], color=INK2, lw=1, ls='--', label='ideal (omp-simd)')
        for a in (a1, a2):
            a.set_xscale('log', base=2); a.set_xticks(threads); a.set_xticklabels([str(t) for t in threads]); a.set_xlabel('threads')
            a.minorticks_off()
        a1.set_yscale('log'); a1.set_ylabel('time (ms, log)'); a2.set_ylabel('speedup vs serial-scalar')
        a1.set_title('Strong scaling: {} ({:.0f} MB)'.format(wl, sub['bytes'].iloc[0] / 1e6), loc='left', color=INK, pad=26)
        a2.legend(loc='upper left', fontsize=7)
        save(fig, out, 'strong_scaling_' + wl)


def fig_weak(s, out):
    d = s[s['experiment'] == 'weak']
    if not len(d) or d['threads'].nunique() < 2:
        return
    wls = [w for w in WORKLOAD_ORDER if w in set(d['workload'])]
    fig, axes = plt.subplots(1, len(wls), figsize=(4.2 * len(wls), 3.3), squeeze=False)
    for ax, wl in zip(axes[0], wls):
        sub = d[d['workload'] == wl]
        threads = sorted(sub['threads'].unique())
        for m in [m for m in ('omp-scalar', 'omp-simd') if m in set(sub['mode'])]:
            r = sub[sub['mode'] == m].sort_values('threads')
            ax.plot(r['threads'], r['t_med'] * 1e3, marker='o', ms=4, lw=2, color=MODE_COLOR[m], label=m)
            ax.annotate('{:.0f}%'.format(100 * r['efficiency'].iloc[-1]), (r['threads'].iloc[-1], r['t_med'].iloc[-1] * 1e3),
                        textcoords='offset points', xytext=(4, 0), fontsize=7, color=INK2, va='center')
        ax.set_xscale('log', base=2); ax.set_xticks(threads); ax.set_xticklabels([str(t) for t in threads]); ax.minorticks_off()
        ax.set_ylim(bottom=0); ax.set_xlabel('threads (input = {:.0f} MB x threads)'.format(sub['bytes'].min() / 1e6))
        ax.set_ylabel('time (ms); ideal is flat'); ax.set_title('Weak scaling: ' + wl, loc='left', color=INK, pad=26)
        ax.legend(loc='lower right', fontsize=7)
    save(fig, out, 'weak_scaling')


def fig_chunk(s, out):
    d = s[s['experiment'] == 'chunk'].sort_values('chunk_kib')
    if len(d) < 2:
        return
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(d['chunk_kib'], d['gbs_med'], marker='o', ms=4, lw=2, color=MODE_COLOR['omp-simd'])
    ax.fill_between(d['chunk_kib'], 1 / (d['t_max'] / d['bytes'] * 1e9), 1 / (d['t_min'] / d['bytes'] * 1e9), color=MODE_COLOR['omp-simd'], alpha=0.15, lw=0)
    ax.set_xscale('log', base=2); ax.set_xticks(d['chunk_kib']); ax.set_xticklabels([str(int(k)) for k in d['chunk_kib']]); ax.minorticks_off()
    ax.set_xlabel('chunk size (KiB)'); ax.set_ylabel('throughput (GB/s)'); ax.set_ylim(bottom=0)
    ax.set_title('Chunk size sensitivity ({}, omp-simd, {} threads)'.format(d['workload'].iloc[0], int(d['threads'].iloc[0])), loc='left', color=INK, pad=26)
    save(fig, out, 'chunk_sensitivity')


def fig_python(py, out):
    if py is None:
        return
    for task in ('validate', 'column', 'dicts'):
        d = py[py['experiment'] == task]
        if not len(d):
            continue
        cats = [w for w in WORKLOAD_ORDER if w in set(d['workload'])]
        d = d.copy(); d['label'] = d.apply(lambda r: r['mode'] if r['threads'] == 1 and r['mode'] != 'fastjson' else '{} T={}'.format(r['mode'], r['threads']), axis=1)
        tmax = d['threads'].max()
        keep = d[(d['threads'] == 1) | (d['threads'] == tmax)]
        labels = list(dict.fromkeys(keep.sort_values(['mode', 'threads'])['label']))
        piv = keep.pivot_table(index='workload', columns='label', values='mbs_med').reindex(cats)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        n = len(labels); x = np.arange(len(cats)); width = min(0.8 / n, 0.25)
        for i, lab in enumerate(labels):
            mode = lab.split(' T=')[0]
            v = piv[lab].to_numpy(dtype=float)
            alpha = 1.0 if ('T=' not in lab or lab.endswith('T={}'.format(tmax))) else 0.55
            bars = ax.bar(x + (i - (n - 1) / 2) * width, v, width * 0.9, color=MODE_COLOR.get(mode, SLOTS[i % 8]), alpha=alpha, label=lab, linewidth=0)
            for b, val in zip(bars, v):
                if np.isfinite(val):
                    ax.text(b.get_x() + b.get_width() / 2, val, '{:.0f}'.format(val), ha='center', va='bottom', fontsize=6, color=INK2, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel('MB/s (end to end from bytes in memory)')
        ax.grid(axis='x', visible=False); ax.legend(ncol=4, fontsize=7, loc='lower left', bbox_to_anchor=(0, 1.0))
        ax.set_title({'validate': 'Python: validate / count records', 'column': 'Python: extract one field into numpy', 'dicts': 'Python: full materialization to dicts'}[task], loc='left', color=INK, pad=40)
        save(fig, out, 'python_' + task)
    fj = py[(py['library'] == 'fastjson') & (py['experiment'] == 'dicts')]
    if len(fj):
        cats = [w for w in WORKLOAD_ORDER if w in set(fj['workload'])]
        threads = sorted(fj['threads'].unique())
        fig, ax = plt.subplots(figsize=(8, 3.4))
        x = np.arange(len(cats)); n = len(threads); width = min(0.8 / n, 0.25)
        for i, t in enumerate(threads):
            r = fj[fj['threads'] == t].set_index('workload').reindex(cats)
            p = (r['t_parse_med'] * 1e3).to_numpy(); m = (r['t_mat_med'] * 1e3).to_numpy()
            ax.bar(x + (i - (n - 1) / 2) * width, p, width * 0.9, color=STAGE_COLOR['stage1'], label='parse (parallel, no GIL)' if i == 0 else None, linewidth=0)
            ax.bar(x + (i - (n - 1) / 2) * width, m, width * 0.9, bottom=p, color=STAGE_COLOR['split'], label='materialize (GIL held)' if i == 0 else None, linewidth=0)
            for xi, tot in zip(x + (i - (n - 1) / 2) * width, p + m):
                ax.text(xi, tot, 'T={}'.format(t), ha='center', va='bottom', fontsize=6.5, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel('ms'); ax.grid(axis='x', visible=False)
        ax.legend(ncol=2, loc='upper left', bbox_to_anchor=(0, 1.15))
        ax.set_title('fastjson to_pylist(): parallel parse vs serial Python object construction', loc='left', color=INK, pad=26)
        save(fig, out, 'python_split')


def update_report(run, text):
    path = os.path.join(ROOT, 'REPORT-DRAFT.md')
    begin, end = '<!-- RESULTS:BEGIN -->', '<!-- RESULTS:END -->'
    block = '{}\n_Generated by scripts/build_report.py from `{}`._\n\n{}\n{}'.format(begin, os.path.relpath(run, ROOT), text, end)
    if os.path.exists(path):
        cur = open(path).read()
        if begin in cur and end in cur:
            cur = cur[:cur.index(begin)] + block + cur[cur.index(end) + len(end):]
        else:
            cur += '\n' + block + '\n'
    else:
        cur = '# Report draft\n\n' + block + '\n'
    open(path, 'w').write(cur)
    print('updated', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=None)
    ap.add_argument('--no-report', action='store_true')
    a = ap.parse_args()
    run = a.run or analyze.newest_run()
    out = os.path.join(run, 'plots'); os.makedirs(out, exist_ok=True)
    s = analyze.summarize_cpp(analyze.load_cpp(run))
    py = analyze.summarize_py(run)
    fig_simd_vs_scalar(s, out); fig_stage_breakdown(s, out); fig_strong(s, out); fig_weak(s, out); fig_chunk(s, out); fig_python(py, out)
    text = analyze.write_markdown(run, s, py)
    if not a.no_report:
        update_report(run, text)


if __name__ == '__main__':
    main()
