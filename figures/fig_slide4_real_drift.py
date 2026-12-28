"""Slide 4: two real fixations with the same duration and spread but different drift.

Place in ADHD_OU_final/figures/, beside fig4_4_trace.py.
    python figures/fig_slide4_real_drift.py "path/to/raw/sessions"
    python figures/fig_slide4_real_drift.py "path/to/raw/sessions" --pick 2

Both fixations come from one child (default Subject 9) and last 500 ms.
Pairs must have nearly equal Radius_50 and SD. They are then ranked by how
different their OU drift (B) and diffusion (S) values are.
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig4_4_trace import BASE, MATCHED, OU, check, gh, load_tables, session_file

N = 500
AXES = {'x': (0, 'B00', 'S00', 'Horizontal'), 'y': (1, 'B11', 'S11', 'Vertical')}


def raw_root(path):
    if path is None and (BASE / 'path.txt').is_file():
        path = Path((BASE / 'path.txt').read_text().strip().strip('"'))

    path = path or BASE / 'session'
    check(path.is_dir(), f'Raw session folder not found: {path}')
    return path


def read_fixations(path, rows, col):
    raw = pd.read_csv(path, usecols=['time_ms', 'gaze_x', 'gaze_y'])
    traces = []
    for r in rows.itertuples():
        seg = raw.iloc[r.start_row:r.end_row_exclusive]
        t = seg.time_ms.to_numpy(float)
        check(len(seg) == N and t[0] == r.start_ms and np.all(np.diff(t) == 1),
              f'Trial {r.trial}, delay {r.delay}: raw rows do not match the archive')
        deg = gh.angles(seg[['gaze_x', 'gaze_y']].to_numpy(float), 'rojas')
        np.testing.assert_allclose(gh.ou(deg), rows.loc[r.Index, OU].to_numpy(float),
                                   rtol=1e-8, atol=1e-10)
        traces.append(deg[:, col] - deg[:, col].mean())

    return traces


def rel_diff(a, b):
    return abs(a - b) / ((a + b) / 2)


def rank_pairs(rows, B, S, tol):
    pairs = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows.iloc[i], rows.iloc[j]
        if a[S] < b[S]:
            a, b, i, j = b, a, j, i

        if rel_diff(a.radius_50, b.radius_50) > tol or rel_diff(a.sd, b.sd) > tol:
            continue

        # the smaller ratio is used, so B and S must both be different
        score = min(a[B] / b[B], a[S] / b[S])
        if score > 1:
            pairs.append((score, i, j))

    return sorted(pairs, reverse=True)


def plot(pair, traces, B, S, name, out):
    plt.rcParams.update({'font.size': 15, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.2), sharex=True, sharey=True)
    titles = ['Fixation A: strong pull back, large random steps',
              'Fixation B: weak pull back, small random steps']
    for ax, r, y, title, color in zip(axes, pair, traces, titles, ['#12808A', '#E8A33D']):
        ax.axhline(0, color='#5B6B73', ls='--', lw=1.4)
        ax.plot(np.arange(N), y, color=color, lw=1.8)
        ax.set_title(title, loc='left', fontsize=17, fontweight='bold')
        ax.text(0.99, 0.04, f'$B_{{{B[1:]}}}$ = {r[B]:.1f}   $S_{{{S[1:]}}}$ = {r[S]:.2f}',
                transform=ax.transAxes, ha='right', fontsize=14,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=2))
        ax.spines[['top', 'right']].set_visible(False)

    lim = 1.5 * max(np.abs(y).max() for y in traces)
    axes[0].set_ylim(-lim, lim)
    axes[1].set_xlabel('Time (ms)')
    fig.supylabel(f'{name} position (deg)', fontsize=15)
    fig.tight_layout()
    fig.savefig(out / 'slide4_real_drift.png', dpi=300)
    plt.show()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path, nargs='?', help='Raw session CSV directory')
    p.add_argument('--subject', type=int, default=9)
    p.add_argument('--axis', choices=['x', 'y'], default='y')
    p.add_argument('--tol', type=float, default=0.05, help='Maximum difference in Radius_50 and SD')
    p.add_argument('--pick', type=int, default=1, help='Rank of the pair to plot')
    args = p.parse_args()
    col, B, S, name = AXES[args.axis]

    features, fix = load_tables()
    rows = fix[(fix['sub'] == args.subject) & (fix.fixation_samples == N) & (fix[B] > 0)]
    rows = rows.reset_index(drop=True)
    check(len(rows) > 1, f'Subject {args.subject}: not enough {N} ms fixations')

    subject = features[features['sub'] == args.subject].iloc[0]
    meta = pd.read_csv(BASE / 'data' / 'sessions_summary.csv')
    path, _ = session_file(raw_root(args.root), subject, rows.iloc[0], meta)
    print(f'Reading {path.name}: {len(rows)} fixations of {N} ms')
    traces = read_fixations(path, rows, col)
    rows['sd'] = [y.std() for y in traces]

    pairs = rank_pairs(rows, B, S, args.tol)
    check(len(pairs) >= args.pick, f'Only {len(pairs)} pairs found, try a larger --tol')
    show = ['trial', 'delay', 'radius_50', 'sd', B, S]
    for k, (score, i, j) in enumerate(pairs[:5], 1):
        print(f'\nPair {k}: B and S are both at least {score:.1f} times larger in A')
        print(rows.loc[[i, j], show].assign(fixation=['A', 'B'])
              .set_index('fixation').round(4).to_string())

    _, i, j = pairs[args.pick - 1]
    out = MATCHED / 'figure_slide4'
    out.mkdir(parents=True, exist_ok=True)
    rows.loc[[i, j], ['sub', 'session', 'trial', 'delay', 'start_row', 'end_row_exclusive',
                      'fixation_samples', 'radius_50', 'sd'] + OU].to_csv(
        out / 'slide4_selection.csv', index=False)
    print(f'\nPlotting pair {args.pick}, saved to {out}')
    plot([rows.loc[i], rows.loc[j]], [traces[i], traces[j]], B, S, name, out)


if __name__ == '__main__':
    main()
