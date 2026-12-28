"""Figure 4.4: illustrative 300-ms fixational drift trajectories.

Place in ADHD_OU_final/figures/ and run from the project root.
    python figures/fig4_4_trace.py "path/to/raw/sessions"
    python figures/fig4_4_trace.py --selection-only

Select the ADHD-control pair with the largest absolute difference in
subject-level S00 + S11 from the matched feature matrix. Randomly select
one matched fixation with >=300 samples per subject (seed 71), and plot
its first 300 samples after centering. No new NSLR-HMM segmentation.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaze import gaze_helpers as gh
from gaze.config import OU

BASE = Path(__file__).resolve().parent.parent
MATCHED = BASE / 'results' / 'matched_extraction'
SELECTION = BASE / 'results' / 'reference_extraction' / 'fixation_selection.csv'
WIN = 300
SEED = 71
S00, S11 = OU.index('S00'), OU.index('S11')
KEYS = ['sub', 'grp', 'session', 'trial', 'delay', 'run_id', 'fixation_id',
        'start_row', 'end_row_exclusive']
GROUPS = {'off': 'off-ADHD', 'ctrl': 'Ctrl'}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def select_subjects(features):
    d = features.copy()
    d['diffusion'] = d['S00'] + d['S11']
    a = d[d.grp == 'off'].sort_values('sub').reset_index(drop=True)
    c = d[d.grp == 'ctrl'].sort_values('sub').reset_index(drop=True)
    check(len(a) == 27 and len(c) == 21 and d['sub'].is_unique
          and np.isfinite(d.diffusion).all(), 'Unexpected matched cohort')
    gap = np.abs(a.diffusion.to_numpy()[:, None] - c.diffusion.to_numpy()[None, :])
    i, j = np.unravel_index(np.argmax(gap), gap.shape)
    return a.iloc[i], c.iloc[j]


def load_tables():
    features = pd.read_csv(MATCHED / 'combined_features.csv')
    fix = pd.read_csv(MATCHED / 'matched_fixation_features.csv')
    sel = pd.read_csv(SELECTION)
    check(len(sel) == 34576 and len(fix) == 34159 and sel.eligible.sum() == len(fix),
          'Unexpected archived fixation counts')
    check(not fix.duplicated(KEYS).any() and not sel.duplicated(KEYS).any(),
          'Duplicate fixation identities')

    # Preserve archived row order, identical to the extraction loop.
    eligible = sel.loc[sel.eligible].reset_index(drop=True)
    pd.testing.assert_frame_equal(fix[KEYS].reset_index(drop=True),
                                  eligible[KEYS], check_dtype=False)
    check(eligible.ou_success.all(), 'An eligible fixation failed OU fitting')
    np.testing.assert_array_equal(fix.fixation_samples, eligible.fixation_samples)
    np.testing.assert_array_equal(fix.end_row_exclusive - fix.start_row,
                                  fix.fixation_samples)
    check((eligible.valid_pupil_samples >= eligible.minimum_samples).all()
          and (eligible.valid_pupil_pairs >= eligible.minimum_pairs).all(),
          'Archived pupil eligibility mismatch')

    # Verify all subject-level OU medians, not just S00 and S11.
    actual = fix.groupby(['sub', 'grp'])[OU].median().sort_index()
    expected = features.set_index(['sub', 'grp'])[OU].sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    fix = fix.copy()
    for col in ['start_ms', 'end_ms', 'valid_pupil_samples', 'valid_pupil_pairs',
                'minimum_samples', 'minimum_pairs']:
        fix[col] = eligible[col].to_numpy()

    return features, fix


def pick_fixations(features, fix):
    rng = np.random.default_rng(SEED)
    picks = []
    for subject in select_subjects(features):
        candidates = fix[(fix['sub'] == subject['sub']) & (fix.grp == subject.grp)
                         & (fix.fixation_samples >= WIN)]
        check(len(candidates) > 0, f'Subject {subject["sub"]}: no matched fixation >= {WIN} samples')
        j = int(rng.integers(len(candidates)))
        picks.append((subject, candidates.iloc[j], len(candidates), j))

    return picks


def session_file(root, subject, row, meta):
    m = meta[(meta.subject == subject['sub']) & (meta.session == row.session)
             & (meta.group == GROUPS[subject.grp])]
    check(len(m) == 1, 'Cannot uniquely resolve raw session metadata')
    m = m.iloc[0]
    files = sorted(root.rglob(str(m.csv_file)))
    check(len(files) == 1, f'Expected one raw session named {m.csv_file} under {root}; found {len(files)}')
    return files[0], m


def read_trace(path, meta, row):
    # Read original CSV row order: do not drop NaNs or reset after filtering.
    df = pd.read_csv(path, usecols=['subject', 'group', 'session', 'time_ms', 'gaze_x', 'gaze_y'])
    check(len(df) == int(meta.total_samples), f'{path}: raw sample count mismatch')
    lo, hi = int(row.start_row), int(row.end_row_exclusive)
    seg = df.iloc[lo:hi]
    check(len(seg) == int(row.fixation_samples) and len(seg) >= WIN,
          'Raw fixation length mismatch')
    for col, value in [('subject', meta.subject), ('group', meta.group), ('session', meta.session)]:
        check(seg[col].eq(value).all(), f'{path}: raw {col} mismatch')

    t = seg.time_ms.to_numpy(float)
    xy = seg[['gaze_x', 'gaze_y']].to_numpy(float)
    check(np.isfinite(t).all() and np.isfinite(xy).all() and np.all(np.diff(t) == 1),
          'Invalid raw gaze or discontinuous fixation timestamps')
    check(t[0] == row.start_ms and t[-1] + 1 == row.end_ms,
          'Archived fixation timestamps do not match raw data')
    angles = gh.angles(xy, 'rojas')
    full = gh.ou(angles)
    check(full is not None, 'Archived full fixation OU fit failed')
    np.testing.assert_allclose(full, row[OU].to_numpy(float), rtol=1e-8, atol=1e-10,
                               err_msg='Full fixation OU values differ from matched archive')
    np.testing.assert_allclose(angles.mean(0), row[['center_x', 'center_y']].to_numpy(float),
                               rtol=1e-8, atol=1e-10, err_msg='Fixation center mismatch')

    # Plot only first 300 samples, not a diffusion-ranked subwindow.
    trace = angles[:WIN].copy()
    v = gh.ou(trace)
    check(v is not None, 'Selected first 300 samples failed OU fitting; no reselection performed')
    trace -= trace.mean(axis=0)
    return trace, v, t[:WIN]


def plot_traces(results, out, show=True):
    plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
    lim = 1.08 * max(0.1, max(np.abs(trace).max() for _, trace, _ in results))
    for ax, (subject, trace, info), color in zip(axes, results, ['#b2182b', '#2166ac']):
        group = 'ADHD' if subject.grp == 'off' else 'Control'
        ax.plot(trace[:, 0], trace[:, 1], color=color, lw=0.9)
        ax.plot(0, 0, '+', color='#333333', ms=10, mew=1.5)
        ax.plot(*trace[0], 'o', color=color, ms=5, markeredgecolor='white')
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal',
               xlabel='Horizontal drift (deg)')
        ax.set_title(f'{group} (Subject {int(subject["sub"])})\n'
                     f'$S_{{00}}$ = {info["S00"]:.3g}, $S_{{11}}$ = {info["S11"]:.3g}',
                     fontsize=11, color=color)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel('Vertical drift (deg)')
    fig.tight_layout()
    fig.savefig(out / 'fig4_4_trace.png', dpi=300, bbox_inches='tight')
    fig.savefig(out / 'fig4_4_trace.pdf', bbox_inches='tight')
    if show:
        plt.show()

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', help='Raw session CSV directory')
    parser.add_argument('--csv-dir', type=Path, help='Alternative to positional raw directory')
    parser.add_argument('--out', type=Path, default=MATCHED / 'figure_4_4')
    parser.add_argument('--selection-only', action='store_true', help='Verify archive and print selections without raw data')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    features, fix = load_tables()
    picks = pick_fixations(features, fix)
    print('PASS: matched fixation identities, eligibility and all subject OU medians verified.')
    for subject, row, n, j in picks:
        print(f'Subject {int(subject["sub"])} ({subject.grp}): subject S00+S11={subject.diffusion:.6f}; '
              f'{n} matched fixations >=300 samples; selected index={j} (zero-based); '
              f'trial={int(row.trial)}, delay={int(row.delay)}, length={int(row.fixation_samples)}; '
              f'rows [{int(row.start_row)}, {int(row.end_row_exclusive)})')

    if args.selection_only:
        return

    if args.root is not None and args.csv_dir is not None:
        parser.error('Provide either the positional path or --csv-dir, not both')

    root = args.root or args.csv_dir
    if root is None and (BASE / 'path.txt').is_file():
        root = Path((BASE / 'path.txt').read_text().strip().strip('"'))

    if root is None:
        root = BASE / 'session'

    if not root.is_dir():
        parser.error('Provide a valid raw session CSV directory')

    meta = pd.read_csv(BASE / 'data' / 'sessions_summary.csv')
    results, records, traces = [], [], []
    for subject, row, n, j in picks:
        path, m = session_file(root, subject, row, meta)
        print(f'Reading {path.name}', flush=True)
        trace, v, t = read_trace(path, m, row)
        info = dict(S00=v[S00], S11=v[S11], diffusion=v[S00] + v[S11])
        results.append((subject, trace, info))
        records.append(dict(**{k: row[k] for k in KEYS}, source_file=path.name,
                            subject_S00=subject.S00, subject_S11=subject.S11,
                            subject_diffusion=subject.diffusion,
                            fixation_samples=int(row.fixation_samples),
                            full_fixation_S00=row.S00, full_fixation_S11=row.S11,
                            valid_pupil_samples=int(row.valid_pupil_samples),
                            valid_pupil_pairs=int(row.valid_pupil_pairs),
                            eligible_fixation_count=n, selected_eligible_index=j,
                            random_seed=SEED, window_start_in_fixation=0, window_samples=WIN,
                            window_start_row=int(row.start_row), window_end_row_exclusive=int(row.start_row)+WIN,
                            **info))
        traces.append(pd.DataFrame(dict(sub=int(subject['sub']), grp=subject.grp,
                                        time_ms=t-t[0], original_time_ms=t,
                                        x_deg=trace[:, 0], y_deg=trace[:, 1])))
        print(f'  PASS: raw full-fixation OU fit matches archive; first 300 samples S00+S11={info["diffusion"]:.6g}')

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out / 'fig4_4_selection.csv', index=False)
    pd.concat(traces, ignore_index=True).to_csv(args.out / 'fig4_4_coordinates.csv', index=False)
    plot_traces(results, args.out, show=not args.no_show)
    print(f'Figure and audit saved to: {args.out}')


if __name__ == '__main__':
    main()
