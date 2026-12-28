"""Figure 4.5: age vs B11 before/after training-only age residualization.
Place in the ADHD_OU_final project root and run:
    python fig4_5_age_residualization_B11.py
No raw session data or NSLR-HMM is required.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path,
                        default=BASE / 'results/matched_extraction/combined_features.csv')
    parser.add_argument('--splits', type=Path,
                        default=BASE / 'results/matched_cv/outer_splits.csv')
    parser.add_argument('--out', type=Path,
                        default=BASE / 'results/matched_cv/figure_4_5_B11')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()

    features = pd.read_csv(args.features, usecols=['sub', 'grp', 'age', 'B11'])
    splits = pd.read_csv(args.splits, usecols=['sub', 'fold', 'y'])
    if set(features['sub']) != set(splits['sub']):
        raise ValueError('Subject identities differ between feature and split files')

    d = features.merge(splits, on='sub', validate='one_to_one').sort_values('sub')
    if len(d) != 48 or set(d.fold) != {1, 2, 3, 4, 5}:
        raise ValueError('Expected 48 participants in five outer folds')

    if not np.isfinite(d[['age', 'B11']].to_numpy()).all():
        raise ValueError('Non-finite age or B11 values')

    if not np.array_equal(d.grp.map({'off': 1, 'ctrl': 0}), d.y):
        raise ValueError('Group labels differ between feature and split files')

    # Outer iteration 1: fold 1 is held out; all other folds are training.
    train = d.fold.to_numpy() != 1
    test = ~train
    if (train.sum(), test.sum()) != (38, 10):
        raise ValueError('Expected 38 training and 10 test subjects')

    age = d.age.to_numpy(float)
    original = d.B11.to_numpy(float)
    a = np.c_[np.ones(len(age)), age]

    # Same OLS operation as nested_cv.preprocess(), before winsorization.
    coef = np.linalg.lstsq(a[train], original[train], rcond=None)[0]
    predicted = a @ coef
    residual = original - predicted
    residual_coef = np.linalg.lstsq(a[train], residual[train], rcond=None)[0]
    if not np.allclose(residual_coef, 0, atol=1e-10):
        raise RuntimeError('Training residual trend is not approximately zero')

    d['set'] = np.where(train, 'Training', 'Test')
    d['predicted_B11'] = predicted
    d['residualized_B11'] = residual
    args.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out / 'fig4_5_B11_values.csv', index=False)

    # Retain the old figure's group colors, markers and two-panel layout.
    # Filled markers: training; open markers: test. No age jitter or clipping.
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharex=True, sharey=True)
    groups = [('off', 'ADHD', '#2166ac', 'o'),
              ('ctrl', 'Control', '#b2182b', 's')]
    grid = np.linspace(age.min(), age.max(), 100)
    grid_a = np.c_[np.ones(len(grid)), grid]
    for ax, vals, b, title in zip(
            axes, [original, residual], [coef, residual_coef],
            ['(a) Before residualization', '(b) After residualization']):
        # Test subjects plotted last, so open markers stay visible where possible.
        for mask, filled in [(train, True), (test, False)]:
            for grp, _, color, marker in groups:
                idx = mask & (d.grp.to_numpy() == grp)
                ax.scatter(age[idx], vals[idx], marker=marker, s=34 if filled else 55,
                           facecolors=color if filled else 'none', edgecolors=color,
                           linewidths=0.8 if filled else 1.35,
                           alpha=0.78 if filled else 1, zorder=3 if filled else 4)

        ax.plot(grid, grid_a @ b, '--', color='#333333', lw=1.4, zorder=2)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Age (years)')
        ax.set_xticks(np.arange(int(age.min()), int(age.max()) + 1))
        ax.set_xlim(age.min() - .25, age.max() + .25)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelleft=True)

    lo = min(original.min(), residual.min())
    hi = max(original.max(), residual.max())
    pad = .055 * (hi-lo)
    axes[0].set_ylim(lo-pad, hi+pad)
    axes[0].set_ylabel(r'$B_{11}$ value')

    handles = [Line2D([], [], marker=marker, linestyle='None', color=color,
                      markerfacecolor=color if filled else 'none',
                      markeredgewidth=1.2, markersize=6.5,
                      label=f'{label} ({"training" if filled else "test"})')
               for filled in (True, False) for _, label, color, marker in groups]
    handles.append(Line2D([], [], color='#333333', linestyle='--',
                          label='Training linear trend'))
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False,
               fontsize=10, columnspacing=1.4, handletextpad=.45)
    fig.tight_layout(rect=[0, 0, 1, .85])
    fig.savefig(args.out / 'fig4_5_age_residualization_B11.png', dpi=300, bbox_inches='tight')
    fig.savefig(args.out / 'fig4_5_age_residualization_B11.pdf', bbox_inches='tight')
    print(f'Outer iteration 1: {train.sum()} training / {test.sum()} test')
    print(f'Training regression: B11 = {coef[0]:.9f} + {coef[1]:.9f} * age')
    print(f'Training residual slope: {residual_coef[1]:.3e}')
    print(d.loc[d['sub'].isin([1, 7, 48]),
                ['sub', 'set', 'age', 'B11', 'predicted_B11', 'residualized_B11']]
          .to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print(f'Figure and audit saved to: {args.out}')
    if not args.no_show:
        plt.show()

    plt.close(fig)


if __name__ == '__main__':
    main()
