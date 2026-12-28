from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description='Figure 4.9: permutation null distributions for Pupil + OU with RBF-SVM and KNN')
parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent.parent / 'results' / 'matched_cv')
parser.add_argument('--out', type=Path, default=None)
args = parser.parse_args()
BASE = args.results
OUT = args.out if args.out is not None else BASE / 'figure_4_9'
OUT.mkdir(parents=True, exist_ok=True)

NULL = pd.read_csv(BASE / 'null_auroc.csv')
PERM = pd.read_csv(BASE / 'permutation_results_bonferroni24.csv')

PANELS = [
    {
        'group': 'pupil_ou',
        'procedure': 'SVM',
        'null_col': 'pupil_ou__SVM',
        'title': 'Pupil + OU features (RBF-SVM)',
        'panel': '(a)'
    },
    {
        'group': 'pupil_ou',
        'procedure': 'KNN',
        'null_col': 'pupil_ou__KNN',
        'title': 'Pupil + OU features (KNN)',
        'panel': '(b)'
    },
]

summary_rows = []
for spec in PANELS:
    row = PERM[(PERM['group'] == spec['group']) & (PERM['procedure'] == spec['procedure'])].iloc[0]
    vals = NULL[spec['null_col']].astype(float)
    assert len(vals) == 999 and np.isfinite(vals).all()
    exceedances = int(np.sum(vals >= row['observed'] - 1e-12))
    assert exceedances == int(row['exceedances'])
    assert np.isclose(vals.mean(), row['null_mean'])
    assert np.isclose(np.quantile(vals, .95), row['null_p95'])
    assert np.isclose((exceedances + 1) / (len(vals) + 1), row['p'])
    assert np.isclose(min(24 * row['p'], 1), row['p_bonferroni_24_tests'])
    summary_rows.append({
        'panel': spec['panel'],
        'feature_set': spec['group'],
        'procedure': spec['procedure'],
        'observed_mean_auroc': row['observed'],
        'null_mean_auroc': row['null_mean'],
        'null_p95': row['null_p95'],
        'exceedances': int(row['exceedances']),
        'p_value': row['p'],
        'adjusted_p_value_24_tests': row['p_bonferroni_24_tests'],
        'n_permutations': int(vals.shape[0]),
    })
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / 'fig4_9_summary_2panels.csv', index=False)

# figure
plt.rcParams.update({'pdf.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
# common bins over [0,1]
bins = np.linspace(0, 1, 31)

for ax, spec in zip(axes, PANELS):
    row = PERM[(PERM['group'] == spec['group']) & (PERM['procedure'] == spec['procedure'])].iloc[0]
    vals = NULL[spec['null_col']].astype(float)
    ax.hist(vals, bins=bins, edgecolor='black', linewidth=0.6, alpha=0.8)
    ax.axvline(row['null_mean'], color='#333333', linestyle='--', linewidth=1.5, label='Null mean')
    ax.axvline(row['null_p95'], color='#555555', linestyle=':', linewidth=2.0, label='95th percentile')
    ax.axvline(row['observed'], color='#b2182b', linewidth=2.0, label='Observed mean AUROC')
    ax.set_xlim(0, 1)
    ax.set_xlabel('Mean outer-fold AUROC')
    ax.set_title(f"{spec['panel']} {spec['title']}", fontsize=11)
    txt = (
        f"Observed = {row['observed']:.4f}\n"
        f"Null mean = {row['null_mean']:.4f}\n"
        f"p = {row['p']:.3f}\n"
        f"Adj. p = {row['p_bonferroni_24_tests']:.3f}"
    )
    ax.text(0.025, 0.98, txt, transform=ax.transAxes, ha='left', va='top',
            fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='gray'))
    ax.grid(axis='y', alpha=0.25)

axes[0].set_ylabel('Frequency')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1))

png = OUT / 'fig4_9_permutation_null_distribution_2panels.png'
pdf = OUT / 'fig4_9_permutation_null_distribution_2panels.pdf'
fig.savefig(png, dpi=300, bbox_inches='tight')
fig.savefig(pdf, bbox_inches='tight')
print('Saved:', png)
print('Saved:', pdf)
print('Saved:', OUT / 'fig4_9_summary_2panels.csv')
