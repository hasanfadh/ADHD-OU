"""Figure 4.10: grouped bar chart of mean outer-fold AUROC for the matched analysis.
Place this script in the ADHD_OU_final project root, then run it.
Optional: --results PATH --out PATH
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GROUPS = [('pupil', 'Pupil'), ('traditional', 'Traditional'), ('ou', 'OU'),
          ('pupil_traditional', 'Pupil + Traditional'), ('pupil_ou', 'Pupil + OU'),
          ('traditional_ou', 'Traditional + OU')]
PROCEDURES = [('LR', 'LR'), ('SVM', 'RBF-SVM'), ('KNN', 'KNN'), ('JOINT', 'JOINT')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent.parent / 'results' / 'matched_cv')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.results / 'figure_4_10'
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.results / 'classification_summary.csv').set_index(['group', 'procedure'])
    perm = pd.read_csv(args.results / 'permutation_results_bonferroni24.csv').set_index(['group', 'procedure'])
    folds = pd.read_csv(args.results / 'outer_fold_results.csv')
    if len(summary) != 24 or len(perm) != 24 or len(folds) != 120:
        raise ValueError('Expected 24 results and 120 outer-fold records.')

    rows = []
    for group, label in GROUPS:
        for procedure, title in PROCEDURES:
            r = summary.loc[group, procedure]
            vals = folds.loc[(folds.group == group) & (folds.procedure == procedure)].sort_values('outer_fold')
            if vals.outer_fold.tolist() != [1,2,3,4,5]:
                raise ValueError(f'Unexpected outer folds for {group}, {procedure}')

            values = vals.auroc.to_numpy(float)
            np.testing.assert_allclose(values, [r[f'fold_{i}'] for i in range(1,6)])
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)], [r.auroc, r.fold_sd])
            p = perm.loc[group, procedure]
            np.testing.assert_allclose(p.observed, r.auroc)
            np.testing.assert_allclose(p.p_bonferroni_24_tests, min(24*p.p,1))
            rows.append(dict(feature_set=label, procedure=title, mean_auroc=r.auroc,
                             fold_sd=r.fold_sd, adjusted_p=p.p_bonferroni_24_tests,
                             **{f'fold_{i+1}': v for i,v in enumerate(values)}))

    data = pd.DataFrame(rows)
    data.to_csv(out / 'fig4_10_values.csv', index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42})
    fig, ax = plt.subplots(figsize=(11.4, 5.1))
    colors = ['#56B4E9', '#E69F00', '#009E73', '#A69BC8', '#0072B2', '#CC79A7']
    centers = np.arange(len(PROCEDURES)) * 1.43
    width = .185
    for j, ((_, label), color) in enumerate(zip(GROUPS, colors)):
        g = data[data.feature_set == label].set_index('procedure').loc[[t for _,t in PROCEDURES]]
        xs = centers + (j-2.5)*width
        bars = ax.bar(xs, g.mean_auroc, width=width*.91, label=label,
                      color=color, edgecolor='#333333', linewidth=.4, zorder=3)
        for bar, (_, r) in zip(bars, g.iterrows()):
            star = '*' if r.adjusted_p < .05 else ''
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.014,
                    f'{r.mean_auroc:.3f}{star}', ha='center', va='bottom', fontsize=7.6)

    ax.axhline(.5, color='#555555', linestyle='--', linewidth=1.0, zorder=4)
    ax.set_xticks(centers, [t for _,t in PROCEDURES])
    ax.set_xlabel('Classification procedure', labelpad=8)
    ax.set_ylabel('Mean outer-fold AUROC')
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.set_xlim(centers[0]-.68, centers[-1]+.68)
    ax.grid(axis='y', color='#dedede', linewidth=.65, zorder=0)
    ax.spines[['top','right']].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()

    # Matplotlib fills legends column-wise; reorder for two rows in feature order.
    order = [0,3,1,4,2,5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               ncol=3, loc='upper center', bbox_to_anchor=(.52,.99), frameon=False,
               columnspacing=2.2, handlelength=1.7)
    fig.text(.5, .028, 'Dashed line: AUROC = 0.5;  * Adjusted p < 0.05 (Bonferroni correction)',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.085,right=.985,top=.83,bottom=.18)
    fig.savefig(out / 'fig4_10_grouped_bar.png', dpi=300, bbox_inches='tight', pad_inches=.12)
    fig.savefig(out / 'fig4_10_grouped_bar.pdf', bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    print(f'PASS: all 24 mean AUROCs, fold SDs, and adjusted p-values verified. Files saved to {out}')

if __name__ == '__main__':
    main()
