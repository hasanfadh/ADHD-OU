"""Plot every affected feature in outer iteration 1 of the matched pipeline.
Place in ADHD_OU_final and run: python figures/fig_winsorization.py
The training set alone determines the OLS coefficients and 3*IQR bounds.
Both training and test values are included in each boxplot; no raw data needed.
"""
import argparse
import math
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

BASE = Path(__file__).resolve().parent.parent
FAMILIES = {'pupil': 9, 'traditional': 10, 'ou': 14}


def read_splits(path):
    if path.is_file():
        return pd.read_csv(path)

    archive = path.parent.with_suffix('.zip')
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if Path(n).name == path.name]
            if len(names) == 1:
                return pd.read_csv(z.open(names[0]))

    raise FileNotFoundError(path)


def box_stats(values, lo, hi):
    # Boxes: quartiles of all displayed subjects. Whiskers and fliers:
    # use the FIXED training-derived bounds, not a new pooled IQR.
    q1, med, q3 = np.quantile(values, [.25, .5, .75])
    inside = values[(values >= lo) & (values <= hi)]
    if not len(inside) or not lo <= q1 <= q3 <= hi:
        raise ValueError('Cannot draw pooled quartiles within fixed bounds')

    return dict(q1=q1, med=med, q3=q3, whislo=inside.min(),
                whishi=inside.max(), fliers=values[(values < lo) | (values > hi)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, default=BASE/'results/matched_extraction/combined_features.csv')
    p.add_argument('--splits', type=Path, default=BASE/'results/matched_cv/outer_splits.csv')
    p.add_argument('--schema', type=Path, default=BASE/'reference/feature_schema.csv')
    p.add_argument('--out', type=Path, default=BASE/'results/matched_cv/figure_winsorization')
    p.add_argument('--cols', type=int, default=3)
    p.add_argument('--no-show', action='store_true')
    args = p.parse_args()
    if args.cols < 1:
        p.error('--cols must be positive')

    schema = pd.read_csv(args.schema)
    if schema.feature.duplicated().any() or schema.family.value_counts().to_dict() != FAMILIES:
        raise ValueError('Expected 33 unique features in the matched schema')

    names = schema.feature.tolist()
    features = pd.read_csv(args.features)
    splits = read_splits(args.splits)[['sub', 'fold', 'y']]
    if set(features['sub']) != set(splits['sub']):
        raise ValueError('Subject identities differ')

    d = features.merge(splits, on='sub', validate='one_to_one').sort_values('sub')
    if len(d) != 48 or set(d.fold) != {1, 2, 3, 4, 5} or not np.array_equal(d.grp.map({'off': 1, 'ctrl': 0}), d.y):
        raise ValueError('Unexpected matched subjects, folds or labels')

    tr = d.fold.to_numpy() != 1
    if (tr.sum(), (~tr).sum()) != (38, 10):
        raise ValueError('Expected 38 training and 10 test subjects')

    x = d[names].to_numpy(float)
    age = d.age.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(age).all():
        raise ValueError('Nonfinite features or ages')

    # Same operations as nested_cv.preprocess(), before scaling.
    a = np.c_[np.ones(len(age)), age]
    coef = np.linalg.lstsq(a[tr], x[tr], rcond=None)[0]
    r = x - a @ coef
    q1, q3 = np.quantile(r[tr], [.25, .75], axis=0)
    iqr = q3 - q1
    lo, hi = q1 - 3*iqr, q3 + 3*iqr
    w = np.clip(r, lo, hi)
    changed = r != w
    assert np.all((w >= lo) & (w <= hi))
    assert np.array_equal(changed, (r < lo) | (r > hi))
    summary = schema.assign(q1=q1, q3=q3, iqr=iqr, lower_bound=lo,
                            upper_bound=hi, modified_train=changed[tr].sum(0),
                            modified_test=changed[~tr].sum(0), modified_total=changed.sum(0))
    records = []
    for j, f in enumerate(names):
        records.append(pd.DataFrame(dict(sub=d['sub'].to_numpy(), grp=d.grp.to_numpy(),
            fold=d.fold.to_numpy(), set=np.where(tr,'Train','Test'), age=age,
            feature=f, original=x[:,j], predicted=(a@coef)[:,j],
            residualized=r[:,j], winsorized=w[:,j], changed=changed[:,j])))

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out/'winsorization_summary.csv', index=False)
    pd.concat(records, ignore_index=True).to_csv(args.out/'winsorization_values.csv', index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':11, 'pdf.fonttype':42})
    for family in FAMILIES:
        indices = [j for j in range(len(names)) if schema.family.iloc[j] == family and changed[:,j].any()]
        print(f'{family}: {len(indices)} affected features, {changed[:,indices].sum()} modified values')
        if not indices:
            continue

        cols = min(args.cols, len(indices))
        rows = math.ceil(len(indices)/cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.15*cols, 2.65*rows+.35), squeeze=False)
        for ax,j in zip(axes.flat, indices):
            b = ax.bxp([box_stats(r[:,j], lo[j], hi[j]), box_stats(w[:,j], lo[j], hi[j])],
                       positions=[1,2], widths=.48, patch_artist=True, showfliers=True,
                       medianprops={'color':'black'},
                       flierprops={'marker':'o','markersize':3.5,'markerfacecolor':'none','markeredgecolor':'#444444'})
            for patch,color in zip(b['boxes'], ['#A9C5DF','#B8D8C1']):
                patch.set_facecolor(color)

            ax.set_xticks([1,2], ['Before','After'])
            for bound in (lo[j],hi[j]):
                ax.axhline(bound, color='0.45', linestyle='--', linewidth=.8, zorder=0)

            title = names[j]
            if family == 'pupil':
                title = title.replace('pupil_', '').replace('_rate', ' rate').replace('_',' ')
                title = title.capitalize()

            ax.set_title(f'{title} (n = {changed[:,j].sum()})', pad=10)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            fmt=ScalarFormatter(useOffset=False)
            fmt.set_scientific(False)
            ax.yaxis.set_major_formatter(fmt)
            ax.spines[['top','right']].set_visible(False)
            print(f'  {names[j]}: train={changed[tr,j].sum()}, test={changed[~tr,j].sum()}')

        for ax in list(axes.flat)[len(indices):]:
            ax.set_visible(False)

        fig.supxlabel('Dashed lines: training-derived 3 × IQR bounds; n: number of modified values', fontsize=10)
        fig.tight_layout(rect=[0,.035,1,1], h_pad=1.65)
        for ext in ('png','pdf'):
            fig.savefig(args.out/f'fig_winsorization_{family}.{ext}', dpi=300, bbox_inches='tight')

        if args.no_show:
            plt.close(fig)

    print(f'Total: {changed.any(0).sum()} affected features; {changed.sum()} modified values ({changed[tr].sum()} train, {changed[~tr].sum()} test)')
    print('S01 example:')
    print(pd.concat(records, ignore_index=True).query("feature == 'S01' and sub in [1,7,48]")[['sub','set','residualized','winsorized']].to_string(index=False))
    print(f'Saved to {args.out}')
    if not args.no_show:
        plt.show()

if __name__ == '__main__':
    main()
