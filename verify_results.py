#!/usr/bin/env python3
"""Compare a reproduced primary run with the frozen reference results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from nested_cv import GROUPS, PROCEDURES, adjust_primary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('results/reproduced'))
    p.add_argument('--reference', type=Path, default=Path('results/reference_run'))
    args = p.parse_args()
    run, ref = args.run, args.reference
    for name in ('classification_summary', 'outer_fold_results', 'inner_search',
                 'inner_splits', 'outer_predictions', 'outer_splits', 'descriptive_deltas'):
        pd.testing.assert_frame_equal(pd.read_csv(run / f'{name}.csv'),
            pd.read_csv(ref / f'{name}.csv'), check_dtype=False, rtol=1e-8, atol=1e-10)
        print(f'PASS {name}')
    if not (run / 'null_nested.npz').exists():
        print('Observed-only run: permutation results not verified.')
        return
    with np.load(run / 'null_nested.npz') as a, np.load(ref / 'null_nested.npz') as b:
        n = len(a['mean_auroc'])
        assert 1 <= n <= 999
        for key in ('groups', 'procedures'):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_allclose(a['mean_auroc'], b['mean_auroc'][:n], rtol=0, atol=1e-12)
        null = a['mean_auroc']
        print(f'PASS first {n} null AUROC iterations')
    pd.testing.assert_frame_equal(pd.read_csv(run/'permuted_labels.csv'),
        pd.read_csv(ref/'permuted_labels.csv').iloc[:n], check_dtype=False)
    r = pd.read_csv(run/'permutation_results.csv')
    observed = r.observed.to_numpy().reshape(null.shape[1:])
    counts = (null >= observed[None] - 1e-12).sum(axis=0).ravel()
    np.testing.assert_array_equal(r.exceedances, counts)
    np.testing.assert_allclose(r.p, (1+counts)/(n+1), rtol=0, atol=1e-12)
    joint = r.procedure.eq('JOINT')
    assert list(zip(r.group, r.procedure)) == [(g, p) for g in GROUPS for p in PROCEDURES]
    assert joint.sum() == 6
    # Independent check of the Bonferroni formula; secondary p-values stay unadjusted.
    np.testing.assert_allclose(r.loc[joint,'p_bonferroni_6_groups'], np.minimum(1.0, 6*r.loc[joint,'p']), rtol=0, atol=1e-12)
    assert r.loc[~joint,'p_bonferroni_6_groups'].isna().all()
    assert 'p_holm_6_groups' not in r.columns
    if n == 999:
        reference_results = pd.read_csv(ref/'permutation_results.csv')
        # Legacy frozen reference stores Holm; retain and compare every raw result,
        # replacing only the adjustment column in memory for the comparison.
        if 'p_bonferroni_6_groups' not in reference_results.columns:
            reference_results = adjust_primary(reference_results)
        pd.testing.assert_frame_equal(r, reference_results,
            check_dtype=False, rtol=1e-8, atol=1e-10)
        print('PASS complete primary permutation results and Bonferroni correction')
    else:
        print('PASS p-values for this partial run; full 999-permutation p-values not reproduced.')

if __name__ == '__main__':
    main()
