#!/usr/bin/env python3
"""Audit the matched-fixation CV outputs for internal consistency.

Recomputes every fold metric from the stored per-subject predictions, checks
that the summary means match the per-fold values, confirms the outer folds
equal the frozen reference splits, and re-derives the permutation p-values and
Bonferroni corrections from the run's own null distribution.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
from nested_cv import GROUPS, PROCEDURES, bonferroni


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, default=Path('results/matched_cv'))
    ap.add_argument('--reference', type=Path, default=Path('reference'))
    args = ap.parse_args()
    run = args.run

    info = json.loads((run / 'run_info.json').read_text())
    assert info['status'] == 'complete' and info['analysis'] == 'matched_fixations'
    summary = pd.read_csv(run / 'classification_summary.csv')
    folds = pd.read_csv(run / 'outer_fold_results.csv')
    pred = pd.read_csv(run / 'outer_predictions.csv')
    expected = [(g, p) for g in GROUPS for p in PROCEDURES]
    assert list(zip(summary.group, summary.procedure)) == expected
    assert len(folds) == 120 and len(pred) == 1152

    metrics = ['auroc', 'accuracy', 'sensitivity', 'specificity', 'f1']

    # Recompute each fold metric from the stored per-subject predictions.
    for r in folds.itertuples(index=False):
        q = pred[(pred.group == r.group) & (pred.procedure == r.procedure) & (pred.outer_fold == r.outer_fold)]
        assert len(q) == r.n_test and q['sub'].is_unique
        tn, fp, fn, tp = confusion_matrix(q.y, q.prediction, labels=[0, 1]).ravel()
        recomputed = [roc_auc_score(q.y, q.score), (tp + tn) / len(q), tp / (tp + fn),
                      tn / (tn + fp), 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.]
        np.testing.assert_allclose(recomputed, [getattr(r, c) for c in metrics], rtol=0, atol=1e-12)

    # Summary means must match the per-fold values.
    for r in summary.itertuples(index=False):
        q = folds[(folds.group == r.group) & (folds.procedure == r.procedure)].sort_values('outer_fold')
        assert len(q) == 5
        np.testing.assert_allclose(q[metrics].mean(), [getattr(r, c) for c in metrics], rtol=0, atol=1e-12)
        np.testing.assert_allclose(q.auroc, [getattr(r, f'fold_{i}') for i in range(1, 6)], rtol=0, atol=1e-12)

    # Outer folds must equal the frozen reference splits.
    got = pd.read_csv(run / 'outer_splits.csv')[['sub', 'fold', 'y']].sort_values('sub').reset_index(drop=True)
    ref = pd.read_csv(args.reference / 'outer_splits.csv')[['sub', 'fold', 'y']].sort_values('sub').reset_index(drop=True)
    pd.testing.assert_frame_equal(got, ref, check_dtype=False)
    print('PASS observed metrics, summary means, and frozen outer folds')

    if not (run / 'null_nested.npz').exists():
        print('Observed-only run: no permutation inference.')
        return

    with np.load(run / 'null_nested.npz') as z:
        n = len(z['mean_auroc'])
        null = z['mean_auroc']
        assert 1 <= n <= 999 and null.shape == (n, 6, 4) and np.isfinite(null).all()
        np.testing.assert_array_equal(z['groups'], list(GROUPS))
        np.testing.assert_array_equal(z['procedures'], list(PROCEDURES))

    r = pd.read_csv(run / 'permutation_results.csv')
    assert list(zip(r.group, r.procedure)) == expected
    np.testing.assert_allclose(r.observed, summary.auroc, rtol=0, atol=1e-12)
    observed = r.observed.to_numpy().reshape(6, 4)
    counts = (null >= observed[None] - 1e-12).sum(axis=0).ravel()
    np.testing.assert_array_equal(r.exceedances, counts)
    np.testing.assert_allclose(r.p, (1 + counts) / (n + 1), rtol=0, atol=1e-12)
    joint = r.procedure.eq('JOINT')
    np.testing.assert_allclose(r.loc[joint, 'p_bonferroni_6_groups'], bonferroni(r.loc[joint, 'p']), rtol=0, atol=1e-12)
    assert r.loc[~joint, 'p_bonferroni_6_groups'].isna().all()
    print(f'PASS {n} permutation p-values and six-group Bonferroni correction')

    b24 = run / 'permutation_results_bonferroni24.csv'
    if b24.exists():
        r24 = pd.read_csv(b24)
        np.testing.assert_allclose(r24['p_bonferroni_24_tests'], np.minimum(1.0, 24 * r24['p']), rtol=0, atol=1e-12)
        print('PASS 24-test Bonferroni correction')


if __name__ == '__main__':
    main()
