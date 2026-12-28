#!/usr/bin/env python3
"""Bonferroni correction for the permutation test results.

The permutation test produces one p-value per feature set and procedure. This
script applies the Bonferroni correction by multiplying each p-value by the
number of tests and capping the result at 1. With six feature sets and four
procedures, there are 24 tests in total.

It reads permutation_results.csv from a completed run and writes a copy with
the adjusted p-values added as the p_bonferroni_24_tests column.
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, default=Path('results/matched_cv'),
                    help='Run directory containing permutation_results.csv')
    ap.add_argument('--output', type=Path, default=None,
                    help='Output CSV (default: <run>/permutation_results_bonferroni24.csv)')
    args = ap.parse_args()

    results = pd.read_csv(args.run / 'permutation_results.csv')
    n_tests = len(results)
    if n_tests != 24:
        raise ValueError(f'Expected 24 tests (6 feature sets x 4 procedures), found {n_tests}')

    results['p_bonferroni_24_tests'] = (n_tests * results['p']).clip(upper=1.0)

    output = args.output or args.run / 'permutation_results_bonferroni24.csv'
    results.to_csv(output, index=False)

    significant = results[results['p_bonferroni_24_tests'] < 0.05]
    print(results[['group', 'procedure', 'p', 'p_bonferroni_24_tests']].to_string(index=False))
    print(f'\nSignificant after correction (p < 0.05): {len(significant)}')
    if not significant.empty:
        print(significant[['group', 'procedure', 'p_bonferroni_24_tests']].to_string(index=False))

    print(f'Output: {output}')


if __name__ == '__main__':
    main()
