# ADHD classification using Ornstein-Uhlenbeck features of fixational drift

Final research pipeline for the thesis and manuscript. It classifies ADHD
versus control subjects from eye-tracking data using pupil features,
traditional eye movement features, and Ornstein-Uhlenbeck (OU) features of
fixational drift, under nested cross-validation.

All feature families are extracted from one common set of matched fixation
segments, so the three families are compared on the same fixations.

## Directory layout

- `extract_features.py`: shared extraction library (pupil cleaning, fixation
  handling, SIVP gaze modules, feature formulas). Running it directly also
  regenerates the frozen `results/reference_extraction/` inputs.
- `extract.py`: builds the matched-fixation feature matrix. Writes
  `results/matched_extraction/`.
- `nested_cv.py`: nested 5x4 CV classification, 999 label permutations, and
  Bonferroni correction across the 24 tests (six feature sets by four
  procedures). Writes `results/matched_cv/`, with the adjusted p-values in
  `permutation_results_bonferroni24.csv`.
- `ou_group_analysis.py`: descriptive comparison across OU feature groups
  (manuscript Table 4.26). Writes `results/ou_group_analysis/`.
- `age_analysis.py`: retained-subject age analysis and Welch test
  (Table 4.3). Writes `results/age_analysis/`.
- `verify.py`: audits the matched CV outputs for internal consistency.
- `figures/`: all figure scripts (manuscript Figures 4.1, 4.4 to 4.11, and a
  presentation slide figure).
- `gaze/`: SIVP config, timing windows, gaze helpers, and NSLR-HMM modules.
- `data/`: archived primary input (`combined_features.csv`) and session
  metadata (`sessions_summary.csv`).
- `reference/`: frozen feature schema, gaze and extraction audits, outer
  splits, permuted labels, and provenance.
- `results/reference_extraction/`: frozen fixation selection and pupil
  fixation features. These are a required input to `extract.py`.
- `tools/export_mat_to_csv.py`: optional MATLAB-to-CSV export for provenance.

Run all commands from the root of this folder. Raw session data are not
included; keep them private and check dataset and third-party licensing before
any public release.

## Running the pipeline

Reproduce classification from the existing matched feature matrix:

```
python nested_cv.py
python verify.py
```

Recalculate only the Bonferroni correction of a completed run (no training):

```
python nested_cv.py --correction-only results/matched_cv
```

Regenerate the matched feature matrix from raw CSVs (optional, needs the raw
`session_*.csv` files and the original NSLR environment):

```
python extract_features.py --self-test
python extract.py
```

Supporting analyses and figures:

```
python age_analysis.py
python ou_group_analysis.py
python figures/plot_age.py
python figures/fig4_10_grouped_bar.py
```

The classification scripts refuse a nonempty output directory; use a new
`--output` folder to rerun.

## Methodology

- 48 subjects: 27 off-medication ADHD, 21 control.
- Six feature sets: pupil (9), traditional (10), OU (14), and the three
  pairwise combinations. No feature selection.
- Preprocessing fitted on training data only: OLS age residualization,
  3 IQR winsorization, StandardScaler. Refitted separately in the inner and
  outer loops.
- Nested CV: stratified 5 outer folds, 4 inner folds, seed 71. LR, RBF-SVM,
  KNN, 18 configurations. JOINT selects classifier and hyperparameters in the
  inner loop; per-classifier results are reported alongside.
- Primary statistic: unweighted mean outer-fold AUROC.
- Significance: 999 within-outer-fold label permutations, seed 20261214.
  Bonferroni correction across the 24 tests.

## Final results

OU features reached a mean AUROC up to 0.7857 but did not stay significant
after the 24-test Bonferroni correction. The pupil and OU combination reached
the highest mean AUROC, 0.8217 with RBF-SVM and 0.8137 with KNN, and both
stayed significant after correction. Consult the archived CSVs in
`results/matched_cv/` for full precision.

## Licensing

`gaze/nslr_hmm.py` keeps its original AGPL-3.0 copyright notice. Verify the
upstream license and any publication obligations before public release.
