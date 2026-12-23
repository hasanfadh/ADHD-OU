# ADHD classification using Ornstein–Uhlenbeck features of fixational drift

Frozen primary research pipeline for thesis and manuscript. This is a cleanup of the validated fixation-based nested CV experiment, not a new experiment.

## Directory layout

- `extract_features.py`: original fixation-based pupil extraction and gaze feature regeneration/verification, with updated file paths.
- `nested_cv.py`: primary classification and 999 label permutations.
- `verify_results.py`: comparison of reproduced outputs against frozen primary results.
- `gaze/`: original SIVP config, timing, gaze helpers and NSLR-HMM modules, unchanged.
- `data/combined_features.csv`: exact archived primary input (48 subjects, 33 predictors, 5 metadata columns).
- `data/sessions_summary.csv`: original export metadata (all recorded sessions; extraction selects the original cohort).
- `reference/`: frozen feature schema, gaze feature and extraction audit references, C3 audit counts, outer splits, permuted labels and provenance. No old statistical screening results or old classifier scores.
- `results/reference_run/`: unchanged archived final nested CV output, including original run_info, all 999 null AUROCs and Bonferroni results.
- `results/reference_extraction/`: unchanged archived final extraction output, including fixation-level pupil features and selection audit.
- `tools/export_mat_to_csv.py`: optional original MATLAB export script, unchanged; not needed for already exported session CSV files.

Run all commands from the root of this folder. The scripts refuse nonempty output directories. Raw data are not included. Keep data private and check dataset permissions and third-party licensing before any public release.

## 1. Reproduce classification from the existing feature matrix

Prefer the same working Python environment as the original primary run. Original recorded versions: Python 3.13.12 (Windows/Anaconda), NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.7.0. The requirements file records these known versions; the exact threadpoolctl, SciPy and NSLR versions were not recorded.

```powershell
python nested_cv.py --permutations 0 --output results/observed_check
python verify_results.py --run results/observed_check
```

Full experiment:

```powershell
python nested_cv.py
python verify_results.py
```

Default: 999 permutations, up to four workers, new output `results/reproduced`. Use `--jobs 1` for a serial run. The frozen result folder is never overwritten by default. If a run is interrupted, use a new output directory; automatic resume is not implemented. Use `pip install -r requirements.txt` only if setting up a compatible new environment; no need to change the working environment unnecessarily.

## 2. Regenerate the feature matrix from raw CSVs (optional)

Use the existing NSLR-enabled Python environment from SIVP. Put the raw `session_*.csv` files in `session/`, or use `--csv-dir` to point to the existing directory. Original `sessions_summary.csv` is included. For a new environment see `requirements-extraction.txt` (NSLR installation may require its original installation/build procedure).

```powershell
python extract_features.py --self-test
python extract_features.py --subjects 3 41 --output results/extraction_check
python extract_features.py
python nested_cv.py --input results/extracted/combined_features.csv --output results/reproduced_from_raw
python verify_results.py --run results/reproduced_from_raw
```

The extraction code retains the original 500-ms end-aligned delay windows, NSLR-HMM fixation identification (minimum 50 samples), 10 traditional and 14 OU feature definitions. Pupil cleaning is C3 (positive finite values, unscaled MAD multiplier 16, maximum speed interval 200 ms, gap >75 and <2000 ms padded 50 ms). Pupil features use >=80% valid samples and consecutive pairs, with median aggregation over eligible fixations. Pupil eligibility does not exclude fixations from gaze aggregation. The code regenerates gaze features and verifies against the frozen gaze features and audit counts; it deliberately merges the archived gaze feature values after verification to retain exact numerical compatibility with the primary run. It is a reproduction pipeline for this cohort, not a general new-dataset extraction API. No archived per-fixation timestamps from SIVP exist for independently confirming original interval identity. Full raw dataset and NSLR are not present in the packaging environment; full raw extraction was not rerun here.

If starting with the original MAT file rather than CSVs, `tools/export_mat_to_csv.py` is provided for provenance; it requires the original `mat73_reader` dependency and `Pupil_dataset.mat`, exports into `rojas_export/sessions`, and has not been retested here. Its source is copied verbatim.

## 3. Fixed classification methodology

- Six feature sets: pupil, traditional, OU, pupil+traditional, pupil+OU, traditional+OU. All features in each family are retained.
- Train-only OLS age residualization (intercept + age), 3 IQR winsorization, StandardScaler, independently fitted in inner and outer CV.
- Original stratified outer 5-fold, inner stratified 4-fold, seed 71; LR, RBF-SVM, KNN, 18 configurations. No screening or feature subset selection.
- JOINT selects classifier and hyperparameters in inner CV; separate per-classifier estimates are secondary. Primary statistic is unweighted mean outer-fold AUROC. Native model decision thresholds for secondary metrics.
- 999 archived subject-level label permutations within outer folds, RNG seed 20261214. Inner splits and model selection recomputed for every draw. Bonferroni correction across six JOINT tests. P-values test performance against the permutation null, not superiority between groups. Assumes label exchangeability within outer folds, not an age-conditional test. No independent external validation; exploratory choices used this cohort previously.

## 4. Frozen primary results

| Family | JOINT AUROC | Permutation p | Holm p |
|---|---:|---:|---:|
| Pupil | 0.5373 | 0.372 | 0.372 |
| Traditional | 0.6287 | 0.116 | 0.333 |
| OU | 0.8120 | 0.003 | 0.018 |
| Pupil + Traditional | 0.6883 | 0.049 | 0.196 |
| Pupil + OU | 0.8020 | 0.005 | 0.025 |
| Traditional + OU | 0.6403 | 0.111 | 0.333 |

Consult the archived CSVs for full precision. No new statistical conclusions are introduced by this cleanup. Previous delay-based pupil, non-nested, exhaustive search, Vimalajeewa and supplementary statistical experiments are intentionally not packaged. Retain their original archives separately for research transparency.

## 5. Verification of this cleanup

The updated scripts preserve core numerical functions. The package was tested with Python in the packaging environment (NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0): extraction synthetic tests passed, all 24 observed classification summaries, 120 outer-fold results, inner search, inner/outer splits, predictions and descriptive deltas matched the reference within numerical tolerance. The first two permutations matched all 24 AUROCs exactly. Full 999 permutations were not rerun during packaging. Archived 999-permutation output is retained unchanged. `verify_results.py` can compare a fresh run with it. Original source hashes are in `reference/provenance.json`.

The NSLR-HMM source retains its original AGPL-3.0 copyright notice. The supplied source ZIP did not include the referenced LICENSE file; verify the upstream license and any publication/distribution obligations before public release. No upstream license file is fabricated here.


# Bonferroni update

Replace `nested_cv.py` and `verify_results.py` in the existing ADHD_OU_final project with the files supplied here. Keep `results/reference_run/` and `results/reproduced/` unchanged as historical archives.

From the project root, to recalculate only the correction using an existing complete run (no model training or permutation rerun):

```bash
python nested_cv.py --correction-only results/reproduced --output results/bonferroni
python verify_results.py --run results/bonferroni
```

If the completed run is only available in `results/reference_run`, use that as `--correction-only` instead. The source must be a directory containing the completed 999-permutation run; extract a ZIP first. The output must be new or empty. The bundled `results/bonferroni/` already contains the recalculated output; use a different output folder if you want to repeat the calculation with that folder already present.

The default full-run path also now applies Bonferroni instead of Holm. The `p_bonferroni_6_groups` column contains min(1, 6*p) for JOINT rows only; LR/SVM/KNN p-values remain unadjusted exploratory results. The revised verifier supports the original Holm reference archive by recalculating its correction column in memory, without modifying it.

The bundled output was generated using the user's reproduced.zip, whose 11 numerical/result files were confirmed byte-identical to the frozen reference archive before the correction. All ten unaffected result files remain byte-identical. Raw permutation statistics were verified numerically against the original results; CSV reserialization may affect textual floating-point formatting. run_info.json retains the original training run metadata and separately records correction-only provenance. No new model training or permutation iterations were performed for this update. See verification.txt.
