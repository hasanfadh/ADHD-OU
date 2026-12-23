#!/usr/bin/env python3
"""Supplementary descriptive analysis of Table 3.4 OU feature groups.

Place this file beside nested_cv_matched.py in ADHD_OU_final and run:
    python ou_group_analysis.py

Uses the original audited matched-fixation inputs, nested CV functions,
model grid, scoring, preprocessing, and deterministic selection.
No permutation tests. No feature selection. Original results are read only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

DRIFT = ["B00", "B01", "B10", "B11"]
DRIFT_SE = ["sB00", "sB01", "sB10", "sB11"]
DIFFUSION = ["S00", "S01", "S11"]
DIFFUSION_SE = ["sS00", "sS01", "sS11"]
GROUPS = {
    "drift_parameters": DRIFT,
    "drift_standard_errors": DRIFT_SE,
    "diffusion_covariance_parameters": DIFFUSION,
    "diffusion_standard_errors": DIFFUSION_SE,
    "all_parameter_estimates": DRIFT + DIFFUSION,
    "all_standard_errors": DRIFT_SE + DIFFUSION_SE,
    "all_ou_features": DRIFT + DRIFT_SE + DIFFUSION + DIFFUSION_SE,
}
METRICS = ["accuracy", "sensitivity", "specificity", "f1"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_original(root):
    path = root / "nested_cv_matched.py"
    spec = importlib.util.spec_from_file_location("nested_cv_matched", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_frames(actual, expected, keys, atol=1e-10):
    """Compare row identities, text fields, and numerical values."""
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False, check_exact=False, atol=atol, rtol=0,
    )


def audit_against_main(archive, folds, inner_splits, fold_results, predictions):
    # Compare actual generated splits, not only the random seed.
    compare_frames(folds, pd.read_csv(archive / "outer_splits.csv"), ["sub"])
    compare_frames(
        inner_splits, pd.read_csv(archive / "inner_splits.csv"),
        ["outer_fold", "inner_fold", "role", "sub"],
    )
    # The all-OU baseline must reproduce the previously reported experiment.
    original_folds = pd.read_csv(archive / "outer_fold_results.csv")
    actual = fold_results.loc[fold_results.group.eq("all_ou_features")].copy()
    actual["group"] = "ou"
    expected = original_folds.loc[original_folds.group.eq("ou")]
    compare_frames(actual, expected, ["procedure", "outer_fold"])

    original_predictions = pd.read_csv(archive / "outer_predictions.csv")
    actual = predictions.loc[predictions.group.eq("all_ou_features")].copy()
    actual["group"] = "ou"
    expected = original_predictions.loc[original_predictions.group.eq("ou")]
    compare_frames(actual, expected, ["procedure", "outer_fold", "sub"], atol=1e-8)


def summarize(obs, st, fold_results, predictions, procedures):
    rows = []
    for i, group in enumerate(GROUPS):
        for j, procedure in enumerate(procedures):
            f = fold_results[(fold_results.group == group) &
                             (fold_results.procedure == procedure)].sort_values("outer_fold")
            p = predictions[(predictions.group == group) &
                            (predictions.procedure == procedure)]
            if len(f) != 5 or len(p) != 48 or not p["sub"].is_unique:
                raise ValueError("Unexpected OOF coverage")
            for k in range(1, 6):
                q = p[p.outer_fold == k]
                np.testing.assert_allclose(roc_auc_score(q.y, q.score),
                                           obs[i, j, k-1], rtol=0, atol=1e-12)
            rows.append({
                "group": group, "procedure": procedure,
                "n_features": len(st["features"][group]),
                "features": ";".join(st["features"][group]),
                "auroc": obs[i, j].mean(),
                "fold_sd": obs[i, j].std(ddof=1),
                **{m: f[m].mean() for m in METRICS},
                "selected_models": ";".join(f.model),
                **{f"fold_{k+1}": v for k, v in enumerate(obs[i, j])},
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path,
                    default=Path(__file__).resolve().parent,
                    help="Folder containing nested_cv_matched.py and the archived inputs")
    ap.add_argument("--output", type=Path, default=None,
                    help="New empty output directory (default: results/ou_group_analysis)")
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = (args.output or root / "results" / "ou_group_analysis").resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(f"Output must be a new or empty directory: {out}")

    start = time.monotonic()
    # The original loader uses a few root-relative audit paths internally.
    os.chdir(root)
    original = import_original(root)
    input_path = root / "results" / "matched_extraction" / "combined_features.csv"
    reference = root / "reference"
    archive = root / "results" / "matched_cv"

    # Run the original input verification before redefining its group map.
    # permutations=0 means no label shuffles are generated or evaluated.
    load_args = argparse.Namespace(input=str(input_path),
                                   reference=str(reference), permutations=0)
    with threadpool_limits(limits=1):
        st, y, folds, _, _ = original.load(load_args)

    schema = pd.read_csv(reference / "feature_schema.csv")
    names = list(schema.feature)
    original_ou = st["features"]["ou"]
    features = {g: [name for name in names if name in cols]
                for g, cols in GROUPS.items()}
    for g, cols in GROUPS.items():
        if set(features[g]) != set(cols) or len(features[g]) != len(cols):
            raise ValueError(f"Missing or duplicate predictors for {g}")
    if features["all_ou_features"] != original_ou:
        raise ValueError("All OU group must match original feature order")

    # Keep all 33 original predictor columns and training-only transforms;
    # select the fixed feature group only when fitting each classifier.
    st["features"] = features
    st["cols"] = [np.array([names.index(n) for n in cols])
                  for cols in features.values()]
    original.GROUPS = GROUPS
    original.init(st)
    print("PASS: audited matched-fixation data, 48 subjects, original outer folds.")
    print("Running observed 5x4 nested CV for seven OU groups; no permutations.", flush=True)
    obs, raw = original.evaluate(y, details=True)
    inner_search, inner_splits, fold_results, predictions = map(pd.DataFrame, raw)
    summary = summarize(obs, st, fold_results, predictions, original.PROCEDURES)
    audit_against_main(archive, folds, inner_splits, fold_results, predictions)

    main_summary = pd.read_csv(archive / "classification_summary.csv")
    full = summary.loc[summary.group.eq("all_ou_features")].copy()
    full["group"] = "ou"
    compare_frames(full, main_summary.loc[main_summary.group.eq("ou")],
                   ["procedure"])
    print("PASS: inner/outer splits and all-OU models, predictions, scores and metrics match the main experiment.")

    # Descriptive differences only; no statistical hypothesis tests.
    delta_rows = []
    for baseline, comparison in [
        ("all_parameter_estimates", "all_standard_errors"),
        ("all_parameter_estimates", "all_ou_features"),
        ("all_standard_errors", "all_ou_features"),
    ]:
        a, b = list(GROUPS).index(baseline), list(GROUPS).index(comparison)
        for j, procedure in enumerate(original.PROCEDURES):
            diff = obs[b, j] - obs[a, j]
            delta_rows.append({
                "baseline": baseline, "comparison": comparison, "procedure": procedure,
                "baseline_auroc": obs[a, j].mean(),
                "comparison_auroc": obs[b, j].mean(),
                "delta_auroc": diff.mean(),
                **{f"fold_{k+1}_delta": v for k, v in enumerate(diff)},
            })
    means = summary.pivot(index="group", columns="procedure", values="auroc")
    means = means.reindex(index=list(GROUPS), columns=original.PROCEDURES)

    # Save in a separate directory only after all audits pass.
    out.mkdir(parents=True, exist_ok=True)
    for name, df in {
        "outer_splits": folds, "inner_splits": inner_splits,
        "inner_search": inner_search, "outer_fold_results": fold_results,
        "outer_predictions": predictions, "classification_summary": summary,
        "descriptive_deltas": pd.DataFrame(delta_rows),
    }.items():
        df.to_csv(out / f"{name}.csv", index=False)
    means.to_csv(out / "mean_auroc.csv")
    info = {
        "status": "complete", "analysis": "supplementary_ou_feature_groups",
        "subjects": len(y), "feature_groups": features,
        "procedures": list(original.PROCEDURES), "grids": original.GRID,
        "outer_cv": "original stratified 5-fold, seed 71",
        "inner_cv": "original stratified 4-fold, seed 71",
        "preprocessing": "original train-only age OLS, 3 IQR winsorization, StandardScaler",
        "feature_selection": False, "permutations": 0,
        "selection": "original maximum mean inner AUROC with deterministic tie rule",
        "metrics": "unweighted mean outer-fold metrics; sample SD for AUROC",
        "validation": "all original inner and outer splits; all OU folds, "
                      "predictions, scores and summary match archived main results",
        "input_sha256": sha256(input_path),
        "schema_sha256": sha256(reference / "feature_schema.csv"),
        "original_script_sha256": sha256(root / "nested_cv_matched.py"),
        "script_sha256": sha256(Path(__file__).resolve()),
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "elapsed_seconds": time.monotonic() - start,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("\nMEAN OUTER AUROC (descriptive)\n" + means.to_string(float_format=lambda a: f"{a:.4f}"))
    print(f"\nSaved results to: {out}")


if __name__ == "__main__":
    main()
