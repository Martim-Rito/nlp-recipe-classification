"""Command-line entry point of the corrected evaluation (ADDED IN THE REVISION).

    python -m recipe_pipeline.run_experiment --train-csv path/to/train.csv --out results/corrected

The course data is not part of this repository; the file is read from the given path and only
aggregate metrics (no recipe text, no per-recipe predictions) are written to the output folder.
"""
import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from . import evaluate as ev
from .data import load_train, sha256_of
from .models import build_models

PRIMARY_SEED = 42
EXTRA_SEEDS = (43, 44, 45, 46)


def run_seed(X, y, seed, models, verbose=True):
    dev, test = ev.outer_split(y, seed)
    X_dev, y_dev, X_test, y_test = X.iloc[dev], y[dev], X.iloc[test], y[test]
    results, preds = [], {}
    for name, (factory, grid, desc) in models.items():
        t0 = time.time()
        res, pred = ev.select_and_test(name, factory, grid, X_dev, y_dev, X_test, y_test, seed)
        res["description"] = desc
        res["test_acc_ci95"] = ev.bootstrap_ci(y_test, pred, accuracy_score, seed=seed)
        res["test_macro_f1_ci95"] = ev.bootstrap_ci(y_test, pred, lambda a, b: f1_score(a, b, average="macro"), seed=seed)
        results.append(res)
        preds[name] = pred
        if verbose:
            print(f"seed {seed} {name:34s} val {res['cv']['val_acc']:.3f}  test {res['test_acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    best = max(results, key=lambda r: r["cv"]["val_acc"])["name"]
    out = {"seed": seed, "n_dev": int(len(dev)), "n_test": int(len(test)), "best_by_validation": best,
           "models": results}
    labels, cm = ev.confusion(y_test, preds[best])
    out["confusion_best"] = {"labels": labels, "matrix": cm}
    if best != "svm_all_fields_tfidf":
        out["best_vs_svm_baseline_acc_diff_ci95"] = ev.paired_bootstrap_diff(
            y_test, preds[best], preds["svm_all_fields_tfidf"], seed=seed)
    return out, preds, y_test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", default="results/corrected")
    ap.add_argument("--seeds", type=int, nargs="*", default=[PRIMARY_SEED, *EXTRA_SEEDS])
    ap.add_argument("--skip-controls", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    X, y = load_train(args.train_csv)
    models = build_models(PRIMARY_SEED)
    report = {
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
        "data": {"file_sha256": sha256_of(args.train_csv), "n_rows": int(len(y)),
                 "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}},
        "protocol": {"outer_test_fraction": 0.2, "cv_folds": 5, "selection_metric": "mean validation accuracy",
                     "seeds": args.seeds, "bootstrap_resamples": 1000},
        "runs": [],
    }
    for seed in args.seeds:
        mods = build_models(seed)
        out, _, _ = run_seed(X, y, seed, mods)
        report["runs"].append(out)

    if not args.skip_controls:
        dev, _ = ev.outer_split(y, PRIMARY_SEED)
        X_dev, y_dev = X.iloc[dev], y[dev]
        mods = build_models(PRIMARY_SEED)
        ctrl = {"chance_majority_rate": float(pd.Series(y_dev).value_counts(normalize=True).iloc[0])}
        for name in ("svm_all_fields_tfidf", "centroid_sims_gradient_boosting"):
            factory, grid, _ = mods[name]
            params = grid[2] if len(grid) > 2 else grid[0]
            ctrl[f"corrected_{name}_shuffled_labels_val_acc"] = ev.permutation_control(factory, params, X_dev, y_dev, PRIMARY_SEED)
            print("control", name, ctrl[f"corrected_{name}_shuffled_labels_val_acc"], flush=True)
        ctrl["original_protocol_centroid_gradient_boosting_shuffled_labels_val_acc"] = ev.leaky_permutation_control(X_dev, y_dev, PRIMARY_SEED)
        print("control original protocol", ctrl["original_protocol_centroid_gradient_boosting_shuffled_labels_val_acc"], flush=True)
        report["negative_control_shuffled_labels"] = ctrl

    import os
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
