"""Turns results.json into a Markdown summary and figures (ADDED IN THE REVISION).

    python -m recipe_pipeline.report results/corrected/results.json
"""
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHORT = {
    "majority_class": "majority class",
    "svm_description_tfidf": "SVM, description only",
    "svm_all_fields_tfidf": "SVM, all fields (baseline)",
    "svm_all_fields_numeric": "SVM, all fields + numeric",
    "logreg_all_fields_tfidf": "logistic regression, all fields",
    "centroid_sims_logreg": "centroid sims + logreg",
    "centroid_sims_decision_tree": "centroid sims + decision tree",
    "centroid_sims_random_forest": "centroid sims + random forest",
    "centroid_sims_gradient_boosting": "centroid sims + gradient boosting",
}


def load(path):
    return json.load(open(path))


def per_model(report):
    names = [m["name"] for m in report["runs"][0]["models"]]
    out = {}
    for n in names:
        rows = [next(m for m in run["models"] if m["name"] == n) for run in report["runs"]]
        out[n] = rows
    return out


def markdown(report):
    pm = per_model(report)
    seeds = [r["seed"] for r in report["runs"]]
    primary = report["runs"][0]
    L = []
    L.append(f"# Corrected evaluation: results\n\nGenerated from `results.json`. Data file SHA-256: `{report['data']['file_sha256']}`; "
             f"{report['data']['n_rows']} labelled recipes. Environment: {report['environment']}.\n")
    L.append(f"Protocol: stratified internal test set of 20% ({primary['n_test']} recipes) held out; 5-fold stratified cross-validation on the remaining "
             f"{primary['n_dev']} recipes provides the validation scores; models are refitted on those {primary['n_dev']} recipes and scored once on the internal test set. "
             f"Seeds: {seeds}. Seed {seeds[0]} is the primary run (the one with confidence intervals and the confusion matrix).\n")
    L.append(f"## Primary run (seed {seeds[0]})\n")
    L.append("| Model | Train (CV folds) | Validation acc (5-fold) | Validation macro-F1 | Test acc [95% CI] | Test macro-F1 [95% CI] | Chosen params |")
    L.append("|---|---|---|---|---|---|---|")
    for m in primary["models"]:
        c = m["cv"]
        L.append(f"| {SHORT[m['name']]} | {c['train_acc']:.3f} | {c['val_acc']:.3f} ± {c['val_acc_std']:.3f} | {c['val_macro_f1']:.3f} | "
                 f"{m['test_acc']:.3f} [{m['test_acc_ci95'][0]:.3f}, {m['test_acc_ci95'][1]:.3f}] | "
                 f"{m['test_macro_f1']:.3f} [{m['test_macro_f1_ci95'][0]:.3f}, {m['test_macro_f1_ci95'][1]:.3f}] | {m['params'] or '-'} |")
    L.append(f"\nModel with the highest mean validation accuracy (declared before looking at the test scores): **{SHORT[primary['best_by_validation']]}**.\n")
    L.append(f"## Stability over {len(seeds)} outer splits (seeds {seeds})\n")
    L.append("Mean and standard deviation over the outer splits. The splits overlap, so the standard deviations understate the real uncertainty.\n")
    L.append("| Model | Validation acc | Test acc | Test macro-F1 |")
    L.append("|---|---|---|---|")
    for n, rows in pm.items():
        v = [r["cv"]["val_acc"] for r in rows]; t = [r["test_acc"] for r in rows]; f = [r["test_macro_f1"] for r in rows]
        L.append(f"| {SHORT[n]} | {st.mean(v):.3f} ± {st.stdev(v):.3f} | {st.mean(t):.3f} ± {st.stdev(t):.3f} | {st.mean(f):.3f} ± {st.stdev(f):.3f} |")
    L.append("\nBest model by validation accuracy in each run: " + ", ".join(f"seed {r['seed']}: {SHORT[r['best_by_validation']]}" for r in report["runs"]) + ".\n")
    if "negative_control_shuffled_labels" in report:
        c = report["negative_control_shuffled_labels"]
        L.append("## Negative control: shuffled labels\n")
        L.append("With the labels randomly permuted there is nothing to learn, so an honest protocol must score near chance (1/6 = 0.167 for six classes; "
                 f"the majority-class rate is {c['chance_majority_rate']:.3f}).\n")
        L.append("| Protocol | Validation accuracy on shuffled labels |\n|---|---|")
        L.append(f"| Corrected pipeline, SVM all fields | {c['corrected_svm_all_fields_tfidf_shuffled_labels_val_acc']:.3f} |")
        L.append(f"| Corrected pipeline, centroid similarities + gradient boosting | {c['corrected_centroid_sims_gradient_boosting_shuffled_labels_val_acc']:.3f} |")
        L.append(f"| Original protocol (centroids fitted on all rows), gradient boosting | {c['original_protocol_centroid_gradient_boosting_shuffled_labels_val_acc']:.3f} |\n")
    return "\n".join(L) + "\n"


def figures(report, out_dir):
    primary = report["runs"][0]
    pm = per_model(report)
    names = list(pm)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(names))
    val = [st.mean(r["cv"]["val_acc"] for r in pm[n]) for n in names]
    tst = [st.mean(r["test_acc"] for r in pm[n]) for n in names]
    tsd = [st.stdev(r["test_acc"] for r in pm[n]) for n in names]
    ax.barh(y - 0.2, val, 0.4, label="validation (5-fold CV, mean over splits)", color="#4f81bd")
    ax.barh(y + 0.2, tst, 0.4, xerr=tsd, label="internal test (mean ± sd over splits)", color="#9bbb59", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy")
    ax.set_title("Corrected pipeline: validation vs internal test accuracy")
    ax.grid(axis="x", alpha=.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "corrected-model-comparison.png"), dpi=150)
    plt.close(fig)

    best = primary["best_by_validation"]
    labels = [str(x) for x in primary["confusion_best"]["labels"]]
    cm = np.array(primary["confusion_best"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted chef")
    ax.set_ylabel("true chef")
    ax.set_title(f"Internal test set, seed {primary['seed']}\n{SHORT[best]} (n={cm.sum()})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "corrected-confusion-matrix-test.png"), dpi=150)
    plt.close(fig)

    if "negative_control_shuffled_labels" in report:
        c = report["negative_control_shuffled_labels"]
        vals = [c["corrected_svm_all_fields_tfidf_shuffled_labels_val_acc"],
                c["corrected_centroid_sims_gradient_boosting_shuffled_labels_val_acc"],
                c["original_protocol_centroid_gradient_boosting_shuffled_labels_val_acc"]]
        labs = ["corrected\nSVM", "corrected\ncentroids + GB", "original protocol\ncentroids + GB"]
        fig, ax = plt.subplots(figsize=(6.2, 4))
        bars = ax.bar(labs, vals, color=["#4f81bd", "#4f81bd", "#c0504d"])
        ax.axhline(1 / 6, color="gray", ls="--", label="chance for 6 classes (0.167)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center")
        ax.set_ylim(0, 1)
        ax.set_ylabel("validation accuracy, labels shuffled")
        ax.set_title("Negative control: random labels")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "negative-control-shuffled-labels.png"), dpi=150)
        plt.close(fig)


def main():
    path = sys.argv[1]
    report = load(path)
    out_dir = os.path.dirname(os.path.abspath(path))
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(markdown(report))
    img = os.path.join(os.path.dirname(os.path.dirname(out_dir)), "docs", "images")
    os.makedirs(img, exist_ok=True)
    figures(report, img)
    print("wrote results.md and figures to", img)


if __name__ == "__main__":
    main()
