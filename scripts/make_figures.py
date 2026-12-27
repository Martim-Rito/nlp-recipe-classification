"""Regenerates the two summary figures in docs/images from numbers logged in the original runs.

Added in the portfolio version. The numbers are copied from outputs stored in the original
notebooks (embedding fine-tuning table in notebook 03, validation accuracies in notebooks 03 and 06)
and from `scripts/leakage_check.py`; nothing is recomputed here.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images")

# (sample_size, epochs, freeze, validation accuracy) for multilingual-e5-base, notebook 03 results table.
E5 = [
    (300, 2, False, .648333), (600, 2, False, .646667), (300, 3, False, .641667), (150, 3, False, .640000),
    (200, 1, False, .635000), (450, 2, False, .631667), (150, 3, True, .630000), (150, 2, True, .630000),
    (150, 2, False, .628333), (300, 1, False, .628333), (150, 1, True, .628333), (200, 3, False, .626667),
    (250, 2, False, .626667), (150, 1, False, .626667), (200, 2, False, .626667), (250, 3, False, .626667),
    (25, 2, True, .625000), (50, 3, True, .625000), (25, 3, False, .625000), (50, 2, True, .625000),
    (25, 3, True, .625000), (100, 2, False, .623333), (100, 1, True, .623333), (25, 2, False, .621667),
    (100, 2, True, .620000), (100, 1, False, .620000), (50, 2, False, .618333), (250, 1, False, .618333),
    (50, 3, False, .616667), (50, 1, True, .615000), (25, 1, True, .615000), (25, 1, False, .613333),
    (100, 3, True, .613333), (50, 1, False, .611667), (100, 3, False, .606667),
]
NO_FT_E5, NO_FT_MINILM = 0.608, 0.520   # two attributes, no fine-tuning, notebook 03


def finetuning():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for epochs, marker in ((1, "o"), (2, "s"), (3, "^")):
        pts = sorted((s, a) for s, e, f, a in E5 if e == epochs and not f)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, label=f"fine-tuned, {epochs} epoch(s)")
    ax.axhline(NO_FT_E5, color="gray", ls="--", label="e5 without fine-tuning")
    ax.set_xlabel("positive/negative pairs per chef (sample_size)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("multilingual-e5-base, chef-centroid classifier on title + description\n(20% validation split, runs with freeze=False)")
    ax.set_ylim(0.55, 0.70)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "embedding-finetuning-validation.png"), dpi=150)


def protocols():
    labels = ["P1 as submitted\n(features use all labels)", "P2 test-time-like", "P3 leakage-free"]
    vals = [0.942, 0.882, 0.908]   # scripts/leakage_check.py on the course train.csv, 20% validation split
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, vals, color=["#c0504d", "#9bbb59", "#4f81bd"])
    ax.axhline(0.252, color="gray", ls="--", label="majority class (0.252)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("validation accuracy")
    ax.set_title("Same features and split, different leakage protocols\n(HistGradientBoosting stand-in for XGBoost)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "leakage-protocols.png"), dpi=150)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    finetuning()
    protocols()
