"""Leakage check for the TF-IDF chef-centroid features used in this project.

Added in the portfolio version; it is not part of the original submission.

The original pipeline fits TF-IDF vectorizers and per-chef centroids on ALL labelled
recipes and then adds, for each recipe, its cosine similarity to every chef centroid.
A recipe is therefore compared with a centroid that already contains itself, and a later
train/validation split of those features overestimates accuracy.

This script recomputes comparable features under three protocols and evaluates a
gradient-boosting classifier (scikit-learn's HistGradientBoostingClassifier, used as a
stand-in for XGBoost) on the same 80/20 split:

  P1  as submitted     : features from all labelled rows, then split
  P2  test-time-like   : training rows keep self-included features, validation rows are
                         scored against centroids fitted on the training rows only
  P3  leakage-free     : training features are computed out-of-fold, validation rows are
                         scored against centroids fitted on the training rows only
  REF linear SVM       : TF-IDF of the four text fields fitted on the training rows only

The embedding features of the original dataset are random noise (see the README), so they
are left out here. The dataset itself is NOT part of this repository: pass the path to the
course file `train.csv` (semicolon separated).

Usage:  python scripts/leakage_check.py path/to/train.csv
"""
import argparse
import ast
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize

FIELDS = {
    "tags_t": {},
    "ingr_t": {},
    "desc_t": {},
    "steps_t": {"ngram_range": (2, 2), "min_df": 5, "max_df": 0.6},
}
NUMERIC = ["n_steps", "desc_words", "has_amp", "date", "n_ingredients"]


def _parse_list(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return []


def _norm(t):
    return re.sub(r"\s+", " ", t.lower().strip()).strip(",;.:!")


def _tokenize(text):
    return [t.replace(" ", "") for t in re.findall(r"\d+\s*/\s*\d+ | & | \b\w+\b", text.lower())]


def prepare(df):
    """Build the text and numeric columns used by the feature functions."""
    df = df.copy()
    for src, dst, dedupe in (("tags", "tags_t", True), ("ingredients", "ingr_t", True), ("steps", "steps_t", False)):
        def conv(s, dedupe=dedupe):
            items = [_norm(x) for x in _parse_list(s) if isinstance(x, str) and x.strip()]
            return " ".join(sorted(set(items)) if dedupe else items)
        df[dst] = df[src].apply(conv)
    df["desc_t"] = df["description"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df["n_steps"] = df["steps"].apply(lambda s: len(_parse_list(s)))
    df["desc_words"] = df["description"].astype(str).apply(lambda x: len(x.split()))
    df["has_amp"] = df.apply(lambda r: int(any("&" in str(v) for v in r.values if pd.notnull(v))), axis=1)
    df["date"] = df["data"].apply(lambda s: int(s.split("/")[2] + s.split("/")[1]))
    return df


def make_features(df, y, fit_idx, apply_idx):
    """Fit vectorizers and chef centroids on `fit_idx`; return features for `apply_idx`."""
    chefs = np.sort(np.unique(y))
    blocks = []
    for col, kw in FIELDS.items():
        params = dict(ngram_range=(1, 2), min_df=2, max_df=0.95)
        params.update(kw)
        vec = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, preprocessor=None, **params)
        X = vec.fit_transform(df[col].iloc[fit_idx])
        yfit = y[fit_idx]
        cent = normalize(np.vstack([np.asarray(X[yfit == c].mean(axis=0)).ravel() for c in chefs]))
        blocks.append(normalize(vec.transform(df[col].iloc[apply_idx])).dot(cent.T))
    blocks.append(df[NUMERIC].iloc[apply_idx].values)
    return np.hstack(blocks)


def _model():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, random_state=42)


def run(df, seed=42):
    """Return a dict of train/validation accuracies for protocols P1 to P3."""
    warnings.filterwarnings("ignore")
    df = prepare(df)
    y = df["chef_id"].to_numpy()
    allidx = np.arange(len(df))
    tr, va = train_test_split(allidx, test_size=0.2, random_state=seed)
    out = {}

    f_all = make_features(df, y, allidx, allidx)
    m = _model().fit(f_all[tr], y[tr])
    out["P1_as_submitted"] = ((m.predict(f_all[tr]) == y[tr]).mean(), (m.predict(f_all[va]) == y[va]).mean())

    f_tr = make_features(df, y, tr, tr)
    f_va = make_features(df, y, tr, va)
    m = _model().fit(f_tr, y[tr])
    out["P2_test_time_like"] = ((m.predict(f_tr) == y[tr]).mean(), (m.predict(f_va) == y[va]).mean())

    f_oof = np.zeros_like(f_tr)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y[tr]):
        f_oof[b] = make_features(df, y, tr[a], tr[b])
    m = _model().fit(f_oof, y[tr])
    out["P3_leakage_free"] = ((m.predict(f_oof) == y[tr]).mean(), (m.predict(f_va) == y[va]).mean())

    # Reference: linear SVM on TF-IDF of the four text fields, everything fitted on the training rows only
    xs, xv = [], []
    for col in FIELDS:
        vec = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, preprocessor=None, min_df=2)
        xs.append(vec.fit_transform(df[col].iloc[tr]))
        xv.append(vec.transform(df[col].iloc[va]))
    svm = LinearSVC().fit(hstack(xs).tocsr(), y[tr])
    out["REF_linear_svm_tfidf"] = (None, (svm.predict(hstack(xv).tocsr()) == y[va]).mean())

    out["majority_class_rate_val"] = pd.Series(y[va]).value_counts(normalize=True).iloc[0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_csv", help="path to the course file train.csv (not included in this repository)")
    args = ap.parse_args()
    res = run(pd.read_csv(args.train_csv, sep=";"))
    for k, v in res.items():
        if isinstance(v, tuple):
            tr_txt = "n/a  " if v[0] is None else f"{v[0]:.3f}"
            print(f"{k:22s} train {tr_txt}   validation {v[1]:.3f}")
        else:
            print(f"{k:22s} {v:.3f}")


if __name__ == "__main__":
    main()
