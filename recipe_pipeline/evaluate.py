"""Splitting, model selection and metrics (ADDED IN THE REVISION).

Protocol
--------
1. A stratified outer split holds out an *internal test set* (20%). It is not used for any decision.
2. On the remaining development set (80%), models are compared with stratified 5-fold cross-validation.
   The held-out fold of each split is the *validation* set; the fitted part is the *training* set.
   Hyperparameters (C, max_depth) are chosen by the mean validation accuracy.
3. Each model is refitted on the whole development set with the chosen hyperparameters and evaluated
   once on the internal test set. The model declared "best" is the one with the highest mean
   validation accuracy, fixed before the test scores are computed.
4. Bootstrap confidence intervals (1,000 resamples) are reported for the test metrics.
All random choices use fixed seeds.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split


def outer_split(y, seed, test_size=0.2):
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    return dev, test


def cross_validate(make_estimator, params, X, y, seed, n_splits=5):
    """Return per-fold train and validation accuracy and macro-F1 for one parameter setting."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    rows = []
    for tr, va in skf.split(X, y):
        est = make_estimator(**params)
        est.fit(X.iloc[tr], y[tr])
        p_tr, p_va = est.predict(X.iloc[tr]), est.predict(X.iloc[va])
        rows.append((accuracy_score(y[tr], p_tr), accuracy_score(y[va], p_va),
                     f1_score(y[va], p_va, average="macro")))
    a = np.array(rows)
    return {"train_acc": a[:, 0].mean(), "val_acc": a[:, 1].mean(), "val_acc_std": a[:, 1].std(ddof=1),
            "val_macro_f1": a[:, 2].mean()}


def select_and_test(name, factory, grid, X_dev, y_dev, X_test, y_test, seed, n_splits=5):
    """Pick hyperparameters by validation accuracy, refit on the dev set, score once on the test set."""
    best = None
    for params in grid:
        cv = cross_validate(factory, params, X_dev, y_dev, seed, n_splits)
        if best is None or cv["val_acc"] > best[1]["val_acc"]:
            best = (params, cv)
    params, cv = best
    est = factory(**params)
    est.fit(X_dev, y_dev)
    pred_dev, pred_test = est.predict(X_dev), est.predict(X_test)
    return {
        "name": name, "params": params, "cv": cv,
        "dev_fit_acc": accuracy_score(y_dev, pred_dev),
        "test_acc": accuracy_score(y_test, pred_test),
        "test_macro_f1": f1_score(y_test, pred_test, average="macro"),
    }, pred_test


def bootstrap_ci(y_true, y_pred, metric, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(y_true), len(y_true))
        vals.append(metric(y_true[i], y_pred[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y_true, pred_a, pred_b, n=1000, seed=0):
    """95% interval of accuracy(a) - accuracy(b) on resampled test sets."""
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n):
        i = rng.randint(0, len(y_true), len(y_true))
        d.append(accuracy_score(y_true[i], pred_a[i]) - accuracy_score(y_true[i], pred_b[i]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def confusion(y_true, y_pred):
    labels = np.unique(y_true)
    return labels.tolist(), confusion_matrix(y_true, y_pred, labels=labels).tolist()


def permutation_control(make_estimator, params, X, y, seed, n_splits=5):
    """Negative control: with shuffled labels there is nothing to learn, so a leakage-free protocol must
    score near chance. Returns the mean validation accuracy."""
    rng = np.random.RandomState(seed)
    y_perm = rng.permutation(y)
    return cross_validate(make_estimator, params, X, y_perm, seed, n_splits)["val_acc"]


def leaky_permutation_control(X, y, seed, n_splits=5):
    """The same negative control for the ORIGINAL protocol: centroid similarities computed on all rows
    (each row compared with a centroid containing itself), then cross-validated. Used only to demonstrate
    the leakage; it is not a model of the corrected pipeline."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .data import NUMERIC_COLUMNS, TEXT_COLUMNS
    from .transformers import _column, _fit_centroids, _similarities

    rng = np.random.RandomState(seed)
    y_perm = rng.permutation(y)
    classes = np.unique(y_perm)
    blocks = []
    for col in TEXT_COLUMNS:
        texts = _column(X[[col]])
        vec, cent = _fit_centroids(texts, y_perm, classes, dict(ngram_range=(1, 2), min_df=2, max_df=0.95))
        blocks.append(_similarities(vec, cent, texts))
    F = np.hstack(blocks + [X[NUMERIC_COLUMNS].to_numpy()])
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, va in skf.split(F, y_perm):
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, random_state=seed)
        m.fit(F[tr], y_perm[tr])
        accs.append(accuracy_score(y_perm[va], m.predict(F[va])))
    return float(np.mean(accs))
