"""Model zoo for the corrected evaluation (ADDED IN THE REVISION).

Every model is a scikit-learn Pipeline starting from the prepared frame of `data.prepare_frame`,
so vectorizers, centroids and scalers are fitted inside each training split.

XGBoost and TensorFlow were not available in the environment used for this revision, so the
boosted model is scikit-learn's HistGradientBoostingClassifier (same depth, learning rate and
number of iterations as the original XGBoost model) and the feed-forward network of the
original notebooks is not re-evaluated here.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data import NUMERIC_COLUMNS, TEXT_COLUMNS
from .transformers import ChefCentroidSimilarity, tokenize

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def _tfidf(col):
    return (f"tfidf_{col}", TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                            ngram_range=(1, 2), min_df=2, max_df=0.95), col)


def _tfidf_block(columns, numeric=False):
    parts = [_tfidf(c) for c in columns]
    if numeric:
        parts.append(("numeric", StandardScaler(), NUMERIC_COLUMNS))
    return ColumnTransformer(parts, sparse_threshold=1.0)


def _centroid_block(seed):
    parts = [(f"sim_{c}", ChefCentroidSimilarity(random_state=seed), [c]) for c in TEXT_COLUMNS]
    parts.append(("numeric", "passthrough", NUMERIC_COLUMNS))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def build_models(seed):
    """Return {name: (estimator factory taking **params, parameter grid, description)}."""
    return {
        "majority_class": (lambda: Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), [{}],
                           "Always predicts the most frequent chef"),
        "svm_description_tfidf": (lambda C=1.0: Pipeline([
            ("features", _tfidf_block(["desc_t"])), ("clf", LinearSVC(C=C, random_state=seed))]),
            [{"C": c} for c in C_GRID], "Course weak baseline: linear SVM on TF-IDF of the description"),
        "svm_all_fields_tfidf": (lambda C=1.0: Pipeline([
            ("features", _tfidf_block(TEXT_COLUMNS)), ("clf", LinearSVC(C=C, random_state=seed))]),
            [{"C": c} for c in C_GRID], "Course strong baseline: linear SVM on TF-IDF of all text fields"),
        "svm_all_fields_numeric": (lambda C=1.0: Pipeline([
            ("features", _tfidf_block(TEXT_COLUMNS, numeric=True)), ("clf", LinearSVC(C=C, random_state=seed))]),
            [{"C": c} for c in C_GRID], "Linear SVM on TF-IDF of all text fields plus scaled numeric features"),
        "logreg_all_fields_tfidf": (lambda C=1.0: Pipeline([
            ("features", _tfidf_block(TEXT_COLUMNS)), ("clf", LogisticRegression(C=C, max_iter=2000, random_state=seed))]),
            [{"C": c} for c in C_GRID], "Logistic regression on TF-IDF of all text fields"),
        "centroid_sims_logreg": (lambda C=1.0: Pipeline([
            ("features", _centroid_block(seed)), ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=2000, random_state=seed))]),
            [{"C": c} for c in C_GRID], "Cross-fitted chef-centroid similarities + numeric, logistic regression"),
        "centroid_sims_decision_tree": (lambda max_depth=8: Pipeline([
            ("features", _centroid_block(seed)),
            ("clf", DecisionTreeClassifier(max_depth=max_depth, random_state=seed))]),
            [{"max_depth": d} for d in (4, 8, 16)], "Cross-fitted centroid similarities + numeric, decision tree"),
        "centroid_sims_random_forest": (lambda: Pipeline([
            ("features", _centroid_block(seed)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1))]),
            [{}], "Cross-fitted centroid similarities + numeric, random forest"),
        "centroid_sims_gradient_boosting": (lambda: Pipeline([
            ("features", _centroid_block(seed)),
            ("clf", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, random_state=seed))]),
            [{}], "Corrected version of the original pipeline: cross-fitted similarities + numeric, gradient boosting"),
    }
