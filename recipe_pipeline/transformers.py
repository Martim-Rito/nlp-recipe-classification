"""Supervised feature transformer (ADDED IN THE REVISION).

`ChefCentroidSimilarity` reproduces the idea of the original notebook 04 (cosine similarity of a
text to one TF-IDF centroid per chef) without its leakage:

* the vectorizer and the centroids are fitted only on the rows passed to `fit`;
* the features returned for those same training rows are computed out-of-fold (cross-fitting), so a
  training recipe is never compared with a centroid that contains it;
* `transform` on new rows uses centroids fitted on all training rows and never needs labels.
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

_TOKEN = re.compile(r"\d+/\d+|&|\w+")


def tokenize(text):
    """Words, fractions such as 1/2, and the ampersand (a known signal for one chef)."""
    return _TOKEN.findall(text.lower())


def make_vectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95):
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                           ngram_range=ngram_range, min_df=min_df, max_df=max_df)


def _column(X):
    """Accept a one-column DataFrame, a Series or an array and return a list of strings."""
    if hasattr(X, "iloc") and getattr(X, "ndim", 1) == 2:
        X = X.iloc[:, 0]
    return [str(t) for t in np.asarray(X).ravel()]


def _fit_centroids(texts, y, classes, vec_kwargs):
    vec = make_vectorizer(**vec_kwargs)
    X = vec.fit_transform(texts)
    cent = normalize(np.vstack([np.asarray(X[y == c].mean(axis=0)).ravel() for c in classes]))
    return vec, cent


def _similarities(vec, cent, texts):
    return normalize(vec.transform(texts)).dot(cent.T)


class ChefCentroidSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, ngram_range=(1, 2), min_df=2, max_df=0.95, n_splits=5, random_state=0):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.n_splits = n_splits
        self.random_state = random_state

    def _kw(self):
        return dict(ngram_range=self.ngram_range, min_df=self.min_df, max_df=self.max_df)

    def fit(self, X, y):
        texts = _column(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.vec_, self.cent_ = _fit_centroids(texts, y, self.classes_, self._kw())
        return self

    def fit_transform(self, X, y=None):
        if y is None:
            raise ValueError("ChefCentroidSimilarity needs labels to fit")
        texts = np.array(_column(X), dtype=object)
        y = np.asarray(y)
        self.fit(texts, y)
        oof = np.zeros((len(texts), len(self.classes_)))
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for fit_idx, app_idx in skf.split(texts, y):
            vec, cent = _fit_centroids(list(texts[fit_idx]), y[fit_idx], self.classes_, self._kw())
            oof[app_idx] = _similarities(vec, cent, list(texts[app_idx]))
        return oof

    def transform(self, X):
        return _similarities(self.vec_, self.cent_, _column(X))
