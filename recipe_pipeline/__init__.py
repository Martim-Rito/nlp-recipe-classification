"""Corrected evaluation pipeline for the recipe-to-chef classification task.

ADDED IN THE METHODOLOGICAL REVISION. This package is not part of the original academic
submission (the original notebooks in `notebooks/` are preserved unchanged). Every
transformation that learns from labels or from the data (TF-IDF vocabularies, chef centroids,
scalers) lives inside a scikit-learn Pipeline, so it is fitted on the training part of each
split only.
"""
