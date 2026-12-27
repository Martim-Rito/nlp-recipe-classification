"""Tests for the corrected pipeline (ADDED IN THE REVISION). They use an invented dataset, not course data."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from recipe_pipeline import evaluate as ev  # noqa: E402
from recipe_pipeline.data import NUMERIC_COLUMNS, TEXT_COLUMNS, prepare_frame  # noqa: E402
from recipe_pipeline.models import build_models  # noqa: E402
from recipe_pipeline.transformers import ChefCentroidSimilarity  # noqa: E402
from test_leakage_check import synthetic  # noqa: E402


def frame(n_per_chef=80):
    raw = synthetic(n_per_chef=n_per_chef, seed=3)
    return prepare_frame(raw), raw["chef_id"].to_numpy()


class Data(unittest.TestCase):
    def test_prepare_frame_columns_and_no_labels(self):
        X, y = frame()
        self.assertEqual(list(X.columns), ["name_t", "desc_t", "tags_t", "ingr_t", "steps_t"] + NUMERIC_COLUMNS)
        self.assertNotIn("chef_id", X.columns)
        self.assertEqual(len(X), len(y))


class Split(unittest.TestCase):
    def test_outer_split_is_disjoint_stratified_and_deterministic(self):
        _, y = frame()
        dev, test = ev.outer_split(y, 42)
        self.assertEqual(len(set(dev) & set(test)), 0)
        self.assertEqual(len(dev) + len(test), len(y))
        for c in np.unique(y):
            self.assertAlmostEqual((y[test] == c).mean() * len(test) / (y == c).sum(), 0.2, delta=0.03)
        dev2, test2 = ev.outer_split(y, 42)
        self.assertTrue((dev == dev2).all() and (test == test2).all())


class CentroidTransformer(unittest.TestCase):
    def test_training_features_are_cross_fitted(self):
        X, y = frame()
        t = ChefCentroidSimilarity(random_state=0)
        oof = t.fit_transform(X[["desc_t"]], y)
        insample = t.transform(X[["desc_t"]])
        classes = list(t.classes_)
        own = np.array([classes.index(c) for c in y])
        own_oof = oof[np.arange(len(y)), own].mean()
        own_in = insample[np.arange(len(y)), own].mean()
        self.assertLess(own_oof, own_in)          # self-inclusion inflates the similarity to the own chef

    def test_transform_needs_no_labels_and_is_deterministic(self):
        X, y = frame()
        t = ChefCentroidSimilarity(random_state=0).fit(X[["desc_t"]], y)
        a = t.transform(X[["desc_t"]].iloc[:20])
        b = t.transform(X[["desc_t"]].iloc[:20])
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(a.shape, (20, len(np.unique(y))))


class Controls(unittest.TestCase):
    def test_shuffled_labels_give_chance_level_but_original_protocol_does_not(self):
        X, y = frame(n_per_chef=100)
        factory, grid, _ = build_models(0)["centroid_sims_gradient_boosting"]
        corrected = ev.permutation_control(factory, grid[0], X, y, 0)
        original = ev.leaky_permutation_control(X, y, 0)
        self.assertLess(corrected, 1 / 3 + 0.12)   # nothing to learn: close to chance for 3 balanced classes
        self.assertGreater(original, corrected + 0.15)   # leakage fabricates accuracy from random labels

    def test_fixed_seed_gives_identical_predictions(self):
        X, y = frame()
        factory, grid, _ = build_models(0)["svm_all_fields_tfidf"]
        preds = []
        for _ in range(2):
            m = factory(**grid[2])
            m.fit(X.iloc[:200], y[:200])
            preds.append(m.predict(X.iloc[200:]))
        self.assertTrue((preds[0] == preds[1]).all())


class Models(unittest.TestCase):
    def test_every_model_fits_and_predicts(self):
        X, y = frame(n_per_chef=60)
        for name, (factory, grid, _) in build_models(0).items():
            est = factory(**grid[0])
            est.fit(X.iloc[:120], y[:120])
            pred = est.predict(X.iloc[120:])
            self.assertEqual(len(pred), len(y) - 120, name)


if __name__ == "__main__":
    unittest.main()
