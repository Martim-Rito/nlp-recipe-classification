"""Tests for scripts/leakage_check.py on a small synthetic dataset (no course data needed)."""
import os
import random
import sys
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import leakage_check as lc  # noqa: E402


def synthetic(n_per_chef=60, seed=0):
    """Invented recipes: each fake chef has a few favourite words, plus shared noise words."""
    rnd = random.Random(seed)
    favourites = {1: ["lemon", "thyme", "grill"], 2: ["cocoa", "vanilla", "bake"], 3: ["chili", "cumin", "simmer"]}
    common = ["salt", "water", "mix", "serve", "pan", "stir", "add", "heat"]
    rows = []
    for chef, fav in favourites.items():
        for _ in range(n_per_chef):
            words = lambda k: [rnd.choice(fav + common) for _ in range(k)]  # noqa: E731
            steps = [" ".join(words(6)) for _ in range(rnd.randint(2, 5))]
            rows.append({
                "chef_id": chef,
                "recipe_name": " ".join(words(3)),
                "data": f"{rnd.randint(1, 28):02d}/{rnd.randint(1, 12):02d}/{rnd.randint(2000, 2010)}",
                "tags": str(list({rnd.choice(fav + common) for _ in range(4)})),
                "steps": str(steps),
                "description": " ".join(words(12)),
                "ingredients": str(list({rnd.choice(fav + common) for _ in range(5)})),
                "n_ingredients": rnd.randint(3, 12),
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


class LeakageCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic()
        cls.res = lc.run(cls.df)

    def test_prepare_builds_expected_columns(self):
        p = lc.prepare(self.df)
        for col in list(lc.FIELDS) + lc.NUMERIC:
            self.assertIn(col, p.columns)
        self.assertTrue((p["n_steps"] >= 2).all())

    def test_feature_matrix_shape(self):
        p = lc.prepare(self.df)
        y = p["chef_id"].to_numpy()
        feats = lc.make_features(p, y, list(range(100)), list(range(100, 130)))
        self.assertEqual(feats.shape, (30, 4 * 3 + len(lc.NUMERIC)))

    def test_all_protocols_return_valid_accuracies(self):
        for key in ("P1_as_submitted", "P2_test_time_like", "P3_leakage_free"):
            for acc in self.res[key]:
                self.assertTrue(0.0 <= acc <= 1.0)
        self.assertTrue(0.0 <= self.res["REF_linear_svm_tfidf"][1] <= 1.0)

    def test_signal_is_learned_beyond_chance(self):
        self.assertGreater(self.res["P3_leakage_free"][1], 1 / 3 + 0.1)


if __name__ == "__main__":
    unittest.main()
