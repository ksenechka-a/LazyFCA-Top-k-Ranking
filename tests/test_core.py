import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.data import NUMERIC, CATEGORICAL, make_split
from src.pattern_structure import MixedPatterns, bool_bits
from src.descriptions import Pattern, meet
from src.candidate_generation import LazyFCA, Candidate
from src.evaluation import classification_metrics, choose_threshold


def frame(values):
    n = len(values)
    d = {c: np.zeros(n) for c in NUMERIC}

    for c in CATEGORICAL:
        d[c] = ["x"] * n

    d["Administrative"] = values
    d["VisitorType"] = ["return" if i % 2 else "new" for i in range(n)]

    return pd.DataFrame(d)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.X = frame([1, 2, 3, 4, 5, 6])
        self.y = np.array([0, 0, 1, 1, 0, 1])
        self.ps = MixedPatterns(8).fit(self.X, self.y)

    def test_bits_order(self):
        self.assertEqual(bool_bits([True, False, True]), 5)

    def test_meet_is_commutative_and_covers_sources(self):
        n, c = self.ps.train_num, self.ps.train_cat

        for i in range(6):
            for j in range(6):
                p = meet(n[i], c[i], n[j], c[j])
                self.assertEqual(p, meet(n[j], c[j], n[i], c[i]))
                coverage = self.ps.coverage(p)
                self.assertTrue((coverage >> i) & 1)
                self.assertTrue((coverage >> j) & 1)

    def test_fast_coverage_matches_direct(self):
        n, c = self.ps.train_num, self.ps.train_cat

        for i in range(6):
            for j in range(6):
                p = meet(n[i], c[i], n[j], c[j])
                self.assertEqual(
                    self.ps.coverage(p), bool_bits(self.ps.naive_coverage(p))
                )

    def test_numeric_interval_hull_includes_middle(self):
        n, c = self.ps.train_num, self.ps.train_cat
        p = meet(n[0], c[0], n[4], c[4])
        # Equal nominal descriptions restrict the set to even-indexed rows
        self.assertEqual(
            [i for i in range(6) if (self.ps.coverage(p) >> i) & 1], [0, 2, 4]
        )

    def test_unknown_category_generalizes_to_wildcard(self):
        q = self.X.iloc[[0]].copy()
        q["VisitorType"] = "unseen"
        n, c = self.ps.transform(q)
        p = meet(n[0], c[0], self.ps.train_num[0], self.ps.train_cat[0])
        j = self.ps.categorical.index("VisitorType")
        self.assertEqual(p.cats[j], -1)

    def test_display_compression_preserves_coverage(self):
        n, c = self.ps.train_num, self.ps.train_cat
        p = meet(n[0], c[0], n[4], c[4])
        conditions = self.ps.conditions(p)
        target = self.ps.coverage(p)
        keep = list(conditions)

        for cond in conditions:
            remaining = [x for x in keep if x is not cond]
            cov = self.ps.universe
            for _, _, bits in remaining:
                cov &= bits
            if cov == target:
                keep = remaining

        cov = self.ps.universe

        for _, _, bits in keep:
            cov &= bits

        self.assertEqual(cov, target)
        self.assertLessEqual(len(keep), len(conditions))

    def test_quota_has_same_total_k(self):
        cs = [Candidate(None, i % 2, 3, 1, 0.5, i, 2) for i in range(20)]
        score = np.arange(20)

        for k in [1, 3, 5, 10]:
            idx = LazyFCA.select(cs, score, k, "balanced_quota")
            self.assertEqual(len(idx), k)
            if k > 1:
                for cls in [0, 1]:
                    self.assertGreaterEqual(sum(cs[i].cls == cls for i in idx), k // 2)

    def test_candidate_count_uses_training_only(self):
        model = LazyFCA(nearest_per_class=2, random_per_class=1).fit(self.X, self.y)
        qn, qc = model.ps.transform(self.X.iloc[[2]])
        cs = model.candidates(qn[0], qc[0], [2])
        cov = model.ps.naive_coverage(cs[0].pattern)
        self.assertEqual(cs[0].tp, int(np.sum(cov & (self.y == 1))))

    def test_duplicate_candidate_deduplication(self):
        model = LazyFCA(nearest_per_class=2, random_per_class=1).fit(self.X, self.y)
        n, c = model.ps.transform(self.X.iloc[[2]])
        self.assertEqual(len(model.candidates(n[0], c[0], [2, 2, 2])), 1)

    def test_metrics_match_sklearn(self):
        y = np.array([0, 0, 1, 1, 1])
        p = np.array([0.2, 0.7, 0.4, 0.6, 0.8])
        metrics = classification_metrics(y, p, 0.5)
        self.assertAlmostEqual(metrics["f1"], f1_score(y, p >= 0.5))

    def test_threshold_chooses_validation_f1(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        threshold, f1 = choose_threshold(y, p)
        self.assertAlmostEqual(f1, 1.0)
        self.assertTrue(0.2 < threshold <= 0.3)

    def test_grouped_split_no_exact_predictor_leakage(self):
        X = pd.concat(
            [frame(list(range(50))), frame(list(range(50)))], ignore_index=True
        )
        y = np.tile(np.arange(50) % 2, 2)
        tr, va, te = make_split(X, y, 42)
        g = pd.util.hash_pandas_object(X, index=False).to_numpy()
        self.assertFalse(set(g[tr]) & set(g[va]))
        self.assertFalse(set(g[tr]) & set(g[te]))
        self.assertFalse(set(g[va]) & set(g[te]))


if __name__ == "__main__":
    unittest.main()
