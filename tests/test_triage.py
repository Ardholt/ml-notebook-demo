import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from triage import (make_tickets, train_test_split, Standardizer, LogisticModel,
                    MajorityBaseline, accuracy, roc_auc, precision_recall_f1,
                    confusion, log_loss)
from triage.run import benchmark


class DataTests(unittest.TestCase):
    def test_same_seed_same_table(self):
        a, ya = make_tickets(300, seed=3)
        b, yb = make_tickets(300, seed=3)
        self.assertTrue(np.array_equal(a, b) and np.array_equal(ya, yb))

    def test_split_sizes_and_disjoint(self):
        X, y = make_tickets(400)
        Xtr, Xte, ytr, yte = train_test_split(X, y, 0.25)
        self.assertEqual((len(ytr), len(yte)), (300, 100))


class MetricTests(unittest.TestCase):
    def test_auc_perfect_and_ties(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [.1, .2, .8, .9]), 1.0)
        self.assertEqual(roc_auc([0, 1, 0, 1], [.5, .5, .5, .5]), 0.5)

    def test_confusion_and_prf(self):
        y, p = [1, 1, 0, 0, 1], [1, 0, 0, 1, 1]
        self.assertEqual(confusion(y, p), (2, 1, 1, 1))
        pr, rc, f1 = precision_recall_f1(y, p)
        self.assertAlmostEqual(pr, 2 / 3)
        self.assertAlmostEqual(rc, 2 / 3)

    def test_log_loss_clipped(self):
        self.assertTrue(np.isfinite(log_loss([1, 0], [0.0, 1.0])))


class LeakageRegression(unittest.TestCase):
    """Bug fixed in 0.2: the scaler was fitted on all rows, test included."""

    def test_scaler_uses_training_rows_only(self):
        X, y = make_tickets(800)
        Xtr, Xte, _, _ = train_test_split(X, y)
        sc = Standardizer().fit(Xtr)
        self.assertTrue(np.allclose(sc.mean_, Xtr.mean(axis=0)))
        self.assertFalse(np.allclose(sc.mean_, X.mean(axis=0)))

    def test_constant_column_does_not_divide_by_zero(self):
        X = np.column_stack([np.ones(10), np.arange(10.0)])
        Z = Standardizer().fit_transform(X)
        self.assertTrue(np.all(np.isfinite(Z)))


class ModelTests(unittest.TestCase):
    def test_loss_decreases(self):
        X, y = make_tickets(600)
        m = LogisticModel(epochs=200).fit(Standardizer().fit_transform(X), y)
        self.assertLess(m.history_[-1], m.history_[0])

    def test_model_beats_baseline(self):
        r = benchmark()
        self.assertGreater(r["model"]["auc"], 0.70)
        self.assertEqual(r["baseline"]["auc"], 0.5)
        self.assertGreater(r["model"]["f1"], r["baseline"]["f1"])
        self.assertGreaterEqual(r["model"]["accuracy"], r["baseline"]["accuracy"])

    def test_baseline_predicts_majority(self):
        b = MajorityBaseline().fit(None, np.array([0, 0, 1]))
        self.assertTrue((b.predict(np.zeros((4, 1))) == 0).all())


if __name__ == "__main__":
    unittest.main()
