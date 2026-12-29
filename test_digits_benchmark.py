"""Optional research-dependency unit tests; dedicated CPU CI installs all requirements."""
import importlib.util
import unittest

HAS_RESEARCH_DEPS = all(importlib.util.find_spec(name) is not None for name in ("numpy", "scipy", "sklearn", "threadpoolctl"))
if HAS_RESEARCH_DEPS:
    import numpy as np
    from digits_benchmark import (CLASSES, TARGET_COVERAGE, apply_temperature, corrupt, coverage_threshold, digest,
                                  fit_temperature, get_data, metrics, paired_bootstrap, per_example_nll, risk_coverage_auc,
                                  split_indices, validate_probabilities, confidence)


@unittest.skipUnless(HAS_RESEARCH_DEPS, "optional research dependencies missing; run pip install -r requirements-research.txt")
class TestDigitsBenchmark(unittest.TestCase):
    def test_dataset_fingerprint_and_shape(self):
        x, y, info = get_data()
        self.assertEqual((1797, 64), x.shape)
        self.assertEqual((1797,), y.shape)
        self.assertEqual("484a4d874029be70dea3731336230ecc8dfb97e04ad9e0a02a313c103bd80abb", info["features_sha256"])
        self.assertEqual("d6c917d2ef199a11772e4e3c5aa8dacb65d94368c6ec96766415dc70f5907461", info["labels_sha256"])
        self.assertEqual((0.0, 1.0), (float(x.min()), float(x.max())))

    def test_split_disjoint_complete_stratified_reproducible(self):
        _, y, _ = get_data()
        split = split_indices(y, 15001)
        self.assertEqual([1077, 180, 180, 360], [len(v) for v in split.values()])
        combined = np.concatenate(list(split.values()))
        self.assertTrue(np.array_equal(np.sort(combined), np.arange(len(y))))
        repeated = split_indices(y, 15001)
        for k, v in split.items():
            self.assertTrue(np.array_equal(v, repeated[k]))
            self.assertEqual(set(y[v]), set(range(10)))
            self.assertLess(np.max(np.abs(np.bincount(y[v], minlength=10) / len(v) - np.bincount(y) / len(y))), 0.015)
        self.assertFalse(np.array_equal(split["test"], split_indices(y, 15002)["test"]))

    def test_corruption_preserves_inputs_and_shape(self):
        x = np.arange(64, dtype=float).reshape(1, 64) / 63
        original = x.copy()
        np.testing.assert_array_equal(corrupt(x, "clean", 1), original)
        shifted = corrupt(x, "shift", 1).reshape(8, 8)
        np.testing.assert_array_equal(shifted[1:, 1:], original.reshape(8, 8)[:-1, :-1])
        self.assertTrue(np.all(shifted[0, :] == 0))
        self.assertTrue(np.all(shifted[:, 0] == 0))
        occlusion = corrupt(x, "occlusion", 1).reshape(8, 8)
        self.assertTrue(np.all(occlusion[3:5, 3:5] == 0))
        noise = corrupt(x, "noise", 1)
        self.assertTrue(np.all((noise >= 0) & (noise <= 1)))
        np.testing.assert_array_equal(noise, corrupt(x, "noise", 1))
        self.assertFalse(np.array_equal(noise, corrupt(x, "noise", 2)))
        np.testing.assert_array_equal(x, original)
        with self.assertRaises(ValueError):
            corrupt(x, "unrecognized", 1)

    def test_invalid_probabilities_rejected(self):
        for p in [np.ones((2, 10)), np.full((1, 10), np.nan), np.full((1, 9), 1 / 9), np.array([[-0.1, 1.1] + [0.0] * 8])]:
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    validate_probabilities(p)
        for t in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                apply_temperature(np.eye(10), t)

    def test_perfect_and_uniform_metrics(self):
        y = np.arange(CLASSES)
        perfect = metrics(np.eye(CLASSES), y, 0.9)
        self.assertEqual(1.0, perfect["accuracy"])
        self.assertEqual(0.0, perfect["nll"])
        self.assertEqual(0.0, perfect["ece_top_label_10"])
        self.assertEqual(0.0, perfect["brier_multiclass"])
        self.assertEqual(0.0, perfect["aurc"])
        self.assertEqual(1.0, perfect["coverage"])
        uniform = metrics(np.full((10, 10), 0.1), y, 0.5)
        self.assertAlmostEqual(0.1, uniform["accuracy"])
        self.assertAlmostEqual(np.log(10), uniform["nll"])
        self.assertAlmostEqual(0.9, uniform["brier_multiclass"])
        self.assertAlmostEqual(0.9, uniform["aurc"])
        self.assertEqual(0.0, uniform["coverage"])
        self.assertIsNone(uniform["selective_error"])

    def test_aurc_ties_order_independent(self):
        c = np.array([0.9, 0.8, 0.8, 0.2])
        correct = np.array([True, False, True, False])
        expected = 0.25*0 + 0.50/3 + 0.25*0.5
        self.assertAlmostEqual(expected, risk_coverage_auc(correct, c))
        order = np.array([2, 0, 3, 1])
        self.assertAlmostEqual(expected, risk_coverage_auc(correct[order], c[order]))

    def test_calibration_and_coverage(self):
        p = np.full((10, 10), 0.01 / 9)
        p[:, 0] = 0.99
        y = np.arange(10)
        t = fit_temperature(p, y)
        calibrated = apply_temperature(p, t)
        self.assertGreater(t, 1.0)
        self.assertLessEqual(per_example_nll(calibrated, y).mean(), per_example_nll(p, y).mean())
        np.testing.assert_array_equal(p.argmax(axis=1), calibrated.argmax(axis=1))
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)
        u = np.linspace(0.1, 0.99, 13)
        pv = np.full((len(u), 10), (1 - u[:, None]) / 9)
        pv[:, 0] = u
        cutoff = coverage_threshold(pv)
        self.assertGreaterEqual(float((confidence(pv) >= cutoff).mean()), TARGET_COVERAGE)
        self.assertEqual(int(np.ceil(TARGET_COVERAGE * len(u))), int((confidence(pv) >= cutoff).sum()))

    def test_paired_bootstrap_constant_and_repeat(self):
        result = paired_bootstrap([1.0] * 7, 17, n_reps=20)
        self.assertEqual({"mean": 1.0, "p2_5": 1.0, "p97_5": 1.0, "replicates": 20}, result)
        self.assertEqual(paired_bootstrap(np.arange(5), 18), paired_bootstrap(np.arange(5), 18))

    def test_digest_depends_on_shape_and_values(self):
        self.assertNotEqual(digest(np.arange(4), "<i8"), digest(np.arange(4).reshape(2, 2), "<i8"))
        self.assertNotEqual(digest(np.arange(4), "<i8"), digest(np.arange(5), "<i8"))


if __name__ == "__main__":
    unittest.main()
