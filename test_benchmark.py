import unittest

from benchmark import Example, data, evaluate, export_tasks, score_submission, train, run


class BenchmarkTests(unittest.TestCase):
    def test_seed_repeatability_and_regime(self):
        self.assertEqual(data(42, 10, "aligned"), data(42, 10, "aligned"))
        self.assertNotEqual(data(42, 10, "aligned"), data(42, 10, "reversed"))
        self.assertNotEqual(data(42, 10, "aligned"), data(43, 10, "aligned"))

    def test_metrics_perfect_and_uninformative(self):
        rows = [Example("a", (0, 0), 0), Example("b", (0, 0), 1)]
        m = evaluate(rows, [0, 1])
        self.assertEqual((m.accuracy, m.brier, m.ece, m.coverage, m.selective_error), (1, 0, 0, 1, 0))
        m = evaluate(rows, [.5, .5])
        self.assertEqual((m.accuracy, m.brier, m.ece, m.coverage), (.5, .25, 0, 0))
        self.assertIsNone(m.selective_error)

    def test_invalid_probabilities(self):
        rows = data(1, 1, "aligned")
        for p in (-.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                evaluate(rows, [p])

    def test_submission_alignment(self):
        rows = [Example("a", (1, 2), 0), Example("b", (3, 4), 1)]
        self.assertEqual(export_tasks(rows), [{"id": "a", "features": [1, 2]},
                                             {"id": "b", "features": [3, 4]}])
        self.assertEqual(score_submission(rows, [{"id":"b","probability":1},
                                                {"id":"a","probability":0}]).accuracy, 1)
        with self.assertRaises(ValueError):
            score_submission(rows, [{"id":"a","probability":0}])
        with self.assertRaises(ValueError):
            score_submission(rows, [{"id":"a","probability":0}, {"id":"a","probability":1}])
        with self.assertRaises(ValueError):
            score_submission(rows, [{"id":"a","probability":0}, {"id":"c","probability":1}])

    def test_stable_feature_model_ignores_context(self):
        model = train(data(7, 100, "aligned"), (0,))
        self.assertEqual(model.predict((1, -100)), model.predict((1, 100)))

    def test_no_train_test_id_overlap(self):
        training = {r.id for r in data(100, 10, "aligned")}
        testing = {r.id for r in data(101, 10, "aligned")}
        self.assertFalse(training & testing)

    def test_run_reproducibility(self):
        a = run(2, 30, 24, 20)
        self.assertEqual(a, run(2, 30, 24, 20))
        self.assertEqual(a["evaluated_probabilities"], 360)
        self.assertEqual(len(a["rows"]), 18)


if __name__ == "__main__":
    unittest.main()
