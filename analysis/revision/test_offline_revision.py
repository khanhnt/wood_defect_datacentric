"""Focused offline threshold/metric tests; no fixtures are written."""

import unittest
import random
from pathlib import Path

import numpy as np

from analysis.revision.run_offline_revision import (
    DetectionMetrics,
    ROOT,
    budget,
    cp,
    core,
    public_path,
    select_maxima,
    sample_indices,
    DRAW_SEED,
)


class OfflineRevisionTests(unittest.TestCase):
    def test_report_paths_do_not_include_checkout_or_external_parent(self):
        self.assertEqual(public_path(ROOT / "data" / "manifest.jsonl"), "data/manifest.jsonl")
        self.assertEqual(public_path(Path("/private/input/predictions.json")), "predictions.json")

    def test_exact_threshold_excludes_boundary_in_original_float32_evaluator(self):
        conf = float(np.float32(.67))
        selection = select_maxima(np.array([conf, .2, 0]), 0, "exact")
        self.assertGreater(selection["threshold"], conf)
        self.assertFalse(np.array([conf], dtype=np.float32) >= selection["threshold"])

    def test_budget_and_ties(self):
        self.assertEqual(budget(.01, 225), 2)
        self.assertEqual(budget(.01, 2988), 29)
        a = np.array([.8, .7, .7, .6])
        s = select_maxima(a, .5, "exact")
        self.assertEqual(s["boundary_confidence"], .7)
        self.assertLessEqual(np.count_nonzero(a >= s["threshold"]), 2)

    def test_floor_is_explicitly_censored(self):
        s = select_maxima(np.zeros(75), 0, "exact")
        self.assertTrue(s["floor_censored"])
        self.assertEqual(s["threshold"], .001)
        self.assertEqual(s["threshold_label"], "<=0.001 (export floor)")

    def test_grid_selection(self):
        self.assertEqual(select_maxima(np.array([.670, .051, .047]), 0, "grid05")["threshold"], .7)
        self.assertEqual(select_maxima(np.array([.670, .051, .047]), 0, "grid01")["threshold"], .68)

    def test_exact_binomial_endpoints(self):
        low, high = cp(0, 75)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, .0479950640551423)
        self.assertEqual(cp(75, 75)[1], 1)

    def test_original_figure_random_stream_is_preserved(self):
        subsets = sample_indices(200)
        rng = random.Random(DRAW_SEED)
        source_ids = [str(i) for i in range(996)]
        for v in ("baseline", "p2_illumination", "a1_crop"):
            for n in (25, 50, 75, 150, 300, 600, 996):
                for draw in range(200):
                    expected = [int(x) for x in rng.sample(source_ids, n)]
                    self.assertEqual(subsets[v, n][draw].tolist(), expected)

    def test_per_class_accounting_matches_imported_estimator(self):
        payload = {"class_names": ["a", "b"], "images": [
            {"gt_boxes": [[0,0,1,1,"a"], [0,0,1,1,"a"], [0,0,1,1,"b"]],
             "predictions": [{"conf": .9, "class_id": 0, "validator_tp_mask": 1},
                             {"conf": .8, "class_id": 1, "validator_tp_mask": 1},
                             {"conf": .4, "class_id": 0, "validator_tp_mask": 1}]},
            {"gt_boxes": [], "predictions": [{"conf": .6, "class_id": 0, "validator_tp_mask": 0}]}]}
        metrics = DetectionMetrics(payload)
        for threshold in [.001, .5, .85, .95]:
            expected = core.evaluate_detection_payload(payload, threshold, .5)
            actual, classes = metrics.at(threshold)
            self.assertEqual(expected["mAP50"], actual["retained_AP50_macro"])
            self.assertEqual(expected["recall"], actual["retained_recall_micro"])
            self.assertTrue(all(c["AP50_le_recall_plus_1over101"] for c in classes))
        actual, _ = metrics.at(.5)
        self.assertAlmostEqual(actual["retained_recall_micro"], 2/3)
        self.assertAlmostEqual(actual["retained_recall_macro"], .75)


if __name__ == "__main__":
    unittest.main()
