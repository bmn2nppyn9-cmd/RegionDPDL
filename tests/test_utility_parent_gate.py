from __future__ import annotations

import unittest
import zlib

import torch

from train_utility_parent_gate import evaluate_scores, parent_group, thresholds_by_predicted_class


class ParentUtilityTest(unittest.TestCase):
    def test_parent_hash_is_stable(self):
        parent = "DJ-RT-T-20230919-5"
        self.assertEqual(parent_group(parent), zlib.crc32(parent.encode("utf-8")) % 5)
        self.assertEqual(parent_group(parent), parent_group(parent))

    def test_class_conditional_known_calibration(self):
        predicted = torch.arange(1000) % 5
        scores = torch.arange(1000).float() / 1000
        thresholds = thresholds_by_predicted_class(scores, predicted, 0.95)
        self.assertEqual(len(thresholds), 5)
        for class_id in range(5):
            selected = predicted == class_id
            acceptance = (scores[selected] < thresholds[class_id]).float().mean()
            self.assertAlmostEqual(float(acceptance), 0.95, places=6)

    def test_evaluation_reports_every_original_class(self):
        classes = torch.arange(1000) % 5
        unknown = (torch.arange(1000) % 2).long()
        scores = torch.rand(1000, generator=torch.Generator().manual_seed(17))
        result = evaluate_scores(scores, unknown, classes, classes, 0.95)
        self.assertEqual(set(result), {"global", "predicted_class"})
        for report in result.values():
            self.assertEqual(set(report["per_original_class"]), {str(index) for index in range(5)})
            self.assertGreaterEqual(report["minimum_class_unknown_rejection"], 0.0)
            self.assertLessEqual(report["macro_unknown_rejection"], 1.0)


if __name__ == "__main__":
    unittest.main()
