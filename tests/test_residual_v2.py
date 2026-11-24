"""Unit tests for v2 residual sampling, loss, and instance evaluation."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = None
try:
    import torch
except ImportError:
    pass

from mask_dpdl.residual_v2 import (
    InstanceBalancedSampler,
    instance_representatives,
    pairwise_ranking,
    parent_group,
    residual_v2_loss,
)
from mask_dpdl.instance_eval_v2 import (
    ValidationGeometry,
    class_agnostic_nms,
    evaluate_scoring,
    iou_matrix,
)


class TestInstanceRepresentatives(unittest.TestCase):
    def test_winner_preferred(self):
        gt_id = ["a", "a", "b"]
        matched = ["a", "", ""]
        confidence = torch.tensor([0.1, 0.9, 0.5])
        reps = instance_representatives(gt_id, matched, confidence, [0, 1, 2])
        self.assertEqual(reps["a"], 0)  # winner wins even with lower confidence
        self.assertEqual(reps["b"], 2)

    def test_fallback_highest_confidence(self):
        gt_id = ["a", "a", "a"]
        matched = ["", "", ""]
        confidence = torch.tensor([0.2, 0.9, 0.5])
        reps = instance_representatives(gt_id, matched, confidence, [0, 1, 2])
        self.assertEqual(reps["a"], 1)

    def test_duplicate_winner_rejected(self):
        gt_id = ["a", "a"]
        matched = ["a", "a"]
        confidence = torch.tensor([0.5, 0.6])
        with self.assertRaises(ValueError):
            instance_representatives(gt_id, matched, confidence, [0, 1])


class TestParentGroup(unittest.TestCase):
    def test_deterministic_and_bounded(self):
        parents = ["raw_A", "raw_B", "raw_A", "raw_C"]
        g1 = parent_group(parents, 5)
        g2 = parent_group(parents, 5)
        self.assertTrue(np.array_equal(g1, g2))
        self.assertTrue(((g1 >= 0) & (g1 < 5)).all())
        self.assertEqual(g1[0], g1[2])


class TestSampler(unittest.TestCase):
    def _make(self):
        # three known instances (classes 0,1), two unknown, bg rows from one parent
        known = {0: [("g", "k0")], 1: [("g", "k1a"), ("g", "k1b")]}
        unknown = [("g", "u0"), ("g", "u1")]
        bg = [("g", 100 + i) for i in range(20)]
        reps = {("g", "k0"): ("g", 0), ("g", "k1a"): ("g", 1),
                ("g", "k1b"): ("g", 2), ("g", "u0"): ("g", 3),
                ("g", "u1"): ("g", 4)}
        parents = {}
        for i in range(10):
            parents[("g", i)] = "pA"
        for i in range(20):
            parents[("g", 100 + i)] = "pB" if i < 10 else "pE"
        parents[("g", 0)] = "pC"
        parents[("g", 3)] = "pD"
        rng = np.random.default_rng(0)
        return InstanceBalancedSampler(known, unknown, bg, reps, parents, rng,
                                       parent_cap_fraction=0.25, max_cap_attempts=30)

    def test_spec_balance(self):
        sampler = self._make()
        specs, tokens = sampler.sample_batch(10, 10, 10)
        kinds = [k for k, _ in specs]
        self.assertEqual(kinds.count("unknown"), 10)
        self.assertEqual(kinds.count("known"), 10)
        self.assertEqual(kinds.count("background"), 10)
        # known classes balanced (5 each)
        known_cls = [c for k, c in specs if k == "known"]
        self.assertEqual(known_cls.count(0), 5)
        self.assertEqual(known_cls.count(1), 5)

    def test_tokens_valid(self):
        sampler = self._make()
        _, tokens = sampler.sample_batch(8, 8, 8)
        for token in tokens:
            self.assertIn(token, sampler.parent_of)

    def test_parent_cap(self):
        sampler = self._make()
        for _ in range(50):
            specs, tokens = sampler.sample_batch(20, 20, 20)
            from collections import Counter
            counts = Counter(sampler.parent_of[t] for t in tokens)
            cap = max(1, int(round(0.25 * len(tokens))))
            self.assertLessEqual(max(counts.values()), cap)


@unittest.skipIf(torch is None, "torch not available")
class TestLoss(unittest.TestCase):
    def test_pairwise_ranking(self):
        high = torch.tensor([1.0, 2.0])
        low = torch.tensor([0.0, 0.0])
        good = float(pairwise_ranking(high, low))
        bad = float(pairwise_ranking(low, high))
        self.assertLess(good, bad)

    def test_residual_v2_loss_terms(self):
        unknown = torch.tensor([1.0])
        known = torch.tensor([0.0])
        bg = torch.tensor([0.5])
        corr = torch.tensor([0.0])
        l0 = float(residual_v2_loss(known, unknown, bg, corr, beta=0.0))
        l1 = float(residual_v2_loss(known, unknown, bg, corr, beta=1.0))
        self.assertGreater(l1, l0)
        # bg above unknown is worse than bg below unknown
        bad_bg = float(residual_v2_loss(known, torch.tensor([1.0]),
                                        torch.tensor([1.5]), corr, beta=1.0))
        self.assertGreater(bad_bg, l1)


class TestNMS(unittest.TestCase):
    def test_suppression(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]],
                         dtype=float)
        conf = np.array([0.9, 0.8, 0.7])
        kept = class_agnostic_nms(boxes, conf, 0.5)
        self.assertEqual(sorted(kept.tolist()), [0, 2])

    def test_iou_matrix(self):
        a = np.array([[0, 0, 10, 10]], dtype=float)
        b = np.array([[5, 5, 15, 15], [20, 20, 30, 30]], dtype=float)
        m = iou_matrix(a, b)
        self.assertAlmostEqual(m[0, 0], 25 / 175, places=5)
        self.assertEqual(m[0, 1], 0.0)


class TestInstanceEval(unittest.TestCase):
    def _images(self):
        # image 1: one unknown GT [0,0,10,10], one known GT class 1 [40,40,50,50]
        # 300-query dump: 4 candidate rows; two overlap the unknown GT
        d1 = dict(
            boxes=np.array([[0, 0, 10, 10], [1, 1, 9, 9], [40, 40, 50, 50],
                            [60, 60, 70, 70]], dtype=np.float32),
            confidence=np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32),
            known_distances=np.zeros((4, 4), dtype=np.float32),
            gt_boxes=np.array([[0, 0, 10, 10], [40, 40, 50, 50]], dtype=np.float32),
            gt_classes=np.array([0, 1], dtype=np.int64),
            height=100, width=100, holdout=0, known_map={1: 0},
            a=np.zeros(4, dtype=np.float32),
        )
        d2 = dict(
            boxes=np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32),
            confidence=np.array([0.9, 0.5], dtype=np.float32),
            known_distances=np.zeros((2, 4), dtype=np.float32),
            gt_boxes=np.array([[0, 0, 10, 10]], dtype=np.float32),
            gt_classes=np.array([0], dtype=np.int64),
            height=100, width=100, holdout=0, known_map={},
            a=np.zeros(2, dtype=np.float32),
        )
        return [d1, d2]

    def test_fixed_point(self):
        geometry = ValidationGeometry(self._images(), holdout=None,
                                      known_original_ids=None)
        geometry.set_tau_v(0.5)
        v = [np.ones(len(im["boxes"])) for im in geometry.images]
        geometry.set_validity(v)
        # scores: rows 0,1 unknown-ish (high), rows 2,3 low
        scores = [np.array([0.9, 0.8, 0.1, 0.05]), np.array([0.9, 0.5])]
        res = evaluate_scoring(geometry, scores, threshold=0.5, budgets=(1.0,))
        fixed = res["fixed"]
        # unknown GT total = 2; TP: image1 row0 matches, image2 row0 matches
        self.assertEqual(fixed["unknown_tp"], 2)
        self.assertEqual(fixed["unknown_gt"], 2)
        self.assertEqual(fixed["unknown_recall"], 1.0)
        # image1 row1 is an unmatched unknown prediction -> FP
        self.assertEqual(fixed["unknown_fp"], 1)
        self.assertAlmostEqual(fixed["unknown_fp_per_tile"], 0.5, places=5)
        # known branch: image1 row2 matches known GT of class 1 -> correct TP
        self.assertEqual(fixed["known_correct_tp"], 1)
        self.assertEqual(fixed["known_gt"], 1)

    def test_froc_monotone(self):
        geometry = ValidationGeometry(self._images(), holdout=None,
                                      known_original_ids=None)
        geometry.set_tau_v(0.5)
        v = [np.ones(len(im["boxes"])) for im in geometry.images]
        geometry.set_validity(v)
        scores = [np.array([0.9, 0.8, 0.1, 0.05]), np.array([0.9, 0.5])]
        res = evaluate_scoring(geometry, scores, threshold=0.5, budgets=(1.0,))
        self.assertEqual(res["budget_recall"]["1.0"], 1.0)
        scores = [np.array([0.05, 0.04, 0.1, 0.05]), np.array([0.04, 0.5])]
        res = evaluate_scoring(geometry, scores, threshold=0.5, budgets=(1.0,))
        self.assertEqual(res["budget_recall"]["1.0"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
