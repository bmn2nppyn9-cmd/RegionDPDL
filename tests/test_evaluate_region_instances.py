from __future__ import annotations

import unittest
from unittest import mock

import torch

from evaluate_region_instances import (
    coverage_summary, instance_population, metric_subsets, population_summary,
    recover_instance_scores, select_valid_regions,
)
from mask_dpdl.distance_baselines import (
    DISTANCE_METHODS, distance_in_batches, empirical_ood_score, feature_distances,
    fit_pooled_gaussian, reference_distances_in_batches, source_prototype_distance,
)
from mask_dpdl.models import RegionDPDL


class InstanceRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.known = {
            "images": [{"id": index, "parent_id": f"parent-{index}"} for index in range(1, 5)],
            "categories": [{"id": 1, "name": "已知"}],
            "annotations": [
                {"id": 10, "image_id": 1, "category_id": 1},
                {"id": 11, "image_id": 2, "category_id": 1},
                {"id": 12, "image_id": 2, "category_id": 1},
                {"id": 13, "image_id": 4, "category_id": 1},
            ],
        }
        self.unknown = {
            "categories": [{"id": 1, "name": "未知"}],
            "annotations": [
                {"id": 20, "image_id": 1, "category_id": 1},
                {"id": 21, "image_id": 3, "category_id": 1},
                {"id": 22, "image_id": 3, "category_id": 1},
            ],
        }

    def test_population_excludes_only_ambiguous_same_class_images(self):
        population = instance_population(self.known, self.unknown)
        self.assertEqual(len(population), 7)
        self.assertEqual([row["gt_id"] for row in population if row["recoverable"]],
                         ["known:10", "known:13", "unknown:20"])
        summary = population_summary(population)
        self.assertEqual(summary["recoverable_known"], 2)
        self.assertEqual(summary["recoverable_unknown"], 1)
        self.assertEqual(summary["ambiguous_annotations"], 4)

    def test_region_selection_excludes_background_and_invalid_regions(self):
        scores = {
            "valid": torch.tensor([1, 1, 1, 0], dtype=torch.uint8),
            "known_class_id": torch.tensor([0, -1, -2, 0]),
            "unknown": torch.tensor([0, 0, 1, 0], dtype=torch.uint8),
            "class_id": torch.tensor([0, -1, 1, 0]),
        }
        self.assertEqual(select_valid_regions(scores).tolist(), [True, False, True, False])

    def test_duplicate_queries_choose_most_known_and_uncovered_is_unknown(self):
        population = instance_population(self.known, self.unknown)
        scores = {
            "valid": torch.ones(4, dtype=torch.uint8),
            "known_class_id": torch.tensor([0, -2, -2, -2]),
            "unknown": torch.tensor([0, 1, 1, 1], dtype=torch.uint8),
            "class_id": torch.tensor([0, 1, 1, 1]),
            "image_id": torch.tensor([1, 1, 1, 3]),
            "query_id": torch.tensor([4, 5, 6, 7]),
            "iou": torch.tensor([0.6, 0.7, 0.8, 0.9]),
        }
        selected = select_valid_regions(scores)
        values = torch.tensor([2.0, 3.0, 1.0, 9.0])
        region_scores = {name: values.clone() for name in DISTANCE_METHODS}
        region_scores["1-confidence"] = torch.tensor([0.1, 0.8, 0.7, 0.2])
        fit = {"references": {name: torch.tensor([0.0, 1.5, 2.5, 4.0]) for name in DISTANCE_METHODS}}
        rows = recover_instance_scores(population, scores, selected, region_scores, fit)
        bridge = [row for row in rows if row["method"] == "B"]
        self.assertEqual(len(bridge), 3)
        by_gt = {row["gt_id"]: row for row in bridge}
        self.assertEqual(by_gt["unknown:20"]["selected_query_id"], 6)
        self.assertAlmostEqual(by_gt["unknown:20"]["selected_mask_iou"], 0.8)
        self.assertFalse(by_gt["known:13"]["covered"])
        self.assertEqual(by_gt["known:13"]["ood_score"], 1.0)
        self.assertEqual(by_gt["unknown:20"]["ood_score"], 0.25)
        self.assertEqual(coverage_summary(rows)["covered"], 2)
        self.assertEqual(set(metric_subsets(rows)), set(region_scores))

    def test_empirical_cdf_is_train_reference_and_handles_ties(self):
        reference = torch.tensor([1.0, 2.0, 2.0, 4.0])
        result = empirical_ood_score(torch.tensor([0.0, 2.0, 5.0]), reference)
        self.assertEqual(result.tolist(), [0.0, 0.75, 1.0])


class DistanceBaselineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = RegionDPDL(feature_dimension=4, embedding_dimension=4,
                                num_known=2, normal_prototypes=2, bridge_hidden=8)
        self.model.eval()
        self.features = torch.randn(12, 4)
        self.labels = torch.tensor([0] * 6 + [1] * 6)

    def test_no_bridge_distance_equals_direct_source_prototype_distance(self):
        expected = self.model.prototypes.distance(
            self.model.encoder(self.features), self.model.prototypes.known_mean,
            self.model.prototypes.known_logvar,
        ).min(dim=1).values
        with mock.patch.object(self.model, "transform",
                               side_effect=AssertionError("bridge must not be called")):
            actual = source_prototype_distance(self.model, self.features)
        self.assertTrue(torch.allclose(actual, expected))

    def test_feature_ablation_does_not_call_bridge_and_returns_finite_scores(self):
        fit = {
            "feature_slice": [0, 4],
            "raw": fit_pooled_gaussian(self.features, self.labels, 2),
            "source": fit_pooled_gaussian(self.model.encoder(self.features), self.labels, 2),
        }
        with mock.patch.object(self.model, "transform",
                               side_effect=AssertionError("bridge must not be called")):
            scores = feature_distances(self.model, self.features, fit, include_bridge=False)
        self.assertEqual(set(scores), set(DISTANCE_METHODS) - {"B"})
        for values in scores.values():
            self.assertTrue(torch.isfinite(values).all())
            self.assertEqual(values.shape, (len(self.features),))

    def test_reference_distances_obey_batch_size_and_match_direct_scoring(self):
        fit = {
            "feature_slice": [0, 4],
            "raw": fit_pooled_gaussian(self.features, self.labels, 2),
            "source": fit_pooled_gaussian(self.model.encoder(self.features), self.labels, 2),
        }
        with mock.patch("mask_dpdl.distance_baselines.feature_distances",
                        wraps=feature_distances) as scorer:
            batched = distance_in_batches(self.model, self.features, fit,
                                          include_bridge=True, batch_size=5)
        direct = feature_distances(self.model, self.features, fit, include_bridge=True)
        self.assertEqual([len(call.args[1]) for call in scorer.call_args_list], [5, 5, 2])
        for name in DISTANCE_METHODS:
            self.assertTrue(torch.allclose(batched[name], direct[name]))

    def test_fit_references_preserve_raw_slice_and_match_direct_scoring(self):
        model = RegionDPDL(feature_dimension=8, embedding_dimension=4,
                           num_known=2, normal_prototypes=2, bridge_hidden=8)
        model.eval()
        features = torch.randn(12, 8)
        raw = features[..., model.encoder.feature_slice]
        source = model.encoder(features)
        fit = {
            "feature_slice": [0, 6],
            "raw": fit_pooled_gaussian(raw, self.labels, 2),
            "source": fit_pooled_gaussian(source, self.labels, 2),
        }
        expected = feature_distances(model, features, fit, include_bridge=True)
        with mock.patch.object(model.encoder, "forward",
                               side_effect=AssertionError("source is already encoded")):
            actual = reference_distances_in_batches(model, raw, source, fit, batch_size=5)
        for name in DISTANCE_METHODS:
            self.assertTrue(torch.allclose(actual[name], expected[name].sort().values))
            self.assertTrue(torch.isfinite(actual[name]).all())

    def test_gaussian_fit_rejects_missing_or_singleton_classes(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            fit_pooled_gaussian(self.features[:3], torch.tensor([0, 0, 1]), 2)
        with self.assertRaisesRegex(ValueError, "at least two"):
            fit_pooled_gaussian(self.features[:3], torch.tensor([0, 0, 0]), 2)


if __name__ == "__main__":
    unittest.main()
