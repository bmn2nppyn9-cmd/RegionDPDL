from __future__ import annotations

from copy import deepcopy
import unittest
from unittest import mock

import torch

from evaluate_region_gt_instances import (
    population_summary,
    primary_region_targets,
    recover_gt_instance_scores,
    select_evaluation_regions,
    select_primary_population,
    validate_loco_manifest,
    validated_population,
)
from evaluate_region_instances import select_valid_regions
from mask_dpdl.distance_baselines import (
    DISTANCE_METHODS,
    feature_distances,
    fit_pooled_gaussian,
)
from mask_dpdl.models import RegionDPDL
import train_region_dpdl as training


KNOWN_NAMES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]
UNKNOWN_NAMES = ["未熔合", "夹钨", "焊瘤", "内凹"]


def source_documents() -> tuple[dict, dict]:
    known = {
        "images": [{"id": 1, "parent_id": "parent_1"}],
        "categories": [
            {"id": index + 1, "name": name} for index, name in enumerate(KNOWN_NAMES)
        ],
        "annotations": [
            {"id": 10 + index, "image_id": 1, "category_id": index + 1}
            for index in range(len(KNOWN_NAMES))
        ],
    }
    unknown = {
        "categories": [
            {"id": index + 1, "name": name} for index, name in enumerate(UNKNOWN_NAMES)
        ],
        "annotations": [
            {"id": 100, "image_id": 1, "category_id": 1},
            {"id": 101, "image_id": 1, "category_id": 1},
        ],
    }
    return known, unknown


def small_model(use_bridge: bool) -> RegionDPDL:
    return RegionDPDL(
        feature_dimension=8,
        embedding_dimension=4,
        num_known=2,
        normal_prototypes=2,
        bridge_hidden=8,
        bridge_blocks=1,
        use_bridge=use_bridge,
    )


class IndependentNoBridgeTest(unittest.TestCase):
    def test_transform_forward_loss_and_gradients_do_not_use_bridge(self):
        torch.manual_seed(11)
        model = small_model(use_bridge=False)
        features = torch.randn(12, 8)
        labels = torch.tensor([-1, 0, 1] * 4)
        source = model.encoder(features)
        self.assertFalse(model.config["use_bridge"])
        self.assertTrue(all(not parameter.requires_grad for parameter in model.bridge.parameters()))
        with mock.patch.object(
            model.bridge, "forward", side_effect=AssertionError("bridge was called")
        ), mock.patch.object(
            model.prototypes, "sample_targets",
            side_effect=AssertionError("bridge target was sampled"),
        ):
            self.assertIs(model.transform(source), source)
            outputs = model(features)
            bridge_loss = model.bridge_loss(source, labels)
            losses = model.loss(features, labels)
        self.assertIs(outputs["transformed"], outputs["source"])
        self.assertEqual(float(bridge_loss), 0.0)
        self.assertEqual(float(losses["bridge"]), 0.0)
        expected = model.prototypes.distance(
            outputs["source"], model.prototypes.known_mean, model.prototypes.known_logvar
        ).min(dim=1).values
        self.assertTrue(torch.allclose(outputs["B"], expected))
        losses["loss"].backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.bridge.parameters()))
        self.assertTrue(any(
            parameter.grad is not None for parameter in model.encoder.parameters()
        ))

    def test_default_bridge_behavior_and_legacy_config_are_unchanged(self):
        torch.manual_seed(12)
        model = small_model(use_bridge=True)
        features = torch.randn(3, 8)
        with mock.patch.object(model.bridge, "forward", wraps=model.bridge.forward) as bridge:
            outputs = model(features, bridge_steps=3)
        self.assertEqual(bridge.call_count, 3)
        self.assertTrue(model.config["use_bridge"])
        self.assertTrue(all(parameter.requires_grad for parameter in model.bridge.parameters()))
        self.assertFalse(torch.equal(outputs["source"], outputs["transformed"]))
        legacy_config = dict(model.config)
        legacy_config.pop("use_bridge")
        self.assertTrue(RegionDPDL(**legacy_config).use_bridge)

    def test_nb_distance_b_is_exactly_source_prototype(self):
        torch.manual_seed(13)
        model = small_model(use_bridge=False)
        features = torch.randn(12, 8)
        labels = torch.tensor([0] * 6 + [1] * 6)
        raw = features[..., model.encoder.feature_slice]
        source = model.encoder(features)
        fit = {
            "feature_slice": [model.encoder.feature_slice.start, model.encoder.feature_slice.stop],
            "raw": fit_pooled_gaussian(raw, labels, 2),
            "source": fit_pooled_gaussian(source, labels, 2),
        }
        with mock.patch.object(
            model.bridge, "forward", side_effect=AssertionError("bridge was called")
        ):
            scores = feature_distances(model, features, fit, include_bridge=True)
        self.assertEqual(set(scores), set(DISTANCE_METHODS))
        self.assertTrue(torch.allclose(scores["B"], scores["source_prototype"]))


class TrainingConfigurationTest(unittest.TestCase):
    def parse(self, bridge_mode: str | None = None):
        argv = [
            "train_region_dpdl.py", "--cache", "unused-cache", "--output", "unused-output",
        ]
        if bridge_mode is not None:
            argv.extend(["--bridge-mode", bridge_mode])
        with mock.patch("sys.argv", argv):
            return training.parse_args()

    def test_model_config_persists_bridge_mode(self):
        manifest = {"feature_dimension": 1024, "known_original_ids": [0, 1, 3, 4]}
        default_config = training.build_model_config(manifest, self.parse())
        no_bridge_config = training.build_model_config(manifest, self.parse("none"))
        self.assertTrue(default_config["use_bridge"])
        self.assertFalse(no_bridge_config["use_bridge"])
        self.assertEqual(no_bridge_config["num_known"], 4)

    def test_resume_rejects_mode_mismatch_and_accepts_legacy_bridge(self):
        training.validate_resume_mode({"model_config": {}}, {"use_bridge": True})
        training.validate_resume_mode(
            {"model_config": {"use_bridge": False}}, {"use_bridge": False}
        )
        with self.assertRaisesRegex(ValueError, "Resume bridge mode mismatch"):
            training.validate_resume_mode({"model_config": {}}, {"use_bridge": False})
        with self.assertRaisesRegex(ValueError, "Resume bridge mode mismatch"):
            training.validate_resume_mode(
                {"model_config": {"use_bridge": False}}, {"use_bridge": True}
            )


class LocoPopulationTest(unittest.TestCase):
    def test_loco_targets_external_exclusion_and_manifest_validation(self):
        source = validated_population(*source_documents())
        primary, excluded = select_primary_population(source, holdout_original_id=2)
        self.assertEqual(excluded, 2)
        self.assertEqual(len(primary), 5)
        self.assertEqual([record["target"] for record in primary], [0, 0, 1, 0, 0])
        self.assertTrue(all(record["source"] == "known" for record in primary))
        summary = population_summary(primary, KNOWN_NAMES, [2])
        self.assertEqual(summary["present_unknown_classes"], ["裂纹"])
        self.assertEqual(summary["absent_unknown_classes"], [])
        self.assertEqual(
            [summary["per_class"][name]["target"] for name in KNOWN_NAMES], [0, 0, 1, 0, 0]
        )
        manifest = {
            "known_classes": KNOWN_NAMES,
            "known_original_ids": [0, 1, 3, 4],
            "holdout_original_id": 2,
        }
        validate_loco_manifest(manifest, 2)
        wrong_known = deepcopy(manifest)
        wrong_known["known_original_ids"] = [0, 1, 2, 3, 4]
        with self.assertRaisesRegex(ValueError, "known_original_ids"):
            validate_loco_manifest(wrong_known, 2)
        wrong_holdout = deepcopy(manifest)
        wrong_holdout["holdout_original_id"] = 1
        with self.assertRaisesRegex(ValueError, "holdout differs"):
            validate_loco_manifest(wrong_holdout, 2)

    def test_default_population_and_selection_preserve_b0(self):
        source = validated_population(*source_documents())
        primary, excluded = select_primary_population(source)
        self.assertIs(primary, source)
        self.assertEqual(excluded, 0)
        scores = {
            "valid": torch.tensor([1, 1, 1, 0]),
            "known_class_id": torch.tensor([0, -2, -1, 0]),
            "unknown": torch.tensor([0, 1, 0, 0]),
            "class_id": torch.tensor([0, 5, -1, 0]),
            "gt_id": ["known:10", "unknown:100", "", ""],
            "matched_gt_id": ["known:10", "unknown:100", "", ""],
        }
        expected = select_valid_regions(scores)
        region, instance = select_evaluation_regions(scores, primary)
        self.assertTrue(torch.equal(region, expected))
        self.assertTrue(torch.equal(instance, expected))


class LocoCrossExternalMatchingTest(unittest.TestCase):
    @staticmethod
    def record(identity: str, original_class: int, target: int, source: str) -> dict:
        return {
            "gt_id": identity,
            "image_id": 1,
            "parent_id": "parent_1",
            "original_class": original_class,
            "class_name": (KNOWN_NAMES + UNKNOWN_NAMES)[original_class],
            "target": target,
            "source": source,
            "same_class_annotations_in_image": 1,
        }

    def fixture(self):
        primary = [
            self.record("known:10", 0, 0, "known"),
            self.record("known:11", 1, 1, "known"),
            self.record("known:12", 0, 0, "known"),
        ]
        source = primary + [
            self.record("unknown:20", 5, 1, "unknown"),
            self.record("unknown:21", 5, 1, "unknown"),
        ]
        scores = {
            "confidence": torch.tensor([0.90, 0.80, 0.70, 0.60, 0.50]),
            "class_id": torch.tensor([0, 5, 5, 0, -1]),
            "known_class_id": torch.tensor([0, -2, -2, 0, -1]),
            "unknown": torch.tensor([0, 1, 1, 0, 0]),
            "valid": torch.tensor([1, 1, 1, 1, 0]),
            "query_id": torch.tensor([10, 11, 12, 13, 14]),
            "image_id": torch.ones(5, dtype=torch.long),
            "iou": torch.tensor([0.90, 0.90, 0.80, 0.70, 0.00]),
            "matched_iou": torch.tensor([0.80, 0.80, 0.00, 0.60, 0.00]),
            "gt_id": ["known:10", "unknown:20", "unknown:21", "known:12", ""],
            "matched_gt_id": ["known:10", "known:11", "", "unknown:20", ""],
        }
        return primary, source, scores

    def test_region_and_instance_selections_handle_cross_external_matches(self):
        primary, source, scores = self.fixture()
        region, instance = select_evaluation_regions(scores, primary, holdout_original_id=1)
        self.assertEqual(region.nonzero().flatten().tolist(), [0, 3])
        self.assertEqual(instance.nonzero().flatten().tolist(), [0, 1, 3])
        self.assertEqual(primary_region_targets(scores, region, primary).tolist(), [0, 0])
        instance_scores = {
            name: torch.tensor([0.10, 0.20, 0.30]) for name in DISTANCE_METHODS
        }
        instance_scores["1-confidence"] = 1.0 - scores["confidence"][instance]
        fit = {"references": {name: torch.tensor([0.0, 1.0]) for name in DISTANCE_METHODS}}
        rows = recover_gt_instance_scores(
            primary, scores, instance, instance_scores, fit, positive_iou=0.5,
            source_population=source,
        )
        bridge = {row["gt_id"]: row for row in rows if row["method"] == "B"}
        self.assertEqual(set(bridge), {"known:10", "known:11", "known:12"})
        self.assertTrue(bridge["known:10"]["covered"])
        # Best GT is external, but its greedy match belongs to the held class.
        self.assertTrue(bridge["known:11"]["covered"])
        self.assertEqual(bridge["known:11"]["selected_query_id"], 11)
        # A primary-best candidate matched to an external GT must not cover that primary GT.
        self.assertFalse(bridge["known:12"]["covered"])
        self.assertEqual(bridge["known:12"]["selected_query_id"], -1)
        self.assertEqual(len(rows), 3 * 7)

    def test_primary_candidate_cannot_be_silently_excluded(self):
        primary, source, scores = self.fixture()
        _, instance = select_evaluation_regions(scores, primary, holdout_original_id=1)
        instance[1] = False
        instance_scores = {
            name: torch.tensor([0.10, 0.30]) for name in DISTANCE_METHODS
        }
        instance_scores["1-confidence"] = torch.tensor([0.10, 0.40])
        fit = {"references": {name: torch.tensor([0.0, 1.0]) for name in DISTANCE_METHODS}}
        with self.assertRaisesRegex(ValueError, "primary GT candidate was excluded"):
            recover_gt_instance_scores(
                primary, scores, instance, instance_scores, fit, positive_iou=0.5,
                source_population=source,
            )


class EmptyDiagnosticTest(unittest.TestCase):
    def test_one_class_metrics_have_null_deltas_and_printable_summary(self):
        import tempfile
        from pathlib import Path
        from evaluate_region_gt_instances import (
            format_metric, nullable_deltas, write_summary,
        )
        from mask_dpdl.distance_baselines import SCORE_METHODS
        from mask_dpdl.metrics import binary_metrics

        one_class = binary_metrics(torch.tensor([0.1, 0.2]), torch.tensor([0, 0]))
        metrics = {name: dict(one_class) for name in SCORE_METHODS}
        deltas = nullable_deltas(metrics)
        self.assertEqual(format_metric(None), "—")
        self.assertTrue(all(
            value is None
            for method in deltas.values()
            for value in method.values()
        ))
        report = {
            "split": "ood_dev",
            "images": 1,
            "evaluation": {
                "mode": "loco",
                "holdout_class": "夹渣",
                "known_original_ids": [0, 2, 3, 4],
                "external_unknown_excluded": 2,
            },
            "model_info": {"use_bridge": False, "primary_method_label": "独立无桥接 NB"},
            "region": {"metrics": metrics},
            "instance": {
                "population": {
                    "annotations": 2,
                    "known": 2,
                    "unknown": 0,
                    "same_class_multi_annotation_groups": 0,
                    "present_unknown_classes": [],
                    "absent_unknown_classes": ["夹渣"],
                },
                "coverage": {"covered": 0, "instances": 2, "per_class": {}},
                "metrics": metrics,
                "covered_only_diagnostics": {"metrics": metrics},
            },
        }
        with tempfile.TemporaryDirectory(
            prefix="_empty_diagnostic_test_", dir=Path(__file__).parent
        ) as temporary:
            output = Path(temporary)
            write_summary(report, output)
            summary = (output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| — | — | — |", summary)
        self.assertIn("独立无桥接 NB", summary)


if __name__ == "__main__":
    unittest.main()
