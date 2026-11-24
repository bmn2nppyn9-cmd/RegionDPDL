from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate_region_gt_instances import (
    recover_gt_instance_scores, validate_gt_manifest, validated_population,
)
from mask_dpdl.data import GT_CACHE_VERSION
from mask_dpdl.distance_baselines import DISTANCE_METHODS, SCORE_METHODS
from evaluate_region_instances import select_valid_regions


def documents() -> tuple[dict, dict]:
    known = {
        "images": [{"id": 1, "parent_id": "parent_1"}],
        "categories": [{"id": 1, "name": "气孔"}],
        "annotations": [
            {"id": annotation_id, "image_id": 1, "category_id": 1}
            for annotation_id in (10, 11, 12)
        ],
    }
    unknown = {
        "categories": [{"id": 1, "name": "未熔合"}],
        "annotations": [{"id": 7, "image_id": 1, "category_id": 1}],
    }
    return known, unknown


def score_fixture() -> tuple[list[dict], dict, torch.Tensor, dict, dict]:
    population = validated_population(*documents())
    scores = {
        "confidence": torch.tensor([0.90, 0.80, 0.70, 0.60, 0.50, 0.95]),
        "class_id": torch.tensor([0, 0, 0, 0, 1, -1]),
        "known_class_id": torch.tensor([0, 0, 0, 0, -2, -1]),
        "unknown": torch.tensor([0, 0, 0, 0, 1, 0]),
        "valid": torch.tensor([1, 1, 1, 1, 1, 0]),
        "query_id": torch.arange(6),
        "image_id": torch.ones(6, dtype=torch.long),
        "iou": torch.tensor([0.90, 0.95, 0.80, 0.70, 0.60, 0.00]),
        "matched_iou": torch.tensor([0.80, 0.90, 0.75, 0.00, 0.00, 0.00]),
        "split_id": torch.zeros(6, dtype=torch.long),
        "gt_id": ["known:10", "known:11", "known:10", "known:12", "unknown:7", ""],
        "matched_gt_id": ["known:11", "known:12", "unknown:7", "", "", ""],
        "parent_id": ["parent_1"] * 6,
        "file_name": ["tile.png"] * 6,
    }
    selected = select_valid_regions(scores)
    region_scores = {
        name: torch.tensor([0.40, 0.60, 0.70, 0.30, 0.50])
        for name in DISTANCE_METHODS
    }
    region_scores["1-confidence"] = 1.0 - scores["confidence"][selected]
    fit = {"references": {name: torch.tensor([0.0, 1.0]) for name in DISTANCE_METHODS}}
    return population, scores, selected, region_scores, fit


class GTInstanceRecoveryTest(unittest.TestCase):
    def test_all_gt_survive_multi_annotation_cross_class_matching_and_misses(self):
        rows = recover_gt_instance_scores(*score_fixture(), positive_iou=0.5)
        self.assertEqual(len(rows), 4 * len(SCORE_METHODS))
        for name in SCORE_METHODS:
            subset = {row["gt_id"]: row for row in rows if row["method"] == name}
            self.assertEqual(set(subset), {"known:10", "known:11", "known:12", "unknown:7"})
            self.assertEqual(subset["known:10"]["same_class_annotations_in_image"], 3)
            self.assertFalse(subset["known:10"]["covered"])
            self.assertEqual(subset["known:10"]["ood_score"], 1.0)
            self.assertEqual(subset["known:10"]["selected_query_id"], -1)
            # The best-IoU GT is known, but the greedy match is an unknown source GT.
            self.assertEqual(subset["unknown:7"]["target"], 1)
            self.assertEqual(subset["unknown:7"]["selected_query_id"], 2)
            self.assertTrue(subset["unknown:7"]["covered"])
            self.assertEqual(
                {row["selected_query_id"] for row in subset.values() if row["covered"]},
                {0, 1, 2},
            )

    def test_cache_scoring_outputs_every_distance_and_confidence(self):
        from unittest.mock import patch
        from evaluate_region_gt_instances import score_gt_cache

        _, cached, _, _, _ = score_fixture()
        rows = []
        for index in range(2):
            row = {
                key: value[index] for key, value in cached.items()
                if isinstance(value, torch.Tensor)
            }
            row.update({key: cached[key][index] for key in (
                "gt_id", "matched_gt_id", "parent_id", "file_name"
            )})
            row["features"] = torch.zeros(4)
            rows.append(row)
        distances = {name: torch.tensor([0.4, 0.6]) for name in DISTANCE_METHODS}
        with patch("evaluate_region_gt_instances.feature_distances", return_value=distances):
            result = score_gt_cache(object(), rows, {}, torch.device("cpu"), batch_size=2)
        for name in SCORE_METHODS:
            self.assertEqual(result[name].shape, (2,))
            self.assertTrue(bool(torch.isfinite(result[name]).all()))
        self.assertTrue(torch.allclose(result["1-confidence"], torch.tensor([0.1, 0.2])))

    def test_duplicate_match_and_background_identity_are_rejected(self):
        for description, mutate, message in [
            (
                "duplicate match",
                lambda scores: scores["matched_gt_id"].__setitem__(1, "known:11"),
                "Invalid or duplicate one-to-one match",
            ),
            (
                "background identity",
                lambda scores: scores["gt_id"].__setitem__(5, "known:10"),
                "Background candidates must not carry GT identities",
            ),
        ]:
            with self.subTest(description=description):
                population, scores, selected, region_scores, fit = score_fixture()
                mutate(scores)
                with self.assertRaisesRegex(ValueError, message):
                    recover_gt_instance_scores(
                        population, scores, selected, region_scores, fit, positive_iou=0.5
                    )


class GTManifestTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="_gt_manifest_test_", dir=Path(__file__).parent
        )
        self.root = Path(self.temporary.name)
        self.known, self.unknown = documents()
        self.known_path = self.root / "ood_dev" / "instances.json"
        self.unknown_path = self.root / "ood_dev" / "unknown_instances.json"
        self.known_path.parent.mkdir()
        self.known_path.write_text(json.dumps(self.known), encoding="utf-8")
        self.unknown_path.write_text(json.dumps(self.unknown), encoding="utf-8")
        self.manifest = {
            "format_version": GT_CACHE_VERSION,
            "save_gt_ids": True,
            "splits": ["ood_dev"],
            "num_images": 1,
            "query_mode": "all",
            "max_positives_per_class": 0,
            "include_unknown": True,
            "positive_iou": 0.5,
            "annotation_sha256": {
                "ood_dev": {
                    "known": hashlib.sha256(self.known_path.read_bytes()).hexdigest(),
                    "unknown": hashlib.sha256(self.unknown_path.read_bytes()).hexdigest(),
                }
            },
        }

    def tearDown(self):
        self.temporary.cleanup()

    def validate(self, manifest):
        validate_gt_manifest(manifest, self.known, self.unknown, self.root, "ood_dev")

    def test_complete_manifest_and_annotation_hash_are_required(self):
        self.validate(self.manifest)
        cases = {
            "legacy cache": ("format_version", 1),
            "missing identities": ("save_gt_ids", False),
            "sampled images": ("num_images", 0),
            "partial queries": ("query_mode", "top100"),
            "capped positives": ("max_positives_per_class", 16),
            "wrong split": ("splits", ["ood_final"]),
            "missing unknown": ("include_unknown", False),
        }
        for description, (field, value) in cases.items():
            with self.subTest(description=description):
                manifest = deepcopy(self.manifest)
                manifest[field] = value
                with self.assertRaises(ValueError):
                    self.validate(manifest)
        changed = deepcopy(self.manifest)
        changed["annotation_sha256"]["ood_dev"]["known"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source annotations differ"):
            self.validate(changed)


if __name__ == "__main__":
    unittest.main()
