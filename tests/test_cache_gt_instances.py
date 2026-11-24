from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from cache_region_features import (
    greedy_instance_assignment, instance_source_gt_ids, restore_shards,
)
from mask_dpdl.data import CandidateCache, GT_CACHE_VERSION, ShardWriter


def sample(gt_id: str, matched_gt_id: str, original_class: int = 0) -> dict:
    valid = int(original_class >= 0)
    return {
        "features": torch.zeros(4, dtype=torch.float16),
        "confidence": torch.tensor(0.8),
        "mask_quality": torch.tensor(0.8),
        "mask_area": torch.tensor(0.1),
        "ring_area": torch.tensor(0.2),
        "class_id": torch.tensor(original_class, dtype=torch.int16),
        "known_class_id": torch.tensor(0 if valid else -1, dtype=torch.int16),
        "unknown": torch.tensor(0, dtype=torch.uint8),
        "valid": torch.tensor(valid, dtype=torch.uint8),
        "query_id": torch.tensor(0, dtype=torch.int16),
        "image_id": torch.tensor(1, dtype=torch.int64),
        "boxes": torch.tensor([0.0, 0.0, 1.0, 1.0]),
        "iou": torch.tensor(0.9 if valid else 0.0),
        "matched_iou": torch.tensor(0.8 if matched_gt_id else 0.0),
        "split_id": torch.tensor(0, dtype=torch.int8),
        "parent_id": "image_1",
        "file_name": "image_1.png",
        "gt_id": gt_id,
        "matched_gt_id": matched_gt_id,
    }


class GreedyAssignmentTest(unittest.TestCase):
    def test_score_ordered_class_agnostic_one_to_one_matching(self):
        ious = torch.tensor([
            [0.90, 0.80, 0.00],
            [0.85, 0.70, 0.00],
            [0.00, 0.95, 0.00],
            [0.00, 0.00, 0.60],
        ])
        confidence = torch.tensor([0.90, 0.80, 0.95, 0.10])
        matched, matched_iou = greedy_instance_assignment(ious, confidence, [0, 1, 2, 3])
        self.assertEqual(matched.tolist(), [0, -1, 1, 2])
        self.assertTrue(torch.allclose(
            matched_iou, torch.tensor([0.90, 0.00, 0.95, 0.60])
        ))

    def test_source_identity_comes_from_mapper_field_not_instance_position(self):
        class FakeInstances:
            gt_source_ids = torch.tensor([11, 4])

            def __len__(self):
                return 2

            @staticmethod
            def has(name):
                return name == "gt_source_ids"

        record = {"_gt_id_map": {11: "known:9", 4: "unknown:3"}}
        self.assertEqual(instance_source_gt_ids(record, FakeInstances()), ["known:9", "unknown:3"])


class GTCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="_gt_cache_test_", dir=Path(__file__).parent
        )
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def writer(self, name):
        return ShardWriter(
            self.root / name, {"feature_dimension": 4, "positive_iou": 0.5},
            images_per_shard=1, cache_version=GT_CACHE_VERSION,
        )

    @staticmethod
    def records():
        return [[{
            "image_id": 1, "file_name": "image_1.png",
            "_gt_class_by_id": {"known:7": 0, "known:8": 0},
        }]]

    def test_v2_roundtrip_resume_and_legacy_compatibility(self):
        writer = self.writer("v2")
        writer.add_image([
            sample("known:7", "known:7"),
            sample("known:8", ""),
            sample("", "", original_class=-1),
        ])
        manifest = writer.close()
        self.assertEqual(manifest["format_version"], 2)
        dataset = CandidateCache(self.root / "v2")
        self.assertEqual(dataset[0]["gt_id"], "known:7")
        self.assertEqual(dataset[1]["matched_gt_id"], "")
        self.assertEqual(float(dataset[0]["matched_iou"]), 0.800000011920929)

        resumed = self.writer("v2")
        totals = restore_shards(
            resumed, self.records(), {0: 0}, -1, save_gt_ids=True,
        )
        self.assertEqual(totals["matched_instances"], 1)
        self.assertEqual(totals["positive"], 2)

        legacy = ShardWriter(self.root / "v1", {"feature_dimension": 4}, images_per_shard=1)
        row = sample("ignored", "ignored")
        for field in ("gt_id", "matched_gt_id", "matched_iou"):
            del row[field]
        legacy.add_image([row])
        self.assertEqual(legacy.close()["format_version"], 1)
        self.assertNotIn("gt_id", CandidateCache(self.root / "v1")[0])

    def test_resume_rejects_duplicate_gt_assignment(self):
        writer = self.writer("duplicate")
        writer.add_image([
            sample("known:7", "known:7"),
            sample("known:8", "known:7"),
        ])
        writer.close()
        with self.assertRaisesRegex(RuntimeError, "invalid one-to-one"):
            restore_shards(
                self.writer("duplicate"), self.records(), {0: 0}, -1, save_gt_ids=True,
            )


if __name__ == "__main__":
    unittest.main()
