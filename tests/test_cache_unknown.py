from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

from cache_region_features import (
    KNOWN_CLASSES,
    UNKNOWN_CLASSES,
    candidate_label,
    load_records,
    merge_coco_with_unknown,
    restore_shards,
)
from mask_dpdl.data import ShardWriter

try:  # the registration checks below need the Detectron2 catalog
    import detectron2  # noqa: F401
    HAS_DETECTRON2 = True
except Exception:  # pragma: no cover - depends on the environment
    HAS_DETECTRON2 = False


def categories(names, supercategory):
    return [
        {"id": index, "name": name, "supercategory": supercategory}
        for index, name in enumerate(names, 1)
    ]


def annotation(annotation_id, image_id, category_id):
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [0, 0, 10, 10],
        "area": 100,
        "iscrowd": 0,
    }


class UnknownAnnotationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="_unknown_cache_test_", dir=Path(__file__).parent
        )
        self.root = Path(self.temporary.name)
        self.data_root = self.root / "data"
        self.split_root = self.data_root / "ood_dev"
        self.split_root.mkdir(parents=True)
        self.cache_root = self.root / "cache"
        self.known_path = self.split_root / "instances.json"
        self.unknown_path = self.split_root / "unknown_instances.json"
        self.known = {
            "info": {"description": "known"},
            "images": [
                {"id": 10, "file_name": "known.png", "width": 20, "height": 20},
                {"id": 20, "file_name": "other.png", "width": 20, "height": 20},
            ],
            "annotations": [annotation(7, 10, 1), annotation(8, 20, 5)],
            "categories": categories(KNOWN_CLASSES, "defect"),
        }
        self.unknown = {
            "info": {"description": "unknown"},
            "images": [{"id": 999, "file_name": "must_not_be_merged.png"}],
            "annotations": [annotation(index + 6, 10, category_id)
                            for index, category_id in enumerate([1, 2, 3, 4], 1)],
            "categories": categories(UNKNOWN_CLASSES, "unknown"),
        }
        self.known_path.write_text(json.dumps(self.known, ensure_ascii=False), encoding="utf-8")
        self.unknown_path.write_text(
            json.dumps(self.unknown, ensure_ascii=False), encoding="utf-8"
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_merge_remaps_categories_and_ids_without_touching_sources(self):
        known_before = self.known_path.read_bytes()
        unknown_before = self.unknown_path.read_bytes()
        output = merge_coco_with_unknown(
            self.known_path,
            self.unknown_path,
            self.cache_root / "registration_annotations" / "ood_dev_with_unknown.json",
        )
        merged = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(merged["images"], self.known["images"])
        self.assertEqual([category["id"] for category in merged["categories"]], list(range(1, 10)))
        self.assertEqual(
            [category["name"] for category in merged["categories"]],
            KNOWN_CLASSES + UNKNOWN_CLASSES,
        )
        self.assertEqual(
            [item["category_id"] for item in merged["annotations"]], [1, 5, 6, 7, 8, 9]
        )
        annotation_ids = [item["id"] for item in merged["annotations"]]
        self.assertEqual(len(annotation_ids), len(set(annotation_ids)))
        self.assertEqual(self.known_path.read_bytes(), known_before)
        self.assertEqual(self.unknown_path.read_bytes(), unknown_before)

    def test_load_records_uses_shared_images_and_contiguous_unknown_classes(self):
        records, registration, metadata = self.load_with_fake_detectron2(
            include_unknown=True, image_root=self.data_root / "ood_test" / "images"
        )
        self.assertEqual(Path(registration["image_root"]), self.data_root / "ood_test" / "images")
        self.assertEqual(
            Path(registration["json_file"]),
            self.cache_root / "registration_annotations" / "ood_dev_with_unknown.json",
        )
        self.assertEqual(metadata["thing_classes"], KNOWN_CLASSES + UNKNOWN_CLASSES)
        self.assertEqual(
            metadata["thing_dataset_id_to_contiguous_id"],
            {category_id: category_id - 1 for category_id in range(1, 10)},
        )
        self.assertEqual(
            records[0]["file_name"], str(self.data_root / "ood_test" / "images" / "known.png")
        )
        self.assertEqual(
            [item["category_id"] for item in records[0]["annotations"]], [0, 5, 6, 7, 8]
        )

    @unittest.skipUnless(HAS_DETECTRON2, "Detectron2 is required for COCO registration")
    def test_detectron2_registration_produces_original_ids_0_to_8(self):
        image_root = self.data_root / "ood_test" / "images"
        records = load_records(
            self.data_root,
            "ood_dev",
            include_unknown=True,
            output=self.cache_root,
            image_root=image_root,
        )
        self.assertEqual(
            [item["category_id"] for item in records[0]["annotations"]], [0, 5, 6, 7, 8]
        )
        self.assertEqual(records[0]["file_name"], str(image_root / "known.png"))

    @unittest.skipUnless(HAS_DETECTRON2, "Detectron2 is required for COCO registration")
    def test_gt_identity_keeps_source_namespace_and_registration_index(self):
        records = load_records(
            self.data_root, "ood_dev", include_unknown=True, output=self.cache_root,
            image_root=self.data_root / "ood_test" / "images", preserve_gt_ids=True,
        )
        self.assertTrue(records[0]["_preserve_gt_ids"])
        self.assertEqual(records[0]["_gt_id_map"], {
            1: "known:7", 3: "unknown:7", 4: "unknown:8", 5: "unknown:9", 6: "unknown:10",
        })
        self.assertEqual(
            [item["gt_source_id"] for item in records[0]["annotations"]], [1, 3, 4, 5, 6]
        )
        self.assertEqual(records[0]["_gt_class_by_id"]["known:7"], 0)
        self.assertEqual(records[0]["_gt_class_by_id"]["unknown:7"], 5)

    def test_default_registration_is_unchanged(self):
        records, registration, metadata = self.load_with_fake_detectron2(include_unknown=False)
        self.assertEqual(Path(registration["json_file"]), self.known_path)
        self.assertEqual(Path(registration["image_root"]), self.split_root / "images")
        self.assertEqual(metadata["thing_classes"], KNOWN_CLASSES)
        self.assertEqual(records[0]["annotations"][0]["category_id"], 0)
        self.assertFalse((self.cache_root / "registration_annotations").exists())

    def load_with_fake_detectron2(self, include_unknown, image_root=None):
        registrations = []
        metadata_by_name = {}
        datasets = {}

        class Metadata:
            def __init__(self):
                self.values = {}

            def set(self, **values):
                self.values.update(values)
                return self

        class MetadataCatalog:
            @classmethod
            def list(cls):
                return list(metadata_by_name)

            @classmethod
            def get(cls, name):
                return metadata_by_name.setdefault(name, Metadata())

        class DatasetCatalog:
            @classmethod
            def get(cls, name):
                return datasets[name]

        def register_coco_instances(name, _metadata, json_file, image_root):
            registrations.append({"json_file": json_file, "image_root": image_root})
            coco = json.loads(Path(json_file).read_text(encoding="utf-8"))
            ordered_categories = sorted(coco["categories"], key=lambda item: item["id"])
            id_mapping = {
                category["id"]: index for index, category in enumerate(ordered_categories)
            }
            MetadataCatalog.get(name).set(
                thing_classes=[category["name"] for category in ordered_categories],
                thing_dataset_id_to_contiguous_id=id_mapping,
            )
            annotations_by_image = {}
            for item in coco["annotations"]:
                mapped = dict(item)
                mapped["category_id"] = id_mapping[item["category_id"]]
                annotations_by_image.setdefault(item["image_id"], []).append(mapped)
            datasets[name] = [
                {
                    "image_id": image["id"],
                    "file_name": str(Path(image_root) / image["file_name"]),
                    "annotations": annotations_by_image.get(image["id"], []),
                }
                for image in coco["images"]
            ]

        data_module = types.ModuleType("detectron2.data")
        data_module.DatasetCatalog = DatasetCatalog
        data_module.MetadataCatalog = MetadataCatalog
        datasets_module = types.ModuleType("detectron2.data.datasets")
        datasets_module.register_coco_instances = register_coco_instances
        detectron2_module = types.ModuleType("detectron2")
        detectron2_module.data = data_module
        modules = {
            "detectron2": detectron2_module,
            "detectron2.data": data_module,
            "detectron2.data.datasets": datasets_module,
        }
        with mock.patch.dict(sys.modules, modules):
            records = load_records(
                self.data_root,
                "ood_dev",
                include_unknown=include_unknown,
                output=self.cache_root,
                image_root=image_root,
            )
        return records, registrations[0], next(iter(metadata_by_name.values())).values


class UnknownLabelTest(unittest.TestCase):
    def test_known_unknown_holdout_and_background_labels(self):
        known_to_fold = {original: original for original in range(5)}
        for original in range(5):
            self.assertEqual(candidate_label(original, known_to_fold, -1, True), (original, 0, 1))
        for original in range(5, 9):
            self.assertEqual(candidate_label(original, known_to_fold, -1, True), (-2, 1, 1))
        self.assertEqual(candidate_label(4, {0: 0}, 4, True), (-2, 1, 1))
        self.assertEqual(candidate_label(-1, known_to_fold, -1, True), (-1, 0, 0))

    def test_resume_accepts_external_unknown_only_with_matching_setting(self):
        with tempfile.TemporaryDirectory(
            prefix="_unknown_resume_test_", dir=Path(__file__).parent
        ) as temporary:
            output = Path(temporary)
            records = [[
                {"image_id": 0, "file_name": "known.png"},
                {"image_id": 1, "file_name": "unknown.png"},
                {"image_id": 2, "file_name": "background.png"},
            ]]
            original = ShardWriter(output, {"feature_dimension": 4}, images_per_shard=3)
            for record, original_class in zip(records[0], [0, 6, -1]):
                original.add_image([self.sample(record, original_class)])

            resumed = ShardWriter(output, {"feature_dimension": 4}, images_per_shard=3)
            totals = restore_shards(resumed, records, {0: 0}, -1, include_unknown=True)
            self.assertEqual(
                totals, {"positive": 2, "unknown": 1, "background": 1, "images": 3}
            )
            self.assertEqual(resumed.shards[0]["known_class_id"], [0, -2, -1])
            self.assertEqual(resumed.shards[0]["unknown"], [0, 1, 0])
            self.assertEqual(resumed.shards[0]["valid"], [1, 1, 0])

            incompatible = ShardWriter(output, {"feature_dimension": 4}, images_per_shard=3)
            with self.assertRaisesRegex(RuntimeError, "cached labels are incompatible"):
                restore_shards(incompatible, records, {0: 0}, -1, include_unknown=False)

    @staticmethod
    def sample(record, original_class):
        known_class, unknown, valid = candidate_label(original_class, {0: 0}, -1, True)
        image_id = record["image_id"]
        return {
            "features": torch.zeros(4, dtype=torch.float16),
            "confidence": torch.tensor(0.2),
            "mask_quality": torch.tensor(0.8),
            "mask_area": torch.tensor(0.1),
            "ring_area": torch.tensor(0.2),
            "class_id": torch.tensor(original_class, dtype=torch.int16),
            "known_class_id": torch.tensor(known_class, dtype=torch.int16),
            "unknown": torch.tensor(unknown, dtype=torch.uint8),
            "valid": torch.tensor(valid, dtype=torch.uint8),
            "query_id": torch.tensor(0, dtype=torch.int16),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "boxes": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            "iou": torch.tensor(0.5),
            "split_id": torch.tensor(0, dtype=torch.int8),
            "parent_id": Path(record["file_name"]).stem,
            "file_name": record["file_name"],
        }


if __name__ == "__main__":
    unittest.main()
