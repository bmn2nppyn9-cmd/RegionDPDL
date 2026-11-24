from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from cache_region_features import restore_shards
from mask_dpdl.data import CandidateCache, ShardWriter


KNOWN_TO_FOLD = {0: 0, 2: 1}
HOLDOUT = 4


def make_records() -> list[list[dict]]:
    return [
        [
            {"image_id": 0, "file_name": "train/image_0.jpg"},
            {"image_id": 1, "file_name": "train/image_1.jpg"},
            {"image_id": 2, "file_name": "train/image_2.jpg"},
        ],
        [
            {"image_id": 3, "file_name": "train_crop/image_3__x0.jpg", "parent_id": "image_3"},
            {"image_id": 4, "file_name": "train_crop/image_4__x0.jpg", "parent_id": "image_4"},
            {"image_id": 5, "file_name": "train_crop/image_5__x0.jpg", "parent_id": "image_5"},
        ],
    ]


def make_sample(record: dict, split_id: int, original_class: int) -> dict:
    valid = int(original_class != -1)
    unknown = int(valid and original_class == HOLDOUT)
    known_class = KNOWN_TO_FOLD.get(original_class, -2) if valid else -1
    image_id = int(record["image_id"])
    parent_id = str(
        record.get("parent_id") or Path(record["file_name"]).stem.split("__x")[0]
    )
    return {
        "features": torch.full((4,), float(image_id), dtype=torch.float16),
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
        "split_id": torch.tensor(split_id, dtype=torch.int8),
        "parent_id": parent_id,
        "file_name": str(record["file_name"]),
    }


class RestoreShardsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="_resume_test_", dir=Path(__file__).parent
        )
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def directory(self, name: str) -> Path:
        path = self.root / name
        path.mkdir()
        return path

    def writer(self, directory: Path, images_per_shard: int = 2, feature_dimension: int = 4):
        return ShardWriter(
            directory,
            {"feature_dimension": feature_dimension},
            images_per_shard,
            temporary_suffix=".resume-test.tmp",
        )

    def populate(self, writer: ShardWriter, count: int, classes=None):
        records = make_records()
        classes = classes or [0, 4, 2, -1, -1, 0]
        ordered = [(split_id, record) for split_id, split in enumerate(records) for record in split]
        for split_id, record in ordered[:count]:
            writer.add_image([make_sample(record, split_id, classes[record["image_id"]])])

    def test_resume_appends_and_restores_labels_order_and_totals(self):
        directory = self.directory("success")
        original = self.writer(directory)
        self.populate(original, 4)
        original_shards = {
            path.name: path.read_bytes() for path in directory.glob("shard_*.pt")
        }
        damaged_temporary = directory / "shard_00002.pt.tmp"
        damaged_temporary.write_bytes(b"disk-full partial write")
        temporary_bytes = damaged_temporary.read_bytes()

        resumed = self.writer(directory)
        totals = restore_shards(resumed, make_records(), KNOWN_TO_FOLD, HOLDOUT)
        self.assertEqual(
            totals, {"positive": 3, "unknown": 1, "background": 1, "images": 4}
        )
        self.assertEqual(resumed.total_images, 4)
        self.assertEqual([shard["file"] for shard in resumed.shards], [
            "shard_00000.pt", "shard_00001.pt"
        ])

        records = make_records()
        for split_id, record in [(1, records[1][1]), (1, records[1][2])]:
            resumed.add_image([
                make_sample(record, split_id, [-1, 0][record["image_id"] - 4])
            ])
        manifest = resumed.close()

        self.assertEqual(manifest["num_images"], 6)
        self.assertEqual(manifest["num_samples"], 6)
        self.assertEqual([shard["file"] for shard in manifest["shards"]], [
            "shard_00000.pt", "shard_00001.pt", "shard_00002.pt"
        ])
        dataset = CandidateCache(directory)
        self.assertEqual([int(dataset[index]["image_id"]) for index in range(6)], list(range(6)))
        self.assertEqual(dataset.known_class_id.tolist(), [0, -2, 1, -1, -1, 0])
        self.assertEqual(dataset.unknown.tolist(), [0, 1, 0, 0, 0, 0])
        self.assertEqual(dataset.valid.tolist(), [1, 1, 1, 0, 0, 1])
        self.assertEqual(
            [int(dataset[index]["split_id"]) for index in range(6)], [0, 0, 0, 1, 1, 1]
        )
        self.assertEqual(damaged_temporary.read_bytes(), temporary_bytes)
        for filename, contents in original_shards.items():
            self.assertEqual((directory / filename).read_bytes(), contents)

    def test_resume_normalizes_detectron2_relative_and_absolute_file_names(self):
        directory = self.directory("normalized_file_names")
        cached_records = make_records()
        for records in cached_records:
            for record in records:
                record["file_name"] = str(Path(record["file_name"]).resolve())
        original = self.writer(directory)
        ordered = [
            (split_id, record)
            for split_id, records in enumerate(cached_records)
            for record in records
        ]
        for split_id, record in ordered[:2]:
            original.add_image([
                make_sample(record, split_id, [0, 4][record["image_id"]])
            ])

        resumed = self.writer(directory)
        totals = restore_shards(resumed, make_records(), KNOWN_TO_FOLD, HOLDOUT)
        self.assertEqual(totals["images"], 2)
        self.assertEqual(totals["positive"], 2)
        self.assertEqual(totals["unknown"], 1)

    def test_resume_uses_mmap_cached_paths_and_reports_progress(self):
        directory = self.directory("mmap_and_progress")
        cached_records = make_records()
        for records in cached_records:
            for record in records:
                record["file_name"] = str(Path(record["file_name"]).resolve())
        original = self.writer(directory)
        for split_id, record in [(0, cached_records[0][0]), (0, cached_records[0][1])]:
            sample = make_sample(record, split_id, [0, 4][record["image_id"]])
            original.add_image([sample, sample])

        output = io.StringIO()
        original_resolve = Path.resolve
        with (
            mock.patch("cache_region_features.torch.load", wraps=torch.load) as load,
            mock.patch.object(
                Path, "resolve", autospec=True,
                side_effect=lambda path: original_resolve(path),
            ) as resolve,
            redirect_stdout(output),
        ):
            restore_shards(self.writer(directory), make_records(), KNOWN_TO_FOLD, HOLDOUT)

        self.assertEqual(load.call_count, 1)
        self.assertIs(load.call_args.kwargs["mmap"], True)
        image_path_calls = [
            call for call in resolve.call_args_list if "image_" in str(call.args[0])
        ]
        self.assertEqual(len(image_path_calls), 4)
        self.assertIn("[resume 1/1] shard_00000.pt samples=4 elapsed=", output.getvalue())

    def test_rejects_missing_discontinuous_corrupt_and_empty_shards(self):
        empty_directory = self.directory("no_shards")
        with self.assertRaisesRegex(RuntimeError, "no complete"):
            restore_shards(self.writer(empty_directory), make_records(), KNOWN_TO_FOLD, HOLDOUT)

        gap_directory = self.directory("gap")
        original = self.writer(gap_directory)
        self.populate(original, 4)
        (gap_directory / "shard_00001.pt").rename(gap_directory / "shard_00002.pt")
        with self.assertRaisesRegex(RuntimeError, "not contiguous"):
            restore_shards(self.writer(gap_directory), make_records(), KNOWN_TO_FOLD, HOLDOUT)

        corrupt_directory = self.directory("corrupt")
        original = self.writer(corrupt_directory, images_per_shard=1)
        self.populate(original, 1)
        (corrupt_directory / "shard_00000.pt").write_bytes(b"not a torch file")
        with self.assertRaisesRegex(RuntimeError, "failed to load"):
            restore_shards(
                self.writer(corrupt_directory, images_per_shard=1),
                make_records(), KNOWN_TO_FOLD, HOLDOUT,
            )

        zero_directory = self.directory("empty")
        original = self.writer(zero_directory, images_per_shard=1)
        original.add_image([])
        with self.assertRaisesRegex(RuntimeError, "empty shard"):
            restore_shards(
                self.writer(zero_directory, images_per_shard=1),
                make_records(), KNOWN_TO_FOLD, HOLDOUT,
            )

    def test_rejects_incompatible_data_features_and_labels(self):
        feature_directory = self.directory("features")
        original = self.writer(feature_directory)
        self.populate(original, 2)
        with self.assertRaisesRegex(RuntimeError, "incompatible feature shape"):
            restore_shards(
                self.writer(feature_directory, feature_dimension=8),
                make_records(), KNOWN_TO_FOLD, HOLDOUT,
            )

        label_directory = self.directory("labels")
        original = self.writer(label_directory)
        self.populate(original, 2)
        with self.assertRaisesRegex(RuntimeError, "cached labels are incompatible"):
            restore_shards(self.writer(label_directory), make_records(), KNOWN_TO_FOLD, -1)

        data_directory = self.directory("data")
        original = self.writer(data_directory)
        self.populate(original, 2)
        changed_records = make_records()
        changed_records[0][1]["file_name"] = "train/changed.jpg"
        with self.assertRaisesRegex(RuntimeError, "does not match the selected data order"):
            restore_shards(self.writer(data_directory), changed_records, KNOWN_TO_FOLD, HOLDOUT)


if __name__ == "__main__":
    unittest.main()
