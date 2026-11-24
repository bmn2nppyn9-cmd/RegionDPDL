from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest import mock

import torch

from mask_dpdl.data import CandidateCache, ShardWriter
from mask_dpdl.resident import (
    active_swap_bytes, prepare_resident_dataset, public_memory_report,
    require_no_swap, tensor_storage_regions, unlock_dataset_tensors,
)
import train_region_dpdl as training


class ResidentMemoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(__file__).parent / "_resident_cache_test"
        if self.directory.exists():
            shutil.rmtree(self.directory)
        writer = ShardWriter(self.directory, {"feature_dimension": 8}, images_per_shard=1)
        for index, label in enumerate([-1, 0, 1, -1]):
            writer.add_image([{
                "features": torch.randn(8).half(),
                "confidence": torch.tensor(0.2), "mask_quality": torch.tensor(0.8),
                "mask_area": torch.tensor(0.1), "ring_area": torch.tensor(0.2),
                "class_id": torch.tensor(label, dtype=torch.int16),
                "known_class_id": torch.tensor(label, dtype=torch.int16),
                "unknown": torch.tensor(0, dtype=torch.uint8),
                "valid": torch.tensor(label != -1, dtype=torch.uint8),
                "query_id": torch.tensor(index, dtype=torch.int16),
                "image_id": torch.tensor(index, dtype=torch.int64),
                "boxes": torch.tensor([0., 0., 1., 1.]), "iou": torch.tensor(0.5),
                "split_id": torch.tensor(0, dtype=torch.int8),
                "parent_id": f"parent-{index}", "file_name": "unused.png",
            }])
        writer.close()

    def tearDown(self):
        if self.directory.exists():
            shutil.rmtree(self.directory)

    def test_swap_parser_and_explicit_rejection(self):
        table = (
            "Filename Type Size Used Priority\n"
            "/dev/sdc partition 2097152 0 -2\n"
        )
        self.assertEqual(active_swap_bytes(table), 2 * 1024 ** 3)
        self.assertEqual(active_swap_bytes("Filename Type Size Used Priority\n"), 0)
        with self.assertRaisesRegex(RuntimeError, "swap to be disabled"):
            require_no_swap(table)
        require_no_swap("Filename Type Size Used Priority\n")

    def test_preload_and_lock_all_tensor_storages(self):
        dataset = CandidateCache(self.directory, preload=True)
        self.assertEqual(len(dataset._loaded_shards), 4)
        expected = sum(region[1] for region in tensor_storage_regions(dataset))
        with mock.patch("mask_dpdl.resident.require_no_swap"), \
                mock.patch("mask_dpdl.resident.active_swap_bytes", return_value=0):
            lock = prepare_resident_dataset(dataset, reserve_bytes=0)
        try:
            self.assertEqual(lock["locked_tensor_bytes"], expected)
            self.assertEqual(lock["loaded_shards"], 4)
            self.assertGreater(lock["locked_storages"], 0)
            self.assertNotIn("_regions", public_memory_report(lock))
        finally:
            unlock_dataset_tensors(lock)
        self.assertEqual(lock["_regions"], [])

    def test_capacity_preflight_fails_before_preloading(self):
        dataset = CandidateCache(self.directory)
        with mock.patch("mask_dpdl.resident.require_no_swap"), \
                mock.patch("mask_dpdl.resident.linux_memory_status", return_value={"MemAvailable": 1}):
            with self.assertRaisesRegex(RuntimeError, "Insufficient available physical memory"):
                prepare_resident_dataset(dataset, reserve_bytes=0)
        self.assertEqual(len(dataset._loaded_shards), 1)


class CheckpointResumeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "_training_resume_test"
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir()
        self.cache = self.root / "cache"
        writer = ShardWriter(self.cache, {
            "feature_dimension": 8, "known_original_ids": [0, 1],
            "holdout_original_id": -1, "known_classes": ["a", "b"],
        }, images_per_shard=2)
        torch.manual_seed(100)
        for index in range(12):
            label = [-1, 0, 1][index % 3]
            writer.add_image([{
                "features": torch.randn(8).half(),
                "confidence": torch.tensor(0.2), "mask_quality": torch.tensor(0.8),
                "mask_area": torch.tensor(0.1), "ring_area": torch.tensor(0.2),
                "class_id": torch.tensor(label, dtype=torch.int16),
                "known_class_id": torch.tensor(label, dtype=torch.int16),
                "unknown": torch.tensor(0, dtype=torch.uint8),
                "valid": torch.tensor(label != -1, dtype=torch.uint8),
                "query_id": torch.tensor(index, dtype=torch.int16),
                "image_id": torch.tensor(index, dtype=torch.int64),
                "boxes": torch.tensor([0., 0., 1., 1.]), "iou": torch.tensor(0.5),
                "split_id": torch.tensor(0, dtype=torch.int8),
                "parent_id": f"parent-{index}", "file_name": "unused.png",
            }])
        writer.close()

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def arguments(self, output: Path, resume: bool = False) -> list[str]:
        arguments = [
            "--cache", str(self.cache), "--output", str(output), "--device", "cpu",
            "--epochs", "2", "--steps-per-epoch", "3", "--batch-size", "6",
            "--embedding-dim", "4", "--bridge-hidden", "8", "--bridge-blocks", "1",
            "--normal-prototypes", "2", "--checkpoint-interval-steps", "1",
            "--seed", "123",
        ]
        if resume:
            arguments.append("--resume")
        return arguments

    def run_training(self, output: Path, resume: bool = False):
        with contextlib.redirect_stdout(io.StringIO()):
            return training.main(self.arguments(output, resume))

    def test_mid_epoch_resume_matches_uninterrupted_bridge_training(self):
        full = self.root / "full"
        resumed = self.root / "resumed"
        self.run_training(full)
        original_save = training.atomic_save
        injected = {"done": False}

        def interrupt_after_first_checkpoint(payload, path):
            original_save(payload, path)
            if path.name == "last.pt" and not injected["done"]:
                injected["done"] = True
                raise KeyboardInterrupt("synthetic interruption after durable checkpoint")

        with mock.patch.object(training, "atomic_save", side_effect=interrupt_after_first_checkpoint):
            with self.assertRaisesRegex(KeyboardInterrupt, "synthetic interruption"):
                self.run_training(resumed)
        checkpoint = torch.load(resumed / "last.pt", map_location="cpu", weights_only=False)
        self.assertEqual((checkpoint["epoch"], checkpoint["step"], checkpoint["epoch_complete"]),
                         (0, 1, False))
        self.run_training(resumed, resume=True)
        expected = torch.load(full / "region_dpdl.pt", map_location="cpu", weights_only=False)
        actual = torch.load(resumed / "region_dpdl.pt", map_location="cpu", weights_only=False)
        self.assertEqual(expected["model_config"], actual["model_config"])
        for name, value in expected["model"].items():
            self.assertTrue(torch.equal(value, actual["model"][name]), name)
        expected_history = [
            {key: value for key, value in record.items() if key != "elapsed_seconds"}
            for record in json.loads((full / "region_metrics.json").read_text())["epochs"]
        ]
        actual_history = [
            {key: value for key, value in record.items() if key != "elapsed_seconds"}
            for record in json.loads((resumed / "region_metrics.json").read_text())["epochs"]
        ]
        self.assertEqual(actual_history, expected_history)

    def test_resume_rejects_changed_cache_or_mode_and_preserves_output_guard(self):
        output = self.root / "guarded"
        self.run_training(output)
        with self.assertRaisesRegex(SystemExit, "Refusing to overwrite"):
            self.run_training(output)
        arguments = self.arguments(output, resume=True)
        arguments[arguments.index("--epochs") + 1] = "3"
        with self.assertRaisesRegex(ValueError, "Resume configuration mismatch"):
            training.main(arguments)
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        checkpoint["training_signature"]["cache_manifest_sha256"] = "wrong"
        training.atomic_save(checkpoint, output / "last.pt")
        with self.assertRaisesRegex(ValueError, "Resume configuration mismatch"):
            training.main(self.arguments(output, resume=True))


if __name__ == "__main__":
    unittest.main()
