from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest
from unittest import mock

import numpy as np
import torch

from mask_dpdl.data import BalancedRegionBatchSampler, CandidateCache, ShardWriter, stable_group_split
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.models import ABCGate, RegionDPDL
from mask_dpdl.region import pool_region_features


class RegionPoolingTest(unittest.TestCase):
    def test_shapes_and_gradients(self):
        torch.manual_seed(1)
        features = torch.randn(1, 4, 8, 8, requires_grad=True)
        logits = torch.full((1, 2, 8, 8), -8.0, requires_grad=True)
        with torch.no_grad():
            logits[0, 0, 2:6, 2:6] = 8.0
        boxes = torch.tensor([[[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.25, 0.25]]])
        result = pool_region_features(features, logits, boxes, [(32, 32)], (32, 32), query_chunk=1)
        self.assertEqual(result["features"].shape, (1, 2, 16))
        self.assertEqual(result["mask_quality"].shape, (1, 2))
        self.assertTrue(torch.isfinite(result["features"]).all())
        self.assertGreater(float(result["mask_quality"][0, 0]), 0.9)
        result["features"].sum().backward()
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


class RegionDPDLTest(unittest.TestCase):
    def make_model(self):
        return RegionDPDL(
            feature_dimension=16, embedding_dimension=8, num_known=2,
            normal_prototypes=3, bridge_hidden=16, bridge_blocks=2, bridge_noise=0.1,
        )

    def test_loss_and_backward(self):
        torch.manual_seed(2)
        model = self.make_model()
        features = torch.randn(12, 16)
        labels = torch.tensor([-1, 0, 1] * 4)
        losses = model.loss(features, labels, bridge_steps=2)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        outputs = model(features, bridge_steps=3)
        self.assertEqual(outputs["A"].shape, (12,))
        self.assertEqual(outputs["B"].shape, (12,))
        model.normalizer.fit(outputs["A"].detach(), outputs["B"].detach())
        a, b = model.normalized_scores(outputs["A"], outputs["B"])
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.isfinite(b).all())


class GateTest(unittest.TestCase):
    def test_all_modes_and_backward(self):
        a, b = torch.randn(9), torch.randn(9)
        confidence, quality = torch.rand(9), torch.rand(9)
        unknown = torch.tensor([0, 0, 1] * 3)
        valid = torch.tensor([0, 1, 1] * 3)
        for mode in ["abc_dynamic", "abc_fixed", "c_only", "a_c", "b_c"]:
            gate = ABCGate(hidden_dimension=8, mode=mode)
            outputs = gate(a, b, confidence, quality)
            self.assertTrue(((outputs["U"] >= 0) & (outputs["U"] <= 1)).all())
            self.assertTrue(((outputs["U"] - outputs["V"] <= 1e-6)).all())
            self.assertTrue(torch.allclose(outputs["weights"].sum(-1), torch.ones(9), atol=1e-6))
            loss = gate.loss(outputs, unknown, valid)["loss"]
            loss.backward()
        self.assertEqual(len(list(gate.parameters())), len(list(gate.parameters())))

    def test_validity_can_suppress_high_deviation(self):
        gate = ABCGate(hidden_dimension=8)
        final = gate.validity_network[-1]
        torch.nn.init.zeros_(final.weight)
        torch.nn.init.constant_(final.bias, -100.0)
        outputs = gate(torch.full((2,), 10.0), torch.full((2,), 10.0),
                       torch.zeros(2), torch.ones(2))
        self.assertTrue(torch.all(outputs["U"] < 1e-6))


class DataAndMetricsTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(__file__).parent / "_cache_test"
        if self.directory.exists():
            shutil.rmtree(self.directory)

    def tearDown(self):
        if self.directory.exists():
            shutil.rmtree(self.directory)

    def sample(self, index, label, unknown=0):
        return {
            "features": torch.randn(16).half(),
            "confidence": torch.tensor(0.2), "mask_quality": torch.tensor(0.8),
            "mask_area": torch.tensor(0.1), "ring_area": torch.tensor(0.2),
            "class_id": torch.tensor(label, dtype=torch.int16),
            "known_class_id": torch.tensor(label, dtype=torch.int16),
            "unknown": torch.tensor(unknown, dtype=torch.uint8),
            "valid": torch.tensor(label != -1, dtype=torch.uint8),
            "query_id": torch.tensor(index, dtype=torch.int16),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "boxes": torch.tensor([0., 0., 1., 1.]), "iou": torch.tensor(0.5),
            "split_id": torch.tensor(0, dtype=torch.int8),
            "parent_id": f"parent-{index // 2}", "file_name": "unused.png",
        }

    def test_cache_roundtrip_and_balanced_sampler(self):
        writer = ShardWriter(self.directory, {"feature_dimension": 16}, images_per_shard=2)
        writer.add_image([self.sample(0, -1), self.sample(1, 0)])
        writer.add_image([self.sample(2, -1), self.sample(3, 1)])
        writer.add_image([self.sample(4, -2, unknown=1)])
        writer.close()
        dataset = CandidateCache(self.directory)
        self.assertEqual(len(dataset), 5)
        self.assertEqual(dataset[3]["features"].shape, (16,))
        sampler = BalancedRegionBatchSampler(dataset, batch_size=6, steps_per_epoch=2)
        for batch in sampler:
            self.assertEqual(len(batch), 6)
            self.assertNotIn(4, batch)

    def test_candidate_cache_loads_each_shard_once_with_interleaved_access(self):
        writer = ShardWriter(self.directory, {"feature_dimension": 16}, images_per_shard=1)
        labels = [-1, 0, 1]
        for index, label in enumerate(labels):
            sample = self.sample(index, label)
            sample["features"].fill_(index)
            writer.add_image([sample])
        writer.close()
        dataset = CandidateCache(self.directory)

        with mock.patch("mask_dpdl.data.torch.load", wraps=torch.load) as load:
            for index in [0, 1, 0, 2, 1, 2, 0]:
                sample = dataset[index]
                self.assertEqual(int(sample["image_id"]), index)
                self.assertEqual(int(sample["known_class_id"]), labels[index])
                self.assertTrue(torch.equal(
                    sample["features"], torch.full((16,), float(index))
                ))

        self.assertEqual(load.call_count, 3)
        loaded_files = sorted(Path(call.args[0]).name for call in load.call_args_list)
        self.assertEqual(loaded_files, ["shard_00000.pt", "shard_00001.pt", "shard_00002.pt"])

    def test_group_split_and_metrics(self):
        parents, unknown, valid = [], [], []
        for group in range(20):
            for label in [-1, 0, 1]:
                parents.append(f"parent-{group}")
                unknown.append(int(label == 1))
                valid.append(int(label != -1))
        train, validation = stable_group_split(parents, unknown, valid, seed=3)
        self.assertFalse(set(np.asarray(parents)[train]) & set(np.asarray(parents)[validation]))
        self.assertTrue((validation & (np.asarray(unknown) == 1)).any())
        metrics = binary_metrics(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0, 0, 1, 1]))
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)
        self.assertAlmostEqual(metrics["fpr95"], 0.0)


if __name__ == "__main__":
    unittest.main()
