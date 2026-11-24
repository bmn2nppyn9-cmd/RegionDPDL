from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import evaluate_vccg
import fit_vccg_conformal
import score_bridge_v2
import train_vccg_gate
from mask_dpdl.bridge_v2 import BridgeBv2
from mask_dpdl.data import CandidateCache, ShardWriter, save_score_cache
from mask_dpdl.models import RegionDPDL
from mask_dpdl.vccg import BridgeVCCGate, load_vccg_gate


class BridgeVCCGUnitTest(unittest.TestCase):
    def test_raw_scores_and_class_delta(self):
        torch.manual_seed(7)
        base = RegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
        )
        features = torch.randn(6, 8)
        with torch.no_grad():
            output = base(features)
            base.normalizer.fit(output["A"], output["B"])
            details = BridgeBv2.raw_gate_scores(base, features)
            source = base.prototypes.distances(output["source"])[1]
            expected = output["known_distances"] - source.min(dim=1).values[:, None]
            self.assertTrue(torch.allclose(details["class_delta"], expected))
            self.assertTrue(torch.allclose(
                details["same_class_delta"], output["known_distances"] - source
            ))
            references = details["raw"].T.contiguous()
            bridge = BridgeBv2(base, references)
            legacy = bridge(features)
            gate = bridge.gate_scores(features)
            self.assertTrue(torch.equal(legacy["raw"], gate["raw"]))
            self.assertTrue(torch.equal(legacy["delta"], gate["b_delta"]))
            self.assertTrue(torch.equal(legacy["endpoint"], gate["b_endpoint"]))
            expected_a, _ = base.normalizer(details["A"], details["raw"][:, 0])
            self.assertTrue(torch.allclose(expected_a, gate["a"]))

    def test_predict_validity_boolean_mask_across_batches(self):
        torch.manual_seed(19)
        head = train_vccg_gate.BridgeValidityHead(8).eval()
        data = {
            name: torch.linspace(0.0, 1.0, 11)
            for name in ("a", "b_endpoint", "b_delta", "class_confidence", "mask_quality")
        }
        data["valid"] = torch.ones(11, dtype=torch.long)
        mask = torch.tensor([False, True, False, True, True, False, True, False, True, False, True])
        from_mask = train_vccg_gate.predict_validity(
            head, data, mask, torch.device("cpu"), batch_size=2, score_schema="bridge_v2"
        )
        from_indices = train_vccg_gate.predict_validity(
            head, data, mask.nonzero(as_tuple=False).squeeze(1), torch.device("cpu"),
            batch_size=2, score_schema="bridge_v2",
        )
        self.assertEqual(len(from_mask), int(mask.sum()))
        self.assertTrue(torch.equal(from_mask, from_indices))

    def test_validity_sampler_cached_groups_preserve_draws(self):
        unknown = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0])
        valid = np.array([0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0])
        allowed = np.array([True] * 10 + [False] * 2)
        from mask_dpdl.data import balanced_gate_indices
        for batch_size, steps in ((9, 4), (37, 128)):
            for epoch in range(2):
                sampler = train_vccg_gate.ValidityBatchSampler(
                    unknown, valid, allowed, batch_size=batch_size, steps=steps, seed=29,
                )
                sampler.epoch = epoch
                rng = np.random.default_rng(29 + epoch)
                expected = [
                    balanced_gate_indices(unknown, valid, allowed, batch_size, rng)
                    for _ in range(steps)
                ]
                self.assertEqual(list(sampler), expected)
        sampler = train_vccg_gate.ValidityBatchSampler(
            unknown, valid, allowed, batch_size=37, steps=128, seed=29,
        )
        sampler.prepare_epochs(epochs=2, workers=2)
        for epoch in range(2):
            sampler.epoch = epoch
            rng = np.random.default_rng(29 + epoch)
            expected = [
                balanced_gate_indices(unknown, valid, allowed, 37, rng)
                for _ in range(128)
            ]
            self.assertTrue(np.array_equal(np.asarray(list(sampler)), np.asarray(expected)))

    def test_packed_validity_matches_legacy_batches(self):
        generator = torch.Generator().manual_seed(81)
        data = {"a": torch.randn(97, generator=generator)}
        for name in ("b_endpoint", "b_delta", "class_confidence", "mask_quality"):
            data[name] = torch.rand(97, generator=generator)
        data["valid"] = (torch.arange(97) % 3 != 0).long()
        head = train_vccg_gate.BridgeValidityHead(8).eval()
        indices = torch.arange(0, 97, 2)
        reference = train_vccg_gate.predict_validity(
            head, data, indices, torch.device("cpu"), batch_size=7,
            score_schema="bridge_v2",
        )
        packed = train_vccg_gate.pack_validity_inputs(
            head, data, torch.device("cpu"), "bridge_v2"
        )
        accelerated = train_vccg_gate.predict_validity(
            head, data, indices, torch.device("cpu"), batch_size=64,
            score_schema="bridge_v2", packed_inputs=packed,
        )
        self.assertTrue(torch.allclose(reference, accelerated, rtol=1e-6, atol=1e-7))
        with self.assertRaisesRegex(ValueError, "Packed validity inputs"):
            train_vccg_gate.predict_validity(
                head, data, indices, torch.device("cpu"), packed_inputs=packed[:-1],
                score_schema="bridge_v2",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "GPU residency test requires CUDA")
    def test_gpu_residency_preserves_training(self):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        generator = torch.Generator().manual_seed(82)
        data = {"a": torch.randn(97, generator=generator)}
        for name in ("b_endpoint", "b_delta", "class_confidence", "mask_quality"):
            data[name] = torch.rand(97, generator=generator)
        data["valid"] = (torch.arange(97) % 3 != 0).long()
        data["unknown"] = ((torch.arange(97) % 5 == 0) & (data["valid"] == 1)).long()
        allowed = torch.ones(97, dtype=torch.bool)
        common = dict(
            score_schema="bridge_v2", feature_set="full", hidden_dim=8,
            epochs=3, steps_per_epoch=4, batch_size=12, lr=1e-3,
            weight_decay=1e-5, valid_pos_weight=1.0, evaluation_batch_size=11,
            sampling_workers=3,
        )
        device = torch.device("cuda")
        torch.manual_seed(83)
        reference, _, reference_history, _ = train_vccg_gate.train_validity(
            data, allowed, train_vccg_gate.argparse.Namespace(**common, residency="cpu"),
            device, 84,
        )
        torch.manual_seed(83)
        accelerated, _, accelerated_history, _ = train_vccg_gate.train_validity(
            data, allowed, train_vccg_gate.argparse.Namespace(**common, residency="gpu"),
            device, 84,
        )
        self.assertEqual(reference_history, accelerated_history)
        for name, value in reference.state_dict().items():
            self.assertTrue(torch.equal(value, accelerated.state_dict()[name]), name)
        packed = train_vccg_gate.pack_validity_inputs(
            accelerated, data, device, "bridge_v2"
        )
        indices = torch.arange(97)
        reference_predictions = train_vccg_gate.predict_validity(
            accelerated, data, indices, device, batch_size=7, score_schema="bridge_v2"
        )
        packed_predictions = train_vccg_gate.predict_validity(
            accelerated, data, indices, device, batch_size=64,
            score_schema="bridge_v2", packed_inputs=packed,
        )
        self.assertTrue(torch.allclose(
            reference_predictions, packed_predictions, rtol=1e-6, atol=1e-7
        ))

    def test_source_parent_ids_survive_coco_registration(self):
        from cache_region_features import restore_source_parent_ids
        with tempfile.TemporaryDirectory(prefix="_parent_ids_", dir=Path(__file__).parent) as tmp:
            annotations = Path(tmp) / "instances.json"
            annotations.write_text(json.dumps({"images": [{
                "id": 42, "file_name": "raw_DJ-RT-1__x0_y0.png", "parent_id": "DJ-RT-1",
            }]}), encoding="utf-8")
            records = [{
                "image_id": 42,
                "file_name": "/cloud/val/images/raw_DJ-RT-1__x0_y0.png",
            }]
            restored = restore_source_parent_ids(records, annotations)
            self.assertEqual(restored[0]["parent_id"], "DJ-RT-1")
            records[0]["file_name"] = "/cloud/val/images/unrelated.png"
            with self.assertRaisesRegex(ValueError, "Cannot match"):
                restore_source_parent_ids(records, annotations)

    def test_bridge_validity_and_conformal_decision(self):
        gate = BridgeVCCGate(hidden_dimension=8, num_classes=2, alpha=0.2)
        distances = torch.tensor([
            [0.1, 3.0], [0.2, 3.0], [0.3, 3.0],
            [3.0, 0.1], [3.0, 0.2], [3.0, 0.3],
        ])
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        gate.conformal.fit(distances, labels, min_class_samples=3)
        a = torch.tensor([1.0, 2.0])
        endpoint = torch.tensor([0.2, 0.8])
        delta = torch.tensor([0.1, 0.9])
        confidence = torch.tensor([0.8, 0.2])
        quality = torch.tensor([0.9, 0.7])
        inputs = gate.validity.inputs(a, endpoint, delta, confidence, quality)
        self.assertTrue(torch.allclose(
            inputs[0], torch.tensor([1.0, 0.2, 0.1, 0.2, 0.9])
        ))
        query = torch.tensor([[0.15, 4.0], [4.0, 4.0]])
        outputs = gate(a, endpoint, delta, confidence, quality, query, query, query)
        self.assertEqual(outputs["accepted"].shape, (2, 2))
        self.assertTrue(torch.isfinite(outputs["V"]).all())
        decisions = gate.decide(outputs, 0.5, known_distances=query)
        self.assertEqual(decisions["decision"].shape, (2,))
        outputs["V"].sum().backward()
        self.assertTrue(all(
            parameter.grad is not None for parameter in gate.validity.parameters()
        ))


class BridgeVCCGPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="_bridge_vccg_", dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.train_parents = {"train-parent-0", "train-parent-1"}
        for split in ("train", "train_crop", "val", "ood_dev"):
            parents = self.train_parents if split in {"train", "train_crop"} else set()
            self.write_source(split, parents)

    def tearDown(self):
        self.temporary.cleanup()

    def write_source(self, split, parents):
        directory = self.data / split
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "instances.json").write_text(json.dumps({
            "images": [
                {"id": index, "file_name": f"{parent}.png", "parent_id": parent}
                for index, parent in enumerate(sorted(parents))
            ],
            "annotations": [], "categories": [],
        }), encoding="utf-8")

    @staticmethod
    def sample(index, original, known, unknown, valid, parent, confidence=True):
        generator = torch.Generator().manual_seed(index + 31)
        sample = {
            "features": torch.randn(8, generator=generator).half(),
            "confidence": torch.tensor(0.4), "mask_quality": torch.tensor(0.8),
            "mask_area": torch.tensor(0.1), "ring_area": torch.tensor(0.2),
            "class_id": torch.tensor(original, dtype=torch.int16),
            "known_class_id": torch.tensor(known, dtype=torch.int16),
            "unknown": torch.tensor(unknown, dtype=torch.uint8),
            "valid": torch.tensor(valid, dtype=torch.uint8),
            "query_id": torch.tensor(index, dtype=torch.int16),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "boxes": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            "iou": torch.tensor(0.5 if valid else 0.0),
            "split_id": torch.tensor(0, dtype=torch.int8),
            "parent_id": parent, "file_name": "synthetic.png",
        }
        if confidence:
            sample["class_confidence"] = torch.tensor(0.7 if known >= 0 else 0.2)
        return sample

    def cache(self, name, samples, known_ids, holdout, splits, detector="detector"):
        path = self.root / name
        writer = ShardWriter(path, {
            "config": f"{detector}-config.yaml", "weights": f"{detector}-weights.pth",
            "data_root": str(self.data), "splits": splits, "feature_dimension": 8,
            "known_classes": [str(value) for value in known_ids],
            "unknown_classes": [], "unknown_original_ids": [], "include_unknown": False,
            "known_original_ids": known_ids, "holdout_original_id": holdout,
            "query_mode": "all", "positive_iou": 0.5, "ignore_iou": 0.1,
            "ring_kernel": 9, "max_positives_per_class": 0,
            "amp_enabled": False, "seed": 17, "query_chunk": 32,
            "negatives_per_image": 32,
        }, images_per_shard=8)
        writer.add_image(samples)
        writer.close()
        return path

    def model(self, name, cache, known_ids, holdout, seed):
        torch.manual_seed(seed)
        model = RegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=len(known_ids),
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
        )
        with torch.no_grad():
            output = model(torch.randn(16, 8))
            model.normalizer.fit(output["A"], output["B"])
        path = self.root / f"{name}.pt"
        torch.save({
            "model_config": model.config, "model": model.state_dict(),
            "metadata": {
                "cache": str(cache.resolve()), "known_original_ids": known_ids,
                "holdout_original_id": holdout,
                "known_classes": [str(value) for value in known_ids],
            },
        }, path)
        return path

    def fit_scores(self, name, model, reference, cache, detector="detector"):
        output = self.root / name
        score_bridge_v2.main([
            "fit", "--region-model", str(model), "--reference-cache", str(reference),
            "--cache", str(cache), "--output", str(output), "--device", "cpu",
            "--batch-size", "8", "--maximum-per-class", "4", "--seed", "17",
        ])
        return output

    def test_reproducible_end_to_end_and_strict_rejections(self):
        fold_scores = []
        for fold in range(2):
            samples = []
            for index in range(30):
                kind = index % 3
                if kind == 0:
                    values = (-1, -1, 0, 0)
                elif kind == 1:
                    values = (1 - fold, 0, 0, 1)
                else:
                    values = (fold, -2, 1, 1)
                samples.append(self.sample(
                    index, *values, parent=f"fold-{fold}-parent-{index // 3}"
                ))
            cache = self.cache(
                f"cache_fold_{fold}", samples, [1 - fold], fold, ["train", "train_crop"],
                detector=f"fold-{fold}",
            )
            model = self.model(f"fold_{fold}", cache, [1 - fold], fold, seed=10 + fold)
            fitted = self.fit_scores(f"scores_fold_{fold}", model, cache, cache, f"fold-{fold}")
            fold_scores.append(fitted / "scores.pt")

        train_arguments = [
            "--scores", *[str(path) for path in fold_scores],
            "--score-schema", "bridge_v2", "--expected-fold-count", "2",
            "--hidden-dim", "8", "--epochs", "2", "--steps-per-epoch", "2",
            "--batch-size", "12", "--device", "cpu", "--seed", "23",
        ]
        train_vccg_gate.main([*train_arguments, "--output", str(self.root / "validity")])
        train_vccg_gate.main([*train_arguments, "--output", str(self.root / "validity_repeat")])
        first = torch.load(self.root / "validity" / "validity.pt", map_location="cpu", weights_only=False)
        second = torch.load(
            self.root / "validity_repeat" / "validity.pt", map_location="cpu", weights_only=False
        )
        self.assertEqual(first["thresholds"], second["thresholds"])
        for name, value in first["model"].items():
            self.assertTrue(torch.equal(value, second["model"][name]), name)

        reference_samples = []
        for label in range(2):
            for index in range(8):
                reference_samples.append(self.sample(
                    100 + label * 10 + index, label, label, 0, 1,
                    parent=f"reference-{label}-{index}",
                ))
        reference = self.cache("reference_final", reference_samples, [0, 1], -1, ["train", "train_crop"])
        final_model = self.model("final", reference, [0, 1], -1, seed=55)
        calibration_parents = set()
        calibration_samples = []
        for label in range(2):
            for index in range(6):
                parent = f"calibration-{label}-{index}"
                calibration_parents.add(parent)
                calibration_samples.append(self.sample(
                    200 + label * 10 + index, label, label, 0, 1, parent=parent,
                ))
        self.write_source("val", calibration_parents)
        calibration = self.cache("calibration", calibration_samples, [0, 1], -1, ["val"])
        final_fit = self.fit_scores("final_calibration", final_model, reference, calibration)

        dev_samples = []
        for index in range(24):
            kind = index % 4
            if kind == 0:
                values = (-1, -1, 0, 0)
            elif kind in (1, 2):
                label = kind - 1
                values = (label, label, 0, 1)
            else:
                values = (5, -2, 1, 1)
            dev_samples.append(self.sample(300 + index, *values, parent=f"dev-{index // 4}"))
        dev_cache = self.cache("dev", dev_samples, [0, 1], -1, ["ood_dev"])
        dev_output = self.root / "dev_scores"
        score_bridge_v2.main([
            "score", "--bridge-model", str(final_fit / "bridge_b_v2.pt"),
            "--cache", str(dev_cache), "--output", str(dev_output),
            "--device", "cpu", "--batch-size", "8",
        ])

        for nonconformity in ("known_distances", "class_delta"):
            with self.subTest(nonconformity=nonconformity):
                gate_output = self.root / f"gate_{nonconformity}"
                fit_vccg_conformal.main([
                    "--validity-model", str(self.root / "validity" / "validity.pt"),
                    "--scores", str(final_fit / "scores.pt"), "--output", str(gate_output),
                    "--nonconformity", nonconformity, "--min-class-samples", "2",
                    "--min-class-parents", "5", "--alpha", "0.05",
                ])
                gate, checkpoint = load_vccg_gate(gate_output / "gate.pt", "cpu")
                self.assertEqual(gate.nonconformity, nonconformity)
                self.assertEqual(gate.conformal.counts, [6, 6])
                evaluation = evaluate_vccg.main([
                    "--gate-model", str(gate_output / "gate.pt"),
                    "--scores", str(dev_output / "scores.pt"),
                    "--output", str(self.root / f"evaluation_{nonconformity}"),
                    "--device", "cpu", "--batch-size", "8",
                ])
                self.assertEqual(evaluation["three_way"]["count"], 24)
                self.assertEqual(
                    set(evaluation["three_way"]["per_original_class"]), {"-1", "0", "1", "5"}
                )
                self.assertFalse(evaluation["fit_performed"])
                self.assertTrue((gate_output / "artifact_sha256.json").is_file())
                tampered = torch.load(dev_output / "scores.pt", map_location="cpu", weights_only=False)
                tampered["metadata"]["model_sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "different RegionDPDL"):
                    evaluate_vccg.validate_score_provenance(gate, checkpoint, tampered["metadata"])

        calibration_payload = torch.load(
            final_fit / "scores.pt", map_location="cpu", weights_only=False
        )
        self.write_source("val", {"train-parent-0"})
        with self.assertRaisesRegex(ValueError, "parent_ids are not a subset|parent overlap"):
            fit_vccg_conformal.audit_bridge_calibration(
                calibration_payload, calibration_payload["metadata"], "val"
            )

        legacy = self.cache(
            "legacy_without_confidence", [self.sample(999, 0, 0, 0, 1, "p", confidence=False)],
            [0, 1], -1, ["val"],
        )
        dataset = CandidateCache(legacy)
        region = score_bridge_v2.load_region(final_model, torch.device("cpu"))[0]
        with self.assertRaisesRegex(ValueError, "class_confidence"):
            score_bridge_v2.validate_cache(
                dataset, region, {"known_original_ids": [0, 1], "holdout_original_id": -1}, True
            )


if __name__ == "__main__":
    unittest.main()
