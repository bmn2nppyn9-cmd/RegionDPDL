from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

import evaluate_vccg
import fit_vccg_conformal
import train_vccg_gate
from mask_dpdl.data import CandidateCache, ShardWriter, save_score_cache
from mask_dpdl.models import RegionDPDL
from mask_dpdl.scoring import score_candidate_cache
from mask_dpdl.vccg import (
    BACKGROUND,
    KNOWN,
    UNKNOWN,
    ClassConditionalConformal,
    BridgeVCCGate,
    VCCGate,
    ValidityHead,
    choose_validity_operating_point,
    load_vccg_gate,
    validity_loss,
)


class VCCGUnitTest(unittest.TestCase):
    def test_small_groups_retain_requested_fraction(self):
        # Interpolating the fifth percentile of two samples drops half the group.
        for size in (2, 10, 19, 20, 21, 40):
            scores = torch.linspace(0.1, 0.9, size)
            result = choose_validity_operating_point(
                scores, torch.ones(size), torch.zeros(size), torch.zeros(size), 0.95,
            )
            retained = int((scores >= result["tau_v"]).sum())
            self.assertGreaterEqual(retained / size, 0.95)
            # The next distinct score must fail the requested retention.
            higher = scores[scores > result["tau_v"]]
            if len(higher):
                self.assertLess(int((scores >= higher.min()).sum()) / size, 0.95)

    def test_conformal_threshold_agrees_with_acceptance(self):
        for count in (1, 18, 19, 20, 21):
            calibrator = ClassConditionalConformal(1, alpha=0.05)
            calibrator.fit(torch.arange(count).float()[:, None], torch.zeros(count).long())
            queries = torch.arange(-1, count + 2).float()[:, None]
            self.assertTrue(torch.equal(
                calibrator.p_values(queries) > calibrator.alpha,
                queries <= calibrator.acceptance_thresholds(),
            ))
            diagnostic = calibrator.diagnostics()
            json.dumps(diagnostic, allow_nan=False)
            self.assertEqual(diagnostic["unbounded_acceptance"]["0"], count < 19)
            if count < 19:
                self.assertIsNone(diagnostic["acceptance_thresholds"]["0"])

    def test_invalid_calibration_labels_are_not_truncated(self):
        for label in (0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ClassConditionalConformal(1).fit(torch.ones(1, 1), torch.tensor([label]))

    def test_operating_point_rejects_invalid_inputs(self):
        normal = [torch.tensor([0.2, 0.8]), torch.ones(2), torch.zeros(2), torch.zeros(2)]
        for index, replacement in (
            (0, torch.ones(2, 1)), (0, torch.tensor([float("nan"), 0.8])),
            (1, torch.tensor([0.5, 1.0])), (2, torch.tensor([2, 0])),
            (3, torch.tensor([0.5, 1.0])),
        ):
            inputs = normal.copy()
            inputs[index] = replacement
            with self.assertRaises(ValueError):
                choose_validity_operating_point(*inputs)

    def test_gate_rejects_misaligned_batches(self):
        vector = torch.ones(2)
        for gate in (VCCGate(num_classes=1), BridgeVCCGate(num_classes=1)):
            gate.conformal.fit(torch.ones(1, 1), torch.zeros(1).long())
            with self.assertRaisesRegex(ValueError, "one row per validity input"):
                if isinstance(gate, BridgeVCCGate):
                    gate(vector, vector, vector, vector, vector, torch.ones(1, 1), torch.ones(1, 1))
                else:
                    gate(vector, vector, vector, vector, torch.ones(1, 1))

    def test_decide_rejects_invalid_values_and_supports_empty_batch(self):
        gate = VCCGate(num_classes=1)
        outputs = {"V": torch.tensor([0.9]), "accepted": torch.ones(1, 1).bool()}
        for tau in (float("nan"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                gate.decide(outputs, tau, known_distances=torch.ones(1, 1))
        with self.assertRaises(ValueError):
            gate.decide(outputs, 0.5, known_distances=torch.tensor([[float("nan")]]))
        empty = gate.decide(
            {"V": torch.empty(0), "accepted": torch.empty(0, 1).bool()},
            0.5, known_distances=torch.empty(0, 1),
        )
        self.assertEqual(empty["decision"].shape, (0,))
        two_class = VCCGate(num_classes=2)
        result = two_class.decide(
            {"V": torch.tensor([0.9]), "accepted": torch.ones(1, 2).bool()},
            0.5, known_distances=torch.tensor([[1, 2]], dtype=torch.uint8),
        )
        self.assertEqual(result["known_class"].item(), 0)

    def test_validity_inputs_and_backward(self):
        head = ValidityHead(8)
        a, b = torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.0])
        class_confidence = torch.tensor([0.8, 0.3])
        quality = torch.tensor([0.9, 0.7])
        inputs = head.inputs(a, b, class_confidence, quality)
        self.assertTrue(torch.allclose(inputs[0], torch.tensor([1.0, 0.5, 0.2, 0.5, 0.9])))
        logits = head(a, b, class_confidence, quality)
        loss = validity_loss(logits, torch.tensor([1, 0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in head.parameters()
        ))

    def test_validity_feature_ablation_definitions_and_invariance(self):
        a, b = torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.0])
        confidence = torch.tensor([0.8, 0.3])
        quality = torch.tensor([0.9, 0.7])
        expected = {
            "full": torch.tensor([[1.0, 0.5, 0.2, 0.5, 0.9]]),
            "no_class_confidence": torch.tensor([[1.0, 0.5, 0.5, 0.9]]),
            "structure_only": torch.tensor([[1.0, 0.9]]),
        }
        for feature_set, expected_inputs in expected.items():
            with self.subTest(feature_set=feature_set):
                head = ValidityHead(8, feature_set)
                self.assertTrue(torch.allclose(head.inputs(a, b, confidence, quality)[:1], expected_inputs))
                self.assertEqual(head.network[0].in_features, expected_inputs.shape[1])
                self.assertEqual(head.input_feature_names, tuple(
                    name for name in head.base_feature_names
                    if name in {"a", "b", "1-class_confidence", "a-b", "mask_quality"}
                    and list(head.base_feature_names).index(name) in head.feature_indices[feature_set]
                ))

        no_confidence = ValidityHead(8, "no_class_confidence").eval()
        structure = ValidityHead(8, "structure_only").eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(
                no_confidence(a, b, confidence, quality),
                no_confidence(a, b, 1.0 - confidence, quality),
            ))
            self.assertTrue(torch.equal(
                structure(a, b, confidence, quality),
                structure(a, b + 10.0, 1.0 - confidence, quality),
            ))

        bridge = train_vccg_gate.BridgeValidityHead(8, "full")
        bridge_inputs = bridge.inputs(a, b, b + 0.1, confidence, quality)
        self.assertEqual(bridge.input_feature_names, (
            "a", "b_endpoint", "b_delta", "1-class_confidence", "mask_quality",
        ))
        self.assertTrue(torch.allclose(
            bridge_inputs[0], torch.tensor([1.0, 0.5, 0.6, 0.2, 0.9])
        ))
        gate = VCCGate(hidden_dimension=8, num_classes=2, feature_set="structure_only")
        self.assertEqual(gate.gate_config["feature_set"], "structure_only")
        self.assertEqual(gate.validity.network[0].in_features, 2)
        with self.assertRaisesRegex(ValueError, "feature set"):
            ValidityHead(8, "unknown")

    def test_legacy_b_recovery_from_bridge_raw_endpoint(self):
        from mask_dpdl.reproducibility import sha256
        from mask_dpdl.vccg import materialize_legacy_b

        with tempfile.TemporaryDirectory(prefix="_legacy_b_adapter_", dir=Path(__file__).parent) as tmp:
            model = Path(tmp) / "region.pt"
            torch.save({"model": {
                "normalizer.median": torch.tensor([0.5, 2.0]),
                "normalizer.iqr": torch.tensor([0.5, 4.0]),
                "normalizer.fitted": torch.tensor(True),
            }}, model)
            payload = {
                "A": torch.tensor([1.0, 2.0]), "B": torch.tensor([4.0, 8.0]),
                "a": torch.tensor([1.0, 3.0]),
                "metadata": {
                    "score_schema": "vccg_bridge_v2", "model": str(model),
                    "model_sha256": sha256(model),
                },
            }
            recovered, provenance = materialize_legacy_b(payload)
            self.assertTrue(torch.allclose(recovered["b"], torch.tensor([0.5, 1.5])))
            self.assertNotIn("b", payload)
            self.assertEqual(provenance["a_reproduction_max_absolute_error"], 0.0)
            self.assertFalse(provenance["cdf_substitution"])
            payload["metadata"]["model_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "normalizer"):
                materialize_legacy_b(payload)

    def test_conformal_p_values_include_ties(self):
        calibrator = ClassConditionalConformal(2, alpha=0.2)
        distances = torch.tensor([
            [1.0, 10.0], [2.0, 20.0], [2.0, 30.0], [4.0, 40.0],
        ])
        labels = torch.tensor([0, 0, 0, 0])
        # Fit class 1 separately through a combined two-class calibration set.
        distances = torch.cat([distances, torch.tensor([
            [5.0, 10.0], [5.0, 20.0], [5.0, 30.0], [5.0, 40.0],
        ])])
        labels = torch.cat([labels, torch.ones(4, dtype=torch.long)])
        calibrator.fit(distances, labels, min_class_samples=4)
        query = torch.tensor([[2.0, 50.0], [5.0, 10.0], [1.0, 20.0]])
        p_values = calibrator.p_values(query)
        expected = torch.tensor([[0.8, 0.2], [0.2, 1.0], [1.0, 0.8]])
        self.assertTrue(torch.allclose(p_values, expected))
        self.assertTrue(torch.allclose(p_values, calibrator.p_values(query)))

    def test_empty_partial_and_multiple_acceptance_decisions(self):
        gate = VCCGate(hidden_dimension=8, num_classes=2, alpha=0.05)
        outputs = {
            "V": torch.tensor([0.9, 0.9, 0.9, 0.1]),
            "accepted": torch.tensor([
                [True, False], [False, False], [True, True], [True, False],
            ]),
        }
        probabilities = torch.tensor([
            [0.8, 0.2], [0.7, 0.3], [0.2, 0.9], [0.6, 0.4],
        ])
        decisions = gate.decide(outputs, tau_v=0.5, class_probabilities=probabilities)
        self.assertEqual(decisions["decision"].tolist(), [KNOWN, UNKNOWN, KNOWN, BACKGROUND])
        self.assertEqual(decisions["known_class"].tolist(), [0, -1, 1, -1])

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="_vccg_roundtrip_", dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "gate.pt"
            gate = VCCGate(hidden_dimension=8, num_classes=2, alpha=0.1)
            distances = torch.tensor([
                [1.0, 5.0], [2.0, 5.0], [5.0, 1.0], [5.0, 2.0],
            ])
            labels = torch.tensor([0, 0, 1, 1])
            gate.conformal.fit(distances, labels, min_class_samples=2)
            torch.save({
                "gate_type": "vccg", "model": gate.state_dict(),
                "gate_config": gate.gate_config, "conformal": gate.conformal.state_dict(),
                "thresholds": {"tau_v": 0.4, "alpha": 0.1},
            }, path)
            loaded, checkpoint = load_vccg_gate(path, "cpu")
            query = torch.tensor([[1.5, 6.0], [6.0, 1.5]])
            self.assertTrue(torch.allclose(
                gate.conformal.p_values(query), loaded.conformal.p_values(query)
            ))
            self.assertEqual(float(checkpoint["thresholds"]["tau_v"]), 0.4)

    def test_operating_point_respects_every_fold_and_target(self):
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        valid = torch.ones(6, dtype=torch.long)
        unknown = torch.tensor([0, 0, 1, 0, 0, 1])
        folds = torch.tensor([0, 0, 0, 1, 1, 1])
        operating = choose_validity_operating_point(scores, valid, unknown, folds, retention=1.0)
        self.assertAlmostEqual(operating["tau_v"], 0.4)
        self.assertEqual(len(operating["groups"]), 4)
        self.assertTrue(all(group["retention_at_tau_v"] == 1.0 for group in operating["groups"]))


class VCCGCacheAndPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="_vccg_pipeline_", dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def cache_sample(index, label, unknown=0, with_class_confidence=True):
        sample = {
            "features": torch.randn(8).half(),
            "confidence": torch.tensor(0.4),
            "mask_quality": torch.tensor(0.8),
            "mask_area": torch.tensor(0.1), "ring_area": torch.tensor(0.2),
            "class_id": torch.tensor(label, dtype=torch.int16),
            "known_class_id": torch.tensor(label, dtype=torch.int16),
            "unknown": torch.tensor(unknown, dtype=torch.uint8),
            "valid": torch.tensor(label != -1, dtype=torch.uint8),
            "query_id": torch.tensor(index, dtype=torch.int16),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "boxes": torch.tensor([0.0, 0.0, 1.0, 1.0]), "iou": torch.tensor(0.5),
            "split_id": torch.tensor(0, dtype=torch.int8),
            "parent_id": f"parent-{index}", "file_name": "synthetic.png",
        }
        if with_class_confidence:
            sample["class_confidence"] = torch.tensor(0.5)
        return sample

    def test_optional_confidence_and_known_distances_are_scored(self):
        writer = ShardWriter(self.root / "cache", {"feature_dimension": 8}, images_per_shard=2)
        writer.add_image([self.cache_sample(0, -1), self.cache_sample(1, 0)])
        writer.add_image([self.cache_sample(2, 1), self.cache_sample(3, -2, unknown=1)])
        writer.close()
        dataset = CandidateCache(self.root / "cache")
        self.assertTrue(dataset.has_field("class_confidence"))
        model = RegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
        )
        scores = score_candidate_cache(
            model, dataset, torch.device("cpu"), batch_size=2, fit_normalizer=True,
        )
        self.assertEqual(scores["known_distances"].shape, (4, 2))
        self.assertEqual(scores["class_confidence"].shape, (4,))
        legacy_writer = ShardWriter(self.root / "legacy", {"feature_dimension": 8})
        legacy_writer.add_image([self.cache_sample(4, 0, with_class_confidence=False)])
        legacy_writer.close()
        self.assertFalse(CandidateCache(self.root / "legacy").has_field("class_confidence"))

    def write_fold_scores(self, path, fold, count=60):
        generator = torch.Generator().manual_seed(100 + fold)
        valid = torch.zeros(count, dtype=torch.uint8)
        unknown = torch.zeros(count, dtype=torch.uint8)
        known_class = torch.full((count,), -1, dtype=torch.long)
        original_class = torch.full((count,), -1, dtype=torch.long)
        class_confidence = torch.full((count,), 0.1)
        a = torch.randn(count, generator=generator) * 0.1
        b = torch.randn(count, generator=generator) * 0.1
        distances = torch.full((count, 2), 4.0)
        for index in range(count):
            kind = index % 3
            if kind:
                valid[index] = 1
                a[index] += 2.0
            if kind == 1:
                known_class[index] = 0
                original_class[index] = 1 - fold
                class_confidence[index] = 0.8
                b[index] -= 2.0
                distances[index, 0] = 0.5 + 0.01 * index
            elif kind == 2:
                unknown[index] = 1
                known_class[index] = -2
                original_class[index] = fold
                class_confidence[index] = 0.2
                b[index] += 2.0
        payload = {
            "a": a, "b": b, "class_confidence": class_confidence,
            "confidence": class_confidence * 0.8, "mask_quality": torch.full((count,), 0.8),
            "known_distances": distances, "known_class_id": known_class,
            "class_id": original_class, "unknown": unknown, "valid": valid,
            "parent_id": [f"fold-{fold}-parent-{index // 3}" for index in range(count)],
            "file_name": ["synthetic.png"] * count,
        }
        save_score_cache(path, payload, {
            "synthetic_smoke_only": True, "holdout_original_id": fold,
            "known_original_ids": [1 - fold], "model": f"synthetic-fold-{fold}",
        })

    def write_calibration_scores(self, path, count_per_class=20):
        distances, labels, parents = [], [], []
        for label in range(2):
            for index in range(count_per_class):
                row = torch.full((2,), 5.0)
                row[label] = 0.5 + 0.05 * index
                distances.append(row)
                labels.append(label)
                parents.append(f"calibration-{label}-{index}")
        count = len(labels)
        save_score_cache(path, {
            "known_distances": torch.stack(distances),
            "known_class_id": torch.tensor(labels),
            "unknown": torch.zeros(count, dtype=torch.uint8),
            "valid": torch.ones(count, dtype=torch.uint8),
            "parent_id": parents, "file_name": ["calibration.png"] * count,
        }, {"model": "synthetic-final", "cache": "synthetic-calibration"})

    def test_training_rejects_target_ood_and_calibration_requires_provenance(self):
        fold0, fold1 = self.root / "fold0.pt", self.root / "fold1.pt"
        self.write_fold_scores(fold0, 0)
        self.write_fold_scores(fold1, 1)
        payload = torch.load(fold0, map_location="cpu", weights_only=False)
        unknown_indices = torch.nonzero(payload["unknown"] == 1).flatten()
        payload["class_id"][unknown_indices[0]] = 5
        save_score_cache(fold0, payload, payload["metadata"])
        with self.assertRaisesRegex(ValueError, "Target OOD"):
            train_vccg_gate.load_scores([fold0, fold1])

        calibration = self.root / "calibration.pt"
        self.write_calibration_scores(calibration)
        payload = torch.load(calibration, map_location="cpu", weights_only=False)
        save_score_cache(calibration, payload, {})
        with self.assertRaisesRegex(ValueError, "model metadata"):
            fit_vccg_conformal.load_calibration_scores([calibration])

    def test_train_calibrate_and_evaluate_pipeline(self):
        fold0, fold1 = self.root / "fold0.pt", self.root / "fold1.pt"
        self.write_fold_scores(fold0, 0)
        self.write_fold_scores(fold1, 1)
        train_vccg_gate.main([
            "--scores", str(fold0), str(fold1), "--output", str(self.root / "validity"),
            "--hidden-dim", "8", "--epochs", "2", "--steps-per-epoch", "2",
            "--batch-size", "12", "--device", "cpu", "--seed", "17",
            "--expected-fold-count", "2", "--feature-set", "no_class_confidence",
        ])
        validity_path = self.root / "validity" / "validity.pt"
        self.assertTrue(validity_path.is_file())
        validity = torch.load(validity_path, map_location="cpu", weights_only=False)
        self.assertEqual(validity["gate_config"]["feature_set"], "no_class_confidence")
        self.assertEqual(validity["metrics"]["input_dimension"], 4)
        self.assertEqual(validity["metrics"]["input_feature_names"], [
            "a", "b", "a-b", "mask_quality",
        ])
        calibration = self.root / "calibration.pt"
        self.write_calibration_scores(calibration)
        fit_vccg_conformal.main([
            "--validity-model", str(validity_path), "--scores", str(calibration),
            "--output", str(self.root / "gate"), "--alpha", "0.05",
            "--min-class-samples", "2",
        ])
        gate_path = self.root / "gate" / "gate.pt"
        gate, checkpoint = load_vccg_gate(gate_path, "cpu")
        self.assertEqual(gate.conformal.counts, [20, 20])
        self.assertEqual(gate.validity.feature_set, "no_class_confidence")
        self.assertEqual(gate.validity.network[0].in_features, 4)
        self.assertIn("tau_v", checkpoint["thresholds"])
        evaluation = self.root / "evaluation.pt"
        self.write_fold_scores(evaluation, 0)
        # Evaluation metadata is irrelevant; its two known distance columns match the final gate.
        metrics = evaluate_vccg.main([
            "--gate-model", str(gate_path), "--scores", str(evaluation),
            "--output", str(self.root / "evaluation"), "--device", "cpu",
            "--batch-size", "16",
        ])
        self.assertEqual(metrics["three_way"]["count"], 60)
        self.assertFalse(metrics["fit_performed"])
        saved = json.loads((self.root / "evaluation" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["gate_type"], "vccg")
        predictions = torch.load(
            self.root / "evaluation" / "predictions.pt", map_location="cpu", weights_only=False
        )
        self.assertEqual(predictions["decision"].shape, (60,))
        self.assertEqual(predictions["conformal_p"].shape, (60, 2))


if __name__ == "__main__":
    unittest.main()
