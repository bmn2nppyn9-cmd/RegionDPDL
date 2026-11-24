from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

import evaluate_region_dpdl as evaluation
from mask_dpdl.data import CandidateCache, ShardWriter
from mask_dpdl.models import RegionDPDL


class EvaluateRegionDPDLTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="_evaluate_region_test_", dir=Path(__file__).parent
        )
        self.root = Path(self.temporary.name)
        self.model_path = self.root / "region_dpdl.pt"
        self.cache_path = self.root / "cache"
        self.known_class_id = torch.tensor([0, 1, -1, -1, -2, -2])
        self.unknown = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.uint8)
        self.valid = torch.tensor([1, 1, 0, 0, 1, 1], dtype=torch.uint8)
        self.class_id = torch.tensor([0, 1, -1, -1, 4, 5])
        self.confidence = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.1, 0.2])
        self._write_model()
        self._write_cache()

    def tearDown(self):
        self.temporary.cleanup()

    def _write_model(self):
        model = RegionDPDL(
            feature_dimension=4,
            embedding_dimension=4,
            num_known=2,
            normal_prototypes=2,
            bridge_hidden=8,
            bridge_blocks=1,
            bridge_noise=0.1,
        )
        with torch.no_grad():
            model.normalizer.median.copy_(torch.tensor([1.0, 1.0]))
            model.normalizer.iqr.copy_(torch.tensor([2.0, 2.0]))
            model.normalizer.fitted.fill_(True)
        torch.save(
            {"model_config": model.config, "model": model.state_dict()}, self.model_path
        )

    def _write_cache(self):
        writer = ShardWriter(self.cache_path, {"feature_dimension": 4}, images_per_shard=1)
        samples = []
        for index in range(6):
            samples.append({
                "features": torch.full((4,), float(index), dtype=torch.float16),
                "confidence": self.confidence[index],
                "mask_quality": torch.tensor(0.8),
                "mask_area": torch.tensor(0.1),
                "ring_area": torch.tensor(0.2),
                "class_id": self.class_id[index].to(torch.int16),
                "known_class_id": self.known_class_id[index].to(torch.int16),
                "unknown": self.unknown[index],
                "valid": self.valid[index],
                "query_id": torch.tensor(index, dtype=torch.int16),
                "image_id": torch.tensor(index, dtype=torch.int64),
                "boxes": torch.tensor([0.0, 0.0, 1.0, 1.0]),
                "iou": torch.tensor(0.5),
                "split_id": torch.tensor(0, dtype=torch.int8),
                "parent_id": f"parent-{index}",
                "file_name": f"image-{index}.png",
            })
        writer.add_image(samples)
        writer.close()

    def synthetic_scores(self):
        # ID: A and -B rank known above background. OOD: -A, B, normalized
        # variants, and 1-confidence rank unknown above known.
        a = torch.tensor([4.0, 3.0, 0.0, 1.0, 0.2, 0.1])
        b = torch.tensor([0.1, 0.2, 4.0, 3.0, 4.0, 5.0])
        return {
            "A": a,
            "B": b,
            "a": (a - 1.0) / 2.0,
            "b": (b - 1.0) / 2.0,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "known_class_id": self.known_class_id,
            "unknown": self.unknown,
            "valid": self.valid,
            "query_id": torch.arange(6),
            "image_id": torch.arange(6),
            "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]).repeat(6, 1),
            "iou": torch.full((6,), 0.5),
            "split_id": torch.zeros(6, dtype=torch.int8),
            "parent_id": [f"parent-{index}" for index in range(6)],
            "file_name": [f"image-{index}.png" for index in range(6)],
        }

    def run_main(self, mode: str):
        output = self.root / f"output_{mode}"
        normalizer_before = {}

        def fake_score(model, dataset, device, batch_size, fit_normalizer):
            self.assertIsInstance(dataset, CandidateCache)
            self.assertEqual(len(dataset), 6)
            self.assertEqual(device, torch.device("cpu"))
            self.assertEqual(batch_size, 3)
            self.assertFalse(fit_normalizer)
            normalizer_before.update(evaluation._normalizer_state(model))
            with mock.patch.object(
                model.normalizer, "fit", side_effect=AssertionError("normalizer refit")
            ):
                # No fitting is permitted anywhere in the evaluation path.
                scores = self.synthetic_scores()
            self.scored_model = model
            return scores

        with mock.patch.object(
            evaluation, "score_candidate_cache", side_effect=fake_score
        ) as score:
            report = evaluation.main([
                "--model", str(self.model_path),
                "--cache", str(self.cache_path),
                "--output", str(output),
                "--mode", mode,
                "--batch-size", "3",
                "--device", "cpu",
            ])
        self.assertEqual(score.call_count, 1)
        self.assertIs(score.call_args.kwargs["fit_normalizer"], False)
        for name, value in evaluation._normalizer_state(self.scored_model).items():
            self.assertTrue(torch.equal(value, normalizer_before[name]))
        disk_report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(disk_report, report)
        payload = torch.load(output / "scores.pt", map_location="cpu", weights_only=False)
        self.assertEqual(payload["metadata"]["model"], str(self.model_path.resolve()))
        self.assertEqual(payload["metadata"]["cache"], str(self.cache_path.resolve()))
        self.assertEqual(payload["metadata"]["mode"], mode)
        self.assertIs(payload["metadata"]["fit_normalizer"], False)
        self.assertEqual(payload["A"].numel(), 6)
        self.assertEqual(report["level"], "region")
        self.assertIs(report["normalizer"]["fit_normalizer"], False)
        self.assertEqual(report["normalizer"]["median"], [1.0, 1.0])
        self.assertEqual(report["normalizer"]["iqr"], [2.0, 2.0])
        return report

    def test_selection_excludes_unknown_from_id_and_background_from_ood(self):
        id_mask, id_target, id_counts = evaluation.select_regions(
            self.known_class_id, self.unknown, self.valid, "id", 2, self.class_id
        )
        self.assertEqual(id_mask.tolist(), [True, True, True, True, False, False])
        self.assertEqual(id_target.tolist(), [1, 1, 0, 0])
        self.assertEqual(id_counts["excluded_unknown"], 2)

        ood_mask, ood_target, ood_counts = evaluation.select_regions(
            self.known_class_id, self.unknown, self.valid, "ood", 2, self.class_id
        )
        self.assertEqual(ood_mask.tolist(), [True, True, False, False, True, True])
        self.assertEqual(ood_target.tolist(), [0, 0, 1, 1])
        self.assertEqual(ood_counts["excluded_background"], 2)
        self.assertNotIn("background", ood_counts)

    def test_id_outputs_metrics_direction_and_metadata(self):
        report = self.run_main("id")
        self.assertEqual(set(report["metrics"]), {"A", "minus_B"})
        self.assertEqual(report["counts"]["selected_regions"], 4)
        self.assertEqual(report["counts"]["known"], 2)
        self.assertEqual(report["counts"]["background"], 2)
        for metrics in report["metrics"].values():
            self.assertEqual(metrics["auroc"], 1.0)
            self.assertEqual(metrics["auprc"], 1.0)

    def test_ood_outputs_all_requested_metrics_with_perfect_direction(self):
        report = self.run_main("ood")
        self.assertEqual(
            set(report["metrics"]), {"minus_A", "B", "minus_a", "b", "1-confidence"}
        )
        self.assertEqual(report["counts"]["selected_regions"], 4)
        self.assertEqual(report["counts"]["known"], 2)
        self.assertEqual(report["counts"]["unknown"], 2)
        self.assertEqual(report["counts"]["excluded_background"], 2)
        for metrics in report["metrics"].values():
            self.assertEqual(metrics["auroc"], 1.0)
            self.assertEqual(metrics["auprc"], 1.0)
            self.assertEqual(metrics["fpr95"], 0.0)

    def test_invalid_labels_and_empty_binary_classes_are_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "Valid regions must be either known"):
            evaluation.select_regions(
                torch.tensor([0, -1]), torch.tensor([1, 0]),
                torch.tensor([1, 0]), "id", 2,
            )
        with self.assertRaisesRegex(ValueError, "known=2, background=0"):
            evaluation.select_regions(
                torch.tensor([0, 1]), torch.tensor([0, 0]),
                torch.tensor([1, 1]), "id", 2,
            )
        with self.assertRaisesRegex(ValueError, "known=1, unknown=0"):
            evaluation.select_regions(
                torch.tensor([0, -1]), torch.tensor([0, 0]),
                torch.tensor([1, 0]), "ood", 2,
            )
        with self.assertRaisesRegex(ValueError, "class_id must be -1 for background"):
            evaluation.select_regions(
                self.known_class_id, self.unknown, self.valid,
                "ood", 2, torch.tensor([0, 1, 3, -1, 4, 5]),
            )


if __name__ == "__main__":
    unittest.main()
