from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

import run_validity_feature_ablation


class ValidityFeatureAblationRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="_validity_ablation_", dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)
        self.experiment = self.root / "vccg_bridge"

    def tearDown(self):
        self.temporary.cleanup()

    def write_fold_scores(self):
        paths = []
        for fold in range(5):
            known_ids = [value for value in range(5) if value != fold]
            count = 90
            payload = {
                "a": torch.zeros(count), "b": torch.zeros(count),
                "class_confidence": torch.full((count,), 0.5),
                "mask_quality": torch.full((count,), 0.8),
                "class_id": torch.full((count,), -1, dtype=torch.long),
                "known_class_id": torch.full((count,), -1, dtype=torch.long),
                "unknown": torch.zeros(count, dtype=torch.uint8),
                "valid": torch.zeros(count, dtype=torch.uint8),
                "parent_id": [f"fold-{fold}-parent-{index // 3}" for index in range(count)],
            }
            for index in range(count):
                kind = index % 3
                if kind:
                    payload["valid"][index] = 1
                    payload["a"][index] = 2.0 + 0.01 * index
                if kind == 1:
                    original = known_ids[0]
                    payload["class_id"][index] = original
                    payload["known_class_id"][index] = known_ids.index(original)
                    payload["b"][index] = -1.0
                    payload["class_confidence"][index] = 0.9
                elif kind == 2:
                    payload["class_id"][index] = fold
                    payload["known_class_id"][index] = -2
                    payload["unknown"][index] = 1
                    payload["b"][index] = 1.0
                    payload["class_confidence"][index] = 0.2
            path = self.experiment / f"fold_scores/fold_{fold}/scores.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**payload, "metadata": {
                "model": f"synthetic-fold-{fold}", "holdout_original_id": fold,
                "known_original_ids": known_ids,
            }}, path)
            paths.append(path)
        return paths

    def write_calibration_and_dev(self):
        distances, labels, parents = [], [], []
        for label in range(5):
            for parent in range(5):
                for repeat in range(5):
                    row = torch.full((5,), 5.0)
                    row[label] = 0.5 + 0.01 * parent + 0.001 * repeat
                    distances.append(row)
                    labels.append(label)
                    parents.append(f"calibration-{label}-{parent}")
        calibration = self.experiment / "final_calibration/scores.pt"
        calibration.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "known_distances": torch.stack(distances), "known_class_id": torch.tensor(labels),
            "unknown": torch.zeros(len(labels), dtype=torch.uint8),
            "valid": torch.ones(len(labels), dtype=torch.uint8),
            "parent_id": parents, "file_name": ["calibration.png"] * len(labels),
            "metadata": {"model": "synthetic-final", "cache": "synthetic-calibration"},
        }, calibration)

        count = 60
        known_distances = torch.full((count, 5), 5.0)
        known_class = torch.full((count,), -1, dtype=torch.long)
        original = torch.full((count,), -1, dtype=torch.long)
        unknown = torch.zeros(count, dtype=torch.uint8)
        valid = torch.zeros(count, dtype=torch.uint8)
        a = torch.zeros(count)
        for index in range(count):
            kind = index % 3
            if kind:
                valid[index] = 1
                a[index] = 2.0
            if kind == 1:
                label = (index // 3) % 5
                original[index] = label
                known_class[index] = label
                known_distances[index, label] = 0.6
            elif kind == 2:
                original[index] = 5
                known_class[index] = -2
                unknown[index] = 1
        dev = self.experiment / "ood_dev_scores/scores.pt"
        dev.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "a": a, "b": torch.zeros(count),
            "class_confidence": torch.full((count,), 0.5),
            "mask_quality": torch.full((count,), 0.8),
            "known_distances": known_distances, "known_class_id": known_class,
            "unknown": unknown, "valid": valid, "class_id": original,
            "parent_id": [f"dev-parent-{index // 3}" for index in range(count)],
            "file_name": ["dev.png"] * count,
            "metadata": {"known_original_ids": [0, 1, 2, 3, 4]},
        }, dev)

    def test_abc_end_to_end_and_summary(self):
        self.write_fold_scores()
        self.write_calibration_and_dev()
        output = self.root / "ablation"
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_validity_feature_ablation.main([
                "--experiment-root", str(self.experiment), "--output", str(output),
                "--experiments", "A", "B", "C", "--device", "cpu",
                "--epochs", "1", "--steps-per-epoch", "1", "--batch-size", "12",
                "--hidden-dim", "4", "--seed", "23",
            ])
        self.assertEqual(result, 0)
        summary = json.loads((output / "ablation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(summary["shared_fold_score_hashes"])
        self.assertEqual(set(summary["comparisons"]), {"B_minus_A", "C_minus_A"})
        self.assertEqual(summary["experiments"]["A"]["metrics"]["ood_dev"]["regions"], 60)
        self.assertEqual(summary["experiments"]["B"]["input_features"], [
            "a", "b", "a-b", "mask_quality",
        ])
        self.assertEqual(summary["experiments"]["C"]["input_features"], ["a", "mask_quality"])
        directories = {
            "A": "A_legacy_full", "B": "B_legacy_no_class_confidence",
            "C": "C_legacy_structure_only",
        }
        for name, dimension in (("A", 5), ("B", 4), ("C", 2)):
            validity_dir = output / directories[name] / "validity"
            checkpoint = torch.load(validity_dir / "validity.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["model"]["network.0.weight"].shape[1], dimension)
            self.assertEqual(checkpoint["metrics"]["input_dimension"], dimension)


if __name__ == "__main__":
    unittest.main()
