import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import analyze_paired_bootstrap as bootstrap
from mask_dpdl.metrics import binary_metrics


class WeightedMetricsTest(unittest.TestCase):
    def test_unit_weights_match_the_released_metrics(self):
        rng = np.random.default_rng(7)
        for trial in range(6):
            n = 400
            # Quantise to force many ties, the case where ranking metrics disagree.
            scores = np.round(rng.normal(size=n), 1 if trial % 2 else 0)
            labels = (rng.random(n) < 0.3).astype(np.uint8)
            parents = rng.integers(0, 25, size=n)
            metric = bootstrap.WeightedMetrics(scores, labels, parents)
            ours = metric(np.ones(25))
            reference = binary_metrics(scores, labels)
            self.assertAlmostEqual(ours[0], reference["auroc"], places=12)
            self.assertAlmostEqual(ours[1], reference["auprc"], places=12)
            self.assertAlmostEqual(ours[2], reference["fpr95"], places=12)

    def test_weighted_auroc_equals_duplicated_rows(self):
        rng = np.random.default_rng(11)
        scores = rng.normal(size=60)
        labels = (rng.random(60) < 0.4).astype(np.uint8)
        parents = rng.integers(0, 4, size=60)
        weights = np.array([0, 3, 1, 2])
        ours = bootstrap.WeightedMetrics(scores, labels, parents)(weights)
        rows = np.repeat(np.arange(len(scores)), weights[parents])
        replicated = binary_metrics(scores[rows], labels[rows])
        self.assertAlmostEqual(ours[0], replicated["auroc"], places=12)
        self.assertAlmostEqual(ours[2], replicated["fpr95"], places=12)

    def test_missing_class_yields_nan_instead_of_a_crash(self):
        metric = bootstrap.WeightedMetrics([0.1, 0.2, 0.3], [1, 1, 1], [0, 1, 2])
        self.assertTrue(np.isnan(metric(np.ones(3))).all())


class BuildTableTest(unittest.TestCase):
    def test_cache_slice_and_derived_msp(self):
        payload = {
            "b_delta": torch.tensor([0.5, 0.9, 0.1, 0.7]),
            "class_confidence": torch.tensor([0.2, 0.3, 0.9, 0.1]),
            "unknown": torch.tensor([1, 1, 0, 0], dtype=torch.uint8),
            "valid": torch.tensor([1, 0, 1, 1], dtype=torch.uint8),
            "parent_id": ["p0", "p0", "p1", "p1"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.pt"
            torch.save(payload, path)
            table = bootstrap.build_table(path, ["BBv2=b_delta", "MSP=msp"], True)
        self.assertEqual(table["parent"].tolist(), [0, 1, 1])
        self.assertEqual(table["unknown"].tolist(), [1, 0, 0])
        np.testing.assert_allclose(table["BBv2"], [0.5, 0.1, 0.7], rtol=1e-6)
        np.testing.assert_allclose(table["MSP"], [0.8, 0.1, 0.9], rtol=1e-6)
        self.assertEqual(table["parent_names"].tolist(), ["p0", "p1"])


class BootstrapRunTest(unittest.TestCase):
    def make_table(self, tmp):
        rng = np.random.default_rng(3)
        parents, labels, strong, weak = [], [], [], []
        for parent in range(40):
            for _ in range(25):
                parents.append(parent)
                unknown = int(rng.random() < 0.5)
                labels.append(unknown)
                strong.append(rng.normal(loc=1.5 * unknown, scale=1.0))
                weak.append(rng.normal(loc=0.3 * unknown, scale=1.0))
        table = {
            "parent": np.asarray(parents, dtype=np.int64),
            "parent_names": np.array([f"p{index}" for index in range(40)]),
            "unknown": np.asarray(labels, dtype=np.uint8),
            "strong": np.asarray(strong),
            "weak": np.asarray(weak),
        }
        path = Path(tmp) / "table.npz"
        np.savez(path, **table)
        return path

    def test_intervals_and_paired_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = self.make_table(tmp)
            output = Path(tmp) / "boot"
            bootstrap.main([
                "--table", str(table), "--output", str(output), "--resamples", "200",
                "--seed", "5", "--compare", "strong:weak",
            ])
            intervals = list(csv.DictReader((output / "metric_intervals.csv").open(encoding="utf-8")))
            comparison = list(csv.DictReader((output / "paired_differences.csv").open(encoding="utf-8")))
            protocol = json.loads((output / "bootstrap_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual({row["method"] for row in intervals}, {"strong", "weak"})
        gains = {row["metric"]: row for row in comparison}
        self.assertGreater(float(gains["auroc_gain"]["estimate_pp"]), 0.0)
        self.assertGreater(float(gains["fpr95_reduction"]["estimate_pp"]), 0.0)
        self.assertTrue(gains["auroc_gain"]["ci_excludes_zero"] == "True")
        self.assertEqual(protocol["parents"], 40)
        self.assertEqual(protocol["candidates"], 1000)
        self.assertEqual(protocol["resamples"], 200)

    def test_same_seed_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = self.make_table(tmp)
            first, second = Path(tmp) / "a", Path(tmp) / "b"
            for output in (first, second):
                bootstrap.main(["--table", str(table), "--output", str(output),
                                "--resamples", "50", "--seed", "9"])
            self.assertEqual((first / "metric_intervals.csv").read_text(encoding="utf-8"),
                             (second / "metric_intervals.csv").read_text(encoding="utf-8"))

    def test_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = self.make_table(tmp)
            output = Path(tmp) / "boot"
            output.mkdir()
            (output / "stale.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                bootstrap.main(["--table", str(table), "--output", str(output)])


if __name__ == "__main__":
    unittest.main()
