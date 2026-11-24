from __future__ import annotations

from pathlib import Path
import shutil
import unittest
from unittest import mock

import torch

import fit_region_distances as fitting
from mask_dpdl.distance_baselines import DISTANCE_METHODS, sha256
from mask_dpdl.models import RegionDPDL


class FitDistanceCommandTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / "_fit_distance_command_test"
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir()

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def save_model(self, name: str, use_bridge: bool) -> Path:
        model = RegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
            use_bridge=use_bridge,
        )
        path = self.root / name
        torch.save({"model_config": model.config, "model": model.state_dict()}, path)
        return path

    def fit_payload(self, model_path: Path) -> dict:
        return {
            "format_version": 1,
            "model_sha256": sha256(model_path),
            "feature_slice": [0, 6],
            "training_cache": "unused-cache",
            "training_manifest_sha256": "cache-hash",
            "selected_known_regions": 8,
            "maximum_per_class": 4096,
            "seed": 20261102,
            "source": {"counts": torch.tensor([4, 4])},
            "references": {name: torch.tensor([0.0, 1.0]) for name in DISTANCE_METHODS},
        }

    def test_nb_fit_uses_exact_model_and_refuses_overwrite(self):
        model_path = self.save_model("nb.pt", use_bridge=False)
        output = self.root / "distance_fit.pt"
        arguments = [
            "--model", str(model_path), "--train-cache", "unused-cache",
            "--output", str(output), "--device", "cpu", "--require-no-bridge",
        ]
        payload = self.fit_payload(model_path)
        with mock.patch.object(fitting, "fit_distance_baselines", return_value=payload) as fit:
            fitting.main(arguments)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(fit.call_args.args[1], Path("unused-cache"))
        self.assertEqual(fit.call_args.args[2], model_path)
        self.assertTrue(output.is_file())
        with self.assertRaisesRegex(SystemExit, "Refusing to overwrite"):
            fitting.main(arguments)

    def test_nb_guard_rejects_bridge_model_before_fitting(self):
        model_path = self.save_model("bridge.pt", use_bridge=True)
        with mock.patch.object(fitting, "fit_distance_baselines") as fit:
            with self.assertRaisesRegex(SystemExit, "use_bridge=false"):
                fitting.main([
                    "--model", str(model_path), "--train-cache", "unused-cache",
                    "--output", str(self.root / "bad.pt"), "--device", "cpu",
                    "--require-no-bridge",
                ])
        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
