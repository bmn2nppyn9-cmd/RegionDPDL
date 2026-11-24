from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from mask_dpdl.utility_gate import (
    INPUT_FEATURE_NAMES, UtilityGate, fit_feature_calibration, load_utility_gate,
    operating_metrics, retention_threshold, utility_features,
)


class UtilityGateTest(unittest.TestCase):
    def payload(self, count=60):
        generator = torch.Generator().manual_seed(91)
        known = torch.arange(count) % 2
        payload = {
            "a": torch.randn(count, generator=generator),
            "b_endpoint": torch.rand(count, generator=generator),
            "b_delta": torch.rand(count, generator=generator),
            "class_confidence": torch.rand(count, generator=generator),
            "mask_quality": torch.rand(count, generator=generator),
            "confidence": torch.rand(count, generator=generator),
            "mask_area": torch.rand(count, generator=generator),
            "ring_area": torch.rand(count, generator=generator),
            "valid": torch.ones(count, dtype=torch.long),
            "unknown": torch.zeros(count, dtype=torch.long),
            "known_class_id": known,
            "class_id": known,
        }
        for name in ("known_distances", "same_class_delta"):
            payload[name] = torch.randn(count, 2, generator=generator) + known[:, None].float()
        return payload

    def test_features_threshold_and_serialization(self):
        payload = self.payload()
        calibration = fit_feature_calibration(payload)
        features, p_values = utility_features(payload, calibration)
        self.assertEqual(features.shape, (60, len(INPUT_FEATURE_NAMES)))
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue(torch.equal(
            features, utility_features(payload, calibration, torch.arange(60))[0]
        ))
        self.assertEqual(p_values["known_distances"].shape, (60, 2))
        threshold = retention_threshold(torch.arange(100).float(), 0.95)
        self.assertEqual(threshold, 95.0)
        operating = operating_metrics(torch.arange(100).float(), torch.zeros(100), threshold)
        self.assertAlmostEqual(operating["known_acceptance"], 0.95, places=6)
        self.assertIsNone(operating["unknown_rejection"])

        gate = UtilityGate(num_classes=2, hidden_dimension=8, validity_hidden_dimension=8)
        validity = UtilityGate(num_classes=2, hidden_dimension=8, validity_hidden_dimension=8)
        checkpoint = {
            "gate_type": "vccg_bridge_validity",
            "gate_config": {"hidden_dimension": 8, "feature_set": "full"},
            "model": validity.validity.state_dict(), "thresholds": {"tau_v": 0.4},
        }
        gate.load_validity(checkpoint)
        gate.feature_calibration = calibration
        gate.tau_u = 0.6
        with tempfile.TemporaryDirectory(prefix="_utility_gate_", dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "gate.pt"
            torch.save({
                "gate_type": "utility_v1",
                "gate_config": {
                    "num_classes": 2, "hidden_dimension": 8,
                    "validity_hidden_dimension": 8, "validity_feature_set": "full",
                },
                "model": gate.state_dict(), "feature_calibration": calibration,
                "thresholds": {"tau_v": 0.4, "tau_u": 0.6},
            }, path)
            loaded, _ = load_utility_gate(path)
            with torch.no_grad():
                first = gate(payload)
                second = loaded(payload)
                decisions = loaded.decide(second, known_distances=payload["known_distances"])
            self.assertTrue(torch.equal(first["U"], second["U"]))
            self.assertTrue(torch.equal(first["V"], second["V"]))
            self.assertEqual(decisions["decision"].shape, (60,))
            self.assertTrue(torch.equal(decisions["accepted"].any(dim=1), decisions["is_known"]))
            self.assertTrue(torch.equal(decisions["accepted"].sum(dim=1), decisions["is_known"].long()))
            self.assertTrue(torch.equal(
                decisions["known_class"] >= 0, decisions["is_known"]
            ))

    def test_calibration_rejects_small_or_nonfinite_classes(self):
        payload = self.payload()
        payload["known_distances"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            fit_feature_calibration(payload)
        payload = self.payload(count=20)
        with self.assertRaisesRegex(ValueError, "at least 20"):
            fit_feature_calibration(payload)


    def test_blend_and_predicted_class_thresholds(self):
        payload = self.payload()
        gate = UtilityGate(num_classes=2, hidden_dimension=8, validity_hidden_dimension=8)
        gate.feature_calibration = fit_feature_calibration(payload)
        gate.blend_weight = 0.0
        gate.tau_u_by_class = [0.0, 1.0]
        with torch.no_grad():
            outputs = gate(payload)
            expected = 1.0 - outputs["conformal_p"].max(dim=1).values
            self.assertTrue(torch.allclose(outputs["U"], expected))
            decisions = gate.decide(outputs, tau_v=-1.0, known_distances=payload["known_distances"])
        predicted = outputs["conformal_p"].argmax(dim=1)
        self.assertTrue(torch.equal(decisions["is_known"], predicted == 1))
        self.assertTrue(torch.equal(decisions["is_unknown"], predicted == 0))
        override = gate.decide(outputs, tau_v=-1.0, tau_u=-1.0,
                               known_distances=payload["known_distances"])
        self.assertTrue(bool(override["is_unknown"].all()))


if __name__ == "__main__":
    unittest.main()
