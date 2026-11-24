from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from mask_dpdl.posthoc_detector import logits_from_ffn_activation
from mask_dpdl.strong_baselines import (
    ASH_S_METHODS, KNN_METHODS, POSTHOC_METHODS, REACT_METHODS,
    STRONG_BASELINE_METHODS, NormalizedKNNIndex, ash_s_activation,
    energy_ood_score, normalize_features, react_activation, shape_activation,
)


class EnergyAndActivationTest(unittest.TestCase):
    def test_energy_matches_negative_logsumexp(self):
        logits = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
        expected = -torch.logsumexp(logits, dim=-1)
        self.assertTrue(torch.allclose(energy_ood_score(logits), expected))

    def test_react_only_clips_above_bound(self):
        values = torch.tensor([[-2.0, 0.5, 1.0, 3.0]])
        self.assertTrue(torch.equal(
            react_activation(values, 1.5), torch.tensor([[-2.0, 0.5, 1.0, 1.5]])
        ))

    def test_ash_s_preserves_original_scaling_formula(self):
        values = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        result = ash_s_activation(values, 50)
        expected = torch.tensor([[0.0, 0.0, 3.0, 4.0]]) * torch.exp(torch.tensor(10.0 / 7.0))
        self.assertTrue(torch.allclose(result, expected, rtol=1e-5, atol=1e-6))

    def test_ash_s_zero_threshold_is_not_identity(self):
        values = torch.tensor([[0.0, 0.0, 1.0, 2.0]])
        result = ash_s_activation(values, 50)
        expected = values * torch.exp(torch.tensor(1.0))
        self.assertTrue(torch.allclose(result, expected, rtol=1e-6, atol=1e-7))
        self.assertFalse(torch.equal(result, values))

    def test_ash_s_zero_threshold_with_equal_values_also_scales(self):
        values = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        expected = values * torch.exp(torch.tensor(1.0))
        self.assertTrue(torch.allclose(
            ash_s_activation(values, 50), expected, rtol=1e-6, atol=1e-7
        ))

    def test_shape_dispatch_and_method_inventory(self):
        values = torch.rand(4, 1, 16)
        thresholds = {name: 0.7 for name in REACT_METHODS}
        for name in (*REACT_METHODS, *ASH_S_METHODS):
            shaped = shape_activation(values, name, thresholds)
            self.assertEqual(shaped.shape, values.shape)
            self.assertTrue(bool(torch.isfinite(shaped).all()))
        self.assertEqual(len(KNN_METHODS), 10)
        self.assertEqual(len(POSTHOC_METHODS), 9)
        self.assertEqual(set(STRONG_BASELINE_METHODS), set(KNN_METHODS) | set(POSTHOC_METHODS))


class KNNTest(unittest.TestCase):
    def setUp(self):
        self.reference = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])

    def test_kth_euclidean_distance(self):
        index = NormalizedKNNIndex(self.reference, "cpu")
        result = index.score(torch.tensor([[2.0, 0.0]]), ks=(1, 2, 3), batch_size=1)
        self.assertAlmostEqual(float(result[1][0]), 0.0, places=6)
        self.assertAlmostEqual(float(result[2][0]), 2 ** 0.5, places=5)
        self.assertAlmostEqual(float(result[3][0]), 2.0, places=5)

    def test_leave_one_out_excludes_zero_distance_self(self):
        index = NormalizedKNNIndex(self.reference, "cpu")
        result = index.leave_one_out_references(ks=(1, 2), batch_size=2)
        self.assertTrue(torch.allclose(result[1], torch.full((3,), 2 ** 0.5), atol=1e-5))
        expected_second = torch.tensor([2 ** 0.5, 2.0, 2.0])
        self.assertTrue(torch.allclose(result[2], expected_second, atol=1e-5))
        self.assertTrue(bool((result[1] > 0).all()))

    def test_zero_vectors_remain_finite(self):
        normalized = normalize_features(torch.tensor([[0.0, 0.0], [3.0, 4.0]]))
        self.assertTrue(bool(torch.isfinite(normalized).all()))
        self.assertTrue(torch.allclose(normalized[1], torch.tensor([0.6, 0.8])))


class DummyFFNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(4, 8, bias=True)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(8, 4, bias=True)
        self.dropout3 = nn.Dropout(0.0)
        self.dropout4 = nn.Dropout(0.0)
        self.norm3 = nn.LayerNorm(4)

    def forward_ffn(self, tgt):
        transformed = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout4(transformed))


class DummyPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = DummyFFNLayer()
        self.decoder_norm = nn.LayerNorm(4)
        self.decoder = SimpleNamespace(norm=self.decoder_norm, layers=[self.layer])
        self.class_embed = nn.Linear(4, 3, bias=True)

    def forward_prediction_heads(self, output, mask_features, pred_mask=True):
        self.assert_mask_none(mask_features, pred_mask)
        decoder_output = self.decoder_norm(output).transpose(0, 1)
        return self.class_embed(decoder_output), None

    @staticmethod
    def assert_mask_none(mask_features, pred_mask):
        if mask_features is not None or pred_mask:
            raise AssertionError("The posthoc helper must not recompute masks")


class MaskDINOHeadPropagationTest(unittest.TestCase):
    def test_recomputed_head_follows_both_decoder_norms(self):
        torch.manual_seed(7)
        predictor = DummyPredictor().eval()
        model = SimpleNamespace(
            device=torch.device("cpu"),
            sem_seg_head=SimpleNamespace(predictor=predictor),
        )
        ffn_input = torch.randn(5, 1, 4)
        activation = torch.rand(5, 1, 8)
        actual = logits_from_ffn_activation(
            model, ffn_input, activation, autocast=False
        )
        layer = predictor.layer
        layer_output = layer.norm3(ffn_input + layer.linear2(activation))
        intermediate = predictor.decoder.norm(layer_output)
        expected = predictor.class_embed(
            predictor.decoder_norm(intermediate).transpose(0, 1)
        )[0]
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_unmodified_activation_reproduces_native_ffn_and_head(self):
        torch.manual_seed(17)
        predictor = DummyPredictor().eval()
        model = SimpleNamespace(
            device=torch.device("cpu"),
            sem_seg_head=SimpleNamespace(predictor=predictor),
        )
        ffn_input = torch.randn(5, 1, 4)
        layer = predictor.layer
        activation = layer.activation(layer.linear1(ffn_input))
        with torch.no_grad():
            native_output = layer.forward_ffn(ffn_input)
            native_logits = predictor.forward_prediction_heads(
                predictor.decoder.norm(native_output), None, pred_mask=False
            )[0][0]
            actual = logits_from_ffn_activation(
                model, ffn_input, activation, autocast=False
            )
        self.assertTrue(torch.allclose(actual, native_logits, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
