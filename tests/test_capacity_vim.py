from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn

from evaluate_region_dpdl import load_region_model
from mask_dpdl.ablations import PlainResidualMLP, ResidualMLPRegionDPDL
from mask_dpdl.models import RegionDPDL
from mask_dpdl.posthoc_detector import query_features_from_ffn_activation
from mask_dpdl.vim import fit_vim_statistics, residual_norms, score_vim, vim_ood_score
import train_region_dpdl as training


FULL_CONFIG = dict(
    feature_dimension=1024, embedding_dimension=128, num_known=5,
    normal_prototypes=8, known_prototypes_per_class=1,
    region_mode="mask_ring", bridge_hidden=256, bridge_blocks=3,
    bridge_noise=0.1,
)


class CapacityMatchedResidualTest(unittest.TestCase):
    def test_exact_capacity_and_no_duplicate_frozen_bridge(self):
        bridge = RegionDPDL(**FULL_CONFIG, use_bridge=True)
        residual = ResidualMLPRegionDPDL(
            **FULL_CONFIG, use_bridge=False, residual_hidden=256
        )
        bridge_parameters = sum(p.numel() for p in bridge.bridge.parameters())
        residual_parameters = sum(p.numel() for p in residual.residual_mlp.parameters())
        self.assertEqual(bridge_parameters, 859_200)
        self.assertEqual(residual_parameters, 856_704)
        self.assertEqual(bridge_parameters - residual_parameters, 2_496)
        self.assertEqual(sum(p.numel() for p in residual.parameters()), 1_090_560)
        self.assertEqual(sum(p.numel() for p in bridge.parameters()), 1_093_056)
        self.assertIsInstance(residual.bridge, nn.Identity)
        self.assertFalse(residual.use_bridge)

    def test_forward_is_deterministic_and_steps_never_invoke_an_ode(self):
        torch.manual_seed(11)
        model = ResidualMLPRegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=2,
            use_bridge=False, residual_hidden=7,
        ).eval()
        source = torch.randn(6, 4)
        calls = []
        hook = model.residual_mlp.register_forward_hook(
            lambda module, inputs, output: calls.append(output.detach().clone())
        )
        try:
            first = model.transform(source, steps=0)
            second = model.transform(source, steps=100)
        finally:
            hook.remove()
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, model.residual_mlp(source)))
        outputs = model(torch.randn(6, 8), bridge_steps=0)
        self.assertTrue(torch.equal(outputs["transformed"], model.residual_mlp(outputs["source"])))

    def test_direct_target_loss_trains_mlp_and_prototypes_not_a_bridge(self):
        torch.manual_seed(13)
        model = ResidualMLPRegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
            use_bridge=False, residual_hidden=7,
        )
        labels = torch.tensor([0, 1, -1, 0, 1, -1])
        losses = model.loss(torch.randn(6, 8), labels, bridge_steps=2)
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertTrue(any(
            p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0
            for p in model.residual_mlp.parameters()
        ))
        self.assertTrue(any(
            p.grad is not None and float(p.grad.abs().sum()) > 0
            for p in model.prototypes.parameters()
        ))
        self.assertEqual(len(list(model.bridge.parameters())), 0)

    def test_checkpoint_restores_residual_subclass(self):
        model = ResidualMLPRegionDPDL(
            feature_dimension=8, embedding_dimension=4, num_known=2,
            normal_prototypes=2, bridge_hidden=8, bridge_blocks=1,
            use_bridge=False, residual_hidden=7,
        )
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "residual.pt"
            torch.save({"model_config": model.config, "model": model.state_dict()}, path)
            restored = load_region_model(path, torch.device("cpu"))
        self.assertIsInstance(restored, ResidualMLPRegionDPDL)
        self.assertEqual(restored.config["architecture"], "residual_mlp")
        self.assertEqual(restored.config["residual_hidden"], 7)
        self.assertTrue(torch.equal(
            restored.residual_mlp.output[-1].weight,
            model.residual_mlp.output[-1].weight,
        ))

    def test_cli_selects_residual_and_resume_rejects_architecture_mixing(self):
        manifest = {"feature_dimension": 1024, "known_original_ids": [0, 1, 2, 3, 4]}
        args = training.parse_args([
            "--cache", "unused-cache", "--output", "unused-output",
            "--architecture", "residual_mlp", "--residual-hidden", "256",
        ])
        config = training.build_model_config(manifest, args)
        self.assertEqual(config["architecture"], "residual_mlp")
        self.assertEqual(config["residual_hidden"], 256)
        self.assertFalse(config["use_bridge"])
        default_args = training.parse_args(["--cache", "unused", "--output", "unused"])
        default_config = training.build_model_config(manifest, default_args)
        self.assertNotIn("architecture", default_config)
        self.assertTrue(default_config["use_bridge"])
        training.validate_resume_mode({"model_config": config}, config)
        with self.assertRaisesRegex(ValueError, "architecture mismatch"):
            training.validate_resume_mode({"model_config": config}, default_config)


class SyntheticViMTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.features = torch.randn(96, 4) * torch.tensor([3.0, 2.0, 0.3, 0.2])
        self.weight = torch.tensor([
            [1.0, 0.2, 0.0, 0.1],
            [-0.3, 0.8, 0.1, 0.0],
            [0.4, -0.2, 0.0, 0.2],
        ])
        self.bias = torch.tensor([0.3, -0.5, 0.8])
        self.logits = self.features @ self.weight.T + self.bias

    def test_origin_nullspace_alpha_and_combined_score(self):
        fit = fit_vim_statistics(self.features, self.logits, self.weight, self.bias)
        expected_origin = -torch.linalg.pinv(self.weight.double()) @ self.bias.double()
        self.assertTrue(torch.allclose(fit["origin"], expected_origin))
        self.assertEqual(fit["principal_dimension"], 2)
        self.assertEqual(fit["nullspace"].shape, (4, 2))
        self.assertEqual(fit["training_queries"], 96)
        centered = self.features.double() - expected_origin
        expected_residual = (centered @ fit["nullspace"]).norm(dim=-1)
        expected_alpha = float(
            self.logits.double().max(dim=-1).values.mean() / expected_residual.mean()
        )
        self.assertAlmostEqual(fit["alpha"], expected_alpha, places=12)
        self.assertTrue(torch.allclose(residual_norms(self.features, fit), expected_residual))
        expected_score = (
            expected_alpha * expected_residual - torch.logsumexp(self.logits.double(), dim=-1)
        ).float()
        self.assertTrue(torch.allclose(
            vim_ood_score(self.features, self.logits, fit), expected_score
        ))
        scores = score_vim(self.features, self.logits, fit)
        self.assertEqual(set(scores), {"vim", "query_residual"})
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in scores.values()))
        self.assertEqual(set(fit["references"]), {"vim", "query_residual"})
        for reference in fit["references"].values():
            self.assertEqual(reference.shape, (96,))
            self.assertTrue(torch.equal(reference, reference.sort().values))

    def test_negative_max_logit_mean_preserves_signed_alpha(self):
        fit = fit_vim_statistics(
            self.features, self.logits - 100.0, self.weight, self.bias
        )
        self.assertLess(fit["alpha"], 0.0)
        expected = (
            fit["alpha"] * residual_norms(self.features, fit)
            - torch.logsumexp((self.logits - 100.0).double(), dim=-1)
        ).float()
        self.assertTrue(torch.allclose(
            vim_ood_score(self.features, self.logits - 100.0, fit), expected
        ))

    def test_dimension_and_input_validation(self):
        with self.assertRaisesRegex(ValueError, "principal dimension"):
            fit_vim_statistics(
                self.features, self.logits, self.weight, self.bias, principal_dimension=4
            )
        with self.assertRaisesRegex(ValueError, "feature dimension"):
            score_vim(self.features[:, :3], self.logits, {"feature_dimension": 4})


class DummyFFNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear2 = nn.Linear(8, 4)
        self.dropout3 = nn.Dropout(0.0)
        self.dropout4 = nn.Dropout(0.0)
        self.norm3 = nn.LayerNorm(4)


class DummyPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = DummyFFNLayer()
        self.decoder_norm = nn.LayerNorm(4)
        self.decoder = SimpleNamespace(norm=self.decoder_norm, layers=[self.layer])
        self.class_embed = nn.Linear(4, 3)

    def forward_prediction_heads(self, output, mask_features=None, pred_mask=False):
        if mask_features is not None or pred_mask:
            raise AssertionError("This test only exercises the class head")
        return self.class_embed(self.decoder_norm(output).transpose(0, 1)), None


class QueryFeatureTest(unittest.TestCase):
    def test_reconstructed_feature_is_the_native_class_head_input(self):
        torch.manual_seed(29)
        predictor = DummyPredictor().eval()
        model = SimpleNamespace(sem_seg_head=SimpleNamespace(predictor=predictor))
        ffn_input = torch.randn(5, 1, 4)
        activation = torch.rand(5, 1, 8)
        features = query_features_from_ffn_activation(model, ffn_input, activation)
        layer_output = predictor.layer.norm3(ffn_input + predictor.layer.linear2(activation))
        native_features = predictor.decoder_norm(
            predictor.decoder.norm(layer_output)
        ).transpose(0, 1)[0]
        native_logits = predictor.forward_prediction_heads(
            predictor.decoder.norm(layer_output)
        )[0][0]
        self.assertEqual(features.shape, (5, 4))
        self.assertTrue(torch.allclose(features, native_features, atol=1e-6))
        self.assertTrue(torch.allclose(
            predictor.class_embed(features), native_logits, atol=1e-6
        ))


if __name__ == "__main__":
    unittest.main()
