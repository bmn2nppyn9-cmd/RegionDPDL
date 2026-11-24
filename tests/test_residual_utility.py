import unittest

import torch

from mask_dpdl.metrics import binary_metrics
from mask_dpdl.residual_utility import ResidualUtilityHead, pairwise_loss
from mask_dpdl.utility_gate import INPUT_FEATURE_NAMES


class ResidualUtilityTests(unittest.TestCase):
    def test_initialization_preserves_baseline_and_outside_probability_range(self):
        head = ResidualUtilityHead(.1)
        x = torch.randn(3, len(INPUT_FEATURE_NAMES)); b = torch.tensor([0., .5, 1.])
        s, _ = head(x, b)
        self.assertTrue(torch.equal(s, b))
        with torch.no_grad(): head.head.network[-1].bias.fill_(100.)
        s, _ = head(x, b)
        self.assertAlmostEqual(float(s[-1]), 1.1, places=6)
        self.assertTrue(torch.all((s - b).abs() <= .100001))

    def test_bounded_correction_preserves_well_separated_pairs(self):
        torch.manual_seed(17)
        baseline = torch.linspace(0., 1., 1000)
        features = torch.randn(1000, len(INPUT_FEATURE_NAMES))
        with torch.no_grad():
            head = ResidualUtilityHead(.05)
            head.head.network[-1].bias.fill_(1e3)  # saturate the bounded correction
            scores, _ = head(features, baseline)
        difference = scores[:, None] - scores[None, :]
        base_difference = baseline[:, None] - baseline[None, :]
        self.assertTrue(bool((difference[base_difference > 2 * .05] > 0).all()))
        identity, _ = ResidualUtilityHead(0)(features, baseline)
        self.assertTrue(torch.equal(identity, baseline))
        self.assertTrue(torch.isfinite(scores).all())

    def test_ranking_loss_gradient_pushes_known_down_and_unknown_up(self):
        k = torch.tensor([.8, .6], requires_grad=True)
        u = torch.tensor([.2, .4], requires_grad=True)
        loss = pairwise_loss(k, u, torch.zeros(4))
        loss.backward()
        self.assertTrue(torch.all(k.grad > 0))
        self.assertTrue(torch.all(u.grad < 0))

    def test_metrics_report_ranking_on_tied_scores(self):
        metrics = binary_metrics([0., 1., 1., 2.], [0, 0, 1, 1])
        self.assertAlmostEqual(metrics["auroc"], .875)
        self.assertAlmostEqual(metrics["auprc"], 5 / 6)
        self.assertAlmostEqual(metrics["fpr95"], .5)


if __name__ == "__main__":
    unittest.main()
