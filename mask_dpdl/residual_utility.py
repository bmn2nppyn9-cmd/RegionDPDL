"""Bounded BBv2 residual scoring; scores are not probabilities."""
import torch
from torch import nn
from .utility_gate import INPUT_FEATURE_NAMES, OpenSetUtilityHead


class ResidualUtilityHead(nn.Module):
    def __init__(self, strength=.05, hidden_dimension=64):
        super().__init__()
        if not 0 <= strength <= 1:
            raise ValueError('Residual strength must be in [0,1]')
        self.strength = float(strength)
        self.head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), hidden_dimension)
        # Identity at initialization: avoid destroying the baseline before training.
        nn.init.zeros_(self.head.network[-1].weight)
        nn.init.zeros_(self.head.network[-1].bias)

    def forward(self, features, baseline):
        correction = self.head(features).tanh()
        return baseline + self.strength * correction, correction


def pairwise_loss(known_score, unknown_score, correction, temperature=.1, penalty=.01):
    """Random paired logistic ranking plus a small bounded-correction penalty.

    FPR95 is the selection criterion, not an asserted differentiable loss.
    """
    if known_score.shape != unknown_score.shape or not known_score.numel():
        raise ValueError('Equally sized nonempty known and pseudo-unknown batches required')
    return torch.nn.functional.softplus((known_score-unknown_score)/temperature).mean() + penalty*correction.square().mean()
