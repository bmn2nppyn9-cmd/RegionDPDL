"""Capacity-matched controls for the RegionDPDL transformation."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .models import RegionDPDL


class PlainResidualBlock(nn.Module):
    """An ordinary pre-norm residual MLP, without time conditioning or gates."""

    def __init__(self, dimension: int):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.input = nn.Linear(dimension, dimension * 2)
        self.output = nn.Linear(dimension * 2, dimension)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.output(F.silu(self.input(self.norm(features))))


class PlainResidualMLP(nn.Module):
    """Deterministic source-to-target map with a Bridge-comparable parameter budget."""

    def __init__(self, dimension: int, hidden_dimension: int = 256, blocks: int = 3):
        super().__init__()
        self.input = nn.Linear(dimension, hidden_dimension)
        self.blocks = nn.ModuleList(
            PlainResidualBlock(hidden_dimension) for _ in range(blocks)
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dimension), nn.SiLU(),
            nn.Linear(hidden_dimension, dimension),
        )

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        hidden = self.input(source)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


class ResidualMLPRegionDPDL(RegionDPDL):
    """Same encoder/prototypes and B score, but a plain residual transformation.

    The velocity-matching loss is replaced by direct regression to targets sampled
    from the same trainable distributions. At hidden=256, d=128, blocks=3, the map
    has 856,704 parameters versus 859,200 for the corresponding BridgeVelocity.
    """

    def __init__(self, *args, residual_hidden: int = 256,
                 architecture: str = "residual_mlp", **kwargs):
        if architecture != "residual_mlp":
            raise ValueError(f"Unexpected residual control architecture: {architecture}")
        if kwargs.get("use_bridge", True):
            raise ValueError("ResidualMLPRegionDPDL requires use_bridge=False")
        super().__init__(*args, **kwargs)
        # The control has one learned transformation, not an extra frozen Bridge.
        self.bridge = nn.Identity()
        dimension = self.prototypes.dimension
        self.residual_mlp = PlainResidualMLP(
            dimension, hidden_dimension=residual_hidden, blocks=self.config["bridge_blocks"]
        )
        self.config.update({
            "architecture": "residual_mlp", "residual_hidden": residual_hidden,
        })

    def transform(self, source: torch.Tensor, steps: int = 4) -> torch.Tensor:
        # Keep the parent inference signature; there is no ODE integration here.
        return self.residual_mlp(source)

    def bridge_loss(self, source: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        target = self.prototypes.sample_targets(labels)
        return F.smooth_l1_loss(self.transform(source), target)
