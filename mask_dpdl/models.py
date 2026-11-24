"""RegionDPDL, distribution prototypes, and the validity-aware ABC gate.

This is a mask-region adaptation inspired by DPDL, not the official image-level
DPDL implementation. The detector is frozen; all modules here operate on cached
region descriptors.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=t.dtype, device=t.device)
            / max(half - 1, 1)
        )
        angles = t[:, None] * frequencies[None, :] * 1000.0
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.dimension % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class BridgeResidualBlock(nn.Module):
    def __init__(self, dimension: int, time_dimension: int):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.input = nn.Linear(dimension, dimension * 2)
        self.output = nn.Linear(dimension, dimension)
        self.time = nn.Linear(time_dimension, dimension * 3)
        nn.init.zeros_(self.time.weight)
        nn.init.zeros_(self.time.bias)

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        residual = x
        hidden = self.input(self.norm(x))
        hidden, gate = hidden.chunk(2, dim=-1)
        shift, scale, time_gate = self.time(time).chunk(3, dim=-1)
        hidden = hidden * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        hidden = F.silu(hidden) * torch.sigmoid(gate)
        return residual + time_gate.unsqueeze(1) * self.output(hidden)


class BridgeVelocity(nn.Module):
    """Time-conditioned vector field v(x_t, z_0, t) for the region bridge."""

    def __init__(self, dimension: int, hidden_dimension: int = 256, blocks: int = 3):
        super().__init__()
        time_dimension = 64
        self.time_embedding = SinusoidalTimeEmbedding(time_dimension)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dimension, time_dimension * 2),
            nn.SiLU(),
            nn.Linear(time_dimension * 2, time_dimension),
        )
        self.input = nn.Linear(dimension * 2, hidden_dimension)
        self.blocks = nn.ModuleList(
            [BridgeResidualBlock(hidden_dimension, time_dimension) for _ in range(blocks)]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dimension), nn.SiLU(), nn.Linear(hidden_dimension, dimension)
        )

    def forward(self, x: torch.Tensor, source: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time = self.time_mlp(self.time_embedding(t))
        hidden = self.input(torch.cat([x, source], dim=-1)).unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden, time)
        return self.output(hidden.squeeze(1))


class DistributionPrototypes(nn.Module):
    """Learnable normal multi-Gaussian and known-class diagonal Gaussians."""

    def __init__(
        self,
        dimension: int,
        num_known: int,
        normal_prototypes: int = 8,
        known_prototypes_per_class: int = 1,
    ):
        super().__init__()
        self.dimension = dimension
        self.num_known = num_known
        self.normal_prototypes = normal_prototypes
        self.known_prototypes_per_class = known_prototypes_per_class
        total_known = num_known * known_prototypes_per_class
        self.normal_mean = nn.Parameter(torch.randn(normal_prototypes, dimension) * 0.1)
        self.known_mean = nn.Parameter(torch.randn(total_known, dimension) * 0.1)
        self.normal_logvar = nn.Parameter(torch.zeros(normal_prototypes, dimension))
        self.known_logvar = nn.Parameter(torch.zeros(total_known, dimension))

    @staticmethod
    def distance(features: torch.Tensor, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Mahalanobis squared distance plus Gaussian log-determinant."""
        delta = features[:, None, :] - mean[None, :, :]
        constrained_logvar = logvar.clamp(-6.0, 6.0)
        squared = delta.square() * torch.exp(-constrained_logvar)[None, :, :]
        return squared.sum(-1) + constrained_logvar.sum(-1)[None, :]

    def distances(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.distance(features, self.normal_mean, self.normal_logvar),
            self.distance(features, self.known_mean, self.known_logvar),
        )

    def sample_targets(self, labels: torch.Tensor) -> torch.Tensor:
        """Sample a target endpoint; -1 denotes a normal/background region."""
        count = labels.shape[0]
        normal_indices = torch.randint(
            self.normal_prototypes, (count,), device=labels.device, dtype=torch.long
        )
        safe_labels = labels.clamp_min(0)
        known_indices = (
            safe_labels * self.known_prototypes_per_class
            + torch.randint(
                self.known_prototypes_per_class, (count,), device=labels.device, dtype=torch.long
            )
        )
        is_known = labels >= 0
        mean = torch.where(
            is_known[:, None], self.known_mean[known_indices], self.normal_mean[normal_indices]
        )
        logvar = torch.where(
            is_known[:, None],
            self.known_logvar[known_indices],
            self.normal_logvar[normal_indices],
        )
        noise = torch.randn_like(mean)
        return mean + torch.exp(0.5 * logvar.clamp(-6.0, 6.0)) * noise

    def dispersion_loss(self) -> torch.Tensor:
        """DFL-style anti-collapse regularizer for the normal mixture."""
        mean = F.normalize(self.normal_mean, dim=-1)
        cosine = mean @ mean.transpose(0, 1)
        off_diagonal = ~torch.eye(
            self.normal_prototypes, dtype=torch.bool, device=mean.device
        )
        prototype_dispersion = cosine[off_diagonal].square().mean()
        covariance_regularizer = 0.01 * (
            self.normal_logvar.square().mean() + self.known_logvar.square().mean()
        )
        return prototype_dispersion + covariance_regularizer


class RegionEncoder(nn.Module):
    def __init__(
        self,
        feature_dimension: int,
        embedding_dimension: int,
        hidden_dimension: int = 256,
        region_mode: str = "mask_ring",
    ):
        super().__init__()
        if feature_dimension % 4:
            raise ValueError("feature_dimension must be 4C from pool_region_features")
        self.region_mode = region_mode
        channels = feature_dimension // 4
        slices = {
            "mask": slice(0, channels),
            "ring": slice(channels, 2 * channels),
            "mask_ring": slice(0, 3 * channels),
            "box": slice(3 * channels, 4 * channels),
        }
        if region_mode not in slices:
            raise ValueError(f"Unknown region_mode: {region_mode}")
        self.feature_slice = slices[region_mode]
        input_dimension = len(range(feature_dimension)[self.feature_slice])
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.LayerNorm(hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, embedding_dimension),
            nn.LayerNorm(embedding_dimension),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features[..., self.feature_slice])


class RobustScoreNormalizer(nn.Module):
    """Median/IQR normalization fitted on training regions only."""

    def __init__(self):
        super().__init__()
        self.register_buffer("median", torch.zeros(2))
        self.register_buffer("iqr", torch.ones(2))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, a: torch.Tensor, b: torch.Tensor, max_samples: int = 100000) -> None:
        values = torch.stack([a.detach().float().cpu(), b.detach().float().cpu()], dim=1)
        if values.shape[0] > max_samples:
            generator = torch.Generator().manual_seed(20261102)
            indices = torch.randperm(values.shape[0], generator=generator)[:max_samples]
            values = values[indices]
        quantiles = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75]), dim=0)
        self.median.copy_(quantiles[1])
        self.iqr.copy_((quantiles[2] - quantiles[0]).clamp_min(1e-3))
        self.fitted.fill_(True)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = (torch.stack([a, b], dim=-1) - self.median) / self.iqr
        normalized = normalized.clamp(-12.0, 12.0)
        return normalized[..., 0], normalized[..., 1]


class RegionDPDL(nn.Module):
    def __init__(
        self,
        feature_dimension: int = 1024,
        embedding_dimension: int = 128,
        num_known: int = 5,
        normal_prototypes: int = 8,
        known_prototypes_per_class: int = 1,
        region_mode: str = "mask_ring",
        bridge_hidden: int = 256,
        bridge_blocks: int = 3,
        bridge_noise: float = 0.1,
        use_bridge: bool = True,
    ):
        super().__init__()
        self.config = {
            "feature_dimension": feature_dimension,
            "embedding_dimension": embedding_dimension,
            "num_known": num_known,
            "normal_prototypes": normal_prototypes,
            "known_prototypes_per_class": known_prototypes_per_class,
            "region_mode": region_mode,
            "bridge_hidden": bridge_hidden,
            "bridge_blocks": bridge_blocks,
            "bridge_noise": bridge_noise,
            "use_bridge": use_bridge,
        }
        self.num_known = num_known
        self.known_prototypes_per_class = known_prototypes_per_class
        self.bridge_noise = bridge_noise
        self.use_bridge = bool(use_bridge)
        self.encoder = RegionEncoder(feature_dimension, embedding_dimension, bridge_hidden, region_mode)
        self.prototypes = DistributionPrototypes(
            embedding_dimension, num_known, normal_prototypes, known_prototypes_per_class
        )
        self.bridge = BridgeVelocity(embedding_dimension, bridge_hidden, bridge_blocks)
        if not self.use_bridge:
            self.bridge.requires_grad_(False)
        self.normalizer = RobustScoreNormalizer()

    def bridge_loss(self, source: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not self.use_bridge:
            return source.sum() * 0.0
        count = source.shape[0]
        t = torch.rand(count, device=source.device, dtype=source.dtype) * 0.96 + 0.02
        target = self.prototypes.sample_targets(labels)
        noise = torch.randn_like(source)
        sigma = self.bridge_noise
        bridge_scale = torch.sqrt(t * (1.0 - t)).unsqueeze(1)
        x_t = (1.0 - t[:, None]) * source + t[:, None] * target + sigma * bridge_scale * noise
        # Exact derivative of x_t=(1-t)z0+t*z1+sigma*sqrt(t(1-t))*eps.
        velocity_target = (
            target
            - source
            + sigma
            * ((1.0 - 2.0 * t) / (2.0 * bridge_scale.squeeze(1))).unsqueeze(1)
            * noise
        )
        prediction = self.bridge(x_t, source, t)
        return F.smooth_l1_loss(prediction, velocity_target)

    def transform(self, source: torch.Tensor, steps: int = 4) -> torch.Tensor:
        if not self.use_bridge:
            return source
        if steps < 1:
            raise ValueError("Bridge integration steps must be >= 1")
        current = source
        dt = 1.0 / steps
        for index in range(steps):
            t = torch.full(
                (source.shape[0],), (index + 0.5) * dt, device=source.device, dtype=source.dtype
            )
            current = current + dt * self.bridge(current, source, t)
        return current

    def forward(self, features: torch.Tensor, bridge_steps: int = 4) -> dict[str, torch.Tensor]:
        source = self.encoder(features)
        transformed = self.transform(source, bridge_steps)
        normal_distance, known_distance = self.prototypes.distances(transformed)
        return {
            "source": source,
            "transformed": transformed,
            "normal_distances": normal_distance,
            "known_distances": known_distance,
            "A": normal_distance.min(dim=1).values,
            "B": known_distance.min(dim=1).values,
        }

    def normalized_scores(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(self.normalizer.fitted):
            raise RuntimeError("Score normalizer is not fitted; run fit_normalizer on training data")
        return self.normalizer(a, b)

    def loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        bridge_steps: int = 2,
        bridge_weight: float = 0.2,
        margin: float = 2.0,
        margin_weight: float = 0.5,
        class_weight: float = 0.2,
        dfl_weight: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Train with known-class labels >=0 and normal/background label -1."""
        if not torch.all((labels == -1) | ((labels >= 0) & (labels < self.num_known))):
            raise ValueError("Region training labels must be -1 (normal) or [0, num_known)")
        outputs = self.forward(features, bridge_steps)
        transformed = outputs["transformed"]
        normal_distance, known_distance = outputs["normal_distances"], outputs["known_distances"]
        is_known = labels >= 0
        is_normal = ~is_known
        own = torch.empty_like(outputs["A"])
        own[is_normal] = normal_distance[is_normal].min(dim=1).values
        if is_known.any():
            per_class = known_distance.view(
                known_distance.shape[0], self.num_known, self.known_prototypes_per_class
            ).min(dim=-1).values
            own[is_known] = per_class[is_known, labels[is_known]]
        else:
            per_class = known_distance.new_zeros((known_distance.shape[0], self.num_known))

        other = torch.empty_like(own)
        other[is_normal] = known_distance[is_normal].min(dim=1).values
        if is_known.any():
            other_known = per_class.clone()
            other_known[is_known, labels[is_known]] = float("inf")
            other[is_known] = torch.minimum(
                normal_distance[is_known].min(dim=1).values,
                other_known[is_known].min(dim=1).values,
            )
        attraction = own.mean()
        separation = F.relu(margin + own - other).mean()
        classification = (
            F.cross_entropy(-per_class[is_known], labels[is_known])
            if is_known.any()
            else transformed.sum() * 0.0
        )
        bridge = self.bridge_loss(outputs["source"], labels)
        dfl = self.prototypes.dispersion_loss()
        # Prevent all regions and all prototypes from collapsing to one point.
        spread = transformed.std(dim=0, unbiased=False).mean()
        dfl = dfl + F.relu(0.05 - spread)
        total = (
            attraction
            + bridge_weight * bridge
            + margin_weight * separation
            + class_weight * classification
            + dfl_weight * dfl
        )
        return {
            "loss": total,
            "attraction": attraction.detach(),
            "bridge": bridge.detach(),
            "separation": separation.detach(),
            "classification": classification.detach(),
            "dfl": dfl.detach(),
            "A": outputs["A"].detach(),
            "B": outputs["B"].detach(),
        }


class ABCGate(nn.Module):
    """Dual-axis gate: V removes background; U distinguishes known/unknown."""

    def __init__(self, hidden_dimension: int = 64, mode: str = "abc_dynamic"):
        super().__init__()
        modes = {"abc_dynamic", "abc_fixed", "c_only", "a_c", "b_c"}
        if mode not in modes:
            raise ValueError(f"Unknown gate mode {mode}; choose from {sorted(modes)}")
        self.mode = mode
        self.weight_network = nn.Sequential(
            nn.Linear(5, hidden_dimension), nn.SiLU(), nn.Linear(hidden_dimension, 3)
        )
        self.validity_network = nn.Sequential(
            nn.Linear(5, hidden_dimension), nn.SiLU(), nn.Linear(hidden_dimension, 1)
        )
        self.delta = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("fixed_weights", torch.full((3,), 1.0 / 3.0))

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, confidence: torch.Tensor, mask_quality: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        c = 1.0 - confidence
        inputs = torch.stack([a, b, c, a - b, mask_quality], dim=-1)
        validity = self.validity_network(inputs).squeeze(-1).sigmoid()
        dynamic_weights = self.weight_network(inputs).softmax(dim=-1)
        if self.mode == "abc_dynamic":
            evidence = (dynamic_weights * torch.stack([a, b, c], dim=-1)).sum(-1) + self.delta
            unknown = validity * evidence.sigmoid()
            weights = dynamic_weights
        elif self.mode == "abc_fixed":
            evidence = (self.fixed_weights * torch.stack([a, b, c], dim=-1)).sum(-1) + self.delta
            unknown = validity * evidence.sigmoid()
            weights = self.fixed_weights.expand(a.shape[0], 3)
        elif self.mode == "c_only":
            unknown = validity * c
            weights = torch.zeros((a.shape[0], 3), device=a.device, dtype=a.dtype)
            weights[:, 2] = 1.0
        elif self.mode == "a_c":
            unknown = validity * ((a + c) / 2.0).sigmoid()
            weights = torch.zeros((a.shape[0], 3), device=a.device, dtype=a.dtype)
            weights[:, [0, 2]] = 0.5
        else:  # b_c
            unknown = validity * ((b + c) / 2.0).sigmoid()
            weights = torch.zeros((a.shape[0], 3), device=a.device, dtype=a.dtype)
            weights[:, [1, 2]] = 0.5
        return {"U": unknown, "V": validity, "weights": weights}

    @staticmethod
    def loss(
        outputs: dict[str, torch.Tensor],
        unknown_target: torch.Tensor,
        valid_target: torch.Tensor,
        unknown_pos_weight: Optional[torch.Tensor] = None,
        valid_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        probability = outputs["U"].clamp(1e-6, 1.0 - 1e-6)
        target = unknown_target.float()
        positive_weight = (
            unknown_pos_weight if unknown_pos_weight is not None
            else torch.ones((), device=target.device, dtype=target.dtype)
        )
        unknown_loss = -(
            positive_weight * target * probability.log()
            + (1.0 - target) * (1.0 - probability).log()
        ).mean()
        validity_loss = F.binary_cross_entropy_with_logits(
            torch.logit(outputs["V"].clamp(1e-6, 1.0 - 1e-6)), valid_target.float()
        )
        return {
            "loss": unknown_loss + valid_weight * validity_loss,
            "unknown": unknown_loss.detach(),
            "validity": validity_loss.detach(),
        }
