"""Strong training-free OOD baselines on cached regions and decoder queries.

KNN uses L2-normalized features and the Euclidean distance to the k-th nearest
training feature. ReAct and ASH-S operate on the final decoder FFN's ReLU
activations; the model-specific head propagation lives in posthoc_detector.py.
ASH-S follows Algorithm 3 of Djurisic et al. (ICLR 2023). Its exponential
scaling is exp(s1/s2), not exp(s2/s1): a zero pruning threshold leaves the
activation sums unchanged and multiplies every retained positive value by e.
There is no subsequent division by this scale.
"""
from __future__ import annotations

import torch


KNN_KS = (1, 10, 20, 50, 100)
REACT_PERCENTILES = (90, 95, 99)
ASH_S_PERCENTILES = (60, 70, 80, 90, 95)
KNN_FEATURE_SPACES = ("raw", "source")
KNN_METHODS = tuple(
    f"{space}_knn_k{k}" for space in KNN_FEATURE_SPACES for k in KNN_KS
)
REACT_METHODS = tuple(f"react_p{percentile}" for percentile in REACT_PERCENTILES)
ASH_S_METHODS = tuple(f"ash_s_p{percentile}" for percentile in ASH_S_PERCENTILES)
POSTHOC_METHODS = ("energy", *REACT_METHODS, *ASH_S_METHODS)
STRONG_BASELINE_METHODS = (*KNN_METHODS, *POSTHOC_METHODS)
METHOD_LABELS = {
    **{
        f"{space}_knn_k{k}": (
            f"{'Raw mask+ring' if space == 'raw' else 'Independent NB embedding'} + KNN (k={k})"
        )
        for space in KNN_FEATURE_SPACES for k in KNN_KS
    },
    "energy": "Energy (T=1)",
    **{f"react_p{p}": f"ReAct (ID p{p}) + Energy" for p in REACT_PERCENTILES},
    **{f"ash_s_p{p}": f"ASH-S (prune p{p}) + Energy" for p in ASH_S_PERCENTILES},
}


@torch.no_grad()
def normalize_features(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2 or features.shape[1] < 1:
        raise ValueError("Features must be a non-empty NxD matrix")
    features = features.float()
    return features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)


class NormalizedKNNIndex:
    """Exact batched cosine-similarity search converted to Euclidean distance."""

    def __init__(self, training_features: torch.Tensor, device: torch.device | str):
        self.features = normalize_features(training_features).to(device)
        if len(self.features) < 2:
            raise ValueError("KNN requires at least two training features")
        self.device = torch.device(device)

    @torch.no_grad()
    def score(
        self,
        query_features: torch.Tensor,
        ks=KNN_KS,
        batch_size: int = 256,
        exclude_self: bool = False,
    ) -> dict[int, torch.Tensor]:
        ks = tuple(int(k) for k in ks)
        if not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
            raise ValueError("KNN k values must be unique positive integers")
        if exclude_self and max(ks) >= len(self.features):
            raise ValueError("Leave-one-out KNN requires max(k) < number of training features")
        if not exclude_self and max(ks) > len(self.features):
            raise ValueError("KNN k exceeds the number of training features")
        if exclude_self and len(query_features) != len(self.features):
            raise ValueError("Leave-one-out queries must be the training feature matrix")
        if batch_size < 1:
            raise ValueError("KNN batch_size must be positive")
        query_features = query_features.to(self.device)
        collected = {k: [] for k in ks}
        for start in range(0, len(query_features), batch_size):
            stop = min(start + batch_size, len(query_features))
            query = normalize_features(query_features[start:stop])
            similarities = query @ self.features.transpose(0, 1)
            if exclude_self:
                rows = torch.arange(stop - start, device=self.device)
                columns = torch.arange(start, stop, device=self.device)
                similarities[rows, columns] = -torch.inf
            nearest_similarities = torch.topk(
                similarities, k=max(ks), dim=1, largest=True, sorted=True
            ).values
            distances = (2.0 - 2.0 * nearest_similarities).clamp_min(0.0).sqrt()
            for k in ks:
                collected[k].append(distances[:, k - 1].cpu())
        return {k: torch.cat(values) for k, values in collected.items()}

    @torch.no_grad()
    def leave_one_out_references(self, ks=KNN_KS, batch_size: int = 256) -> dict[int, torch.Tensor]:
        """ID references without the degenerate zero-distance self neighbor."""
        references = self.score(
            self.features, ks=ks, batch_size=batch_size, exclude_self=True
        )
        return {k: values.sort().values for k, values in references.items()}


def energy_ood_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Negative log-sum-exp, with larger values indicating more OOD-like queries."""
    if logits.ndim < 2 or not torch.isfinite(logits).all():
        raise ValueError("Energy requires finite logits with a class dimension")
    if temperature <= 0:
        raise ValueError("Energy temperature must be positive")
    logits = logits.float()
    return -temperature * torch.logsumexp(logits / temperature, dim=-1)


def react_activation(activation: torch.Tensor, upper_bound: float) -> torch.Tensor:
    if not torch.isfinite(activation).all() or upper_bound < 0:
        raise ValueError("ReAct requires finite activations and a nonnegative bound")
    return activation.clamp_max(float(upper_bound))


def ash_s_activation(activation: torch.Tensor, percentile: float) -> torch.Tensor:
    """Original ASH-S: per-sample pruning followed by exp(s1/s2) scaling."""
    if activation.ndim < 2 or not 0 <= percentile < 100:
        raise ValueError("ASH-S requires activations and a percentile in [0, 100)")
    values = activation.float()
    threshold = torch.quantile(values, percentile / 100.0, dim=-1, keepdim=True)
    pruned = torch.where(values < threshold, torch.zeros_like(values), values)
    s1 = values.sum(dim=-1, keepdim=True)
    s2 = pruned.sum(dim=-1, keepdim=True)
    if bool((s2 <= 0).any()):
        raise ValueError("ASH-S encountered an all-zero pruned activation")
    return pruned * torch.exp(s1 / s2)


def shape_activation(
    activation: torch.Tensor,
    method: str,
    react_thresholds: dict[str, float],
) -> torch.Tensor:
    if method in REACT_METHODS:
        return react_activation(activation, react_thresholds[method])
    if method in ASH_S_METHODS:
        percentile = int(method.rsplit("p", 1)[1])
        return ash_s_activation(activation, percentile)
    raise ValueError(f"Not an activation-shaping method: {method}")
