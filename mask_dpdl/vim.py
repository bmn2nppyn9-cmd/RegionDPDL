"""Virtual-logit Matching on detector query features and their linear class head.

This follows the official ViM computation: bias-derived origin, covariance without
mean recentering, half-dimensional principal space for a 256-D query, alpha from
mean maximum logits / mean residual norm, and alpha*residual - logsumexp(logits).
"""
from __future__ import annotations

import torch


def _validate_inputs(features: torch.Tensor, logits: torch.Tensor) -> None:
    if features.ndim != 2 or logits.ndim != 2 or len(features) != len(logits):
        raise ValueError("ViM requires aligned NxD features and NxC logits")
    if len(features) < 2 or features.shape[1] < 2:
        raise ValueError("ViM requires at least two samples and two feature dimensions")
    if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
        raise ValueError("ViM inputs must be finite")


@torch.no_grad()
def residual_norms(features: torch.Tensor, fit: dict) -> torch.Tensor:
    centered = features.double() - fit["origin"].double()
    return (centered @ fit["nullspace"].double()).norm(dim=-1)


@torch.no_grad()
def vim_ood_score(features: torch.Tensor, logits: torch.Tensor, fit: dict) -> torch.Tensor:
    """Larger is more OOD-like; the negative of the official ID-oriented score."""
    virtual_logit = float(fit["alpha"]) * residual_norms(features, fit)
    return (virtual_logit - torch.logsumexp(logits.double(), dim=-1)).float()


@torch.no_grad()
def fit_vim_statistics(
    features: torch.Tensor,
    logits: torch.Tensor,
    classifier_weight: torch.Tensor,
    classifier_bias: torch.Tensor,
    principal_dimension: int | None = None,
) -> dict:
    """Fit ViM using ID queries only, in float64 for the eigensolver."""
    _validate_inputs(features, logits)
    features, logits = features.double(), logits.double()
    weight, bias = classifier_weight.double(), classifier_bias.double()
    dimension = features.shape[1]
    if weight.shape != (logits.shape[1], dimension) or bias.shape != (logits.shape[1],):
        raise ValueError("Classifier weight/bias are inconsistent with query features/logits")
    principal_dimension = dimension // 2 if principal_dimension is None else int(principal_dimension)
    if not 1 <= principal_dimension < dimension:
        raise ValueError("ViM principal dimension must be in [1, feature_dimension)")
    origin = -torch.linalg.pinv(weight) @ bias
    centered = features - origin
    covariance = centered.transpose(0, 1) @ centered / len(features)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    nullspace = eigenvectors[:, :dimension - principal_dimension].contiguous()
    fit = {
        "format_version": 1,
        "feature_dimension": dimension,
        "principal_dimension": principal_dimension,
        "covariance_centering": "origin=-pinv(classifier_weight)@classifier_bias; no mean recentering",
        "origin": origin,
        "nullspace": nullspace,
        "principal_eigenvalue_min": float(eigenvalues[dimension - principal_dimension]),
        "residual_eigenvalue_max": float(eigenvalues[dimension - principal_dimension - 1]),
    }
    residual = residual_norms(features, fit)
    if not bool((residual.mean() > 0).all()):
        raise ValueError("ViM residual mean must be positive")
    fit["alpha"] = float(logits.max(dim=-1).values.mean() / residual.mean())
    fit["references"] = {
        "vim": vim_ood_score(features, logits, fit).sort().values,
        "query_residual": residual.float().sort().values,
    }
    fit["training_queries"] = len(features)
    fit["training_residual_mean"] = float(residual.mean())
    fit["training_max_logit_mean"] = float(logits.max(dim=-1).values.mean())
    return fit


@torch.no_grad()
def score_vim(features: torch.Tensor, logits: torch.Tensor, fit: dict) -> dict[str, torch.Tensor]:
    _validate_inputs(features, logits)
    if features.shape[1] != fit["feature_dimension"]:
        raise ValueError("Query feature dimension differs from the ViM fit")
    return {
        "vim": vim_ood_score(features, logits, fit),
        "query_residual": residual_norms(features, fit).float(),
    }
