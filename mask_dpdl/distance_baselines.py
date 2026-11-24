"""Training-cache-only feature distances for RegionDPDL ablation evaluation.

No gradient-based fitting is performed here. Centroids, a pooled within-class
covariance, and empirical distance references use known training regions only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import CandidateCache


DISTANCE_METHODS = (
    "B",
    "source_prototype",
    "raw_centroid",
    "raw_mahalanobis",
    "source_centroid",
    "source_mahalanobis",
)
SCORE_METHODS = (*DISTANCE_METHODS, "1-confidence")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def source_prototype_distance(model, features: torch.Tensor) -> torch.Tensor:
    """Use source=encoder(features) directly; never call the bridge."""
    source = model.encoder(features)
    distances = model.prototypes.distance(
        source, model.prototypes.known_mean, model.prototypes.known_logvar
    )
    return distances.min(dim=1).values


def fit_pooled_gaussian(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    shrinkage: float = 0.1,
) -> dict:
    """Fit class centroids and a shared, standardized within-class covariance."""
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("features must be NxD and labels must contain N entries")
    if len(features) <= num_classes or num_classes < 1:
        raise ValueError("Not enough regions to fit a pooled within-class covariance")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    features = features.float()
    labels = labels.long().to(features.device)
    means, counts = [], []
    covariance = features.new_zeros((features.shape[1], features.shape[1]))
    for label in range(num_classes):
        selected = features[labels == label]
        if len(selected) < 2:
            raise ValueError(f"Class {label} needs at least two fitting regions")
        mean = selected.mean(dim=0)
        centered = selected - mean
        covariance.addmm_(centered.transpose(0, 1), centered)
        means.append(mean)
        counts.append(len(selected))
    covariance /= len(features) - num_classes
    scale = covariance.diagonal().clamp_min(1e-8).sqrt()
    correlation = covariance / scale[:, None] / scale[None, :]
    # Fixed diagonal shrinkage and ridge are declared before target-OOD evaluation.
    correlation = (1.0 - shrinkage) * correlation + shrinkage * correlation.diagonal().diag()
    correlation += 1e-3 * torch.eye(
        correlation.shape[0], dtype=correlation.dtype, device=correlation.device
    )
    cholesky = torch.linalg.cholesky(correlation)
    return {
        "means": torch.stack(means).cpu(),
        "scale": scale.cpu(),
        "cholesky": cholesky.cpu(),
        "counts": torch.tensor(counts, dtype=torch.long),
        "shrinkage": float(shrinkage),
        "ridge": 1e-3,
        "feature_dimension": features.shape[1],
    }


@torch.no_grad()
def centroid_distance(features: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
    means = means.to(device=features.device, dtype=features.dtype)
    return torch.cdist(features.float(), means.float()).square().min(dim=1).values


@torch.no_grad()
def mahalanobis_distance(features: torch.Tensor, fit: dict) -> torch.Tensor:
    """Nearest-class distance under the same pooled metric for every class."""
    means = fit["means"].to(features.device)
    scale = fit["scale"].to(features.device)
    cholesky = fit["cholesky"].to(features.device)
    features = features.float()
    distances = []
    for mean in means:
        delta = (features - mean) / scale
        solved = torch.cholesky_solve(delta.unsqueeze(-1), cholesky).squeeze(-1)
        distances.append((delta * solved).sum(dim=1))
    return torch.stack(distances, dim=1).min(dim=1).values


@torch.no_grad()
def feature_distances(model, features: torch.Tensor, fit: dict, include_bridge: bool) -> dict:
    features = features.float()
    start, stop = fit["feature_slice"]
    raw = features[..., start:stop]
    source = model.encoder(features)
    result = {
        "source_prototype": model.prototypes.distance(
            source, model.prototypes.known_mean, model.prototypes.known_logvar
        ).min(dim=1).values,
        "raw_centroid": centroid_distance(raw, fit["raw"]["means"]),
        "raw_mahalanobis": mahalanobis_distance(raw, fit["raw"]),
        "source_centroid": centroid_distance(source, fit["source"]["means"]),
        "source_mahalanobis": mahalanobis_distance(source, fit["source"]),
    }
    if include_bridge:
        transformed = model.transform(source, steps=4)
        _, known_distance = model.prototypes.distances(transformed)
        result["B"] = known_distance.min(dim=1).values
    return result


@torch.no_grad()
def distance_in_batches(model, features: torch.Tensor, fit: dict, include_bridge: bool,
                        batch_size: int = 512) -> dict:
    collected = {name: [] for name in DISTANCE_METHODS if include_bridge or name != "B"}
    for start in range(0, len(features), batch_size):
        output = feature_distances(
            model, features[start:start + batch_size], fit, include_bridge
        )
        for name in collected:
            collected[name].append(output[name].cpu())
    return {name: torch.cat(values) for name, values in collected.items()}


@torch.no_grad()
def reference_distances_in_batches(model, raw_values: torch.Tensor,
                                   source_values: torch.Tensor, fit: dict,
                                   batch_size: int = 512) -> dict:
    """Fit references without re-encoding raw features or re-slicing embeddings."""
    if len(raw_values) != len(source_values) or not len(raw_values):
        raise ValueError("Raw and source references must have the same nonzero size")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    collected = {name: [] for name in DISTANCE_METHODS}
    for start in range(0, len(raw_values), batch_size):
        stop = start + batch_size
        raw = raw_values[start:stop]
        collected["raw_centroid"].append(
            centroid_distance(raw, fit["raw"]["means"]).cpu()
        )
        collected["raw_mahalanobis"].append(mahalanobis_distance(raw, fit["raw"]).cpu())
        source = source_values[start:stop]
        source_scores = {
            "source_prototype": model.prototypes.distance(
                source, model.prototypes.known_mean, model.prototypes.known_logvar
            ).min(dim=1).values,
            "source_centroid": centroid_distance(source, fit["source"]["means"]),
            "source_mahalanobis": mahalanobis_distance(source, fit["source"]),
        }
        transformed = model.transform(source, steps=4)
        _, known_distance = model.prototypes.distances(transformed)
        source_scores["B"] = known_distance.min(dim=1).values
        for name in ("B", "source_prototype", "source_centroid", "source_mahalanobis"):
            collected[name].append(source_scores[name].cpu())
    return {name: torch.cat(values).sort().values for name, values in collected.items()}


def empirical_ood_score(distances: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Map distance to its known-training empirical CDF; high means unknown."""
    distances = distances.detach().float().cpu().reshape(-1)
    reference = reference.detach().float().cpu().reshape(-1).sort().values
    if not len(reference) or not bool(torch.isfinite(reference).all()):
        raise ValueError("Distance reference must be non-empty and finite")
    return torch.searchsorted(reference, distances, right=True).float() / len(reference)


def _fit_indices(dataset: CandidateCache, maximum_per_class: int, seed: int) -> torch.Tensor:
    labels = dataset.known_class_id.numpy()
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(np.unique(labels[labels >= 0]).tolist()):
        indices = np.flatnonzero(labels == label)
        if len(indices) > maximum_per_class:
            indices = np.sort(rng.choice(indices, maximum_per_class, replace=False))
        selected.extend(indices.tolist())
    return torch.tensor(sorted(selected), dtype=torch.long)


@torch.no_grad()
def fit_distance_baselines(
    model,
    train_cache: Path,
    model_path: Path,
    maximum_per_class: int = 4096,
    seed: int = 20261102,
    device: str = "cuda",
    batch_size: int = 512,
) -> dict:
    """Fit all ordinary distances and references on known train regions only."""
    if maximum_per_class < 2:
        raise ValueError("maximum_per_class must be at least 2")
    dataset = CandidateCache(Path(train_cache))
    if bool((dataset.unknown != 0).any()):
        raise ValueError("The baseline fitting cache must not contain unknown regions")
    indices = _fit_indices(dataset, maximum_per_class, seed)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False,
                        num_workers=0)
    raw_values, source_values, labels = [], [], []
    for batch in loader:
        features = batch["features"].to(device).float()
        raw_values.append(features[..., model.encoder.feature_slice].cpu())
        source_values.append(model.encoder(features).cpu())
        labels.append(batch["known_class_id"].long())
    raw_values = torch.cat(raw_values).to(device)
    source_values = torch.cat(source_values).to(device)
    labels = torch.cat(labels).to(device)
    fit = {
        "format_version": 1,
        "fit_kind": "class centroids + pooled covariance + empirical CDF; no optimizer/training",
        "training_cache": str(Path(train_cache).resolve()),
        "training_manifest_sha256": sha256(Path(train_cache) / "manifest.json"),
        "model": str(Path(model_path).resolve()),
        "model_sha256": sha256(model_path),
        "seed": int(seed),
        "maximum_per_class": int(maximum_per_class),
        "selected_known_regions": len(indices),
        "feature_slice": [model.encoder.feature_slice.start, model.encoder.feature_slice.stop],
        "raw": fit_pooled_gaussian(raw_values, labels, model.num_known),
        "source": fit_pooled_gaussian(source_values, labels, model.num_known),
    }
    # References are in-sample known-training diagnostics, not calibrated probabilities.
    # Apply the same bounded batches as evaluation; never materialize all N*C*D distances.
    fit["references"] = reference_distances_in_batches(
        model, raw_values, source_values, fit, batch_size=batch_size
    )
    return fit


def validate_fit(model, fit: dict, model_path: Path) -> None:
    if fit.get("format_version") != 1:
        raise ValueError("Unsupported feature-distance fit")
    if fit.get("model_sha256") != sha256(model_path):
        raise ValueError("Feature-distance fit was created from a different RegionDPDL model")
    expected_slice = [model.encoder.feature_slice.start, model.encoder.feature_slice.stop]
    if fit.get("feature_slice") != expected_slice:
        raise ValueError("Feature-distance fit uses a different region feature slice")
    if set(fit.get("references", {})) != set(DISTANCE_METHODS):
        raise ValueError("Feature-distance fit has incomplete empirical references")
