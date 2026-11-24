"""Leakage-controlled learned open-set scoring with a frozen VCCG validity head.

Only leave-one-class-out unknowns are used to learn unknownness. Class-conditional
statistics are fitted on known valid regions; no target OOD labels are permitted.
"""
from __future__ import annotations

from pathlib import Path
import math

import torch
from torch import nn

from .vccg import BACKGROUND, KNOWN, UNKNOWN, BridgeValidityHead


UTILITY_GATE_TYPE = "utility_v1"
SCORE_TYPES = ("known_distances", "same_class_delta")
BASE_FEATURES = (
    "a", "b_endpoint", "b_delta", "one_minus_class_confidence",
    "mask_quality", "confidence", "mask_area", "ring_area",
)
AGGREGATE_FEATURES = (
    "z_min", "z_second", "z_margin", "z_mean", "z_std", "z_max",
    "p_min", "p_max", "p_second_max", "p_mean", "p_std",
    "negative_log_p_min", "negative_log_p_max", "p_le_005", "p_le_020",
)
INPUT_FEATURE_NAMES = tuple(BASE_FEATURES) + tuple(
    f"{score_type}_{name}" for score_type in SCORE_TYPES for name in AGGREGATE_FEATURES
)


def _take(payload, name, indices=None):
    value = payload[name]
    return value if indices is None else value[indices]


def fit_feature_calibration(payload) -> dict:
    """Fit per-class known-only score references for feature construction."""
    valid = payload["valid"].long()
    unknown = payload["unknown"].long()
    known = payload["known_class_id"].long()
    selected = (valid == 1) & (unknown == 0) & (known >= 0)
    if not bool(selected.any()):
        raise ValueError("Known valid regions are required for utility feature calibration")
    num_classes = payload["known_distances"].shape[1]
    references = {}
    for score_type in SCORE_TYPES:
        values = payload[score_type].detach().float().cpu()
        if values.ndim != 2 or values.shape[1] != num_classes:
            raise ValueError(f"Invalid {score_type} shape for utility features")
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"Nonfinite {score_type} in utility feature calibration")
        class_references = []
        for class_index in range(num_classes):
            own = values[selected & (known == class_index), class_index]
            if len(own) < 20:
                raise ValueError(
                    f"Class {class_index} has only {len(own)} known regions; at least 20 required"
                )
            quartiles = torch.quantile(own, torch.tensor([0.25, 0.5, 0.75]))
            class_references.append({
                "median": float(quartiles[1]),
                "iqr": float((quartiles[2] - quartiles[0]).clamp_min(1e-3)),
                "count": len(own),
                "sorted_scores": own.sort().values,
            })
        references[score_type] = class_references
    return {
        "version": 1, "score_types": list(SCORE_TYPES), "num_classes": num_classes,
        "references": references, "known_valid_regions": int(selected.sum()),
    }


def _aggregates(z, p):
    count = z.shape[1]
    if count < 2:
        raise ValueError("Utility features require at least two known classes")
    z_min = z.min(dim=1).values
    z_second = z.kthvalue(2, dim=1).values
    p_min = p.min(dim=1).values
    p_max = p.max(dim=1).values
    return torch.stack([
        z_min, z_second, z_second - z_min, z.mean(dim=1), z.std(dim=1, unbiased=False),
        z.max(dim=1).values, p_min, p_max, p.kthvalue(count - 1, dim=1).values,
        p.mean(dim=1), p.std(dim=1, unbiased=False),
        -p_min.clamp_min(1e-6).log(), -p_max.clamp_min(1e-6).log(),
        (p <= 0.05).float().mean(dim=1), (p <= 0.20).float().mean(dim=1),
    ], dim=1)


def utility_features(payload, calibration, indices=None, device=None) -> tuple[torch.Tensor, dict]:
    """Build detector-class-count-invariant features and class p-values."""
    if not isinstance(calibration, dict) or calibration.get("version") != 1:
        raise ValueError("Missing or unsupported utility feature calibration")
    if calibration.get("score_types") != list(SCORE_TYPES):
        raise ValueError("Utility feature score types differ from the trained schema")
    num_classes = int(calibration["num_classes"])
    base = []
    for name in BASE_FEATURES:
        source = "class_confidence" if name == "one_minus_class_confidence" else name
        value = _take(payload, source, indices)
        if device is not None:
            value = value.to(device)
        value = value.float()
        base.append(1.0 - value if name == "one_minus_class_confidence" else value)
    columns = [*base]
    p_values = {}
    for score_type in SCORE_TYPES:
        values = _take(payload, score_type, indices)
        if device is not None:
            values = values.to(device)
        values = values.float()
        if values.ndim != 2 or values.shape[1] != num_classes:
            raise ValueError(f"Utility input {score_type} has the wrong class dimension")
        references = calibration["references"][score_type]
        median = torch.tensor(
            [item["median"] for item in references], dtype=values.dtype, device=values.device
        )
        iqr = torch.tensor(
            [item["iqr"] for item in references], dtype=values.dtype, device=values.device
        )
        z = ((values - median) / iqr).clamp(-20.0, 20.0)
        p_columns = []
        for class_index, item in enumerate(references):
            sorted_scores = item["sorted_scores"].to(values.device)
            query = values[:, class_index].contiguous()
            first = torch.searchsorted(sorted_scores, query, right=False)
            p_columns.append((1.0 + int(item["count"]) - first) / (int(item["count"]) + 1.0))
        p = torch.stack(p_columns, dim=1).clamp(0.0, 1.0)
        columns.append(_aggregates(z, p))
        p_values[score_type] = p
    features = torch.cat([value.unsqueeze(1) if value.ndim == 1 else value for value in columns], dim=1)
    if features.shape[1] != len(INPUT_FEATURE_NAMES) or not bool(torch.isfinite(features).all()):
        raise RuntimeError("Invalid utility feature matrix")
    return features, p_values


class OpenSetUtilityHead(nn.Module):
    def __init__(self, input_dimension=len(INPUT_FEATURE_NAMES), hidden_dimension=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension), nn.SiLU(),
            nn.Linear(hidden_dimension, hidden_dimension), nn.SiLU(),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)


def retention_threshold(scores, retention=0.95):
    """Upper rejection threshold with conservative finite-sample known retention."""
    values = scores.detach().float().cpu()
    if values.ndim != 1 or len(values) < 20 or not bool(torch.isfinite(values).all()):
        raise ValueError("At least 20 finite known scores are required for threshold calibration")
    if not 0.0 < retention < 1.0:
        raise ValueError("Known retention must be between zero and one")
    rank = min(len(values), math.ceil((len(values) + 1) * retention))
    return float(values.sort().values[rank - 1])


def operating_metrics(scores, unknown, threshold):
    scores = scores.detach().float().cpu()
    unknown = unknown.detach().long().cpu()
    known = unknown == 0
    return {
        "tau_u": float(threshold),
        "known_acceptance": (
            float((scores[known] < threshold).float().mean()) if bool(known.any()) else None
        ),
        "unknown_rejection": (
            float((scores[~known] >= threshold).float().mean()) if bool((~known).any()) else None
        ),
        "known_count": int(known.sum()), "unknown_count": int((~known).sum()),
    }


class UtilityGate(nn.Module):
    gate_type = UTILITY_GATE_TYPE

    def __init__(
        self, num_classes=5, hidden_dimension=64,
        validity_hidden_dimension=64, validity_feature_set="full",
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.validity = BridgeValidityHead(validity_hidden_dimension, validity_feature_set)
        self.unknown_head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), hidden_dimension)
        self.register_buffer("feature_center", torch.zeros(len(INPUT_FEATURE_NAMES)))
        self.register_buffer("feature_scale", torch.ones(len(INPUT_FEATURE_NAMES)))
        self.feature_calibration = None
        self.tau_v = 0.5
        self.tau_u = 0.5
        self.tau_u_by_class = None
        # Legacy utility_v1 checkpoints contain a learned score only (weight one).
        self.blend_weight = 1.0

    def load_validity(self, checkpoint):
        if checkpoint.get("gate_type") != "vccg_bridge_validity":
            raise ValueError("Utility gating requires a bridge validity checkpoint")
        config = checkpoint["gate_config"]
        if (
            config["hidden_dimension"] != self.validity.hidden_dimension
            or config.get("feature_set", "full") != self.validity.feature_set
        ):
            raise ValueError("Validity and utility gate configurations differ")
        self.validity.load_state_dict(checkpoint["model"])
        self.tau_v = float(checkpoint["thresholds"]["tau_v"])

    def forward(self, payload, indices=None):
        if self.feature_calibration is None:
            raise RuntimeError("Utility feature calibration is not loaded")
        features, p_values = utility_features(
            payload, self.feature_calibration, indices, device=self.feature_center.device
        )
        normalized = (features - self.feature_center) / self.feature_scale
        learned_logit = self.unknown_head(normalized)
        baseline = 1.0 - p_values["known_distances"].max(dim=1).values
        unknown_probability = (
            (1.0 - self.blend_weight) * baseline + self.blend_weight * learned_logit.sigmoid()
        )
        blended_logit = unknown_probability.clamp(1e-7, 1.0 - 1e-7).logit()
        validity_inputs = []
        for name in ("a", "b_endpoint", "b_delta", "class_confidence", "mask_quality"):
            value = _take(payload, name, indices).to(self.feature_center.device).float()
            validity_inputs.append(value)
        validity_logit = self.validity(*validity_inputs)
        return {
            "validity_logit": validity_logit,
            "V": validity_logit.sigmoid(),
            "learned_unknown_logit": learned_logit,
            "unknown_logit": blended_logit,
            "U": unknown_probability,
            "baseline_unknown_score": baseline,
            "conformal_p": p_values["known_distances"],
            "feature_p_values": p_values,
        }

    def decide(
        self, outputs, tau_v=None, tau_u=None, class_probabilities=None, known_distances=None,
    ):
        tau_v = self.tau_v if tau_v is None else float(tau_v)
        validity, unknown_score = outputs["V"], outputs["U"]
        if tau_u is not None:
            threshold = torch.full_like(unknown_score, float(tau_u))
        elif self.tau_u_by_class is not None:
            if len(self.tau_u_by_class) != self.num_classes:
                raise ValueError("Class-conditional utility thresholds have the wrong length")
            predicted = outputs["conformal_p"].argmax(dim=1)
            values = torch.tensor(self.tau_u_by_class, device=validity.device, dtype=validity.dtype)
            if not bool(torch.isfinite(values).all()) or bool(((values < 0) | (values > 1)).any()):
                raise ValueError("Class-conditional utility thresholds must be finite probabilities")
            threshold = values[predicted]
        else:
            threshold = torch.full_like(unknown_score, float(self.tau_u))
        is_valid = validity >= tau_v
        is_unknown = is_valid & (unknown_score >= threshold)
        is_known = is_valid & ~is_unknown
        decision = torch.full(
            validity.shape, BACKGROUND, dtype=torch.long, device=validity.device
        )
        decision[is_known] = KNOWN
        decision[is_unknown] = UNKNOWN
        count = len(validity)
        accepted = is_known[:, None].expand(count, self.num_classes)
        if class_probabilities is not None:
            class_scores = class_probabilities[:, :self.num_classes]
        elif known_distances is not None:
            class_scores = -known_distances.float()
        else:
            raise ValueError("Known-class selection requires probabilities or distances")
        if class_scores.shape != accepted.shape or not bool(torch.isfinite(class_scores).all()):
            raise ValueError("Known-class scores have an invalid shape or values")
        known_class = class_scores.masked_fill(~accepted, -torch.inf).argmax(dim=1)
        known_class[~is_known] = -1
        # Utility gating selects one known class; it is not a conformal class set.
        accepted = torch.zeros_like(accepted)
        accepted.scatter_(1, known_class.clamp_min(0)[:, None], is_known[:, None])
        return {
            "decision": decision, "known_class": known_class, "unknown_threshold": threshold,
            "is_known": is_known, "is_unknown": is_unknown, "accepted": accepted,
        }


def load_utility_gate(path: Path, device="cpu"):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("gate_type") != UTILITY_GATE_TYPE:
        raise ValueError("Not a calibrated utility_v1 gate")
    gate = UtilityGate(**checkpoint["gate_config"])
    gate.load_state_dict(checkpoint["model"])
    gate.feature_calibration = checkpoint["feature_calibration"]
    gate.tau_v = float(checkpoint["thresholds"]["tau_v"])
    gate.tau_u = float(checkpoint["thresholds"]["tau_u"])
    gate.tau_u_by_class = checkpoint["thresholds"].get("tau_u_by_class")
    gate.blend_weight = float(checkpoint.get("blend_weight", 1.0))
    if not 0.0 <= gate.blend_weight <= 1.0:
        raise ValueError("Utility blend weight must be in [0,1]")
    return gate.to(device).eval(), checkpoint
