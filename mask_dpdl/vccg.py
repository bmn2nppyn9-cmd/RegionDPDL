"""Validity-conditioned class-conditional conformal gating (VCCG).

Only candidate validity is learned. Unknownness is obtained by rejecting every
known class with class-conditional split-conformal p-values. The conformal
calibrator must be fitted on parent-disjoint, known-class calibration regions.
"""
from __future__ import annotations

from pathlib import Path
import math

import torch
from torch import nn
import torch.nn.functional as F


BACKGROUND = 0
KNOWN = 1
UNKNOWN = 2


def materialize_legacy_b(payload: dict) -> tuple[dict, dict]:
    """Recover legacy normalized b from an unmodified BB-v2 score cache.

    BB-v2 stores the raw legacy endpoint as B and the normalized a, but omits b.
    The exact frozen RegionDPDL normalizer therefore supplies b without rescoring
    region features or substituting the CDF-based b_endpoint.
    """
    if "b" in payload:
        return payload, {"adapter": "native_b"}
    from .reproducibility import sha256

    metadata = payload.get("metadata") or {}
    if metadata.get("score_schema") != "vccg_bridge_v2":
        raise ValueError("Legacy score cache is missing b")
    required = {"A", "B", "a"}
    if not required <= set(payload):
        raise ValueError(f"Bridge-to-legacy b recovery requires {sorted(required)}")
    model_path = Path(metadata.get("model", ""))
    if not model_path.is_file() or sha256(model_path) != metadata.get("model_sha256"):
        raise ValueError("Cannot verify the RegionDPDL normalizer for legacy b recovery")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model") or {}
    required_state = {"normalizer.median", "normalizer.iqr", "normalizer.fitted"}
    if not required_state <= set(state):
        raise ValueError("RegionDPDL checkpoint lacks the frozen score normalizer")
    if not bool(state["normalizer.fitted"]):
        raise ValueError("RegionDPDL score normalizer is not fitted")
    median = state["normalizer.median"].detach().float().cpu()
    iqr = state["normalizer.iqr"].detach().float().cpu()
    if median.shape != (2,) or iqr.shape != (2,) or not bool((iqr > 0).all()):
        raise ValueError("Invalid RegionDPDL score-normalizer state")

    def normalize(values, index):
        return ((values.float() - median[index]) / iqr[index]).clamp(-12.0, 12.0)

    expected_a = normalize(payload["A"], 0)
    actual_a = payload["a"].float()
    if expected_a.shape != actual_a.shape or payload["B"].shape != actual_a.shape:
        raise ValueError("Bridge A/B/a shapes are inconsistent")
    max_a_error = float((expected_a - actual_a).abs().max()) if len(actual_a) else 0.0
    if max_a_error > 1e-5:
        raise ValueError(f"Bridge a does not match the frozen normalizer: {max_a_error}")
    result = dict(payload)
    result["b"] = normalize(payload["B"], 1)
    provenance = {
        "adapter": "raw_B_plus_frozen_region_normalizer",
        "formula": "b = clamp((B - normalizer.median[1]) / normalizer.iqr[1], -12, 12)",
        "region_model": str(model_path.resolve()),
        "region_model_sha256": metadata["model_sha256"],
        "normalizer_median": median.tolist(), "normalizer_iqr": iqr.tolist(),
        "a_reproduction_max_absolute_error": max_a_error,
        "feature_rescoring": False, "cdf_substitution": False,
    }
    return result, provenance


class ValidityHead(nn.Module):
    """Small MLP with an explicitly serialized validity-feature ablation."""

    base_feature_names = ("a", "b", "1-class_confidence", "a-b", "mask_quality")
    feature_indices = {
        "full": (0, 1, 2, 3, 4),
        "no_class_confidence": (0, 1, 3, 4),
        "structure_only": (0, 4),
    }

    def __init__(self, hidden_dimension: int = 64, feature_set: str = "full"):
        super().__init__()
        if hidden_dimension < 1:
            raise ValueError("hidden_dimension must be positive")
        if feature_set not in self.feature_indices:
            raise ValueError(f"Unsupported validity feature set: {feature_set}")
        self.hidden_dimension = int(hidden_dimension)
        self.feature_set = feature_set
        indices = self.feature_indices[feature_set]
        self.input_feature_names = tuple(self.base_feature_names[index] for index in indices)
        self.network = nn.Sequential(
            nn.Linear(len(indices), self.hidden_dimension),
            nn.SiLU(),
            nn.Linear(self.hidden_dimension, 1),
        )

    def select_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[..., list(self.feature_indices[self.feature_set])]

    def inputs(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        tensors = [a, b, class_confidence, mask_quality]
        if any(value.ndim != 1 for value in tensors):
            raise ValueError("VCCG validity inputs must be one-dimensional")
        if any(value.shape != a.shape for value in tensors[1:]):
            raise ValueError("VCCG validity inputs must have matching shapes")
        inputs = torch.stack([a, b, 1.0 - class_confidence, a - b, mask_quality], dim=-1)
        return self.select_features(inputs)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(self.inputs(a, b, class_confidence, mask_quality)).squeeze(-1)


class BridgeValidityHead(ValidityHead):
    """Validity from absolute/relative bridge evidence, without a mixed-unit a-b."""

    base_feature_names = (
        "a", "b_endpoint", "b_delta", "1-class_confidence", "mask_quality",
    )

    def inputs(
        self,
        a: torch.Tensor,
        endpoint_cdf: torch.Tensor,
        delta_cdf: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        tensors = [a, endpoint_cdf, delta_cdf, class_confidence, mask_quality]
        if any(value.ndim != 1 for value in tensors):
            raise ValueError("Bridge VCCG validity inputs must be one-dimensional")
        if any(value.shape != a.shape for value in tensors[1:]):
            raise ValueError("Bridge VCCG validity inputs must have matching shapes")
        inputs = torch.stack(
            [a, endpoint_cdf, delta_cdf, 1.0 - class_confidence, mask_quality], dim=-1
        )
        return self.select_features(inputs)

    def forward(
        self,
        a: torch.Tensor,
        endpoint_cdf: torch.Tensor,
        delta_cdf: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(
            self.inputs(a, endpoint_cdf, delta_cdf, class_confidence, mask_quality)
        ).squeeze(-1)


class ClassConditionalConformal:
    """Exact empirical class-conditional conformal p-values.

    Calibration arrays are intentionally stored as a list because class counts
    differ. They live outside the validity network's state_dict and are saved in
    the gate checkpoint under the separate ``conformal`` key.
    """

    def __init__(self, num_classes: int, alpha: float = 0.05):
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.sorted_scores = [torch.empty(0) for _ in range(self.num_classes)]
        self.counts = [0 for _ in range(self.num_classes)]

    @property
    def fitted(self) -> bool:
        return (
            len(self.sorted_scores) == self.num_classes
            and len(self.counts) == self.num_classes
            and all(count > 0 for count in self.counts)
            and all(
                scores.ndim == 1 and len(scores) == count
                for scores, count in zip(self.sorted_scores, self.counts)
            )
        )

    def fit(
        self,
        known_distances: torch.Tensor,
        known_class_id: torch.Tensor,
        min_class_samples: int = 1,
    ) -> dict:
        distances = known_distances.detach().float().cpu()
        labels = known_class_id.detach().cpu()
        if distances.ndim != 2 or distances.shape[1] != self.num_classes:
            raise ValueError(
                f"known_distances must have shape (N, {self.num_classes})"
            )
        if labels.ndim != 1 or len(labels) != len(distances):
            raise ValueError("known_class_id must contain one label per distance row")
        if len(distances) == 0 or not bool(torch.isfinite(distances).all()):
            raise ValueError("Conformal calibration requires finite, non-empty distances")
        if bool(((labels < 0) | (labels >= self.num_classes)).any()):
            raise ValueError("Calibration labels must be valid known-class indices")
        if not bool(torch.isfinite(labels).all()) or bool((labels != labels.long()).any()):
            raise ValueError("Calibration labels must be finite integer indices")
        labels = labels.long()
        if min_class_samples < 1:
            raise ValueError("min_class_samples must be at least 1")

        sorted_scores, counts = [], []
        for class_index in range(self.num_classes):
            values = distances[labels == class_index, class_index]
            if len(values) < min_class_samples:
                raise ValueError(
                    f"Known class {class_index} has {len(values)} calibration regions; "
                    f"at least {min_class_samples} are required"
                )
            sorted_scores.append(torch.sort(values).values)
            counts.append(len(values))
        self.sorted_scores, self.counts = sorted_scores, counts
        return self.diagnostics()

    def to(self, device: torch.device | str) -> "ClassConditionalConformal":
        self.sorted_scores = [scores.to(device) for scores in self.sorted_scores]
        return self

    def p_values(self, known_distances: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            raise RuntimeError("Conformal calibrator is not fitted for every known class")
        if known_distances.ndim != 2 or known_distances.shape[1] != self.num_classes:
            raise ValueError(
                f"known_distances must have shape (N, {self.num_classes})"
            )
        if not bool(torch.isfinite(known_distances).all()):
            raise ValueError("Cannot score non-finite known-class distances")
        values = []
        for class_index, calibration in enumerate(self.sorted_scores):
            query = known_distances[:, class_index].contiguous()
            if query.device != calibration.device:
                raise RuntimeError("Move VCCG and its inputs to the same device")
            # right=False gives the first calibration score >= the query, which
            # conservatively includes all ties in the numerator.
            first_greater_or_equal = torch.searchsorted(
                calibration, query, right=False
            )
            greater_or_equal = self.counts[class_index] - first_greater_or_equal
            values.append((1.0 + greater_or_equal) / (self.counts[class_index] + 1.0))
        return torch.stack(values, dim=1).clamp(0.0, 1.0)

    def acceptance_thresholds(self) -> torch.Tensor:
        """Distance upper bounds for acceptance; infinity if rejection is impossible."""
        if not self.fitted:
            raise RuntimeError("Conformal calibrator is not fitted")
        thresholds = []
        for scores, count in zip(self.sorted_scores, self.counts):
            rank = math.ceil((count + 1) * (1.0 - self.alpha))
            thresholds.append(
                scores[rank - 1].detach().cpu() if rank <= count
                else torch.tensor(float("inf"))
            )
        return torch.stack(thresholds)

    def diagnostics(self) -> dict:
        if not self.fitted:
            return {"fitted": False, "num_classes": self.num_classes, "alpha": self.alpha}
        return {
            "fitted": True,
            "num_classes": self.num_classes,
            "alpha": self.alpha,
            "counts": {str(index): count for index, count in enumerate(self.counts)},
            "acceptance_thresholds": {
                # JSON has no infinity; null denotes an unbounded threshold.
                str(index): float(value) if torch.isfinite(value) else None
                for index, value in enumerate(self.acceptance_thresholds())
            },
            "unbounded_acceptance": {
                str(index): self.alpha < 1.0 / (count + 1.0)
                for index, count in enumerate(self.counts)
            },
            "minimum_p_value": {
                str(index): 1.0 / (count + 1.0)
                for index, count in enumerate(self.counts)
            },
        }

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "num_classes": self.num_classes,
            "alpha": self.alpha,
            "counts": list(self.counts),
            "sorted_scores": [scores.detach().float().cpu().clone() for scores in self.sorted_scores],
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported VCCG conformal state")
        if int(state.get("num_classes", -1)) != self.num_classes:
            raise ValueError("Conformal state and VCCG num_classes differ")
        if not torch.isclose(
            torch.tensor(float(state.get("alpha", -1.0))),
            torch.tensor(self.alpha),
        ):
            raise ValueError("Conformal state and VCCG alpha differ")
        scores, counts = state.get("sorted_scores"), state.get("counts")
        if not isinstance(scores, list) or not isinstance(counts, list):
            raise ValueError("Invalid conformal calibration arrays")
        if len(scores) != self.num_classes or len(counts) != self.num_classes:
            raise ValueError("Conformal calibration arrays have inconsistent class counts")
        loaded_scores, loaded_counts = [], []
        for values, count in zip(scores, counts):
            tensor = torch.as_tensor(values, dtype=torch.float32).detach().cpu().clone()
            count = int(count)
            if count < 1 or tensor.ndim != 1 or len(tensor) != count:
                raise ValueError("Invalid conformal class calibration tensor")
            if not bool(torch.isfinite(tensor).all()) or bool((tensor[1:] < tensor[:-1]).any()):
                raise ValueError("Conformal class calibration scores must be finite and sorted")
            loaded_scores.append(tensor)
            loaded_counts.append(count)
        self.sorted_scores, self.counts = loaded_scores, loaded_counts


class VCCGate:
    """Validity network plus a separately serialized conformal calibrator."""

    gate_type = "vccg"

    def __init__(
        self,
        hidden_dimension: int = 64,
        num_classes: int = 5,
        alpha: float = 0.05,
        feature_set: str = "full",
    ):
        self.validity = ValidityHead(hidden_dimension, feature_set)
        self.conformal = ClassConditionalConformal(num_classes, alpha)

    @property
    def gate_config(self) -> dict:
        return {
            "hidden_dimension": self.validity.hidden_dimension,
            "num_classes": self.conformal.num_classes,
            "alpha": self.conformal.alpha,
            "feature_set": self.validity.feature_set,
        }

    def to(self, device: torch.device | str) -> "VCCGate":
        self.validity.to(device)
        self.conformal.to(device)
        return self

    def train(self, mode: bool = True) -> "VCCGate":
        self.validity.train(mode)
        return self

    def eval(self) -> "VCCGate":
        return self.train(False)

    def parameters(self):
        return self.validity.parameters()

    def state_dict(self):
        return self.validity.state_dict()

    def load_state_dict(self, state) -> None:
        self.validity.load_state_dict(state)

    def validity_logits(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        return self.validity(a, b, class_confidence, mask_quality)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
        known_distances: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        logits = self.validity_logits(a, b, class_confidence, mask_quality)
        if known_distances.ndim != 2 or len(known_distances) != len(logits):
            raise ValueError("known_distances must contain one row per validity input")
        p_values = self.conformal.p_values(known_distances)
        return {
            "validity_logit": logits,
            "V": logits.sigmoid(),
            "U": 1.0 - p_values.max(dim=1).values,
            "conformal_p": p_values,
            "accepted": p_values > self.conformal.alpha,
        }

    __call__ = forward

    def decide(
        self,
        outputs: dict[str, torch.Tensor],
        tau_v: float,
        class_probabilities: torch.Tensor | None = None,
        known_distances: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        validity, accepted = outputs["V"], outputs["accepted"]
        if not 0.0 <= float(tau_v) <= 1.0:
            raise ValueError("tau_v must be finite and in [0, 1]")
        if validity.ndim != 1 or not bool(torch.isfinite(validity).all()):
            raise ValueError("V must be a finite one-dimensional tensor")
        if bool(((validity < 0) | (validity > 1)).any()):
            raise ValueError("V must be in [0, 1]")
        if accepted.dtype != torch.bool or accepted.device != validity.device:
            raise ValueError("accepted must be boolean and on the same device as V")
        count = len(validity)
        if accepted.shape != (count, self.conformal.num_classes):
            raise ValueError("accepted and V have incompatible shapes")
        if class_probabilities is not None:
            if (
                class_probabilities.ndim != 2
                or len(class_probabilities) != count
                or class_probabilities.shape[1] < self.conformal.num_classes
            ):
                raise ValueError("class_probabilities has an incompatible shape")
            class_scores = class_probabilities[:, :self.conformal.num_classes]
        elif known_distances is not None:
            if known_distances.shape != accepted.shape:
                raise ValueError("known_distances and accepted must have the same shape")
            class_scores = -(known_distances if known_distances.is_floating_point()
                             else known_distances.float())
        else:
            raise ValueError("Provide class probabilities or distances for known-class selection")

        if class_scores.device != validity.device or not bool(torch.isfinite(class_scores).all()):
            raise ValueError("Class scores must be finite and on the same device as V")
        # masked_fill(-inf) requires floating-point scores, including for integer distances.
        if not class_scores.is_floating_point():
            class_scores = class_scores.float()

        is_valid = validity >= float(tau_v)
        has_known = accepted.any(dim=1)
        is_known = is_valid & has_known
        is_unknown = is_valid & ~has_known
        decision = torch.full(
            (count,), BACKGROUND, dtype=torch.long, device=validity.device
        )
        decision[is_known] = KNOWN
        decision[is_unknown] = UNKNOWN
        known_class = class_scores.masked_fill(~accepted, -torch.inf).argmax(dim=1)
        known_class[~is_known] = -1
        return {
            "decision": decision,
            "known_class": known_class,
            "is_known": is_known,
            "is_unknown": is_unknown,
        }


class BridgeVCCGate(VCCGate):
    """VCCG using BB-v2 inputs and selectable class-conditional nonconformity."""

    gate_type = "vccg_bridge_v2"
    nonconformity_choices = {"known_distances", "class_delta", "same_class_delta"}

    def __init__(
        self,
        hidden_dimension: int = 64,
        num_classes: int = 5,
        alpha: float = 0.05,
        nonconformity: str = "class_delta",
        feature_set: str = "full",
    ):
        super().__init__(hidden_dimension, num_classes, alpha, feature_set)
        if nonconformity not in self.nonconformity_choices:
            raise ValueError(f"Unsupported bridge nonconformity: {nonconformity}")
        self.validity = BridgeValidityHead(hidden_dimension, feature_set)
        self.nonconformity = nonconformity

    @property
    def gate_config(self) -> dict:
        return {**super().gate_config, "nonconformity": self.nonconformity}

    def validity_logits(
        self,
        a: torch.Tensor,
        endpoint_cdf: torch.Tensor,
        delta_cdf: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
    ) -> torch.Tensor:
        return self.validity(a, endpoint_cdf, delta_cdf, class_confidence, mask_quality)

    def forward(
        self,
        a: torch.Tensor,
        endpoint_cdf: torch.Tensor,
        delta_cdf: torch.Tensor,
        class_confidence: torch.Tensor,
        mask_quality: torch.Tensor,
        known_distances: torch.Tensor,
        class_delta: torch.Tensor | None = None,
        same_class_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = self.validity_logits(a, endpoint_cdf, delta_cdf, class_confidence, mask_quality)
        scores = {
            "known_distances": known_distances,
            "class_delta": class_delta,
            "same_class_delta": same_class_delta,
        }
        nonconformity = scores[self.nonconformity]
        if nonconformity is None:
            raise ValueError(f"Missing {self.nonconformity} required by this bridge VCCG gate")
        if nonconformity.ndim != 2 or len(nonconformity) != len(logits):
            raise ValueError("Nonconformity must contain one row per validity input")
        p_values = self.conformal.p_values(nonconformity)
        return {
            "validity_logit": logits,
            "V": logits.sigmoid(),
            "U": 1.0 - p_values.max(dim=1).values,
            "conformal_p": p_values,
            "accepted": p_values > self.conformal.alpha,
        }

    __call__ = forward


def validity_loss(
    logits: torch.Tensor,
    valid_target: torch.Tensor,
    positive_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        logits, valid_target.float(), pos_weight=positive_weight
    )


def choose_validity_operating_point(
    scores: torch.Tensor,
    valid: torch.Tensor,
    unknown: torch.Tensor,
    fold_index: torch.Tensor,
    retention: float = 0.95,
) -> dict:
    """Meet the requested retention in every available fold/known/unknown group."""
    if not 0.0 < retention <= 1.0:
        raise ValueError("retention must be in (0, 1]")
    values = scores.detach().float().cpu()
    valid = valid.detach().cpu()
    unknown = unknown.detach().cpu()
    fold_index = fold_index.detach().cpu()
    if values.ndim != 1 or any(tensor.ndim != 1 or len(tensor) != len(values) for tensor in [valid, unknown, fold_index]):
        raise ValueError("VCCG operating-point inputs must be aligned one-dimensional tensors")
    if not bool(torch.isfinite(values).all()) or bool(((values < 0) | (values > 1)).any()):
        raise ValueError("Validity scores must be finite and in [0, 1]")
    if any(bool(((tensor != 0) & (tensor != 1)).any()) for tensor in (valid, unknown)):
        raise ValueError("valid and unknown must be binary labels")
    if bool(((unknown == 1) & (valid != 1)).any()):
        raise ValueError("Unknown candidates must be valid defects")
    if not bool(torch.isfinite(fold_index).all()) or bool((fold_index != fold_index.long()).any()):
        raise ValueError("fold_index must contain finite integer indices")
    if not bool((valid == 1).any()):
        raise ValueError("Cannot choose tau_v without valid defects")

    groups = []
    for fold in sorted(fold_index.unique().tolist()):
        for unknown_value in (0, 1):
            selected = (fold_index == fold) & (valid == 1) & (unknown == unknown_value)
            if bool(selected.any()):
                group_scores = values[selected]
                # With >= tau, retain at least ceil(retention * n) observations.
                # Interpolated quantiles can reject too many in small groups.
                required = math.ceil(retention * len(group_scores))
                threshold = float(group_scores.kthvalue(len(group_scores) - required + 1).values)
                groups.append({
                    "fold": int(fold),
                    "target": "unknown" if unknown_value else "known",
                    "count": int(selected.sum()),
                    "group_threshold": threshold,
                    "selected": selected,
                })
    tau_v = min(group["group_threshold"] for group in groups)
    public_groups = []
    for group in groups:
        selected = group.pop("selected")
        public_groups.append({
            **group,
            "retention_at_tau_v": float((values[selected] >= tau_v).float().mean()),
        })
    valid_mask = valid == 1
    background_mask = ~valid_mask
    return {
        "tau_v": tau_v,
        "selection_method": "empirical_order_statistic_v2",
        "requested_retention": float(retention),
        "valid_retention": float((values[valid_mask] >= tau_v).float().mean()),
        "background_rejection": (
            float((values[background_mask] < tau_v).float().mean())
            if bool(background_mask.any()) else None
        ),
        "groups": public_groups,
    }


def load_vccg_gate(path: Path, device: torch.device | str = "cpu") -> tuple[VCCGate, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    gate_classes = {VCCGate.gate_type: VCCGate, BridgeVCCGate.gate_type: BridgeVCCGate}
    if not isinstance(checkpoint, dict) or checkpoint.get("gate_type") not in gate_classes:
        raise ValueError(f"Not a supported VCCG checkpoint: {path}")
    if "gate_config" not in checkpoint or "model" not in checkpoint:
        raise ValueError("VCCG checkpoint is missing gate_config or model")
    gate = gate_classes[checkpoint["gate_type"]](**checkpoint["gate_config"])
    gate.load_state_dict(checkpoint["model"])
    if checkpoint.get("conformal") is None:
        raise RuntimeError(
            "VCCG validity model has no conformal calibration; run fit_vccg_conformal.py first"
        )
    gate.conformal.load_state_dict(checkpoint["conformal"])
    gate.to(device).eval()
    return gate, checkpoint
