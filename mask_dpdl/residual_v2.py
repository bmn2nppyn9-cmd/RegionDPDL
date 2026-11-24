"""Instance-aware sampling and background-constrained loss for residual-head v2.

The v1 residual training sampled query rows directly: every query of the same
physical GT gained a full weight and background candidates never entered the
loss. v2 samples *instances* (one representative query per source GT) with a
per-parent-image share cap, and adds a pseudo-unknown vs background pairwise
ranking term so candidates that reach the decision stage as false positives
are explicitly constrained.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import unicodedata
import zlib

import numpy as np
import torch


def pairwise_ranking(high_scores: torch.Tensor, low_scores: torch.Tensor,
                     temperature: float = 0.1) -> torch.Tensor:
    """softplus((low - high) / T): penalizes low >= high, minimized when high > low."""
    if high_scores.shape != low_scores.shape or not high_scores.numel():
        raise ValueError("Equal-sized nonempty score batches required")
    return torch.nn.functional.softplus((low_scores - high_scores) / temperature).mean()


def residual_v2_loss(known_scores, unknown_scores, background_scores, correction,
                     beta=0.5, temperature=0.1, penalty=0.01):
    """alpha * pairwise(known < unknown) + beta * pairwise(background < unknown)
    + gamma * mean(tanh(h)^2); alpha=1, gamma=penalty."""
    if (known_scores.shape != unknown_scores.shape
            or background_scores.shape != unknown_scores.shape):
        raise ValueError("Equal-sized known/unknown/background score batches required")
    loss = pairwise_ranking(unknown_scores, known_scores, temperature)
    if beta > 0:
        loss = loss + beta * pairwise_ranking(unknown_scores, background_scores, temperature)
    loss = loss + penalty * correction.square().mean()
    return loss


V2_REQUIRED_FIELDS = {
    "gt_id", "matched_gt_id", "matched_iou", "parent_id", "file_name",
    "class_confidence", "valid", "unknown", "class_id", "known_class_id",
    "b_delta", "known_distances", "same_class_delta", "confidence",
    "mask_quality", "mask_area", "ring_area", "a", "b_endpoint", "image_id", "split_id",
}


def load_fold_scores_v2(path, expected_holdout):
    """Load and validate a v2 fold score payload (source GT identity present)."""
    payload = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise ValueError(f"Invalid fold score payload: {path}")
    metadata = payload.get("metadata") or {}
    if metadata.get("score_schema") != "vccg_bridge_v2":
        raise ValueError("Only vccg_bridge_v2 score caches support v2 training")
    if int(metadata.get("holdout_original_id", -2)) != int(expected_holdout):
        raise ValueError(f"Fold payload holdout mismatch at {path}")
    if not V2_REQUIRED_FIELDS <= set(payload):
        raise ValueError(f"Fold payload {path} lacks v2 fields: "
                         f"{sorted(V2_REQUIRED_FIELDS - set(payload))}")
    image_ids = payload["image_id"].numpy()
    split_ids = payload["split_id"].numpy()
    scoped = {}
    for name in ("gt_id", "matched_gt_id"):
        if not isinstance(payload[name], list) or len(payload[name]) != len(payload["valid"]):
            raise ValueError(f"{name} must be a string list aligned to rows")
        for i, value in enumerate(payload[name]):
            if value:
                key = (int(split_ids[i]), int(image_ids[i]), value)
                payload[name][i] = scoped.setdefault(key, key)
    payload["parent_id"] = [canonical_parent(p) for p in payload["parent_id"]]
    return payload, metadata


def instance_representatives(gt_id, matched_gt_id, confidence, rows):
    """Map each source GT instance to its representative row index.

    The greedy one-to-one winner (matched_gt_id == gt_id) is preferred; other
    instances fall back to their highest-confidence query.
    """
    reps = {}
    for i in rows:
        g = gt_id[i]
        if not g:
            continue
        if matched_gt_id[i] == g:
            if g in reps:
                raise ValueError(f"Duplicate one-to-one winner for instance {g}")
            reps[g] = i
    best_conf = {}
    for i in rows:
        g = gt_id[i]
        if not g or g in reps:
            continue
        c = float(confidence[i])
        if g not in best_conf or c > best_conf[g][0]:
            best_conf[g] = (c, i)
    for g, (_, i) in best_conf.items():
        if g not in reps:
            reps[g] = i
    return reps


@lru_cache(maxsize=32768)
def canonical_parent(parent_id):
    value = unicodedata.normalize("NFKC", str(parent_id)).strip().casefold()
    if not value:
        raise ValueError("Missing physical parent ID")
    return value


def parent_group(parent_id, modulus=5):
    """Raw and crop views of a physical parent share one validation group."""
    return np.asarray([zlib.crc32(canonical_parent(p).encode("utf-8")) % modulus for p in parent_id],
                      dtype=np.int64)


class InstanceBalancedSampler:
    """Sample representative queries with instance-level class balance and a
    per-parent-image share cap so one physical defect never gains multiplied
    weight and no single parent dominates a step.

    Tokens are opaque hashable identifiers; the trainer supplies reps (instance
    token -> row token) and parent_of (row token -> parent string), which lets
    instances be keyed by (fold, gt_id) across pooled folds.
    """

    def __init__(self, known_instances, unknown_instances, background_rows, reps,
                 parent_of, rng, parent_cap_fraction=0.05, max_cap_attempts=30):
        if not known_instances or not unknown_instances or len(background_rows) == 0:
            raise ValueError("Known, pseudo-unknown and background pools are all required")
        for class_id, pool in known_instances.items():
            if not pool:
                raise ValueError(f"Empty known instance pool for class {class_id}")
        self.known_instances = {int(k): list(v) for k, v in known_instances.items()}
        self.unknown_instances = list(unknown_instances)
        self.background_rows = list(background_rows)
        self.reps = reps
        self.parent_of = parent_of
        self.rng = rng
        self.parent_cap_fraction = parent_cap_fraction
        self.max_cap_attempts = max_cap_attempts

    def _draw(self, kind, class_id):
        if kind == "unknown":
            g = self.unknown_instances[int(self.rng.integers(len(self.unknown_instances)))]
            return self.reps[g]
        if kind == "known":
            pool = self.known_instances[class_id]
            g = pool[int(self.rng.integers(len(pool)))]
            return self.reps[g]
        return self.background_rows[int(self.rng.integers(len(self.background_rows)))]

    def sample_batch(self, n_unknown, n_known, n_background):
        """Return (specs, tokens) with balanced specs and capped parent share."""
        classes = sorted(self.known_instances)
        specs = [("unknown", None)] * n_unknown
        for position in range(n_known):
            specs.append(("known", classes[position % len(classes)]))
        specs += [("background", None)] * n_background
        self.rng.shuffle(specs)
        tokens = [self._draw(kind, cls) for kind, cls in specs]
        cap = max(1, int(round(self.parent_cap_fraction * len(tokens))))
        for _ in range(self.max_cap_attempts):
            counts = Counter(self.parent_of[token] for token in tokens)
            over = [pos for pos, token in enumerate(tokens)
                    if counts[self.parent_of[token]] > cap]
            if not over:
                break
            for pos in over:
                kind, cls = specs[pos]
                tokens[pos] = self._draw(kind, cls)
        return specs, tokens
