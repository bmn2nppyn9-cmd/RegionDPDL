"""Evaluate RegionDPDL over sharded caches and export compact gate inputs."""
from __future__ import annotations

from pathlib import Path

import torch

from .data import CandidateCache, save_score_cache


@torch.no_grad()
def score_candidate_cache(
    model,
    dataset: CandidateCache,
    device: torch.device,
    batch_size: int = 512,
    bridge_steps: int = 4,
    fit_normalizer: bool = False,
) -> dict:
    model.eval()
    loader = dataset.iter_batches(batch_size)
    tensor_names = [
        "confidence", "mask_quality", "mask_area", "ring_area", "class_id",
        "known_class_id", "unknown", "valid", "query_id", "image_id", "boxes", "iou", "split_id",
    ]
    if dataset.has_field("class_confidence"):
        tensor_names.append("class_confidence")
    collected = {
        name: [] for name in ["A", "B", "a", "b", "known_distances", *tensor_names]
    }
    parent_ids, file_names = [], []
    normalizer_a, normalizer_b = [], []
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        outputs = model(features, bridge_steps=bridge_steps)
        a_raw, b_raw = outputs["A"], outputs["B"]
        if fit_normalizer:
            eligible = batch["known_class_id"] >= -1  # excludes -2 fold-out unknown
            normalizer_a.append(a_raw[eligible].cpu())
            normalizer_b.append(b_raw[eligible].cpu())
        if bool(model.normalizer.fitted):
            a, b = model.normalizer(a_raw, b_raw)
        else:
            a, b = a_raw, b_raw
        collected["A"].append(a_raw.cpu())
        collected["B"].append(b_raw.cpu())
        collected["a"].append(a.cpu())
        collected["b"].append(b.cpu())
        collected["known_distances"].append(outputs["known_distances"].float().cpu())
        for name in tensor_names:
            collected[name].append(batch[name].cpu())
        parent_ids.extend(batch["parent_id"])
        file_names.extend(batch["file_name"])
    if fit_normalizer:
        if not normalizer_a or sum(len(value) for value in normalizer_a) == 0:
            raise RuntimeError("No eligible training regions for score normalization")
        model.normalizer.fit(torch.cat(normalizer_a), torch.cat(normalizer_b))
        # Refit changes a/b, so recompute the normalized values from raw distances.
        all_a, all_b = torch.cat(collected["A"]), torch.cat(collected["B"])
        a_chunks, b_chunks = [], []
        for start in range(0, len(all_a), batch_size):
            a, b = model.normalizer(
                all_a[start:start + batch_size].to(device),
                all_b[start:start + batch_size].to(device),
            )
            a_chunks.append(a.cpu())
            b_chunks.append(b.cpu())
        collected["a"], collected["b"] = a_chunks, b_chunks
    result = {name: torch.cat(values) for name, values in collected.items()}
    result["parent_id"] = parent_ids
    result["file_name"] = file_names
    return result


def export_scores(path: Path, scores: dict, metadata: dict) -> None:
    save_score_cache(path, scores, metadata)
