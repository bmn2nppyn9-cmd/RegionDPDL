#!/usr/bin/env python3
"""Score an existing GT-aware ood_dev cache with query-level posthoc baselines.

Scores are aligned by (image_id, query_id). Existing region features, confidence
ordering, masks, and one-to-one GT matches are never regenerated or replaced.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cache_region_features import build_mapper, load_records
from fit_posthoc_baselines import evenly_sample
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import sha256
from mask_dpdl.posthoc_detector import (
    build_frozen_detector, extract_query_activations, logits_from_ffn_activation,
)
from mask_dpdl.strong_baselines import (
    POSTHOC_METHODS, energy_ood_score, shape_activation,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", default="ood_dev")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args(argv)


def cache_query_mapping(dataset: CandidateCache) -> dict[int, dict[int, int]]:
    mapping = {}
    loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=0)
    offset = 0
    for batch in loader:
        image_ids = batch["image_id"].tolist()
        query_ids = batch["query_id"].tolist()
        for image_id, query_id in zip(image_ids, query_ids):
            queries = mapping.setdefault(int(image_id), {})
            if int(query_id) in queries:
                raise ValueError(f"Duplicate cache query: {(image_id, query_id)}")
            queries[int(query_id)] = offset
            offset += 1
    if offset != len(dataset):
        raise ValueError("Cache metadata count is inconsistent with its manifest")
    return mapping


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing posthoc scores: {args.output}")
    if args.split == "ood_final":
        raise SystemExit("This pressure-test command intentionally refuses ood_final")
    if args.max_images < 0 or (args.max_images and not args.allow_partial):
        raise SystemExit("--max-images requires explicit --allow-partial")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    fit = torch.load(args.fit, map_location="cpu", weights_only=False)
    if sha256(args.config) != fit["config_sha256"] or sha256(args.weights) != fit["weights_sha256"]:
        raise SystemExit("Detector config/weights differ from the posthoc ID fit")
    dataset = CandidateCache(args.cache)
    manifest = dataset.manifest
    if manifest.get("splits") != [args.split] or not manifest.get("save_gt_ids"):
        raise SystemExit("The score cache must be a GT-aware cache for the requested split")
    query_mapping = cache_query_mapping(dataset)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, cfg = build_frozen_detector(args.config, args.weights, args.device)
    mapper = build_mapper(cfg, training_augmentation=False)
    records = load_records(
        args.data_root, args.split, include_unknown=True, output=args.output.parent,
        image_root=args.image_root, preserve_gt_ids=False,
    )
    if len(records) != manifest["num_images"]:
        raise SystemExit("The source records and cache image counts differ")
    if args.max_images:
        records = evenly_sample(records, args.max_images)
    scores = {
        method: torch.full((len(dataset),), torch.nan, dtype=torch.float32)
        for method in POSTHOC_METHODS
    }
    fill_count = torch.zeros(len(dataset), dtype=torch.int16)
    baseline_errors = []
    seen_images = set()
    for record_index, record in enumerate(records, 1):
        image_id = int(record["image_id"])
        if image_id not in query_mapping:
            raise RuntimeError(f"Image {image_id} is absent from the existing cache")
        datum = mapper(record)
        extracted = extract_query_activations(model, datum, not args.no_amp)
        ffn_input = extracted["ffn_input"]
        ffn_activation = extracted["ffn_activation"]
        recomputed = logits_from_ffn_activation(
            model, ffn_input, ffn_activation, not args.no_amp
        )
        baseline_errors.append(float((recomputed - extracted["pred_logits"]).abs().max()))
        query_scores = {"energy": energy_ood_score(extracted["pred_logits"])}
        for method in POSTHOC_METHODS:
            if method == "energy":
                continue
            shaped = shape_activation(
                ffn_activation, method, fit["react_thresholds"]
            )
            logits = logits_from_ffn_activation(
                model, ffn_input, shaped, not args.no_amp
            )
            query_scores[method] = energy_ood_score(logits)
        rows_by_query = query_mapping[image_id]
        queries = torch.tensor(list(rows_by_query), dtype=torch.long)
        rows = torch.tensor(list(rows_by_query.values()), dtype=torch.long)
        if bool((queries >= len(extracted["pred_logits"])).any()):
            raise RuntimeError(f"Cached query index exceeds current detector queries for image {image_id}")
        for method in POSTHOC_METHODS:
            values = query_scores[method].detach().cpu()
            scores[method][rows] = values[queries]
        fill_count[rows] += 1
        seen_images.add(image_id)
        if record_index % 10 == 0 or record_index == len(records):
            print(
                f"[posthoc-score:{args.split}] {record_index}/{len(records)} "
                f"filled={int((fill_count > 0).sum())}/{len(dataset)}",
                flush=True,
            )
        del extracted, datum
    baseline_max_error = max(baseline_errors, default=0.0)
    if baseline_max_error > 0.05:
        raise RuntimeError(f"Recomputed logits differ from MaskDINO by {baseline_max_error}")
    complete = (
        len(seen_images) == manifest["num_images"]
        and bool((fill_count == 1).all())
        and all(bool(torch.isfinite(values).all()) for values in scores.values())
    )
    if not complete and not args.allow_partial:
        missing = int((fill_count == 0).sum())
        duplicated = int((fill_count > 1).sum())
        raise RuntimeError(
            f"Incomplete score alignment: missing={missing}, duplicated={duplicated}, "
            f"images={len(seen_images)}/{manifest['num_images']}"
        )
    metadata = {
        "format_version": 1,
        "split": args.split,
        "cache": str(args.cache.resolve()),
        "cache_manifest_sha256": sha256(args.cache / "manifest.json"),
        "fit": str(args.fit.resolve()), "fit_sha256": sha256(args.fit),
        "config_sha256": fit["config_sha256"], "weights_sha256": fit["weights_sha256"],
        "methods": list(POSTHOC_METHODS),
        "placement": fit["placement"],
        "energy_temperature": 1.0,
        "complete": complete,
        "images_scored": len(seen_images),
        "cache_rows": len(dataset),
        "rows_missing": int((fill_count == 0).sum()),
        "rows_duplicated": int((fill_count > 1).sum()),
        "baseline_recomputed_logit_max_abs_error": baseline_max_error,
        "candidate_policy": "Original cache rows and original confidence-greedy GT matches are unchanged",
        "target_ood_used_for_fitting": False,
    }
    atomic_save({"scores": scores, "metadata": metadata}, args.output)
    summary = dict(metadata)
    summary["output"] = str(args.output.resolve())
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return scores


if __name__ == "__main__":
    main()
