#!/usr/bin/env python3
"""Score cached ood_dev queries with an existing train-only ViM fit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.distance_baselines import sha256
from mask_dpdl.vim import score_vim


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing ViM scores: {args.output}")
    fit = torch.load(args.fit, map_location="cpu", weights_only=False)
    payload = torch.load(args.queries, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    if metadata["split"] != "ood_dev" or not metadata.get("complete"):
        raise SystemExit("ViM scoring requires a complete ood_dev query extraction")
    for key in ("config_sha256", "weights_sha256"):
        if metadata[key] != fit[key]:
            raise ValueError(f"Evaluation queries and ViM fit differ in {key}")
    if not torch.equal(payload["classifier_weight"], fit["classifier_weight"]):
        raise ValueError("Evaluation queries and ViM fit use different classifier weights")
    if not torch.equal(payload["classifier_bias"], fit["classifier_bias"]):
        raise ValueError("Evaluation queries and ViM fit use different classifier biases")
    features, logits = payload["features"], payload["logits"]
    if features.ndim != 2 or logits.ndim != 2 or features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Evaluation queries and logits must align row-wise; found "
            f"{tuple(features.shape)} and {tuple(logits.shape)}"
        )
    if features.shape[1] != 256:
        raise ValueError(
            f"Expected 256-d MaskDINO class-head features, found {features.shape[1]}"
        )
    scores = score_vim(features, logits, fit)
    if any(not bool(torch.isfinite(values).all()) for values in scores.values()):
        raise ValueError("Non-finite ViM or query-residual scores")
    score_metadata = {
        "format_version": 1, "split": "ood_dev",
        "fit": str(args.fit.resolve()), "fit_sha256": sha256(args.fit),
        "queries": str(args.queries.resolve()), "queries_sha256": sha256(args.queries),
        "cache": metadata["cache"], "cache_manifest_sha256": metadata["cache_manifest_sha256"],
        "config_sha256": metadata["config_sha256"],
        "weights_sha256": metadata["weights_sha256"],
        "features_shape": list(features.shape), "logits_shape": list(logits.shape),
        "cache_rows": metadata["cache_rows"], "images_scored": metadata["image_count"],
        "rows_missing": metadata["rows_missing"],
        "rows_duplicated": metadata["rows_duplicated"], "complete": True,
        "query_logits_max_abs_error": metadata["query_logits_max_abs_error"],
        "methods": ["vim", "query_residual"],
        "score_definition": "OOD = alpha * residual_norm - logsumexp(five_class_logits)",
        "target_ood_used_for_fitting": False,
    }
    atomic_save({"scores": scores, "metadata": score_metadata}, args.output)
    summary = dict(score_metadata)
    summary["output"] = str(args.output.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return scores


if __name__ == "__main__":
    main()
