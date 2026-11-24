#!/usr/bin/env python3
"""Fit query-space ViM strictly on known train/train_crop detector queries."""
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
from mask_dpdl.vim import fit_vim_statistics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-queries", type=Path, nargs="+", required=True)
    parser.add_argument("--posthoc-fit", type=Path, required=True,
                        help="Existing ID fit used to verify the same training images and queries")
    parser.add_argument("--principal-dimension", type=int, default=128)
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
        raise SystemExit(f"Refusing to overwrite existing ViM fit: {args.output}")
    if len(args.train_queries) != 2:
        raise SystemExit("Provide exactly the train and train_crop query files")
    payloads = [torch.load(path, map_location="cpu", weights_only=False)
                for path in args.train_queries]
    splits = [payload["metadata"]["split"] for payload in payloads]
    if set(splits) != {"train", "train_crop"}:
        raise SystemExit(f"ViM training inputs must be train/train_crop, found {splits}")
    first = payloads[0]["metadata"]
    for payload in payloads[1:]:
        metadata = payload["metadata"]
        for key in ("config_sha256", "weights_sha256", "data_root"):
            if metadata[key] != first[key]:
                raise ValueError(f"Training query files differ in {key}")
        if not torch.equal(payload["classifier_weight"], payloads[0]["classifier_weight"]):
            raise ValueError("Training query files use different classifier weights")
        if not torch.equal(payload["classifier_bias"], payloads[0]["classifier_bias"]):
            raise ValueError("Training query files use different classifier biases")
    features = torch.cat([payload["features"] for payload in payloads])
    logits = torch.cat([payload["logits"] for payload in payloads])
    if features.ndim != 2 or logits.ndim != 2 or features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Training queries and logits must align row-wise; found "
            f"{tuple(features.shape)} and {tuple(logits.shape)}"
        )
    if features.shape[1] != 256:
        raise ValueError(
            f"Expected 256-d MaskDINO class-head features, found {features.shape[1]}"
        )
    posthoc = torch.load(args.posthoc_fit, map_location="cpu", weights_only=False)
    expected_images = posthoc["images"]
    actual_images = [
        {**image, "file_name": str(Path(image["file_name"]).resolve())}
        for payload in payloads for image in payload["metadata"]["images"]
    ]
    normalized_expected = [
        {**image, "file_name": str(Path(image["file_name"]).resolve())}
        for image in expected_images
    ]
    if actual_images != normalized_expected:
        raise ValueError("ViM training images differ from the established posthoc ID subset")
    if posthoc["known_query_count"] != len(features):
        raise ValueError("ViM query count differs from the established posthoc ID fit")
    for key in ("config_sha256", "weights_sha256"):
        if posthoc[key] != first[key]:
            raise ValueError(f"ViM and posthoc fits differ in {key}")
    fit = fit_vim_statistics(
        features, logits, payloads[0]["classifier_weight"],
        payloads[0]["classifier_bias"], principal_dimension=args.principal_dimension,
    )
    if fit["feature_dimension"] != 256 or fit["principal_dimension"] != 128:
        raise ValueError("This detector-query ViM protocol requires D=256 and principal dimension=128")
    fit.update({
        "fit_kind": "Official-query-adapted ViM: bias origin + covariance nullspace + virtual logit - logsumexp",
        "training_query_files": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in args.train_queries
        ],
        "posthoc_fit": str(args.posthoc_fit.resolve()),
        "posthoc_fit_sha256": sha256(args.posthoc_fit),
        "config": first["config"], "config_sha256": first["config_sha256"],
        "weights": first["weights"], "weights_sha256": first["weights_sha256"],
        "data_root": first["data_root"],
        "annotation_sha256": {
            split: payload["metadata"]["annotation_sha256"][split]
            for split, payload in zip(splits, payloads)
        },
        "images": actual_images,
        "classifier_weight": payloads[0]["classifier_weight"],
        "classifier_bias": payloads[0]["classifier_bias"],
        "target_ood_used": False,
    })
    atomic_save(fit, args.output)
    summary = {
        "status": "completed", "output": str(args.output.resolve()),
        "training_queries": fit["training_queries"],
        "feature_dimension": fit["feature_dimension"],
        "principal_dimension": fit["principal_dimension"],
        "nullspace_dimension": fit["nullspace"].shape[1],
        "alpha": fit["alpha"],
        "training_residual_mean": fit["training_residual_mean"],
        "training_max_logit_mean": fit["training_max_logit_mean"],
        "target_ood_used": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return fit


if __name__ == "__main__":
    main()
