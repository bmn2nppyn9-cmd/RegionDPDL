#!/usr/bin/env python3
"""Fit ordinary feature distances on known training regions for one saved model.

No gradient training, detector inference, target-OOD fitting, or threshold tuning.
The output is bound to the exact model SHA256 and training-cache manifest SHA256.
"""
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

from evaluate_region_dpdl import load_region_model
from mask_dpdl.distance_baselines import fit_distance_baselines, validate_fit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-fit-per-class", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--require-no-bridge", action="store_true",
                        help="Reject a bridge-trained model to protect the independent NB control")
    return parser.parse_args(argv)


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("batch-size must be positive")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing distance fit: {args.output}")
    if not args.model.is_file():
        raise SystemExit(f"Model does not exist: {args.model}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    model = load_region_model(args.model, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if args.require_no_bridge and model.use_bridge:
        raise SystemExit("The independent NB distance fit requires a use_bridge=false model")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fit = fit_distance_baselines(
        model, args.train_cache, args.model, args.max_fit_per_class,
        args.seed, str(device), args.batch_size,
    )
    validate_fit(model, fit, args.model)
    atomic_save(fit, args.output)
    summary = {
        "status": "completed",
        "model": str(args.model.resolve()),
        "model_sha256": fit["model_sha256"],
        "use_bridge": bool(model.use_bridge),
        "architecture": model.config.get("architecture", "region_dpdl"),
        "training_cache": fit["training_cache"],
        "training_manifest_sha256": fit["training_manifest_sha256"],
        "selected_known_regions": fit["selected_known_regions"],
        "per_class_counts": fit["source"]["counts"].tolist(),
        "maximum_per_class": fit["maximum_per_class"],
        "seed": fit["seed"],
        "output": str(args.output.resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return fit


if __name__ == "__main__":
    main()
