#!/usr/bin/env python3
"""Fit exact normalized KNN baselines on known training regions only.

The feature index is shared with evaluation; ID reference distances use leave-one-out
search so the zero-distance self neighbor is never used as an ID reference.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_region_dpdl import load_region_model
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import _fit_indices, sha256
from mask_dpdl.strong_baselines import (
    KNN_FEATURE_SPACES, KNN_KS, NormalizedKNNIndex,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Independently trained use_bridge=false RegionDPDL checkpoint")
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-fit-per-class", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ks", type=int, nargs="+", default=list(KNN_KS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing KNN fit: {args.output}")
    if args.max_fit_per_class < 2 or args.batch_size < 1:
        raise SystemExit("max-fit-per-class must be >=2 and batch-size positive")
    if not args.ks or any(k < 1 for k in args.ks) or len(set(args.ks)) != len(args.ks):
        raise SystemExit("--ks must contain unique positive integers")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    model = load_region_model(args.model, device).eval()
    if model.use_bridge:
        raise SystemExit("Source KNN must use the independently trained use_bridge=false model")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dataset = CandidateCache(args.train_cache)
    if bool((dataset.unknown != 0).any()):
        raise SystemExit("The KNN fitting cache must not contain unknown regions")
    selected = _fit_indices(dataset, args.max_fit_per_class, args.seed)
    if max(args.ks) >= len(selected):
        raise SystemExit("The largest k must be smaller than the selected training population")
    loader = DataLoader(
        Subset(dataset, selected.tolist()), batch_size=args.batch_size,
        shuffle=False, num_workers=0,
    )
    raw_values, source_values, labels = [], [], []
    for batch_index, batch in enumerate(loader, 1):
        features = batch["features"].to(device).float()
        raw_values.append(features[..., model.encoder.feature_slice].cpu())
        source_values.append(model.encoder(features).cpu())
        labels.append(batch["known_class_id"].long().cpu())
        if batch_index % 10 == 0 or batch_index == len(loader):
            print(f"[knn-fit:features] {batch_index}/{len(loader)}", flush=True)
    values_by_space = {
        "raw": torch.cat(raw_values),
        "source": torch.cat(source_values),
    }
    labels = torch.cat(labels)
    fit = {
        "format_version": 1,
        "fit_kind": "Exact kth-NN Euclidean distance on L2-normalized features; leave-one-out ID references",
        "model": str(args.model.resolve()),
        "model_sha256": sha256(args.model),
        "use_bridge": False,
        "training_cache": str(args.train_cache.resolve()),
        "training_manifest_sha256": sha256(args.train_cache / "manifest.json"),
        "feature_slice": [model.encoder.feature_slice.start, model.encoder.feature_slice.stop],
        "selected_known_regions": len(selected),
        "selected_indices": selected,
        "per_class_counts": torch.bincount(labels, minlength=model.num_known),
        "maximum_per_class": args.max_fit_per_class,
        "seed": args.seed,
        "ks": list(args.ks),
        "references": {},
    }
    for space in KNN_FEATURE_SPACES:
        index = NormalizedKNNIndex(values_by_space[space], device)
        zero_norms = int((values_by_space[space].norm(dim=1) == 0).sum())
        references = index.leave_one_out_references(args.ks, args.batch_size)
        fit[f"{space}_features"] = index.features.cpu()
        fit[f"{space}_zero_norms"] = zero_norms
        for k, values in references.items():
            if not bool(torch.isfinite(values).all()):
                raise RuntimeError(f"Non-finite {space} KNN reference for k={k}")
            fit["references"][f"{space}_knn_k{k}"] = values
        print(f"[knn-fit:{space}] leave-one-out references complete", flush=True)
        del index
        if device.type == "cuda":
            torch.cuda.empty_cache()
    atomic_save(fit, args.output)
    summary = {
        "status": "completed", "output": str(args.output.resolve()),
        "selected_known_regions": len(selected),
        "per_class_counts": fit["per_class_counts"].tolist(),
        "raw_dimension": fit["raw_features"].shape[1],
        "source_dimension": fit["source_features"].shape[1],
        "ks": args.ks, "target_ood_used": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return fit


if __name__ == "__main__":
    main()
