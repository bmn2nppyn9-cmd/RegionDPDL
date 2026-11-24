#!/usr/bin/env python3
"""Fit frozen BB-v2 references and export leakage-checked bridge-VCCG scores.

``fit`` uses only detector-known, valid regions from the exact RegionDPDL
training cache. ``score`` reuses the serialized references and never refits.
All scoring caches must contain raw MaskDINO ``class_confidence``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.bridge_v2 import BridgeBv2
from mask_dpdl.data import CandidateCache, save_score_cache
from mask_dpdl.models import RegionDPDL
from mask_dpdl.reproducibility import (
    atomic_json, cache_fingerprint, environment_record, file_record, sha256,
    source_records, write_artifact_hashes,
)

SCORE_SCHEMA = "vccg_bridge_v2"
CODE_FILES = [
    HERE / "score_bridge_v2.py",
    ROOT / "mask_dpdl" / "bridge_v2.py",
    ROOT / "mask_dpdl" / "data.py",
    ROOT / "mask_dpdl" / "models.py",
    ROOT / "mask_dpdl" / "reproducibility.py",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit = subparsers.add_parser("fit", help="Fit training-known CDF references, then score")
    fit.add_argument("--region-model", type=Path, required=True)
    fit.add_argument("--reference-cache", type=Path, required=True)
    fit.add_argument("--maximum-per-class", type=int, default=4096)
    score = subparsers.add_parser("score", help="Score with frozen serialized references")
    score.add_argument("--bridge-model", type=Path, required=True)
    for subparser in (fit, score):
        subparser.add_argument("--cache", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        subparser.add_argument("--batch-size", type=int, default=512)
        subparser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        subparser.add_argument("--seed", type=int, default=20261102)
        subparser.add_argument(
            "--skip-cache-shard-hashes", action="store_true",
            help="Exploratory runs only; strict experiments must retain full shard hashes",
        )
    return parser.parse_args(argv)


def configure(seed: int, device: str) -> torch.device:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return result


def prepare_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_region(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_config" not in checkpoint or "model" not in checkpoint:
        raise ValueError(f"Invalid RegionDPDL checkpoint: {path}")
    if checkpoint["model_config"].get("architecture", "region_dpdl") != "region_dpdl":
        raise ValueError("Bridge VCCG requires a RegionDPDL checkpoint, not an ablation model")
    model = RegionDPDL(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    model.requires_grad_(False).to(device).eval()
    if not bool(model.normalizer.fitted):
        raise ValueError("RegionDPDL normalizer is not fitted")
    if model.known_prototypes_per_class != 1:
        raise ValueError("Bridge VCCG requires exactly one known prototype per class")
    metadata = checkpoint.get("metadata") or {}
    if not metadata.get("cache") or "known_original_ids" not in metadata:
        raise ValueError("RegionDPDL checkpoint lacks training-cache/class provenance")
    return model, checkpoint


def validate_cache(dataset: CandidateCache, model, metadata: dict, require_confidence: bool) -> None:
    manifest = dataset.manifest
    if manifest.get("feature_dimension") != model.config["feature_dimension"]:
        raise ValueError("Cache and RegionDPDL feature dimensions differ")
    if manifest.get("known_original_ids") != metadata.get("known_original_ids"):
        raise ValueError("Cache and RegionDPDL known_original_ids differ")
    if int(manifest.get("holdout_original_id", -2)) != int(metadata.get("holdout_original_id", -1)):
        raise ValueError("Cache and RegionDPDL holdout_original_id differ")
    if manifest.get("query_mode") != "all":
        raise ValueError("Strict gate experiments require query_mode=all")
    if manifest.get("amp_enabled") is not False or manifest.get("seed") is None:
        raise ValueError("Strict bridge scoring requires a recorded-seed, non-AMP regenerated cache")
    if require_confidence and not dataset.has_field("class_confidence"):
        raise ValueError(
            "Cache lacks class_confidence; regenerate candidates. Composite confidence is forbidden"
        )
    if len(dataset) < 1:
        raise ValueError("Cannot score an empty candidate cache")


def reference_indices(dataset: CandidateCache, maximum_per_class: int, seed: int) -> torch.Tensor:
    if maximum_per_class < 2:
        raise ValueError("maximum_per_class must be at least 2")
    labels = dataset.known_class_id.numpy()
    unknown = dataset.unknown.numpy()
    valid = dataset.valid.numpy()
    expected = set(range(len(dataset.manifest["known_original_ids"])))
    if set(np.unique(labels[labels >= 0]).tolist()) != expected:
        raise ValueError("Reference cache does not contain every detector-known class")
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(expected):
        indices = np.flatnonzero((labels == label) & (unknown == 0) & (valid == 1))
        if not len(indices):
            raise ValueError(f"No eligible known reference regions for class {label}")
        if len(indices) > maximum_per_class:
            indices = np.sort(rng.choice(indices, maximum_per_class, replace=False))
        selected.extend(indices.tolist())
    return torch.tensor(sorted(selected), dtype=torch.long)


def validate_reference_cache(dataset: CandidateCache, region_path: Path, checkpoint: dict) -> None:
    manifest = dataset.manifest
    if not manifest.get("splits") or not set(manifest["splits"]) <= {"train", "train_crop"}:
        raise ValueError("BB-v2 CDF references must come only from train/train_crop")
    if manifest.get("include_unknown"):
        raise ValueError("Reference cache must not include target OOD annotations")
    metadata = checkpoint["metadata"]
    training_manifest_path = Path(metadata["cache"]) / "manifest.json"
    training_manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    same_path = Path(metadata["cache"]).resolve() == dataset.root.resolve()
    if same_path:
        expected_hash = metadata.get("cache_manifest_sha256") or checkpoint.get(
            "training_signature", {}
        ).get("cache_manifest_sha256")
        if expected_hash and sha256(training_manifest_path) != expected_hash:
            raise ValueError("RegionDPDL training-cache manifest hash has changed")
    else:
        # A frozen legacy model may use a regenerated non-AMP view of the exact
        # same source training population. It must not change detector or labels.
        for key in (
            "data_root", "splits", "weights", "config", "known_original_ids",
            "holdout_original_id", "feature_dimension",
        ):
            if manifest.get(key) != training_manifest.get(key):
                raise ValueError(f"Regenerated reference differs from prototype-fit cache: {key}")


def validate_score_detector(dataset: CandidateCache, provenance: dict) -> None:
    reference_manifest = provenance["reference_manifest"]
    for key in (
        "weights", "config", "amp_enabled", "seed", "query_chunk", "query_mode",
        "positive_iou", "ignore_iou", "ring_kernel",
    ):
        if str(dataset.manifest.get(key)) != str(reference_manifest.get(key)):
            raise ValueError(f"Scoring cache {key} differs from the fold training detector/cache")
    if dataset.manifest.get("known_original_ids") != provenance["known_original_ids"]:
        raise ValueError("Scoring cache known_original_ids differ from the fitted bridge")
    if int(dataset.manifest.get("holdout_original_id", -2)) != int(
        provenance["holdout_original_id"]
    ):
        raise ValueError("Scoring cache holdout_original_id differs from the fitted bridge")


def compact_provenance(provenance: dict) -> dict:
    return {
        key: value for key, value in provenance.items()
        if key not in {"reference_cache_fingerprint", "source_files"}
    }


@torch.no_grad()
def fit_references(model, dataset, indices, batch_size, device):
    raw = []
    for batch in DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False):
        if not bool((batch["known_class_id"] >= 0).all()):
            raise RuntimeError("Reference batch contains a non-known region")
        if bool(batch["unknown"].any()) or not bool(batch["valid"].all()):
            raise RuntimeError("Reference batch contains unknown or invalid regions")
        if "class_id" in batch and bool((batch["class_id"] >= 5).any()):
            raise RuntimeError("Target OOD class found in reference fitting")
        raw.append(BridgeBv2.raw_scores(model, batch["features"].to(device).float()).cpu())
    references = torch.cat(raw).T.contiguous()
    if references.shape != (3, len(indices)) or not bool(torch.isfinite(references).all()):
        raise RuntimeError("Invalid fitted BB-v2 references")
    return references


@torch.no_grad()
def score_dataset(model, dataset, batch_size, device):
    tensor_names = [
        "confidence", "class_confidence", "mask_quality", "mask_area", "ring_area",
        "class_id", "known_class_id", "unknown", "valid", "query_id", "image_id",
        "boxes", "iou", "split_id",
    ]
    if dataset.manifest.get("format_version") == 2:
        tensor_names.append("matched_iou")
    score_names = [
        "A", "B", "a", "b_endpoint", "b_delta", "known_distances",
        "class_delta", "same_class_delta", "bridge_raw",
    ]
    collected = {name: [] for name in [*score_names, *tensor_names]}
    strings = {name: [] for name in ["parent_id", "file_name", "gt_id", "matched_gt_id"]}
    for batch in dataset.iter_batches(batch_size):
        output = model.gate_scores(batch["features"].to(device).float())
        values = {
            "A": output["A"], "B": output["legacy_endpoint"], "a": output["a"],
            "b_endpoint": output["b_endpoint"], "b_delta": output["b_delta"],
            "known_distances": output["known_distances"],
            "class_delta": output["class_delta"],
            "same_class_delta": output["same_class_delta"], "bridge_raw": output["raw"],
        }
        for name in score_names:
            collected[name].append(values[name].float().cpu())
        for name in tensor_names:
            collected[name].append(batch[name].cpu())
        for name in strings:
            if name in batch:
                strings[name].extend(batch[name])
    result = {name: torch.cat(values) for name, values in collected.items()}
    result.update({name: values for name, values in strings.items() if values})
    if not all(torch.isfinite(value).all() for value in result.values() if torch.is_tensor(value)):
        raise RuntimeError("Nonfinite value in exported bridge scores")
    return result


def score_metadata(bridge_path, provenance, cache, region_metadata):
    return {
        "score_schema": SCORE_SCHEMA,
        "model": provenance["region_model"]["path"],
        "model_sha256": provenance["region_model"]["sha256"],
        "bridge_model": str(bridge_path.resolve()),
        "bridge_model_sha256": sha256(bridge_path),
        "cache": str(cache.root.resolve()),
        "cache_manifest_sha256": sha256(cache.root / "manifest.json"),
        "cache_splits": cache.manifest.get("splits"),
        "cache_data_root": cache.manifest.get("data_root"),
        "cache_include_unknown": bool(cache.manifest.get("include_unknown")),
        "known_original_ids": provenance["known_original_ids"],
        "holdout_original_id": provenance["holdout_original_id"],
        "region_metadata": region_metadata,
        "reference": compact_provenance(provenance),
        "fit_performed_during_scoring": False,
    }


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    device = configure(args.seed, args.device)
    prepare_output(args.output)
    dataset = CandidateCache(args.cache)
    if args.command == "fit":
        region_path = args.region_model.resolve()
        base, checkpoint = load_region(region_path, device)
        validate_cache(dataset, base, checkpoint["metadata"], require_confidence=True)
        reference = CandidateCache(args.reference_cache)
        validate_cache(reference, base, checkpoint["metadata"], require_confidence=False)
        validate_reference_cache(reference, region_path, checkpoint)
        reference_fingerprint = cache_fingerprint(
            reference.root, include_shards=not args.skip_cache_shard_hashes
        )
        indices = reference_indices(reference, args.maximum_per_class, args.seed)
        references = fit_references(base, reference, indices, args.batch_size, device)
        provenance = {
            "format": SCORE_SCHEMA,
            "region_model": file_record(region_path),
            "region_metadata": checkpoint["metadata"],
            "known_original_ids": checkpoint["metadata"]["known_original_ids"],
            "holdout_original_id": int(checkpoint["metadata"]["holdout_original_id"]),
            "reference_manifest": {
                key: reference.manifest.get(key) for key in (
                    "format_version", "config", "weights", "data_root", "splits",
                    "feature_dimension", "known_original_ids", "holdout_original_id",
                    "query_mode", "positive_iou", "ignore_iou", "ring_kernel",
                    "amp_enabled", "seed", "query_chunk", "negatives_per_image",
                    "include_unknown", "num_images", "num_samples",
                )
            },
            "reference_cache_fingerprint": reference_fingerprint,
            "reference_count": len(indices),
            "reference_counts_by_class": {
                str(label): int((reference.known_class_id[indices] == label).sum())
                for label in range(base.num_known)
            },
            "reference_seed": args.seed,
            "maximum_per_class": args.maximum_per_class,
            "training_updates": 0,
            "mode_preselected": "delta",
            "source_files": source_records(CODE_FILES),
        }
        bridge = BridgeBv2(base, references, mode="delta").to(device).eval()
        bridge_path = args.output / "bridge_b_v2.pt"
        temporary = args.output / "bridge_b_v2.pt.tmp"
        bridge.save(temporary, compact_provenance(provenance))
        os.replace(temporary, bridge_path)
        bridge = BridgeBv2.load(bridge_path, device)
        region_metadata = checkpoint["metadata"]
    else:
        bridge_path = args.bridge_model.resolve()
        payload = torch.load(bridge_path, map_location="cpu", weights_only=False)
        if payload.get("format") != "bridge_b_v2":
            raise ValueError("Not a BB-v2 checkpoint")
        provenance = payload.get("provenance") or {}
        required = {
            "region_model", "region_metadata", "known_original_ids",
            "holdout_original_id", "reference_manifest",
        }
        if not required <= set(provenance):
            raise ValueError(f"Bridge checkpoint lacks strict provenance: {sorted(required - set(provenance))}")
        bridge = BridgeBv2.load(bridge_path, device)
        validate_cache(dataset, bridge.base, provenance["region_metadata"], require_confidence=True)
        validate_score_detector(dataset, provenance)
        region_metadata = provenance["region_metadata"]
    if args.command == "fit":
        validate_score_detector(dataset, provenance)
    scores = score_dataset(bridge, dataset, args.batch_size, device)
    metadata = score_metadata(bridge_path, provenance, dataset, region_metadata)
    save_score_cache(args.output / "scores.pt", scores, metadata)
    score_fingerprint = cache_fingerprint(
        dataset.root, include_shards=not args.skip_cache_shard_hashes
    )
    atomic_json(args.output / "score_provenance.json", {
        "schema": SCORE_SCHEMA,
        "command": args.command,
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        "score_metadata": metadata,
        "score_cache_fingerprint": score_fingerprint,
        "source_files": source_records(CODE_FILES),
        "environment": environment_record(),
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "scores": str(args.output / "scores.pt"),
        "regions": len(dataset), "known_classes": metadata["known_original_ids"],
        "holdout_original_id": metadata["holdout_original_id"],
        "reference_count": provenance.get("reference_count"),
        "strict_cache_hashes": not args.skip_cache_shard_hashes,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
