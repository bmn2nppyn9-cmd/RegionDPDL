#!/usr/bin/env python3
"""Fit VCCG class-conditional conformal calibration on known-only regions.

The score caches must be produced by one final RegionDPDL model from a
parent-disjoint known-class calibration split. Do not use in-sample prototype
training scores, LOCO score mixtures, ood_dev, or ood_final for calibration.
The validity checkpoint itself is never updated by this script.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.reproducibility import (
    atomic_json, environment_record, file_record, sha256, source_records,
    write_artifact_hashes,
)
from mask_dpdl.vccg import ClassConditionalConformal, load_vccg_gate

CODE_FILES = [
    HERE / "fit_vccg_conformal.py", ROOT / "mask_dpdl" / "vccg.py",
    ROOT / "mask_dpdl" / "reproducibility.py",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validity-model", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-class-samples", type=int, default=20)
    parser.add_argument("--min-class-parents", type=int, default=5)
    parser.add_argument(
        "--nonconformity", choices=["known_distances", "class_delta", "same_class_delta"],
        default=None, help="Default: known_distances for legacy, class_delta for bridge_v2",
    )
    parser.add_argument(
        "--calibration-split", default="val",
        help="Required known-only, parent-disjoint source split for bridge_v2 calibration",
    )
    return parser.parse_args(argv)


def atomic_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def source_parent_ids(data_root: Path, splits: list[str]) -> set[str]:
    parents = set()
    for split in splits:
        path = data_root / split / "instances.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("images"):
            raise ValueError(f"Calibration audit found no images in {path}")
        for image in data["images"]:
            if "parent_id" not in image:
                raise ValueError(f"Missing parent_id in {path}; strict calibration is impossible")
            parents.add(str(image["parent_id"]))
    return parents


def audit_bridge_calibration(payload, metadata, calibration_split):
    if metadata.get("score_schema") != "vccg_bridge_v2":
        raise ValueError("Bridge calibration requires vccg_bridge_v2 score provenance")
    if calibration_split in {"train", "train_crop", "ood_dev", "ood_final", "id_test", "ood_test"}:
        raise ValueError(f"Forbidden calibration split: {calibration_split}")
    if metadata.get("cache_splits") != [calibration_split] or metadata.get("cache_include_unknown"):
        raise ValueError("Bridge calibration requires one known-only calibration split")
    model_path = Path(metadata["model"])
    if not model_path.is_file() or sha256(model_path) != metadata.get("model_sha256"):
        raise ValueError("Calibration RegionDPDL path/hash does not match score provenance")
    bridge_path = Path(metadata.get("bridge_model", ""))
    if not bridge_path.is_file() or sha256(bridge_path) != metadata.get("bridge_model_sha256"):
        raise ValueError("Calibration BB-v2 path/hash does not match score provenance")
    region = torch.load(model_path, map_location="cpu", weights_only=False)
    region_metadata = region.get("metadata") or {}
    for key in ("known_original_ids", "holdout_original_id"):
        if region_metadata.get(key) != metadata.get(key):
            raise ValueError(f"Calibration model and score {key} differ")
    training_cache = Path(region_metadata.get("cache", "")) / "manifest.json"
    training_manifest = json.loads(training_cache.read_text(encoding="utf-8"))
    training_root = Path(training_manifest.get("data_root", ""))
    calibration_root = Path(metadata.get("cache_data_root", ""))
    if training_root != calibration_root:
        raise ValueError("Training and calibration caches use different source data roots")
    training_splits = training_manifest.get("splits") or []
    if not training_splits or not set(training_splits) <= {"train", "train_crop"}:
        raise ValueError("Calibration audit requires the exact train/train_crop prototype-fit cache")
    training_parents = source_parent_ids(training_root, training_splits)
    calibration_parents = source_parent_ids(calibration_root, [calibration_split])
    actual_parents = {str(value) for value in payload["parent_id"]}
    if not actual_parents <= calibration_parents:
        raise ValueError("Score parent_ids are not a subset of the declared calibration split")
    overlap = training_parents & calibration_parents
    if overlap:
        raise ValueError(f"Prototype-fit and calibration parent overlap: {sorted(overlap)[:8]}")
    return {
        "calibration_split": calibration_split,
        "prototype_fit_splits": training_splits,
        "prototype_fit_parent_count": len(training_parents),
        "calibration_source_parent_count": len(calibration_parents),
        "calibration_score_parent_count": len(actual_parents),
        "parent_overlap": 0,
        "region_model_sha256": metadata["model_sha256"],
        "bridge_model_sha256": metadata["bridge_model_sha256"],
    }


def load_calibration_scores(
    paths: list[Path], score_schema: str = "legacy", nonconformity: str = "known_distances",
    calibration_split: str = "val", min_class_parents: int = 1,
):
    required = [nonconformity, "known_class_id", "unknown", "valid", "parent_id"]
    if score_schema == "bridge_v2":
        required.append("class_id")
    distances, labels, sources, model_ids = [], [], [], set()
    num_classes = None
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid calibration score cache: {path}")
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(
                f"{path} is missing {missing}; regenerate scores with the current scoring code"
            )
        metadata = payload.get("metadata") or {}
        if not metadata.get("model"):
            raise ValueError(
                f"{path} has no source RegionDPDL model metadata; calibration provenance "
                "must be explicit"
            )
        model_ids.add(str(Path(metadata["model"]).resolve()))
        audit = None
        if score_schema == "bridge_v2":
            audit = audit_bridge_calibration(payload, metadata, calibration_split)
            if bool((payload["class_id"] >= 5).any()):
                raise ValueError("Target OOD classes are forbidden in calibration")
        values = payload[nonconformity].float()
        if values.ndim != 2:
            raise ValueError(f"{nonconformity} must be a matrix in {path}")
        if num_classes is None:
            num_classes = values.shape[1]
        if values.shape[1] != num_classes:
            raise ValueError("Cannot mix score caches with different known-class counts")
        if "known_original_ids" in metadata and len(metadata["known_original_ids"]) != num_classes:
            raise ValueError("Calibration score columns and known_original_ids differ")
        count = len(values)
        if any(len(payload[name]) != count for name in required[1:]):
            raise ValueError(f"Inconsistent calibration cache lengths in {path}")
        valid = payload["valid"].long()
        unknown = payload["unknown"].long()
        known = payload["known_class_id"].long()
        selected = (valid == 1) & (unknown == 0) & (known >= 0)
        if bool(((valid == 0) & ((unknown != 0) | (known != -1))).any()):
            raise ValueError(f"Invalid background labels in {path}")
        if not bool(selected.any()):
            raise ValueError(f"No known-class calibration regions in {path}")
        parent_by_class = {}
        for label in range(num_classes):
            indices = torch.nonzero(selected & (known == label)).flatten().tolist()
            parent_count = len({str(payload["parent_id"][index]) for index in indices})
            parent_by_class[str(label)] = parent_count
            if parent_count < min_class_parents:
                raise ValueError(
                    f"Known class {label} has {parent_count} calibration parents; "
                    f"at least {min_class_parents} required"
                )
        distances.append(values[selected])
        labels.append(known[selected])
        sources.append({
            "scores": str(path.resolve()), "model": metadata.get("model"),
            "cache": metadata.get("cache"), "selected_known_regions": int(selected.sum()),
            "parent_count": len({payload["parent_id"][index]
                                 for index in torch.nonzero(selected).flatten().tolist()}),
            "parent_count_by_class": parent_by_class,
            "nonconformity": nonconformity, "audit": audit,
        })
    if len(model_ids) > 1:
        raise ValueError(f"Refusing to mix calibration scores from different models: {sorted(model_ids)}")
    return torch.cat(distances), torch.cat(labels), int(num_classes), sources


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 < args.alpha < 1.0:
        raise SystemExit("--alpha must be in (0, 1)")
    if args.min_class_samples < 1 or args.min_class_parents < 1:
        raise SystemExit("Minimum class region/parent counts must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output: {args.output}")
    validity = torch.load(args.validity_model, map_location="cpu", weights_only=False)
    validity_types = {"vccg_validity", "vccg_bridge_validity"}
    if not isinstance(validity, dict) or validity.get("gate_type") not in validity_types:
        raise SystemExit("--validity-model must be final validity.pt, not a CV fold checkpoint")
    if "model" not in validity or "gate_config" not in validity or "thresholds" not in validity:
        raise SystemExit("Invalid VCCG validity checkpoint")
    score_schema = validity.get("score_schema", "legacy")
    if args.nonconformity is None:
        args.nonconformity = "class_delta" if score_schema == "bridge_v2" else "known_distances"
    if score_schema == "legacy" and args.nonconformity != "known_distances":
        raise SystemExit("Legacy VCCG supports only known_distances conformal calibration")
    distances, labels, num_classes, sources = load_calibration_scores(
        args.scores, score_schema, args.nonconformity,
        args.calibration_split, args.min_class_parents,
    )
    calibrator = ClassConditionalConformal(num_classes, args.alpha)
    diagnostics = calibrator.fit(
        distances, labels, min_class_samples=args.min_class_samples,
    )
    diagnostics.update({
        "score_schema": score_schema, "nonconformity": args.nonconformity,
        "score_sources": sources, "total_regions": int(len(distances)),
        "policy": (
            "Known valid regions only; target OOD is forbidden. Bridge calibration "
            "programmatically verifies one final model and parent-disjoint out-of-fit data."
        ),
        "validity_model": str(args.validity_model.resolve()),
        "validity_model_sha256": sha256(args.validity_model),
        "validity_weights_unchanged": True,
    })
    gate_config = {
        "hidden_dimension": int(validity["gate_config"]["hidden_dimension"]),
        "feature_set": validity["gate_config"].get("feature_set", "full"),
        "num_classes": num_classes, "alpha": args.alpha,
    }
    gate_type = "vccg_bridge_v2" if score_schema == "bridge_v2" else "vccg"
    if score_schema == "bridge_v2":
        gate_config["nonconformity"] = args.nonconformity
    checkpoint = {
        **validity, "gate_type": gate_type, "score_schema": score_schema,
        "gate_config": gate_config,
        "thresholds": {**validity["thresholds"], "alpha": args.alpha},
        "conformal": calibrator.state_dict(), "calibration": diagnostics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_save(checkpoint, args.output / "gate.pt")
    atomic_json(args.output / "conformal_metrics.json", diagnostics)

    # Verify the actual serialized artifact, not just the in-memory calibrator.
    gate, _ = load_vccg_gate(args.output / "gate.pt", "cpu")
    with torch.no_grad():
        probe = gate.conformal.p_values(distances[: min(8, len(distances))])
    if probe.shape != (min(8, len(distances)), num_classes) or not bool(torch.isfinite(probe).all()):
        raise RuntimeError("Serialized VCCG calibration verification failed")
    atomic_json(args.output / "calibration_provenance.json", {
        "status": "completed",
        "args": {key: ([str(item) for item in value] if isinstance(value, list)
                       else str(value) if isinstance(value, Path) else value)
                 for key, value in vars(args).items()},
        "validity_input": file_record(args.validity_model),
        "score_inputs": [file_record(path) for path in args.scores],
        "source_files": source_records(CODE_FILES), "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "gate_type": gate_type,
        "nonconformity": args.nonconformity, "num_classes": num_classes,
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "gate": str(args.output / "gate.pt"),
        "alpha": args.alpha, "calibration": diagnostics,
    }, ensure_ascii=False, indent=2), flush=True)
    return diagnostics


if __name__ == "__main__":
    main()
