#!/usr/bin/env python3
"""Evaluate a frozen utility_v1 gate without fitting or recalibration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_vccg import subset_payload, three_way_metrics
from mask_dpdl.data import save_score_cache
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.reproducibility import (
    atomic_json, environment_record, file_record, source_records, write_artifact_hashes,
)
from mask_dpdl.utility_gate import INPUT_FEATURE_NAMES, load_utility_gate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


@torch.no_grad()
def predict_scores(gate, payload, device, batch_size):
    names = (
        "a", "b_endpoint", "b_delta", "class_confidence", "mask_quality", "confidence",
        "mask_area", "ring_area", "known_distances", "same_class_delta",
    )
    collected = {
        name: [] for name in ("V", "U", "unknown_ranking", "conformal_p", "accepted",
                              "decision", "known_class")
    }
    for start in range(0, len(payload["valid"]), batch_size):
        end = start + batch_size
        batch = {name: payload[name][start:end].to(device) for name in names}
        outputs = gate(batch)
        decisions = gate.decide(outputs, known_distances=batch["known_distances"])
        outputs["unknown_ranking"] = outputs["V"] * outputs["U"]
        for name in ("V", "U", "unknown_ranking", "conformal_p"):
            collected[name].append(outputs[name].cpu())
        for name in ("accepted", "decision", "known_class"):
            collected[name].append(decisions[name].cpu())
    return {name: torch.cat(values) for name, values in collected.items()}


def validate_score_provenance(checkpoint, metadata):
    if metadata.get("score_schema") != "vccg_bridge_v2":
        raise ValueError("Utility gate and evaluation score schema differ")
    sources = checkpoint.get("calibration", {}).get("score_sources") or []
    if len(sources) != 1:
        raise ValueError("Strict utility evaluation requires one audited calibration source")
    audit = sources[0].get("audit") or {}
    if metadata.get("model_sha256") != audit.get("region_model_sha256"):
        raise ValueError("Evaluation and calibration use different RegionDPDL weights")
    if metadata.get("bridge_model_sha256") != audit.get("bridge_model_sha256"):
        raise ValueError("Evaluation and calibration use different BB-v2 references/weights")
    calibration = checkpoint.get("calibration") or {}
    if calibration.get("ood_dev_used") or calibration.get("ood_final_used"):
        raise ValueError("A target-OOD-fitted utility gate cannot be independently evaluated")


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("Batch size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Refusing to overwrite a nonempty output")
    device = torch.device(args.device)
    gate, checkpoint = load_utility_gate(args.gate_model, device)
    payload = torch.load(args.scores, map_location="cpu", weights_only=False)
    required = [
        "a", "b_endpoint", "b_delta", "class_confidence", "mask_quality", "confidence",
        "mask_area", "ring_area", "known_distances", "same_class_delta", "known_class_id",
        "unknown", "valid", "class_id", "parent_id", "file_name",
    ]
    missing = [name for name in required if name not in payload]
    if missing:
        raise SystemExit(f"Score cache is missing utility fields: {missing}")
    validate_score_provenance(checkpoint, payload.get("metadata") or {})
    count = len(payload["valid"])
    if count < 1 or any(len(payload[name]) != count for name in required):
        raise SystemExit("Empty or inconsistent evaluation score cache")
    if payload["known_distances"].shape != (count, gate.num_classes):
        raise SystemExit("Score and gate known-class counts differ")
    valid, unknown = payload["valid"].long(), payload["unknown"].long()
    if bool(((valid == 0) & ((unknown != 0) | (payload["class_id"] != -1))).any()) or bool(
        ((unknown == 1) & (valid != 1)).any()
    ):
        raise SystemExit("Invalid background/unknown labels")
    predictions = predict_scores(gate, payload, device, args.batch_size)
    defect = valid == 1
    metrics = {
        "gate_type": gate.gate_type, "score_schema": "vccg_bridge_v2",
        "feature_set": "learned_loco_utility",
        "input_feature_names": list(INPUT_FEATURE_NAMES),
        "gate_model": str(args.gate_model.resolve()),
        "gate_model_sha256": file_record(args.gate_model)["sha256"],
        "validity_model_sha256": checkpoint["validity_model_sha256"],
        "scores": str(args.scores.resolve()),
        "tau_v": gate.tau_v, "tau_u": gate.tau_u,
        "tau_u_by_class": gate.tau_u_by_class,
        "threshold_policy": checkpoint["thresholds"].get("threshold_policy", "global"),
        "utility_blend_weight": gate.blend_weight, "alpha": None,
        "nonconformity": "learned_loco_utility",
        "class_selection": "nearest RegionDPDL endpoint prototype",
        "validity": binary_metrics(predictions["V"], valid),
        "unknown_among_valid": binary_metrics(predictions["U"][defect], unknown[defect]),
        "unknown_validity_ranking_among_valid": binary_metrics(
            predictions["unknown_ranking"][defect], unknown[defect]
        ),
        "three_way": three_way_metrics(
            predictions["decision"], predictions["known_class"], valid, unknown,
            payload["known_class_id"], payload["class_id"],
            (payload.get("metadata") or {}).get("known_original_ids"),
        ),
        "mean_accepted_class_count": float(predictions["accepted"].sum(dim=1).float().mean()),
        "original_region_count": count, "excluded_target_ood_regions": 0,
        "parent_count": len(set(payload["parent_id"])),
        "fit_performed": False, "feature_recalibrated": False, "threshold_changed": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_score_cache(
        args.output / "predictions.pt",
        {
            **{name: payload[name] for name in (
                "known_class_id", "unknown", "valid", "class_id", "query_id", "image_id"
            ) if name in payload},
            **predictions, "parent_id": payload["parent_id"], "file_name": payload["file_name"],
        },
        {
            "gate_model": metrics["gate_model"], "scores": metrics["scores"],
            "evaluation_only": True, "excluded_target_ood_regions": 0,
        },
    )
    atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "evaluation_provenance.json", {
        "status": "completed",
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "gate_input": file_record(args.gate_model), "score_input": file_record(args.scores),
        "source_files": source_records([
            HERE / "evaluate_utility_gate.py", ROOT / "mask_dpdl/utility_gate.py",
            ROOT / "mask_dpdl/vccg.py", ROOT / "mask_dpdl/metrics.py",
        ]),
        "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "fit_performed": False, "regions": count,
    })
    write_artifact_hashes(args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    main()
