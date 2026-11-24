#!/usr/bin/env python3
"""Evaluate calibrated legacy/bridge VCCG without fitting or threshold tuning.

Offline caches select known classes by the nearest accepted endpoint prototype.
Full-image inference instead uses MaskDINO probabilities inside the accepted set.
"""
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

from mask_dpdl.data import save_score_cache
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.reproducibility import (
    atomic_json, environment_record, file_record, source_records, write_artifact_hashes,
)
from mask_dpdl.vccg import BACKGROUND, KNOWN, UNKNOWN, load_vccg_gate, materialize_legacy_b

CODE_FILES = [
    HERE / "evaluate_vccg.py", ROOT / "mask_dpdl" / "vccg.py",
    ROOT / "mask_dpdl" / "metrics.py", ROOT / "mask_dpdl" / "reproducibility.py",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--exclude-target-ood", action="store_true",
        help="LOCO evaluation: remove original classes >=5 after scoring, never before caching",
    )
    return parser.parse_args(argv)


def three_way_metrics(
    decisions, predicted_known, valid, unknown, known_class_id,
    class_id=None, known_original_ids=None,
):
    target = torch.where(
        valid == 0, BACKGROUND, torch.where(unknown == 1, UNKNOWN, KNOWN)
    ).long()
    result = {
        "count": int(len(target)),
        "accuracy": float((decisions == target).float().mean()),
        "confusion_matrix_target_rows": {
            name: [int(((target == truth) & (decisions == prediction)).sum())
                   for prediction in (BACKGROUND, KNOWN, UNKNOWN)]
            for name, truth in (("background", BACKGROUND), ("known", KNOWN), ("unknown", UNKNOWN))
        },
    }
    for name, value in [("background", BACKGROUND), ("known", KNOWN), ("unknown", UNKNOWN)]:
        selected = target == value
        result[name] = {
            "count": int(selected.sum()),
            "retention_or_rejection": (
                float((decisions[selected] == value).float().mean())
                if bool(selected.any()) else None
            ),
        }
    true_known = target == KNOWN
    predicted_as_known = decisions == KNOWN
    correct_class = predicted_known == known_class_id.long()
    result["known_class_accuracy_all_known"] = (
        float((predicted_as_known[true_known] & correct_class[true_known]).float().mean())
        if bool(true_known.any()) else None
    )
    class_evaluable = true_known & predicted_as_known
    result["known_class_accuracy_given_known_decision"] = (
        float(correct_class[class_evaluable].float().mean())
        if bool(class_evaluable.any()) else None
    )
    if class_id is not None:
        per_class = {}
        for original in sorted(set(class_id.long().tolist())):
            selected = class_id.long() == original
            target_value = int(target[selected][0])
            entry = {
                "count": int(selected.sum()),
                "target": ["background", "known", "unknown"][target_value],
                "decision_counts": {
                    name: int((decisions[selected] == prediction).sum())
                    for name, prediction in (("background", BACKGROUND), ("known", KNOWN), ("unknown", UNKNOWN))
                },
                "target_retention_or_rejection": float(
                    (decisions[selected] == target_value).float().mean()
                ),
            }
            if target_value == KNOWN:
                accepted_known = selected & predicted_as_known
                entry["class_accuracy_given_known_decision"] = (
                    float(correct_class[accepted_known].float().mean())
                    if bool(accepted_known.any()) else None
                )
                if known_original_ids is not None:
                    expected_local = known_original_ids.index(original)
                    if not bool((known_class_id[selected] == expected_local).all()):
                        raise ValueError("Known class mapping differs inside an original class")
            per_class[str(original)] = entry
        result["per_original_class"] = per_class
    return result


@torch.no_grad()
def predict_scores(gate, scores, tau_v, device, batch_size):
    count = len(scores["valid"])
    collected = {name: [] for name in [
        "V", "U", "unknown_ranking", "conformal_p", "accepted", "decision", "known_class",
    ]}
    for start in range(0, count, batch_size):
        end = min(count, start + batch_size)
        batch = {
            name: scores[name][start:end].to(device) for name in (
                "a", "class_confidence", "mask_quality", "known_distances"
            )
        }
        if gate.gate_type == "vccg_bridge_v2":
            for name in ("b_endpoint", "b_delta", "class_delta", "same_class_delta"):
                batch[name] = scores[name][start:end].to(device)
            outputs = gate(
                batch["a"], batch["b_endpoint"], batch["b_delta"],
                batch["class_confidence"], batch["mask_quality"], batch["known_distances"],
                batch["class_delta"], batch["same_class_delta"],
            )
        else:
            batch["b"] = scores["b"][start:end].to(device)
            outputs = gate(
                batch["a"], batch["b"], batch["class_confidence"],
                batch["mask_quality"], batch["known_distances"],
            )
        decisions = gate.decide(
            outputs, tau_v, known_distances=batch["known_distances"]
        )
        outputs["unknown_ranking"] = outputs["V"] * outputs["U"]
        for name in ["V", "U", "unknown_ranking", "conformal_p", "accepted"]:
            collected[name].append(outputs[name].cpu())
        for name in ["decision", "known_class"]:
            collected[name].append(decisions[name].cpu())
    return {name: torch.cat(values) for name, values in collected.items()}


def validate_score_provenance(gate, checkpoint, metadata):
    if gate.gate_type != "vccg_bridge_v2":
        return
    if metadata.get("score_schema") != "vccg_bridge_v2":
        raise ValueError("Bridge gate and evaluation score schema differ")
    sources = checkpoint.get("calibration", {}).get("score_sources") or []
    if len(sources) != 1:
        raise ValueError("Strict evaluation requires one audited calibration source")
    audit = sources[0].get("audit") or {}
    if metadata.get("model_sha256") != audit.get("region_model_sha256"):
        raise ValueError("Evaluation and calibration use different RegionDPDL weights")
    if metadata.get("bridge_model_sha256") != audit.get("bridge_model_sha256"):
        raise ValueError("Evaluation and calibration use different BB-v2 references/weights")


def subset_payload(payload, selected):
    indices = torch.nonzero(selected).flatten()
    result = {}
    for name, value in payload.items():
        if name == "metadata":
            result[name] = value
        elif torch.is_tensor(value):
            result[name] = value[indices]
        elif isinstance(value, list) and len(value) == len(selected):
            result[name] = [value[index] for index in indices.tolist()]
        else:
            result[name] = value
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    gate, checkpoint = load_vccg_gate(args.gate_model, device)
    payload = torch.load(args.scores, map_location="cpu", weights_only=False)
    legacy_b_provenance = {"adapter": "not_applicable"}
    if gate.gate_type == "vccg":
        payload, legacy_b_provenance = materialize_legacy_b(payload)
    required = [
        "a", "class_confidence", "mask_quality", "known_distances",
        "known_class_id", "unknown", "valid", "class_id", "parent_id", "file_name",
    ]
    required.append("b" if gate.gate_type == "vccg" else "b_endpoint")
    if gate.gate_type == "vccg_bridge_v2":
        required.extend(["b_delta", "class_delta", "same_class_delta"])
    missing = [name for name in required if name not in payload]
    if missing:
        raise SystemExit(f"Score cache is missing required VCCG fields: {missing}")
    validate_score_provenance(gate, checkpoint, payload.get("metadata") or {})
    original_count = len(payload["valid"])
    excluded = int((payload["class_id"] >= 5).sum()) if args.exclude_target_ood else 0
    if args.exclude_target_ood:
        payload = subset_payload(payload, payload["class_id"] < 5)
    count = len(payload["valid"])
    if count < 1:
        raise SystemExit("No evaluation regions remain after the declared filtering")
    if any(len(payload[name]) != count for name in required):
        raise SystemExit("Inconsistent VCCG score-cache lengths")
    if payload["known_distances"].shape != (count, gate.conformal.num_classes):
        raise SystemExit("Score and gate known-class counts differ")
    for name in ("valid", "unknown"):
        if not bool(((payload[name] == 0) | (payload[name] == 1)).all()):
            raise SystemExit(f"Nonbinary {name} labels")
    if bool(((payload["valid"] == 0) & (payload["class_id"] != -1)).any()) or bool(
        ((payload["unknown"] == 1) & (payload["valid"] != 1)).any()
    ):
        raise SystemExit("Invalid background/unknown labels in evaluation scores")
    predictions = predict_scores(
        gate, payload, float(checkpoint["thresholds"]["tau_v"]), device, args.batch_size,
    )
    valid = payload["valid"].long()
    unknown = payload["unknown"].long()
    valid_defect = valid == 1
    metadata = payload.get("metadata") or {}
    metrics = {
        "gate_type": gate.gate_type,
        "score_schema": gate.gate_type,
        "feature_set": gate.validity.feature_set,
        "input_feature_names": list(gate.validity.input_feature_names),
        "legacy_b_adapter": legacy_b_provenance,
        "gate_model": str(args.gate_model.resolve()),
        "gate_model_sha256": file_record(args.gate_model)["sha256"],
        "scores": str(args.scores.resolve()),
        "tau_v": float(checkpoint["thresholds"]["tau_v"]),
        "alpha": gate.conformal.alpha,
        "nonconformity": getattr(gate, "nonconformity", "known_distances"),
        "class_selection": "nearest accepted RegionDPDL endpoint prototype",
        "validity": binary_metrics(predictions["V"], valid),
        "unknown_among_valid": binary_metrics(
            predictions["U"][valid_defect], unknown[valid_defect]
        ),
        "unknown_validity_ranking_among_valid": binary_metrics(
            predictions["unknown_ranking"][valid_defect], unknown[valid_defect]
        ),
        "three_way": three_way_metrics(
            predictions["decision"], predictions["known_class"], valid, unknown,
            payload["known_class_id"], payload["class_id"], metadata.get("known_original_ids"),
        ),
        "mean_accepted_class_count": float(predictions["accepted"].sum(dim=1).float().mean()),
        "original_region_count": original_count,
        "excluded_target_ood_regions": excluded,
        "parent_count": len(set(payload["parent_id"])),
        "fit_performed": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_score_cache(
        args.output / "predictions.pt",
        {**{name: payload[name] for name in [
            "known_class_id", "unknown", "valid", "class_id", "query_id", "image_id"
        ] if name in payload}, **predictions,
         "parent_id": payload["parent_id"], "file_name": payload["file_name"]},
        {"gate_model": metrics["gate_model"], "scores": metrics["scores"],
         "evaluation_only": True, "excluded_target_ood_regions": excluded},
    )
    atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "evaluation_provenance.json", {
        "status": "completed",
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        "gate_input": file_record(args.gate_model), "score_input": file_record(args.scores),
        "source_files": source_records(CODE_FILES), "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "fit_performed": False, "regions": count,
    })
    write_artifact_hashes(args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    main()
