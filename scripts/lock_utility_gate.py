#!/usr/bin/env python3
"""Lock a utility gate using a known-only per-class retention safeguard."""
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
    atomic_json, environment_record, file_record, source_records, write_artifact_hashes,
)
from mask_dpdl.utility_gate import load_utility_gate, retention_threshold
from train_utility_parent_gate import calibration_features, thresholds_by_predicted_class


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--calibration-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--known-retention", type=float, default=0.95)
    parser.add_argument("--minimum-original-class-retention", type=float, default=0.90)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def acceptance_report(scores, threshold, true_classes, predicted_classes):
    per_original, per_predicted = {}, {}
    for class_id in range(5):
        selected = true_classes == class_id
        per_original[str(class_id)] = {
            "count": int(selected.sum()),
            "acceptance": float((scores[selected] < threshold[selected]).float().mean()),
        }
        selected = predicted_classes == class_id
        per_predicted[str(class_id)] = {
            "count": int(selected.sum()),
            "acceptance": float((scores[selected] < threshold[selected]).float().mean()),
        }
    return {
        "known_acceptance": float((scores < threshold).float().mean()),
        "unknown_rejection": None, "known_count": len(scores), "unknown_count": 0,
        "per_original_class": per_original, "per_predicted_class": per_predicted,
    }


@torch.no_grad()
def main():
    args = parse_args()
    if not 0 < args.minimum_original_class_retention <= args.known_retention < 1:
        raise SystemExit("Require 0 < minimum class retention <= known retention < 1")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Refusing to overwrite a nonempty output")
    gate, checkpoint = load_utility_gate(args.candidate, args.device)
    source_audit = checkpoint["calibration"]["score_sources"][0]["audit"]
    payload = torch.load(args.calibration_scores, map_location="cpu", weights_only=False, mmap=True)
    calibration, indices, _, _, audit = calibration_features(payload)
    if audit["region_model_sha256"] != source_audit["region_model_sha256"] or \
            audit["bridge_model_sha256"] != source_audit["bridge_model_sha256"]:
        raise ValueError("Candidate and final calibration model references differ")
    outputs = gate(payload, indices)
    scores = outputs["U"].detach().cpu()
    predicted = outputs["conformal_p"].argmax(dim=1).cpu()
    true_classes = payload["class_id"][indices].long()
    if bool((true_classes < 0).any()) or bool((true_classes >= gate.num_classes).any()):
        raise ValueError("Final threshold calibration must use known original classes")
    global_tau = retention_threshold(scores, args.known_retention)
    class_tau = thresholds_by_predicted_class(scores, predicted, args.known_retention)
    global_threshold = torch.full_like(scores, global_tau)
    class_threshold = torch.tensor(class_tau)[predicted]
    global_report = acceptance_report(scores, global_threshold, true_classes, predicted)
    class_report = acceptance_report(scores, class_threshold, true_classes, predicted)
    global_minimum = min(row["acceptance"] for row in global_report["per_original_class"].values())
    class_minimum = min(row["acceptance"] for row in class_report["per_original_class"].values())
    policy = "global" if global_minimum >= args.minimum_original_class_retention else "predicted_class"
    if policy == "global":
        selected_report, selected_tau = global_report, global_threshold
        gate.tau_u_by_class = None
    else:
        selected_report, selected_tau = class_report, class_threshold
        gate.tau_u_by_class = class_tau
    if policy == "predicted_class" and class_minimum < args.minimum_original_class_retention:
        raise RuntimeError("Neither threshold policy satisfies the known-class retention safeguard")
    gate.tau_u = global_tau
    checkpoint["model"] = gate.state_dict()
    checkpoint["thresholds"].update({
        "tau_u": global_tau, "tau_u_by_class": gate.tau_u_by_class,
        "threshold_policy": policy, "known_retention": args.known_retention,
    })
    checkpoint["calibration"].update({
        "known_retention": args.known_retention, "threshold_policy": policy,
        "operating": {
            "tau_u": global_tau if policy == "global" else None,
            "tau_u_by_class": class_tau if policy == "predicted_class" else None,
            **{key: selected_report[key] for key in (
                "known_acceptance", "unknown_rejection", "known_count", "unknown_count"
            )},
        },
        "per_original_class": selected_report["per_original_class"],
        "per_predicted_class": selected_report["per_predicted_class"],
        "minimum_original_class_retention_required": args.minimum_original_class_retention,
        "global_threshold_assessment": global_report,
        "predicted_class_threshold_assessment": class_report,
        "policy_reason": (
            "Use predicted-class thresholds when the global threshold falls below the "
            "known-only per-original-class retention safeguard. No target OOD is read."
        ),
        "candidate_gate": str(args.candidate.resolve()),
        "candidate_gate_sha256": file_record(args.candidate)["sha256"],
        "score_sources": [{
            "scores": str(args.calibration_scores.resolve()),
            "selected_known_regions": len(scores), "audit": audit,
        }],
        "target_ood_used": False, "ood_dev_used": False, "ood_final_used": False,
    })
    nearest = payload["known_distances"][indices].argmin(dim=1)
    checkpoint["calibration"]["known_class_selection"] = {
        "rule": "nearest RegionDPDL endpoint prototype",
        "known_calibration_accuracy": float((nearest == true_classes).float().mean()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / "gate.pt.tmp"
    torch.save(checkpoint, temporary)
    os.replace(temporary, args.output / "gate.pt")
    candidate_metrics_path = args.candidate.parent / "metrics.json"
    candidate_metrics = json.loads(candidate_metrics_path.read_text()) if candidate_metrics_path.exists() else {}
    metrics = {
        **candidate_metrics, "candidate_threshold_policy": candidate_metrics.get("threshold_policy"),
        "threshold_policy": policy, "calibration": checkpoint["calibration"],
        "candidate_gate": checkpoint["calibration"]["candidate_gate"],
        "candidate_gate_sha256": checkpoint["calibration"]["candidate_gate_sha256"],
        "learned_weights_changed": False, "feature_calibration_changed": False,
        "target_ood_used": False, "ood_dev_used": False, "ood_final_used": False,
    }
    atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "locking_provenance.json", {
        "status": "completed", "args": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "candidate_input": file_record(args.candidate),
        "calibration_input": file_record(args.calibration_scores),
        "source_files": source_records([
            HERE / "lock_utility_gate.py", HERE / "train_utility_parent_gate.py",
            ROOT / "mask_dpdl/utility_gate.py", ROOT / "mask_dpdl/vccg.py",
        ]),
        "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "threshold_policy": policy,
        "known_acceptance": selected_report["known_acceptance"],
        "minimum_original_class_acceptance": min(
            row["acceptance"] for row in selected_report["per_original_class"].values()
        ),
        "target_ood_used": False, "ood_dev_used": False, "ood_final_used": False,
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "gate": str(args.output / "gate.pt"),
        "threshold_policy": policy, "global_minimum_acceptance": global_minimum,
        "predicted_class_minimum_acceptance": class_minimum,
        "calibration": selected_report,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
