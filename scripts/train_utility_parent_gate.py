#!/usr/bin/env python3
"""Parent-disjoint LOCO utility training; target OOD data is never read."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
import zlib

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fit_vccg_conformal import audit_bridge_calibration
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.reproducibility import (
    atomic_json, environment_record, file_record, sha256, source_records, write_artifact_hashes,
)
from mask_dpdl.utility_gate import (
    INPUT_FEATURE_NAMES, OpenSetUtilityHead, UtilityGate, fit_feature_calibration,
    load_utility_gate, operating_metrics, retention_threshold, utility_features,
)
from train_utility_gate import balanced_indices, load_fold_features


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration-scores", type=Path, required=True)
    parser.add_argument("--validity-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--known-retention", type=float, default=0.95)
    parser.add_argument("--evaluation-batch-size", type=int, default=65536)
    parser.add_argument("--blend-weights", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261102)
    return parser.parse_args()


def parent_group(parent_id):
    """Stable across processes and score folds, unlike Python's randomized hash."""
    return zlib.crc32(str(parent_id).encode("utf-8")) % 5


def add_parent_groups(data, paths):
    groups, predicted_classes = [], []
    membership = {}
    for fold, path in enumerate(paths):
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        indices = torch.nonzero(payload["valid"].long() == 1).squeeze(1)
        if len(indices) != int((data["fold"] == fold).sum()):
            raise ValueError("Parent and feature fold sizes differ")
        groups.append(torch.tensor([
            parent_group(payload["parent_id"][int(index)]) for index in indices
        ], dtype=torch.long))
        calibration = fit_feature_calibration(payload)
        _, p_values = utility_features(payload, calibration, indices)
        local = p_values["known_distances"].argmax(dim=1)
        original = torch.tensor(payload["metadata"]["known_original_ids"], dtype=torch.long)
        predicted_classes.append(original[local])
        for value in torch.unique(groups[-1]):
            membership.setdefault(int(value), set()).add(fold)
    data["parent_group"] = torch.cat(groups)
    data["predicted_class"] = torch.cat(predicted_classes)
    if len(data["parent_group"]) != len(data["fold"]):
        raise ValueError("Parent group alignment failed")
    if set(membership) != set(range(5)) or any(folds != set(range(5)) for folds in membership.values()):
        raise ValueError("Every parent group must be auditable across all five LOCO score folds")
    return {
        "group_count": len(membership),
        "group_sizes": {str(group): int((data["parent_group"] == group).sum()) for group in range(5)},
        "hash": "zlib.crc32(parent_id.encode('utf-8')) % 5",
        "groups_present_in_every_score_fold": True,
    }


def make_pools(data_np, excluded_group=None):
    training = np.ones(len(data_np["unknown"]), dtype=bool)
    if excluded_group is not None:
        training &= data_np["parent_group"] != excluded_group
    known, unknown = {}, {}
    for class_id in range(5):
        known_rows = training & (data_np["unknown"] == 0) & (data_np["class_id"] == class_id)
        unknown_rows = training & (data_np["unknown"] == 1) & (data_np["class_id"] == class_id)
        if known_rows.any():
            known[class_id] = np.flatnonzero(known_rows)
        if unknown_rows.any():
            unknown[class_id] = np.flatnonzero(unknown_rows)
    if len(known) != 5 or len(unknown) != 5:
        raise ValueError("Parent training requires all five original known/unknown class pools")
    return known, unknown


def normalization(data, data_np, device, excluded_group=None):
    selected = data_np["unknown"] == 0
    if excluded_group is not None:
        selected &= data_np["parent_group"] != excluded_group
    indices = torch.nonzero(torch.from_numpy(selected)).squeeze(1).to(device)
    values = data["features"].index_select(0, indices)
    center = values.mean(dim=0)
    scale = values.std(dim=0, unbiased=False).clamp_min(1e-3)
    del values, indices
    return center, scale


def train_epoch(head, data, known_pools, unknown_pools, center, scale, optimizer, args, rng):
    head.train()
    running = 0.0
    for _ in range(args.steps_per_epoch):
        unknown_count = args.batch_size // 2
        selected = np.concatenate([
            balanced_indices(unknown_pools, unknown_count, rng),
            balanced_indices(known_pools, args.batch_size - unknown_count, rng),
        ])
        selected = selected[rng.permutation(len(selected))]
        indices = torch.as_tensor(selected, dtype=torch.long, device=center.device)
        target = data["unknown"].index_select(0, indices).float()
        values = data["features"].index_select(0, indices)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            head((values - center) / scale), target
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite utility loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
    return running / args.steps_per_epoch


@torch.no_grad()
def predict_logits(head, features, indices, center, scale, batch_size):
    head.eval()
    result = []
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        values = features.index_select(0, selected)
        result.append(head((values - center) / scale).cpu())
    return torch.cat(result)


def thresholds_by_predicted_class(scores, predicted, retention):
    fallback = retention_threshold(scores, retention)
    result = []
    for class_id in range(5):
        selected = scores[predicted == class_id]
        result.append(retention_threshold(selected, retention) if len(selected) >= 20 else fallback)
    return result


def evaluate_scores(scores, unknown, classes, predicted, retention):
    global_tau = retention_threshold(scores[unknown == 0], retention)
    class_tau = thresholds_by_predicted_class(scores[unknown == 0], predicted[unknown == 0], retention)
    reports = {}
    ranking = binary_metrics(scores, unknown)
    for policy in ("global", "predicted_class"):
        tau = torch.full_like(scores, global_tau) if policy == "global" else torch.tensor(class_tau)[predicted]
        operating = {
            "known_acceptance": float((scores[unknown == 0] < tau[unknown == 0]).float().mean()),
            "unknown_rejection": float((scores[unknown == 1] >= tau[unknown == 1]).float().mean()),
            "known_count": int((unknown == 0).sum()), "unknown_count": int((unknown == 1).sum()),
        }
        per_class = {}
        for class_id in range(5):
            known = (unknown == 0) & (classes == class_id)
            novel = (unknown == 1) & (classes == class_id)
            per_class[str(class_id)] = {
                "known_count": int(known.sum()), "unknown_count": int(novel.sum()),
                "known_acceptance": float((scores[known] < tau[known]).float().mean()) if known.any() else None,
                "unknown_rejection": float((scores[novel] >= tau[novel]).float().mean()) if novel.any() else None,
            }
        rejections = [row["unknown_rejection"] for row in per_class.values() if row["unknown_rejection"] is not None]
        acceptances = [row["known_acceptance"] for row in per_class.values() if row["known_acceptance"] is not None]
        macro_rejection = float(np.mean(rejections))
        selection = (
            0.75 * macro_rejection + 0.25 * min(rejections) + 0.02 * ranking["auroc"]
            - 0.25 * float(np.mean(np.abs(np.array(acceptances) - retention)))
        )
        reports[policy] = {
            "tau_u": global_tau if policy == "global" else None,
            "tau_u_by_class": class_tau if policy == "predicted_class" else None,
            "operating": operating, "per_original_class": per_class,
            "macro_unknown_rejection": macro_rejection,
            "minimum_class_unknown_rejection": min(rejections),
            "macro_class_known_acceptance": float(np.mean(acceptances)),
            "ranking": ranking, "selection_score": float(selection),
        }
    return reports


def calibration_features(payload):
    audit = audit_bridge_calibration(payload, payload["metadata"], "val")
    calibration = fit_feature_calibration(payload)
    indices = torch.nonzero(payload["valid"].long() == 1).squeeze(1)
    features, p_values = utility_features(payload, calibration, indices)
    if bool(payload["unknown"][indices].long().any()):
        raise ValueError("Final calibration must contain known valid regions only")
    return calibration, indices, features, p_values, audit


def main():
    args = parse_args()
    if len(args.scores) != 5 or args.epochs < 1 or args.steps_per_epoch < 1:
        raise SystemExit("Five folds, positive epochs and steps are required")
    if args.batch_size < 2 or args.batch_size % 2 or not 0 < args.known_retention < 1:
        raise SystemExit("Batch size must be positive/even and known retention in (0,1)")
    if not args.blend_weights or any(not 0 <= weight <= 1 for weight in args.blend_weights):
        raise SystemExit("Blend weights must be in [0,1]")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Refusing to overwrite a nonempty output")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "status.json", {"status": "running"})
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("The full utility experiment requires --device cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    cpu_data, fold_metadata = load_fold_features(args.scores)
    parent_report = add_parent_groups(cpu_data, args.scores)
    data_np = {name: cpu_data[name].numpy() for name in ("unknown", "class_id", "fold", "parent_group")}
    data = {"features": cpu_data["features"].to(device), "unknown": cpu_data["unknown"].to(device)}
    print(json.dumps({"stage": "parent_groups", **parent_report}), flush=True)
    fold_reports, baseline_reports = [], []
    oof = torch.full((len(cpu_data["unknown"]),), float("nan"))
    for group in range(5):
        torch.manual_seed(args.seed + group * 1009)
        known_pools, unknown_pools = make_pools(data_np, group)
        center, scale = normalization(data, data_np, device, group)
        head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), args.hidden_dim).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        rng = np.random.default_rng(args.seed + group * 1009)
        selected_rows = cpu_data["parent_group"] == group
        validation_indices = torch.nonzero(selected_rows).squeeze(1).to(device)
        validation_unknown = cpu_data["unknown"][selected_rows]
        validation_classes = cpu_data["class_id"][selected_rows]
        validation_predicted = cpu_data["predicted_class"][selected_rows]
        baseline = cpu_data["baseline_u"][selected_rows]
        baseline_policies = evaluate_scores(
            baseline, validation_unknown, validation_classes, validation_predicted, args.known_retention
        )
        baseline_policy = max(baseline_policies, key=lambda key: baseline_policies[key]["selection_score"])
        baseline_reports.append({"parent_group": group, "threshold_policy": baseline_policy,
                                 **baseline_policies[baseline_policy]})
        stride = max(1, len(validation_unknown) // 100000)
        selection_indices = torch.arange(0, len(validation_unknown), stride)
        selection_values = (
            validation_unknown[selection_indices], validation_classes[selection_indices],
            validation_predicted[selection_indices],
        )
        best = {"selection_score": -float("inf")}
        for epoch in range(args.epochs):
            loss = train_epoch(head, data, known_pools, unknown_pools, center, scale, optimizer, args, rng)
            scheduler.step()
            learned = predict_logits(
                head, data["features"], validation_indices, center, scale, args.evaluation_batch_size
            ).sigmoid()
            for weight in args.blend_weights:
                scores = (1 - weight) * baseline + weight * learned
                policies = evaluate_scores(
                    scores[selection_indices], *selection_values, args.known_retention
                )
                for policy, report in policies.items():
                    candidate = {
                        "epoch": epoch + 1, "loss": loss, "blend_weight": weight,
                        "threshold_policy": policy, "selection_evaluation_count": len(selection_indices),
                        **report,
                    }
                    if candidate["selection_score"] > best["selection_score"]:
                        best = {**candidate, "oof_scores": scores.clone()}
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(json.dumps({
                    "stage": "cv", "parent_group": group, "epoch": epoch + 1, "loss": loss,
                    "best": {key: value for key, value in best.items() if key != "oof_scores"},
                }), flush=True)
        selected_policy = best["threshold_policy"]
        full_report = evaluate_scores(
            best["oof_scores"], validation_unknown, validation_classes, validation_predicted,
            args.known_retention,
        )[selected_policy]
        best.update(full_report)
        best["report_evaluation_count"] = len(validation_unknown)
        oof[selected_rows] = best.pop("oof_scores")
        fold_reports.append({"validation_parent_group": group, "best": best})
        atomic_json(args.output / "status.json", {
            "status": "running", "completed_parent_folds": group + 1, "current_fold_best": best,
        })
    if not bool(torch.isfinite(oof).all()):
        raise RuntimeError("Incomplete parent-disjoint predictions")
    final_epochs = max(1, int(statistics.median(report["best"]["epoch"] for report in fold_reports)))
    final_blend = float(statistics.median(report["best"]["blend_weight"] for report in fold_reports))
    from collections import Counter
    policy_counts = Counter(report["best"]["threshold_policy"] for report in fold_reports)
    threshold_policy = "global" if policy_counts["global"] >= policy_counts["predicted_class"] else "predicted_class"
    torch.manual_seed(args.seed + 7919)
    center, scale = normalization(data, data_np, device)
    known_pools, unknown_pools = make_pools(data_np)
    final_head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(final_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=final_epochs)
    rng = np.random.default_rng(args.seed + 7919)
    for epoch in range(final_epochs):
        loss = train_epoch(final_head, data, known_pools, unknown_pools, center, scale, optimizer, args, rng)
        scheduler.step()
        print(json.dumps({"stage": "final_train", "epoch": epoch + 1, "loss": loss}), flush=True)
    calibration_payload = torch.load(args.calibration_scores, map_location="cpu", weights_only=False, mmap=True)
    calibration, calibration_indices, features, p_values, audit = calibration_features(calibration_payload)
    calibration_classes = calibration_payload["class_id"][calibration_indices].long()
    predicted = p_values["known_distances"].argmax(dim=1)
    baseline = 1 - p_values["known_distances"].max(dim=1).values
    all_indices = torch.arange(len(features), device=device)
    learned = predict_logits(
        final_head, features.to(device), all_indices, center, scale, args.evaluation_batch_size
    ).sigmoid()
    calibration_scores = (1 - final_blend) * baseline + final_blend * learned
    global_tau = retention_threshold(calibration_scores, args.known_retention)
    class_tau = thresholds_by_predicted_class(calibration_scores, predicted, args.known_retention)
    tau = torch.full_like(calibration_scores, global_tau) if threshold_policy == "global" else torch.tensor(class_tau)[predicted]
    per_class, per_predicted = {}, {}
    for class_id in range(5):
        selected = calibration_classes == class_id
        per_class[str(class_id)] = {
            "count": int(selected.sum()), "acceptance": float((calibration_scores[selected] < tau[selected]).float().mean()),
        }
        selected = predicted == class_id
        per_predicted[str(class_id)] = {
            "count": int(selected.sum()),
            "acceptance": float((calibration_scores[selected] < tau[selected]).float().mean()) if selected.any() else None,
        }
    calibration_operating = {
        "tau_u": global_tau if threshold_policy == "global" else None,
        "tau_u_by_class": class_tau if threshold_policy == "predicted_class" else None,
        "known_acceptance": float((calibration_scores < tau).float().mean()),
        "unknown_rejection": None, "known_count": len(calibration_scores), "unknown_count": 0,
    }
    validity_checkpoint = torch.load(args.validity_model, map_location="cpu", weights_only=False)
    gate = UtilityGate(
        num_classes=5, hidden_dimension=args.hidden_dim,
        validity_hidden_dimension=validity_checkpoint["gate_config"]["hidden_dimension"],
        validity_feature_set=validity_checkpoint["gate_config"].get("feature_set", "full"),
    )
    gate.load_validity(validity_checkpoint)
    gate.unknown_head.load_state_dict(final_head.state_dict())
    gate.feature_center.copy_(center.cpu())
    gate.feature_scale.copy_(scale.cpu())
    gate.feature_calibration = calibration
    gate.blend_weight = final_blend
    gate.tau_u = global_tau
    gate.tau_u_by_class = class_tau if threshold_policy == "predicted_class" else None
    checkpoint = {
        "gate_type": gate.gate_type,
        "gate_config": {
            "num_classes": 5, "hidden_dimension": args.hidden_dim,
            "validity_hidden_dimension": validity_checkpoint["gate_config"]["hidden_dimension"],
            "validity_feature_set": validity_checkpoint["gate_config"].get("feature_set", "full"),
        },
        "model": gate.state_dict(), "feature_calibration": calibration,
        "input_feature_names": list(INPUT_FEATURE_NAMES),
        "thresholds": {
            "tau_v": gate.tau_v, "tau_u": global_tau, "tau_u_by_class": gate.tau_u_by_class,
            "threshold_policy": threshold_policy, "known_retention": args.known_retention,
        },
        "blend_weight": final_blend,
        "blend_formula": "(1-w)*(1-max(known_distance_p))+w*sigmoid(learned_logit)",
        "calibration": {
            "known_retention": args.known_retention, "threshold_policy": threshold_policy,
            "operating": calibration_operating, "per_original_class": per_class,
            "per_predicted_class": per_predicted,
            "score_sources": [{
                "scores": str(args.calibration_scores.resolve()),
                "selected_known_regions": len(calibration_scores), "audit": audit,
            }],
            "target_ood_used": False, "ood_dev_used": False, "ood_final_used": False,
        },
        "validity_model": str(args.validity_model.resolve()),
        "validity_model_sha256": sha256(args.validity_model),
        "score_files": [str(path.resolve()) for path in args.scores],
        "training_args": {
            key: str(value) if isinstance(value, Path) else
            [str(item) for item in value] if isinstance(value, list) else value
            for key, value in vars(args).items()
        },
    }
    temporary = args.output / "gate.pt.tmp"
    torch.save(checkpoint, temporary)
    os.replace(temporary, args.output / "gate.pt")
    macro_cv = {
        "known_acceptance": float(np.mean([report["best"]["operating"]["known_acceptance"] for report in fold_reports])),
        "unknown_rejection": float(np.mean([report["best"]["macro_unknown_rejection"] for report in fold_reports])),
        "minimum_class_unknown_rejection": float(min(report["best"]["minimum_class_unknown_rejection"] for report in fold_reports)),
        "baseline_unknown_rejection": float(np.mean([report["macro_unknown_rejection"] for report in baseline_reports])),
        "baseline_minimum_class_unknown_rejection": float(min(report["minimum_class_unknown_rejection"] for report in baseline_reports)),
        "note": "Parent-disjoint internal model-selection results; not unseen-class or target-OOD validation.",
    }
    metrics = {
        "gate_type": gate.gate_type, "input_feature_names": list(INPUT_FEATURE_NAMES),
        "validation_protocol": (
            "Five deterministic parent-disjoint folds over LOCO pseudo-unknown regions. "
            "All original classes occur in training and validation. This is not unseen-class validation. "
            "Final threshold uses known-only parent-disjoint B0 val; target OOD is never read."
        ),
        "parent_groups": parent_report, "folds": fold_metadata, "cv": fold_reports,
        "baseline_cv": baseline_reports, "macro_cv": macro_cv,
        "model_selection_oof_ranking": binary_metrics(oof, cpu_data["unknown"]),
        "final_epochs": final_epochs, "blend_weight": final_blend, "threshold_policy": threshold_policy,
        "calibration": checkpoint["calibration"], "validity_model_sha256": checkpoint["validity_model_sha256"],
        "target_ood_used": False, "ood_dev_used": False, "ood_final_used": False,
        "elapsed_seconds": time.monotonic() - started,
        "cuda_peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
    atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "training_provenance.json", {
        "status": "completed", "args": checkpoint["training_args"],
        "score_inputs": [file_record(path) for path in args.scores],
        "calibration_input": file_record(args.calibration_scores),
        "validity_input": file_record(args.validity_model),
        "source_files": source_records([
            HERE / "train_utility_parent_gate.py", HERE / "train_utility_gate.py",
            ROOT / "mask_dpdl/utility_gate.py", ROOT / "mask_dpdl/vccg.py", ROOT / "mask_dpdl/metrics.py",
        ]),
        "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "final_epochs": final_epochs, "blend_weight": final_blend,
        "threshold_policy": threshold_policy, "tau_u": global_tau,
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "gate": str(args.output / "gate.pt"),
        "macro_cv": macro_cv, "calibration": calibration_operating,
        "per_class_calibration": per_class, "final_epochs": final_epochs,
        "blend_weight": final_blend, "elapsed_seconds": metrics["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
