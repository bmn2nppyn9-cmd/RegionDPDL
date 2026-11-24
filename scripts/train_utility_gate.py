#!/usr/bin/env python3
"""Train and calibrate utility_v1 using only LOCO folds and known validation data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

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
    operating_metrics, retention_threshold, utility_features,
)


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
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261102)
    return parser.parse_args()


def validate_fold(payload, expected_holdout, model_ids):
    metadata = payload.get("metadata") or {}
    required = {
        "score_schema", "model", "model_sha256", "bridge_model", "bridge_model_sha256",
        "cache", "cache_manifest_sha256", "reference", "known_original_ids",
        "holdout_original_id",
    }
    if not required <= set(metadata) or metadata["score_schema"] != "vccg_bridge_v2":
        raise ValueError("Incomplete bridge score provenance")
    if int(metadata["holdout_original_id"]) != expected_holdout:
        raise ValueError("Fold files must be ordered by holdout 0..4")
    expected_known = [value for value in range(5) if value != expected_holdout]
    if metadata["known_original_ids"] != expected_known:
        raise ValueError("Invalid LOCO known-class mapping")
    if metadata["model_sha256"] in model_ids:
        raise ValueError("LOCO folds must use distinct RegionDPDL weights")
    model_ids.add(metadata["model_sha256"])
    class_id = payload["class_id"].long()
    unknown = payload["unknown"].long()
    valid = payload["valid"].long()
    if bool((class_id >= 5).any()):
        raise ValueError("Target OOD classes are forbidden in utility training")
    expected_unknown = (class_id == expected_holdout).long()
    if not torch.equal(unknown, expected_unknown):
        raise ValueError("Unknown labels do not exactly match the LOCO holdout")
    if bool(((valid == 0) & ((class_id != -1) | (unknown != 0))).any()) or bool(
        ((valid == 1) & (class_id < 0)).any()
    ):
        raise ValueError("Invalid validity/class labels")
    known = payload["known_class_id"].long()
    expected = torch.full_like(class_id, -2)
    for local, original in enumerate(expected_known):
        expected[class_id == original] = local
    expected[class_id == -1] = -1
    if not torch.equal(known, expected):
        raise ValueError("Inconsistent known_class_id mapping")
    return {
        "holdout_original_id": expected_holdout,
        "known_original_ids": expected_known,
        "model": metadata["model"], "model_sha256": metadata["model_sha256"],
        "bridge_model_sha256": metadata["bridge_model_sha256"],
        "cache": metadata["cache"], "regions": len(valid),
    }


def load_fold_features(paths):
    features, unknowns, classes, folds, baselines = [], [], [], [], []
    fold_metadata = []
    model_ids = set()
    for fold, path in enumerate(paths):
        started = time.monotonic()
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        fold_metadata.append(validate_fold(payload, fold, model_ids))
        calibration = fit_feature_calibration(payload)
        valid_indices = torch.nonzero(payload["valid"].long() == 1).squeeze(1)
        block, p_values = utility_features(payload, calibration, valid_indices)
        features.append(block)
        unknowns.append(payload["unknown"][valid_indices].long())
        classes.append(payload["class_id"][valid_indices].long())
        folds.append(torch.full((len(valid_indices),), fold, dtype=torch.long))
        baselines.append(1.0 - p_values["known_distances"].max(dim=1).values)
        fold_metadata[-1].update({
            "valid_regions": len(valid_indices),
            "known_regions": int((unknowns[-1] == 0).sum()),
            "unknown_regions": int((unknowns[-1] == 1).sum()),
            "feature_seconds": time.monotonic() - started,
        })
        print(json.dumps({"stage": "features", **fold_metadata[-1]}), flush=True)
    return {
        "features": torch.cat(features), "unknown": torch.cat(unknowns),
        "class_id": torch.cat(classes), "fold": torch.cat(folds),
        "baseline_u": torch.cat(baselines),
    }, fold_metadata


def balanced_indices(pools, count, rng):
    classes = sorted(pools)
    chosen = rng.integers(0, len(classes), size=count)
    result = np.empty(count, dtype=np.int64)
    for position, class_id in enumerate(classes):
        locations = np.flatnonzero(chosen == position)
        pool = pools[class_id]
        result[locations] = pool[rng.integers(0, len(pool), size=len(locations))]
    return result


def make_pools(data_np, excluded_fold=None):
    training = np.ones(len(data_np["unknown"]), dtype=bool)
    if excluded_fold is not None:
        training &= (data_np["fold"] == excluded_fold) | (
            data_np["class_id"] != excluded_fold
        )
        training &= data_np["fold"] != excluded_fold
    known, unknown = {}, {}
    for class_id in range(5):
        if class_id == excluded_fold:
            continue
        known_rows = training & (data_np["unknown"] == 0) & (data_np["class_id"] == class_id)
        unknown_rows = training & (data_np["unknown"] == 1) & (data_np["class_id"] == class_id)
        if known_rows.any():
            known[class_id] = np.flatnonzero(known_rows)
        if unknown_rows.any():
            unknown[class_id] = np.flatnonzero(unknown_rows)
    if not known or not unknown:
        raise ValueError("Both known and unknown training pools are required")
    return known, unknown


@torch.no_grad()
def predict(head, features, indices, center, scale, batch_size):
    head.eval()
    output = []
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        values = features.index_select(0, selected)
        output.append(head((values - center) / scale).sigmoid().cpu())
    return torch.cat(output)


def fit_head(data, data_np, args, device, excluded_fold, epochs, seed):
    known_pools, unknown_pools = make_pools(data_np, excluded_fold)
    known_training = data_np["unknown"] == 0
    if excluded_fold is not None:
        known_training &= data_np["fold"] != excluded_fold
        known_training &= data_np["class_id"] != excluded_fold
    normalization_indices = torch.nonzero(torch.from_numpy(known_training)).squeeze(1).to(device)
    normalization_values = data["features"].index_select(0, normalization_indices)
    center = normalization_values.mean(dim=0)
    scale = normalization_values.std(dim=0, unbiased=False).clamp_min(1e-3)
    del normalization_values, normalization_indices
    head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        head.train()
        running = 0.0
        for _ in range(args.steps_per_epoch):
            unknown_count = args.batch_size // 2
            selected = np.concatenate([
                balanced_indices(unknown_pools, unknown_count, rng),
                balanced_indices(known_pools, args.batch_size - unknown_count, rng),
            ])
            selected = selected[rng.permutation(len(selected))]
            indices = torch.as_tensor(selected, dtype=torch.long, device=device)
            target = data["unknown"].index_select(0, indices).float()
            values = data["features"].index_select(0, indices)
            logits = head((values - center) / scale)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite utility loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(json.dumps({
                "stage": "train", "excluded_fold": excluded_fold,
                "epoch": epoch + 1, "epochs": epochs, "loss": running / args.steps_per_epoch,
            }), flush=True)
    return head, center, scale


def main():
    args = parse_args()
    if len(args.scores) != 5 or args.epochs < 1 or args.steps_per_epoch < 1:
        raise SystemExit("Five folds, positive epochs and steps are required")
    if args.batch_size < 2 or args.batch_size % 2 or not 0 < args.known_retention < 1:
        raise SystemExit("Batch size must be positive/even and known retention in (0,1)")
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
    data_np = {name: cpu_data[name].numpy() for name in ("unknown", "class_id", "fold")}
    data = {
        "features": cpu_data["features"].to(device),
        "unknown": cpu_data["unknown"].to(device),
    }
    oof = torch.full((len(cpu_data["unknown"]),), float("nan"))
    fold_reports = []
    for fold in range(5):
        torch.manual_seed(args.seed + fold * 1009)
        best = {"score": -float("inf"), "epoch": -1, "state": None}
        # Rebuild one epoch at a time so model selection uses only this held-out fold.
        known_pools, unknown_pools = make_pools(data_np, fold)
        known_training = (data_np["unknown"] == 0) & (data_np["fold"] != fold) & (
            data_np["class_id"] != fold
        )
        norm_indices = torch.nonzero(torch.from_numpy(known_training)).squeeze(1).to(device)
        norm_values = data["features"].index_select(0, norm_indices)
        center = norm_values.mean(dim=0)
        scale = norm_values.std(dim=0, unbiased=False).clamp_min(1e-3)
        del norm_indices, norm_values
        head = OpenSetUtilityHead(len(INPUT_FEATURE_NAMES), args.hidden_dim).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        rng = np.random.default_rng(args.seed + fold * 1009)
        validation_indices = torch.nonzero(cpu_data["fold"] == fold).squeeze(1).to(device)
        validation_unknown = cpu_data["unknown"][cpu_data["fold"] == fold]
        validation_baseline = cpu_data["baseline_u"][cpu_data["fold"] == fold]
        for epoch in range(args.epochs):
            head.train()
            running = 0.0
            for _ in range(args.steps_per_epoch):
                unknown_count = args.batch_size // 2
                selected = np.concatenate([
                    balanced_indices(unknown_pools, unknown_count, rng),
                    balanced_indices(known_pools, args.batch_size - unknown_count, rng),
                ])
                selected = selected[rng.permutation(len(selected))]
                indices = torch.as_tensor(selected, dtype=torch.long, device=device)
                target = data["unknown"].index_select(0, indices).float()
                values = data["features"].index_select(0, indices)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    head((values - center) / scale), target
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                running += float(loss.detach())
            scheduler.step()
            scores = predict(
                head, data["features"], validation_indices, center, scale,
                args.evaluation_batch_size,
            )
            tau_u = retention_threshold(scores[validation_unknown == 0], args.known_retention)
            operating = operating_metrics(scores, validation_unknown, tau_u)
            ranking = binary_metrics(scores, validation_unknown)
            selection = operating["unknown_rejection"] + 0.05 * ranking["auroc"]
            record = {
                "epoch": epoch + 1, "loss": running / args.steps_per_epoch,
                "operating": operating, "ranking": ranking,
            }
            if selection > best["score"]:
                best = {
                    "score": selection, "epoch": epoch,
                    "state": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
                    "record": record,
                }
            print(json.dumps({"stage": "cv", "fold": fold, **record}), flush=True)
        head.load_state_dict(best["state"])
        scores = predict(
            head, data["features"], validation_indices, center, scale, args.evaluation_batch_size
        )
        oof[cpu_data["fold"] == fold] = scores
        baseline_tau = retention_threshold(
            validation_baseline[validation_unknown == 0], args.known_retention
        )
        report = {
            "validation_fold": fold, "best_epoch": best["epoch"] + 1,
            "utility": best["record"], "center": center.cpu(), "scale": scale.cpu(),
            "baseline_known_distance_max_p": {
                "operating": operating_metrics(validation_baseline, validation_unknown, baseline_tau),
                "ranking": binary_metrics(validation_baseline, validation_unknown),
            },
        }
        fold_reports.append(report)
        atomic_json(args.output / "status.json", {
            "status": "running", "completed_cv_folds": fold + 1,
            "current_fold_best": best["record"],
        })
    if not bool(torch.isfinite(oof).all()):
        raise RuntimeError("Incomplete utility OOF predictions")
    final_epochs = max(1, int(statistics.median(report["best_epoch"] for report in fold_reports)))
    torch.manual_seed(args.seed + 7919)
    final_head, center, scale = fit_head(
        data, data_np, args, device, None, final_epochs, args.seed + 7919
    )
    calibration_payload = torch.load(
        args.calibration_scores, map_location="cpu", weights_only=False, mmap=True
    )
    audit = audit_bridge_calibration(
        calibration_payload, calibration_payload["metadata"], "val"
    )
    calibration = fit_feature_calibration(calibration_payload)
    calibration_indices = torch.nonzero(calibration_payload["valid"].long() == 1).squeeze(1)
    calibration_features, _ = utility_features(
        calibration_payload, calibration, calibration_indices
    )
    calibration_unknown = calibration_payload["unknown"][calibration_indices].long()
    if bool(calibration_unknown.any()):
        raise ValueError("Final utility threshold calibration must be known-only")
    final_head.eval()
    with torch.no_grad():
        calibration_scores = []
        for start in range(0, len(calibration_features), args.evaluation_batch_size):
            values = calibration_features[start:start + args.evaluation_batch_size].to(device)
            calibration_scores.append(final_head((values - center) / scale).sigmoid().cpu())
        calibration_scores = torch.cat(calibration_scores)
    tau_u = retention_threshold(calibration_scores, args.known_retention)
    calibration_operating = operating_metrics(
        calibration_scores, calibration_unknown, tau_u
    )
    calibration_classes = calibration_payload["class_id"][calibration_indices].long()
    per_class = {}
    for class_id in range(5):
        selected = calibration_classes == class_id
        per_class[str(class_id)] = {
            "count": int(selected.sum()),
            "acceptance": float((calibration_scores[selected] < tau_u).float().mean()),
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
    gate.tau_u = tau_u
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
            "tau_v": gate.tau_v, "tau_u": tau_u,
            "known_retention": args.known_retention,
        },
        "calibration": {
            "known_retention": args.known_retention,
            "operating": calibration_operating, "per_class": per_class,
            "score_sources": [{
                "scores": str(args.calibration_scores.resolve()),
                "selected_known_regions": len(calibration_scores),
                "audit": audit,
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
    public_folds = []
    for report in fold_reports:
        public_folds.append({key: value for key, value in report.items() if key not in {"center", "scale"}})
    metrics = {
        "gate_type": gate.gate_type, "input_feature_names": list(INPUT_FEATURE_NAMES),
        "validation_protocol": (
            "Fold-held-out utility heads; the validation original class is excluded from both "
            "known and unknown training rows. Final threshold uses known-only parent-disjoint val."
        ),
        "folds": fold_metadata, "cv": public_folds,
        "macro_cv": {
            "known_acceptance": float(np.mean([
                report["utility"]["operating"]["known_acceptance"] for report in fold_reports
            ])),
            "unknown_rejection": float(np.mean([
                report["utility"]["operating"]["unknown_rejection"] for report in fold_reports
            ])),
            "minimum_unknown_rejection": float(min(
                report["utility"]["operating"]["unknown_rejection"] for report in fold_reports
            )),
            "baseline_unknown_rejection": float(np.mean([
                report["baseline_known_distance_max_p"]["operating"]["unknown_rejection"]
                for report in fold_reports
            ])),
            "baseline_minimum_unknown_rejection": float(min(
                report["baseline_known_distance_max_p"]["operating"]["unknown_rejection"]
                for report in fold_reports
            )),
        },
        "oof_unknown_ranking": binary_metrics(oof, cpu_data["unknown"]),
        "final_epochs": final_epochs, "calibration": checkpoint["calibration"],
        "validity_model_sha256": checkpoint["validity_model_sha256"],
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
            HERE / "train_utility_gate.py", ROOT / "mask_dpdl/utility_gate.py",
            ROOT / "mask_dpdl/vccg.py", ROOT / "mask_dpdl/metrics.py",
        ]),
        "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "final_epochs": final_epochs, "tau_u": tau_u,
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "gate": str(args.output / "gate.pt"),
        "macro_cv": metrics["macro_cv"], "calibration": calibration_operating,
        "per_class_calibration": per_class, "final_epochs": final_epochs,
        "elapsed_seconds": metrics["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
