#!/usr/bin/env python3
"""Train only the VCCG validity head with leave-one-fold-out validation.

Each score file must come from a different LOCO detector/RegionDPDL fold. Target
OOD classes (lack of fusion, tungsten inclusion, weld overlap, root concavity)
must never be used here. The output is a
validity-only checkpoint; run fit_vccg_conformal.py on separate known-class
calibration scores before inference.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.data import balanced_gate_indices
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.reproducibility import (
    atomic_json, environment_record, file_record, source_records, write_artifact_hashes,
)
from mask_dpdl.vccg import (
    BridgeValidityHead, ValidityHead, choose_validity_operating_point,
    materialize_legacy_b, validity_loss,
)

SCHEMAS = {
    "legacy": {
        "features": ("a", "b"), "head": ValidityHead,
        "validity_type": "vccg_validity", "cv_type": "vccg_validity_cv",
    },
    "bridge_v2": {
        "features": ("a", "b_endpoint", "b_delta"), "head": BridgeValidityHead,
        "validity_type": "vccg_bridge_validity", "cv_type": "vccg_bridge_validity_cv",
    },
}
CODE_FILES = [
    HERE / "train_vccg_gate.py", ROOT / "mask_dpdl" / "vccg.py",
    ROOT / "mask_dpdl" / "data.py", ROOT / "mask_dpdl" / "metrics.py",
    ROOT / "mask_dpdl" / "reproducibility.py",
]


class ValidityBatchSampler(Sampler[list[int]]):
    """Balance known, fold-out unknown, and background for validity learning."""

    def __init__(self, unknown, valid, allowed, batch_size, steps, seed):
        self.batch_size, self.steps, self.seed = batch_size, steps, seed
        self.epoch = 0
        groups = [
            np.flatnonzero(allowed & (unknown == 1)),
            np.flatnonzero(allowed & (unknown == 0) & (valid == 1)),
            np.flatnonzero(allowed & (valid == 0)),
        ]
        self.groups = [group for group in groups if len(group)]
        if not self.groups:
            raise ValueError("No gate samples available after group splitting")

    def __len__(self):
        return self.steps

    def draw_epoch(self, epoch):
        """Draw one epoch with the original scalar RNG calls and their exact order."""
        rng = np.random.default_rng(self.seed + epoch)
        return [
            sorted(
                int(rng.choice(self.groups[index % len(self.groups)]))
                for index in range(self.batch_size)
            )
            for _ in range(self.steps)
        ]

    def prepare_epochs(self, epochs, workers):
        """Overlap deterministic epoch schedules; each epoch owns an independent RNG."""
        if workers < 1 or epochs < 1:
            raise ValueError("Sampling workers and epochs must be positive")
        if workers == 1:
            schedules = [self.draw_epoch(epoch) for epoch in range(epochs)]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as executor:
                schedules = list(executor.map(self.draw_epoch, range(epochs)))
        self.schedules = [np.asarray(schedule, dtype=np.int64) for schedule in schedules]

    def __iter__(self):
        if getattr(self, "schedules", None) is None:
            yield from self.draw_epoch(self.epoch)
        else:
            yield from self.schedules[self.epoch]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-schema", choices=sorted(SCHEMAS), default="legacy")
    parser.add_argument(
        "--feature-set", choices=sorted(ValidityHead.feature_indices), default="full",
        help="full=A/D baseline; no_class_confidence=B; structure_only=C (a, mask_quality)",
    )
    parser.add_argument(
        "--expected-fold-count", type=int, default=5,
        help="Strict runs require holdouts 0..N-1 exactly once; synthetic tests may use 2",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--valid-pos-weight", type=float, default=1.0)
    parser.add_argument("--validity-retention", type=float, default=0.95)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--residency", choices=["cpu", "gpu"], default="cpu",
        help="gpu caches only the five model inputs in VRAM; cpu preserves the original loader",
    )
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=4096,
        help="Inference-only validation batch; does not change optimization batch-size",
    )
    parser.add_argument(
        "--sampling-workers", type=int, default=1,
        help="Pre-generate exact per-epoch sample schedules concurrently for GPU residency",
    )
    parser.add_argument("--seed", type=int, default=20261102)
    return parser.parse_args(argv)


def atomic_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def serialized_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [serialized_value(item) for item in value]
    return value


def serialized_args(args):
    return {key: serialized_value(value) for key, value in vars(args).items()}


def load_scores(paths: list[Path], score_schema: str = "legacy") -> tuple[dict, list[dict]]:
    if len(paths) < 2:
        raise ValueError("Leave-one-fold-out VCCG training requires at least two LOCO score files")
    if score_schema not in SCHEMAS:
        raise ValueError(f"Unknown VCCG score schema: {score_schema}")
    feature_names = [*SCHEMAS[score_schema]["features"], "class_confidence", "mask_quality"]
    tensors, fold_metadata = [], []
    required = [
        *feature_names, "class_id", "known_class_id", "unknown", "valid", "parent_id",
    ]
    holdouts, model_ids = set(), set()
    for fold_index, path in enumerate(paths):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid score cache: {path}")
        legacy_b_provenance = {"adapter": "not_applicable"}
        if score_schema == "legacy":
            payload, legacy_b_provenance = materialize_legacy_b(payload)
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(
                f"{path} is missing {missing}. Regenerate candidates/scores with the "
                "required raw class_confidence and schema; substitutions are forbidden."
            )
        metadata = payload.get("metadata") or {}
        if not metadata.get("model"):
            raise ValueError(f"{path} lacks source RegionDPDL model provenance")
        if score_schema == "bridge_v2":
            required_metadata = {
                "score_schema", "model_sha256", "bridge_model", "bridge_model_sha256",
                "cache", "cache_manifest_sha256", "reference",
            }
            if not required_metadata <= set(metadata):
                raise ValueError(f"{path} lacks strict bridge score provenance")
            if metadata["score_schema"] != "vccg_bridge_v2":
                raise ValueError(f"{path} has the wrong bridge score schema")
            if metadata["model_sha256"] in model_ids:
                raise ValueError("Different LOCO folds must use different RegionDPDL checkpoints")
            model_ids.add(metadata["model_sha256"])
        holdout = int(metadata.get("holdout_original_id", -1))
        if not 0 <= holdout <= 4:
            raise ValueError(
                f"{path} has no valid known-class LOCO holdout_original_id; refusing to train "
                "on unverified or target-OOD scores"
            )
        known_original_ids = metadata.get("known_original_ids")
        if not isinstance(known_original_ids, list) or holdout in known_original_ids:
            raise ValueError(f"Invalid known_original_ids for LOCO fold {holdout} in {path}")
        if holdout in holdouts:
            raise ValueError(f"Duplicate LOCO holdout class {holdout} in score files")
        holdouts.add(holdout)
        count = len(payload["valid"])
        if any(len(payload[name]) != count for name in required):
            raise ValueError(f"Inconsistent score-cache lengths in {path}")
        unknown = payload["unknown"].long()
        valid = payload["valid"].long()
        original_class = payload["class_id"].long()
        known_class = payload["known_class_id"].long()
        if not bool(((unknown == 0) | (unknown == 1)).all()) or not bool(
            ((valid == 0) | (valid == 1)).all()
        ):
            raise ValueError(f"Non-binary valid/unknown labels in {path}")
        if bool(((unknown == 1) & (valid != 1)).any()):
            raise ValueError(f"Unknown candidates must be valid defects in {path}")
        if bool((original_class >= 5).any()):
            raise ValueError(f"Target OOD original classes are forbidden in gate training: {path}")
        if not bool(torch.equal(unknown, (original_class == holdout).long())):
            raise ValueError(f"Unknown labels must exactly match LOCO class {holdout} in {path}")
        expected_known = torch.full_like(original_class, -2)
        for local_class, original in enumerate(known_original_ids):
            expected_known[original_class == int(original)] = local_class
        expected_known[original_class == -1] = -1
        if not bool(torch.equal(known_class, expected_known)):
            raise ValueError(f"known_class_id is inconsistent with the LOCO mapping in {path}")
        if bool(((valid == 0) & ((original_class != -1) | (unknown != 0))).any()) or bool(
            ((valid == 1) & (original_class < 0)).any()
        ):
            raise ValueError(f"valid/class labels are inconsistent in {path}")
        for name in feature_names:
            values = payload[name].float()
            if values.ndim != 1 or not bool(torch.isfinite(values).all()):
                raise ValueError(f"Invalid {name} values in {path}")
        bounded = ["class_confidence", "mask_quality"]
        if score_schema == "bridge_v2":
            bounded.extend(["b_endpoint", "b_delta"])
        for name in bounded:
            values = payload[name].float()
            if bool(((values < 0) | (values > 1)).any()):
                raise ValueError(f"{name} must be in [0, 1] in {path}")
        if not bool((unknown == 1).any()):
            raise ValueError(f"LOCO score file has no fold-out unknown regions: {path}")
        if not bool((valid == 0).any()) or not bool(((valid == 1) & (unknown == 0)).any()):
            raise ValueError(f"LOCO score file needs background and known regions: {path}")
        item = {name: payload[name].float() for name in feature_names}
        item.update({
            "unknown": unknown, "valid": valid,
            "fold_index": torch.full((count,), fold_index, dtype=torch.long),
        })
        tensors.append(item)
        fold_metadata.append({
            "scores": str(path.resolve()), "holdout_original_id": holdout,
            "known_original_ids": known_original_ids, "samples": count,
            "model": metadata["model"], "model_sha256": metadata.get("model_sha256"),
            "bridge_model": metadata.get("bridge_model"),
            "bridge_model_sha256": metadata.get("bridge_model_sha256"),
            "cache": metadata.get("cache"),
            "cache_manifest_sha256": metadata.get("cache_manifest_sha256"),
            "legacy_b_adapter": legacy_b_provenance,
        })
    return {name: torch.cat([item[name] for item in tensors]) for name in tensors[0]}, fold_metadata


def make_sampler(data, allowed, args, seed):
    return ValidityBatchSampler(
        data["unknown"].numpy(), data["valid"].numpy(), allowed.numpy(),
        args.batch_size, args.steps_per_epoch, seed,
    )


def make_loader(data, allowed, args, seed):
    names = [*SCHEMAS[args.score_schema]["features"], "class_confidence", "mask_quality"]
    dataset = TensorDataset(*[data[name] for name in names], data["valid"])
    sampler = make_sampler(data, allowed, args, seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0), sampler


def pack_validity_inputs(model, data, device, score_schema="legacy"):
    """Materialize model inputs once, not repeatedly for every sampled/evaluated row."""
    names = [*SCHEMAS[score_schema]["features"], "class_confidence", "mask_quality"]
    with torch.no_grad():
        inputs = model.inputs(*[data[name].to(device) for name in names])
        return model.select_features(inputs).contiguous()


@torch.no_grad()
def predict_validity(
    model, data, indices, device, batch_size=4096, score_schema="legacy", packed_inputs=None,
):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    model.eval()
    predictions = []
    names = [*SCHEMAS[score_schema]["features"], "class_confidence", "mask_quality"]
    if indices.dtype == torch.bool:
        if indices.ndim != 1 or len(indices) != len(data["valid"]):
            raise ValueError("Boolean validity indices must match the score-cache length")
        indices = indices.nonzero(as_tuple=False).squeeze(1)
    if packed_inputs is not None:
        if (
            packed_inputs.ndim != 2 or len(packed_inputs) != len(data["valid"])
            or packed_inputs.shape[1] != model.network[0].in_features
            or packed_inputs.device != device
        ):
            raise ValueError("Packed validity inputs have an incompatible shape or device")
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        if packed_inputs is None:
            logits = model(*[data[name][selected].to(device) for name in names])
        else:
            logits = model.network(
                packed_inputs.index_select(0, selected.to(device))
            ).squeeze(-1)
        predictions.append(logits.sigmoid().cpu())
    return torch.cat(predictions) if predictions else torch.empty(0)


def train_validity(data, allowed, args, device, seed, validation=None):
    score_schema = getattr(args, "score_schema", "legacy")
    feature_set = getattr(args, "feature_set", "full")
    residency = getattr(args, "residency", "cpu")
    evaluation_batch_size = getattr(args, "evaluation_batch_size", 4096)
    sampling_workers = getattr(args, "sampling_workers", 1)
    if residency not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported training residency: {residency}")
    if residency == "gpu" and device.type != "cuda":
        raise ValueError("GPU residency requires --device cuda")
    loader = None
    if residency == "gpu":
        sampler = make_sampler(data, allowed, args, seed)
    else:
        loader, sampler = make_loader(data, allowed, args, seed)
    model = SCHEMAS[score_schema]["head"](args.hidden_dim, feature_set).to(device)
    packed = None
    valid_on_device = None
    if residency == "gpu":
        if sampling_workers > 1:
            sampler.prepare_epochs(args.epochs, sampling_workers)
        packed = pack_validity_inputs(model, data, device, score_schema)
        valid_on_device = data["valid"].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    positive_weight = torch.tensor(args.valid_pos_weight, device=device)
    best = {"epoch": -1, "auprc": -float("inf"), "state": None, "metrics": None}
    history = []
    validation_indices = None
    if validation is not None:
        validation_indices = validation.nonzero(as_tuple=False).squeeze(1)

    def training_batches():
        if packed is None:
            for *features, valid in loader:
                logits = model(*[value.to(device) for value in features])
                yield logits, valid.to(device)
        else:
            for selected in sampler:
                selected = torch.as_tensor(selected, dtype=torch.long, device=device)
                yield (
                    model.network(packed.index_select(0, selected)).squeeze(-1),
                    valid_on_device.index_select(0, selected),
                )

    for epoch in range(args.epochs):
        sampler.epoch = epoch
        model.train()
        running, batches = 0.0, 0
        for logits, valid in training_batches():
            loss = validity_loss(logits, valid, positive_weight)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite VCCG validity loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        scheduler.step()
        record = {"epoch": epoch + 1, "loss": running / max(1, batches),
                  "lr": optimizer.param_groups[0]["lr"]}
        if validation is not None:
            predictions = predict_validity(
                model, data, validation_indices, device, batch_size=evaluation_batch_size,
                score_schema=score_schema, packed_inputs=packed,
            )
            metrics = binary_metrics(predictions, data["valid"][validation])
            if metrics["auprc"] is None:
                raise RuntimeError("Validation fold lacks both valid and background regions")
            record["validation"] = metrics
            if metrics["auprc"] > best["auprc"]:
                best = {
                    "epoch": epoch, "auprc": metrics["auprc"],
                    "state": {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()},
                    "metrics": metrics,
                }
        history.append(record)
    if validation is not None:
        model.load_state_dict(best["state"])
        predictions = predict_validity(
            model, data, validation_indices, device, batch_size=evaluation_batch_size,
            score_schema=score_schema, packed_inputs=packed,
        )
        return model, best, history, predictions
    return model, {"epoch": args.epochs - 1}, history, None


def main(argv=None):
    args = parse_args(argv)
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 2:
        raise SystemExit("epochs, steps-per-epoch must be positive and batch-size must be >= 2")
    if args.hidden_dim < 1 or args.valid_pos_weight <= 0:
        raise SystemExit("hidden-dim and valid-pos-weight must be positive")
    if args.evaluation_batch_size < 1:
        raise SystemExit("evaluation-batch-size must be positive")
    if args.sampling_workers < 1:
        raise SystemExit("sampling-workers must be positive")
    if args.residency == "gpu" and args.device != "cuda":
        raise SystemExit("GPU residency requires --device cuda")
    if args.expected_fold_count < 2 or len(args.scores) != args.expected_fold_count:
        raise SystemExit("Strict training requires --expected-fold-count distinct score files (default 5)")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data, fold_metadata = load_scores(args.scores, args.score_schema)
    holdouts = sorted(item["holdout_original_id"] for item in fold_metadata)
    if holdouts != list(range(args.expected_fold_count)):
        raise ValueError(f"Expected each holdout 0..{args.expected_fold_count - 1}; got {holdouts}")
    for item in fold_metadata:
        expected_known = [
            value for value in range(args.expected_fold_count)
            if value != item["holdout_original_id"]
        ]
        if item["known_original_ids"] != expected_known:
            raise ValueError(f"Fold class mapping is not strict LOCO: {item}")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "status.json", {
        "status": "running", "score_schema": args.score_schema,
        "expected_fold_count": args.expected_fold_count,
    })
    started = time.monotonic()

    fold_count = len(args.scores)
    schema = SCHEMAS[args.score_schema]
    out_of_fold = torch.full((len(data["valid"]),), float("nan"))
    fold_reports = []
    for validation_fold in range(fold_count):
        training = data["fold_index"] != validation_fold
        validation = data["fold_index"] == validation_fold
        model, best, history, predictions = train_validity(
            data, training, args, device, args.seed + validation_fold * 1009,
            validation=validation,
        )
        out_of_fold[validation] = predictions
        report = {
            "validation_fold": validation_fold,
            "validation_holdout_original_id": fold_metadata[validation_fold]["holdout_original_id"],
            "best_epoch": best["epoch"] + 1,
            "best_validation": best["metrics"],
            "train_samples": int(training.sum()),
            "validation_samples": int(validation.sum()),
            "history": history,
        }
        fold_reports.append(report)
        atomic_save({
            "gate_type": schema["cv_type"], "score_schema": args.score_schema,
            "model": model.state_dict(),
            "gate_config": {
                "hidden_dimension": args.hidden_dim, "feature_set": args.feature_set,
            },
            "validation_fold": validation_fold,
            "validation_holdout_original_id": report["validation_holdout_original_id"],
            "best_epoch": best["epoch"], "metrics": report,
        }, args.output / f"cv_fold_{validation_fold}.pt")
        print(json.dumps({
            "stage": "cv", "validation_fold": validation_fold,
            "best_epoch": best["epoch"] + 1, "validation": best["metrics"],
        }, ensure_ascii=False), flush=True)

    if not bool(torch.isfinite(out_of_fold).all()):
        raise RuntimeError("Incomplete out-of-fold VCCG predictions")
    operating = choose_validity_operating_point(
        out_of_fold, data["valid"], data["unknown"], data["fold_index"],
        retention=args.validity_retention,
    )
    final_epochs = max(1, int(statistics.median(report["best_epoch"] for report in fold_reports)))
    final_args = argparse.Namespace(**{**vars(args), "epochs": final_epochs})
    model, _, final_history, _ = train_validity(
        data, torch.ones_like(data["valid"], dtype=torch.bool),
        final_args, device, args.seed + 7919,
    )
    metrics = {
        "gate_type": schema["validity_type"], "score_schema": args.score_schema,
        "feature_set": args.feature_set,
        "input_feature_names": list(model.input_feature_names),
        "input_dimension": len(model.input_feature_names),
        "validation_protocol": "leave-one-score-fold-out; no target OOD classes",
        "folds": fold_metadata,
        "cv": fold_reports,
        "out_of_fold_validity": binary_metrics(out_of_fold, data["valid"]),
        "operating_point": operating,
        "final_epochs": final_epochs,
        "final_training_history": final_history,
        "elapsed_seconds": time.monotonic() - started,
        "data_policy": (
            "Validity only. Each validation fold is absent from its fold model. "
            "Conformal calibration must use separate known-only, parent-disjoint scores."
        ),
    }
    checkpoint = {
        "gate_type": schema["validity_type"], "score_schema": args.score_schema,
        "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "gate_config": {
            "hidden_dimension": args.hidden_dim, "feature_set": args.feature_set,
        },
        "thresholds": {"tau_v": operating["tau_v"]},
        "conformal": None, "metrics": metrics,
        "score_files": [str(path.resolve()) for path in args.scores],
        "training_args": serialized_args(args),
    }
    atomic_save(checkpoint, args.output / "validity.pt")
    atomic_json(args.output / "validity_metrics.json", metrics)
    atomic_json(args.output / "training_provenance.json", {
        "status": "completed", "args": serialized_args(args),
        "inputs": [file_record(path) for path in args.scores],
        "source_files": source_records(CODE_FILES), "environment": environment_record(),
    })
    atomic_json(args.output / "status.json", {
        "status": "completed", "score_schema": args.score_schema,
        "folds": holdouts, "final_epochs": final_epochs,
    })
    write_artifact_hashes(args.output)
    print(json.dumps({
        "status": "completed", "validity_model": str(args.output / "validity.pt"),
        "final_epochs": final_epochs, "tau_v": operating["tau_v"],
        "out_of_fold_validity": metrics["out_of_fold_validity"],
        "next": "Fit known-only class-conditional conformal calibration before inference.",
    }, ensure_ascii=False, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    main()
