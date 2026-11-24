#!/usr/bin/env python3
"""Train RegionDPDL on cached MaskDINO regions; the detector remains frozen.

Final B0 example:
  python scripts/train_region_dpdl.py --cache output/region_dpdl/cache_b0 \
    --output output/region_dpdl/b0 --epochs 20

A fold model uses its fold cache and automatically excludes known_class_id=-2.
Use --resume to continue the same run from its atomic last.pt checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.data import BalancedRegionBatchSampler, CandidateCache
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.models import RegionDPDL
from mask_dpdl.resident import (
    prepare_resident_dataset, public_memory_report, unlock_dataset_tensors,
)
from mask_dpdl.scoring import export_scores, score_candidate_cache


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-output", type=Path, default=None,
                        help="Optional compact A/B/C scores for ABC gate training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--normal-fraction", type=float, default=0.5)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--architecture", choices=["region_dpdl", "residual_mlp"], default="region_dpdl",
                        help="residual_mlp is a capacity-matched non-time-conditioned control")
    parser.add_argument("--residual-hidden", type=int, default=256)
    parser.add_argument("--bridge-hidden", type=int, default=256)
    parser.add_argument("--bridge-blocks", type=int, default=3)
    parser.add_argument("--normal-prototypes", type=int, default=8)
    parser.add_argument("--known-prototypes-per-class", type=int, default=1)
    parser.add_argument("--region-mode", choices=["mask_ring", "mask", "ring", "box"], default="mask_ring")
    parser.add_argument("--bridge-noise", type=float, default=0.1)
    parser.add_argument("--bridge-mode", choices=["bridge", "none"], default="bridge",
                        help="none trains the encoder/prototypes independently without bridge calls or loss")
    parser.add_argument("--train-bridge-steps", type=int, default=2)
    parser.add_argument("--eval-bridge-steps", type=int, default=4)
    parser.add_argument("--bridge-weight", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--margin-weight", type=float, default=0.5)
    parser.add_argument("--class-weight", type=float, default=0.2)
    parser.add_argument("--dfl-weight", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--resume", action="store_true",
                        help="Resume this exact run, including an unfinished epoch, from output/last.pt")
    parser.add_argument("--checkpoint-interval-steps", type=int, default=50,
                        help="Atomic intra-epoch checkpoint interval; 0 saves only at epoch end")
    parser.add_argument("--memory-mode", choices=["lazy", "resident"], default="lazy",
                        help="resident preloads and mlocks all cache tensors and requires Linux swap=0")
    parser.add_argument("--memory-reserve-mib", type=int, default=1024,
                        help="Minimum MemAvailable headroom beyond the estimated resident cache")
    return parser.parse_args(argv)


def build_model_config(manifest: dict, args: argparse.Namespace) -> dict:
    """Build the persisted model configuration without constructing or training a model."""
    config = {
        "feature_dimension": int(manifest["feature_dimension"]),
        "embedding_dimension": args.embedding_dim,
        "num_known": len(manifest["known_original_ids"]),
        "normal_prototypes": args.normal_prototypes,
        "known_prototypes_per_class": args.known_prototypes_per_class,
        "region_mode": args.region_mode,
        "bridge_hidden": args.bridge_hidden,
        "bridge_blocks": args.bridge_blocks,
        "bridge_noise": args.bridge_noise,
        "use_bridge": args.bridge_mode == "bridge",
    }
    if args.architecture == "residual_mlp":
        config.update({
            "architecture": "residual_mlp",
            "residual_hidden": args.residual_hidden,
            "use_bridge": False,
        })
    return config


def validate_resume_mode(checkpoint: dict, model_config: dict) -> None:
    """Legacy checkpoints default to bridge=True; never mix model families on resume."""
    saved_config = checkpoint.get("model_config", {})
    checkpoint_architecture = saved_config.get("architecture", "region_dpdl")
    requested_architecture = model_config.get("architecture", "region_dpdl")
    if checkpoint_architecture != requested_architecture:
        raise ValueError(
            "Resume architecture mismatch: checkpoint architecture="
            f"{checkpoint_architecture}, requested architecture={requested_architecture}"
        )
    checkpoint_mode = bool(saved_config.get("use_bridge", True))
    requested_mode = bool(model_config.get("use_bridge", True))
    if checkpoint_mode != requested_mode:
        raise ValueError(
            "Resume bridge mode mismatch: checkpoint use_bridge="
            f"{checkpoint_mode}, requested use_bridge={requested_mode}"
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serialized_args(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()}


def training_signature(args: argparse.Namespace, model_config: dict, manifest_sha256: str) -> dict:
    names = (
        "epochs", "steps_per_epoch", "batch_size", "normal_fraction", "train_bridge_steps",
        "eval_bridge_steps", "bridge_weight", "margin", "margin_weight", "class_weight",
        "dfl_weight", "lr", "weight_decay", "grad_clip", "seed",
    )
    return {
        "model_config": model_config,
        "training": {name: getattr(args, name) for name in names},
        "cache_manifest_sha256": manifest_sha256,
    }


def validate_resume_checkpoint(checkpoint: dict, signature: dict) -> None:
    """Version-2 checkpoints must match cache, architecture, budget, losses, and seed exactly."""
    validate_resume_mode(checkpoint, signature["model_config"])
    if "training_signature" in checkpoint and checkpoint["training_signature"] != signature:
        raise ValueError(
            "Resume configuration mismatch: use the original cache, model settings, training "
            "budget, loss weights, and seed; start a new output directory for a different run"
        )


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_write_text(text: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def load_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def history_text(history: list[dict]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in history)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 2:
        raise SystemExit("epochs/steps must be positive and batch-size must be >= 2")
    if args.checkpoint_interval_steps < 0 or args.memory_reserve_mib < 0:
        raise SystemExit("checkpoint interval and memory reserve must be nonnegative")
    checkpoint_path = args.output / "last.pt"
    if args.resume:
        if not checkpoint_path.is_file():
            raise SystemExit(f"Cannot resume: {checkpoint_path} does not exist")
    elif args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(
            f"Refusing to overwrite nonempty output {args.output}; use --resume for the same run "
            "or choose a new directory"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    dataset = CandidateCache(args.cache)
    if len(dataset) == 0:
        raise SystemExit("The candidate cache contains no samples")
    manifest = dataset.manifest
    model_config = build_model_config(manifest, args)
    signature = training_signature(
        args, model_config, file_sha256(args.cache / "manifest.json")
    )
    metadata = {
        "cache": str(args.cache.resolve()),
        "cache_manifest_sha256": signature["cache_manifest_sha256"],
        "known_original_ids": manifest["known_original_ids"],
        "holdout_original_id": manifest["holdout_original_id"],
        "known_classes": manifest["known_classes"],
    }

    checkpoint = None
    start_epoch = 0
    resume_step = 0
    history = []
    elapsed_before_resume = 0.0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_resume_checkpoint(checkpoint, signature)
        epoch_complete = bool(checkpoint.get("epoch_complete", True))
        resume_step = int(checkpoint.get("step", 0))
        if not 0 <= resume_step < args.steps_per_epoch:
            if epoch_complete and resume_step == 0:
                pass
            else:
                raise ValueError(f"Invalid checkpoint step {resume_step}")
        start_epoch = int(checkpoint["epoch"]) + (1 if epoch_complete else 0)
        if start_epoch > args.epochs:
            raise ValueError("Checkpoint epoch exceeds the requested training budget")
        history = checkpoint.get("history")
        if history is None:
            history = load_history(args.output / "history.jsonl")
        elapsed_before_resume = float(checkpoint.get(
            "elapsed_seconds", history[-1]["elapsed_seconds"] if history else 0.0
        ))
        if not epoch_complete:
            resume_step = int(checkpoint["step"])
    else:
        atomic_write_text(json.dumps({
            "args": serialized_args(args),
            "model_config": model_config,
            "training_signature": signature,
        }, ensure_ascii=False, indent=2), args.output / "training_config.json")

    residency = None
    try:
        if args.memory_mode == "resident":
            residency = prepare_resident_dataset(
                dataset, reserve_bytes=args.memory_reserve_mib * 1024 ** 2
            )
        atomic_write_text(json.dumps(public_memory_report(residency) or {"mode": "lazy"},
                                     ensure_ascii=False, indent=2),
                          args.output / "memory_report.json")
        if model_config.get("architecture", "region_dpdl") == "residual_mlp":
            from mask_dpdl.ablations import ResidualMLPRegionDPDL
            model = ResidualMLPRegionDPDL(**model_config).to(device)
        else:
            model = RegionDPDL(**model_config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        sampler = BalancedRegionBatchSampler(
            dataset, args.batch_size, args.steps_per_epoch, args.normal_fraction, args.seed
        )
        # Keep DataLoader's iterator seed away from model/bridge RNG. A resumed
        # iterator must not advance the stochastic bridge sequence by one draw.
        loader_generator = torch.Generator().manual_seed(args.seed + 1)
        loader = DataLoader(
            dataset, batch_sampler=sampler, num_workers=0, pin_memory=False,
            generator=loader_generator,
        )
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            if "rng_state" in checkpoint:
                restore_rng_state(checkpoint["rng_state"])
            print(json.dumps({
                "status": "resumed", "next_epoch": start_epoch + 1,
                "next_step_within_epoch": resume_step + 1,
            }, ensure_ascii=False), flush=True)

        started = time.monotonic()

        def save_checkpoint(epoch: int, step: int, epoch_complete: bool,
                            running: dict | None = None, batches: int = 0) -> None:
            atomic_save({
                "format_version": 2,
                "epoch": epoch,
                "step": step,
                "epoch_complete": epoch_complete,
                "epoch_running": running,
                "epoch_batches": batches,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "model_config": model_config,
                "metadata": metadata,
                "training_signature": signature,
                "history": history,
                "elapsed_seconds": elapsed_before_resume + time.monotonic() - started,
                "rng_state": capture_rng_state(),
            }, checkpoint_path)

        for epoch in range(start_epoch, args.epochs):
            sampler.set_epoch(epoch)
            model.train()
            running = {
                name: 0.0
                for name in ["loss", "attraction", "bridge", "separation", "classification", "dfl"]
            }
            batches = 0
            if resume_step and checkpoint is not None and int(checkpoint["epoch"]) == epoch:
                running.update(checkpoint.get("epoch_running") or {})
                batches = int(checkpoint.get("epoch_batches", resume_step))
            for step, batch in enumerate(loader):
                if step < resume_step:
                    continue
                features = batch["features"].to(device)
                labels = batch["known_class_id"].long().to(device)
                losses = model.loss(
                    features, labels, bridge_steps=args.train_bridge_steps,
                    bridge_weight=args.bridge_weight, margin=args.margin,
                    margin_weight=args.margin_weight, class_weight=args.class_weight,
                    dfl_weight=args.dfl_weight,
                )
                if not torch.isfinite(losses["loss"]):
                    raise RuntimeError(f"Non-finite RegionDPDL loss at epoch {epoch + 1}")
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                for name in running:
                    running[name] += float(losses[name])
                batches += 1
                completed_step = step + 1
                if (
                    args.checkpoint_interval_steps
                    and completed_step < args.steps_per_epoch
                    and completed_step % args.checkpoint_interval_steps == 0
                ):
                    save_checkpoint(
                        epoch, completed_step, epoch_complete=False,
                        running=running, batches=batches,
                    )
            scheduler.step()
            record = {
                "epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                **{name: value / max(batches, 1) for name, value in running.items()},
                "elapsed_seconds": elapsed_before_resume + time.monotonic() - started,
            }
            history.append(record)
            save_checkpoint(epoch, 0, epoch_complete=True)
            atomic_write_text(history_text(history), args.output / "history.jsonl")
            print(json.dumps(record, ensure_ascii=False), flush=True)
            resume_step = 0

        # Normalization is fitted only on this model's training regions, never target OOD.
        scores = score_candidate_cache(
            model, dataset, device, batch_size=512,
            bridge_steps=args.eval_bridge_steps, fit_normalizer=True,
        )
        atomic_save({
            "epoch": args.epochs - 1, "model": model.state_dict(), "model_config": model_config,
            "metadata": metadata, "training_args": serialized_args(args),
            "training_signature": signature,
        }, args.output / "region_dpdl.pt")
        eligible = scores["known_class_id"] >= -1
        known = scores["known_class_id"] >= 0
        normal = scores["known_class_id"] == -1
        selection = eligible & (known | normal)
        target = known[selection].numpy().astype(np.int64)
        metrics = {
            "description": "In-sample diagnostics only; fold-out/target-OOD recognition is evaluated separately.",
            "A_known_vs_normal": binary_metrics(scores["A"][selection], target),
            "minus_B_known_vs_normal": binary_metrics(-scores["B"][selection], target),
            "normalizer_median": model.normalizer.median.cpu().tolist(),
            "normalizer_iqr": model.normalizer.iqr.cpu().tolist(),
            "epochs": history,
        }
        atomic_write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                          args.output / "region_metrics.json")
        if args.score_output:
            export_scores(args.score_output, scores, metadata)
        print(json.dumps({"status": "completed", "model": str(args.output / "region_dpdl.pt"),
                          "samples": len(dataset), "A_diagnostics": metrics["A_known_vs_normal"],
                          "B_diagnostics": metrics["minus_B_known_vs_normal"]},
                         ensure_ascii=False, indent=2))
        return metrics
    finally:
        unlock_dataset_tensors(residency)


if __name__ == "__main__":
    main()
