#!/usr/bin/env python3
"""Fit ID-only statistics for query-level Energy, ReAct, and ASH-S baselines.

ReAct thresholds come from a deterministic uniform sample of final-decoder FFN
ReLU activations. Score references come from known-GT-matched queries in the same
fixed training-image subset. No OOD image or label is read by this command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cache_region_features import build_mapper, load_records, select_queries
from mask_dpdl.distance_baselines import sha256
from mask_dpdl.posthoc_detector import (
    build_frozen_detector, extract_query_activations, logits_from_ffn_activation,
)
from mask_dpdl.strong_baselines import (
    POSTHOC_METHODS, REACT_METHODS, REACT_PERCENTILES, ASH_S_METHODS,
    energy_ood_score, shape_activation,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--fit-splits", nargs="+", default=["train", "train_crop"])
    parser.add_argument("--images-per-split", type=int, default=256)
    parser.add_argument("--activation-samples-per-image", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args(argv)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def evenly_sample(records: list[dict], count: int) -> list[dict]:
    if count < 1:
        raise ValueError("images-per-split must be positive")
    if len(records) <= count:
        return records
    indices = np.linspace(0, len(records) - 1, count, dtype=int)
    return [records[int(index)] for index in indices]


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing posthoc fit: {args.output}")
    if args.batch_size < 1 or args.activation_samples_per_image < 1:
        raise SystemExit("batch-size and activation-samples-per-image must be positive")
    if any(split not in ("train", "train_crop") for split in args.fit_splits):
        raise SystemExit("Posthoc fitting is restricted to ID train/train_crop splits")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, cfg = build_frozen_detector(args.config, args.weights, args.device)
    mapper = build_mapper(cfg, training_augmentation=False)
    selection_args = SimpleNamespace(query_mode="all", positive_iou=0.5, ignore_iou=0.1)
    known_to_fold = {index: index for index in range(5)}
    activation_samples = []
    known_inputs, known_activations, known_logits, known_energy = [], [], [], []
    image_identities = []
    for split in args.fit_splits:
        records = evenly_sample(
            load_records(args.data_root, split, include_unknown=False),
            args.images_per_split,
        )
        for record_index, record in enumerate(records, 1):
            datum = mapper(record)
            extracted = extract_query_activations(model, datum, not args.no_amp)
            flat = extracted["ffn_activation"][:, 0, :].reshape(-1).float().cpu().numpy()
            count = min(args.activation_samples_per_image, len(flat))
            chosen = rng.choice(len(flat), count, replace=False)
            activation_samples.append(torch.from_numpy(flat[chosen]).float())
            instances = datum["instances"].to(model.device)
            positive, _, _, best_gt = select_queries(
                extracted, instances, known_to_fold, -1, selection_args,
                model.test_topk_per_image,
            )
            if positive:
                labels = instances.gt_classes.detach().cpu().tolist()
                if any(int(labels[int(best_gt[query])]) not in known_to_fold for query in positive):
                    raise RuntimeError("Non-ID class encountered during posthoc fitting")
                query_tensor = torch.tensor(positive, device=model.device, dtype=torch.long)
                known_inputs.append(extracted["ffn_input"][:, 0, :][query_tensor].half().cpu())
                known_activations.append(
                    extracted["ffn_activation"][:, 0, :][query_tensor].half().cpu()
                )
                known_logits.append(extracted["pred_logits"][query_tensor].float().cpu())
                known_energy.append(
                    energy_ood_score(extracted["pred_logits"])[query_tensor].float().cpu()
                )
            image_identities.append({
                "split": split, "image_id": int(record["image_id"]),
                "file_name": str(record["file_name"]),
            })
            if record_index % 10 == 0 or record_index == len(records):
                print(
                    f"[posthoc-fit:{split}] {record_index}/{len(records)} "
                    f"known_queries={sum(len(values) for values in known_energy)}",
                    flush=True,
                )
            del extracted, datum, instances
    if not known_energy:
        raise RuntimeError("The ID subset produced no known-GT-matched queries")
    activation_sample = torch.cat(activation_samples)
    react_thresholds = {
        f"react_p{percentile}": float(torch.quantile(
            activation_sample, percentile / 100.0
        ))
        for percentile in REACT_PERCENTILES
    }
    inputs = torch.cat(known_inputs)
    activations = torch.cat(known_activations)
    original_logits = torch.cat(known_logits)
    references = {"energy": torch.cat(known_energy).sort().values}
    shaped_scores = {name: [] for name in POSTHOC_METHODS if name != "energy"}
    baseline_errors = []
    for start in range(0, len(inputs), args.batch_size):
        stop = min(start + args.batch_size, len(inputs))
        batch_input = inputs[start:stop].to(device).float().unsqueeze(1)
        batch_activation = activations[start:stop].to(device).float().unsqueeze(1)
        recomputed = logits_from_ffn_activation(
            model, batch_input, batch_activation, not args.no_amp
        )
        baseline_errors.append((recomputed.cpu() - original_logits[start:stop]).abs().max())
        for method in shaped_scores:
            shaped = shape_activation(batch_activation, method, react_thresholds)
            logits = logits_from_ffn_activation(model, batch_input, shaped, not args.no_amp)
            shaped_scores[method].append(energy_ood_score(logits).cpu())
    baseline_max_error = float(torch.stack(baseline_errors).max())
    if baseline_max_error > 0.05:
        raise RuntimeError(
            f"FFN head recomputation does not match MaskDINO logits: max error {baseline_max_error}"
        )
    for method, values in shaped_scores.items():
        references[method] = torch.cat(values).sort().values
    for method, values in references.items():
        if not bool(torch.isfinite(values).all()):
            raise RuntimeError(f"Non-finite ID reference scores for {method}")
    fit = {
        "format_version": 1,
        "fit_kind": "MaskDINO final decoder FFN ReLU posthoc; ID-only thresholds and score references",
        "config": str(args.config.resolve()), "config_sha256": sha256(args.config),
        "weights": str(args.weights.resolve()), "weights_sha256": sha256(args.weights),
        "data_root": str(args.data_root.resolve()),
        "fit_splits": list(args.fit_splits),
        "annotation_sha256": {
            split: sha256(args.data_root / split / "instances.json")
            for split in args.fit_splits
        },
        "images_per_split": args.images_per_split,
        "images": image_identities,
        "activation_samples_per_image": args.activation_samples_per_image,
        "activation_sample_values": len(activation_sample),
        "activation_sample_sha256": hashlib.sha256(
            activation_sample.numpy().tobytes()
        ).hexdigest(),
        "seed": args.seed,
        "placement": "last decoder layer: ReLU(linear1(tgt)) -> shape -> linear2 -> residual+norm3 -> decoder_norm -> forward_prediction_heads(decoder_norm -> class_embed)",
        "react_thresholds": react_thresholds,
        "ash_variant": "ASH-S; per-query percentile; pruned*exp(s1/s2)",
        "energy_temperature": 1.0,
        "known_query_count": len(inputs),
        "known_query_class_count": 5,
        "baseline_recomputed_logit_max_abs_error": baseline_max_error,
        "references": references,
        "target_ood_used": False,
    }
    atomic_save(fit, args.output)
    summary = {
        "status": "completed", "output": str(args.output.resolve()),
        "images": len(image_identities), "known_queries": len(inputs),
        "activation_sample_values": len(activation_sample),
        "react_thresholds": react_thresholds,
        "baseline_recomputed_logit_max_abs_error": baseline_max_error,
        "methods": list(POSTHOC_METHODS), "target_ood_used": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return fit


if __name__ == "__main__":
    main()
