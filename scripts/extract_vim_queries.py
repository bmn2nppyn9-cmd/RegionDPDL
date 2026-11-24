#!/usr/bin/env python3
"""Extract actual MaskDINO class-head query features for train-only ViM fitting.

Training mode keeps known-GT-matched queries from fixed train/train_crop images.
Evaluation mode aligns every cached ood_dev query without changing candidates or
matches. ood_final is explicitly refused.
"""
from __future__ import annotations

import argparse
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
from fit_posthoc_baselines import evenly_sample
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import sha256
from mask_dpdl.posthoc_detector import build_frozen_detector, extract_query_activations
from score_posthoc_baselines import cache_query_mapping


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", required=True,
                        choices=["train", "train_crop", "ood_dev"])
    parser.add_argument("--images-per-split", type=int, default=256)
    parser.add_argument("--cache", type=Path, default=None,
                        help="Required GT-aware cache when split=ood_dev")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args(argv)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def detector_provenance(args) -> dict:
    return {
        "config": str(args.config.resolve()), "config_sha256": sha256(args.config),
        "weights": str(args.weights.resolve()), "weights_sha256": sha256(args.weights),
        "data_root": str(args.data_root.resolve()),
    }


def annotation_provenance(args) -> dict:
    if args.split in ("train", "train_crop"):
        return {args.split: sha256(args.data_root / args.split / "instances.json")}
    return {args.split: {
        "known": sha256(args.data_root / args.split / "instances.json"),
        "unknown": sha256(args.data_root / args.split / "unknown_instances.json"),
    }}


def validate_image_features(features: torch.Tensor, logits: torch.Tensor) -> None:
    if features.ndim != 2 or logits.ndim != 2 or len(features) != len(logits):
        raise RuntimeError("Extracted query features and logits are not aligned matrices")
    if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(logits).all()):
        raise RuntimeError("Non-finite query features or logits")


@torch.no_grad()
def extract_training(model, mapper, args) -> dict:
    records = evenly_sample(
        load_records(args.data_root, args.split, include_unknown=False),
        args.images_per_split,
    )
    selection_args = SimpleNamespace(query_mode="all", positive_iou=0.5, ignore_iou=0.1)
    known_to_fold = {index: index for index in range(5)}
    features, logits, image_ids, query_ids, images = [], [], [], [], []
    maximum_logit_error = 0.0
    for record_index, record in enumerate(records, 1):
        datum = mapper(record)
        extracted = extract_query_activations(model, datum, not args.no_amp)
        maximum_logit_error = max(
            maximum_logit_error, float(extracted["query_logits_max_abs_error"])
        )
        instances = datum["instances"].to(model.device)
        positive, _, _, best_gt = select_queries(
            extracted, instances, known_to_fold, -1, selection_args,
            model.test_topk_per_image,
        )
        if positive:
            labels = instances.gt_classes.detach().cpu().tolist()
            if any(int(labels[int(best_gt[query])]) not in known_to_fold for query in positive):
                raise RuntimeError("Non-ID class encountered during ViM training extraction")
            query_tensor = torch.tensor(positive, device=model.device, dtype=torch.long)
            features.append(extracted["query_features"][query_tensor].float().cpu())
            logits.append(extracted["query_logits"][query_tensor].float().cpu())
            image_ids.append(torch.full(
                (len(positive),), int(record["image_id"]), dtype=torch.long
            ))
            query_ids.append(torch.tensor(positive, dtype=torch.long))
        images.append({
            "split": args.split, "image_id": int(record["image_id"]),
            "file_name": str(record["file_name"]),
        })
        if record_index % 10 == 0 or record_index == len(records):
            print(
                f"[vim-extract:{args.split}] {record_index}/{len(records)} "
                f"known_queries={sum(len(values) for values in features)}", flush=True,
            )
        del extracted, datum, instances
    if not features:
        raise RuntimeError("The ID subset produced no known-GT-matched queries")
    maximum_logit_error = float(maximum_logit_error)
    if maximum_logit_error > 0.05:
        raise RuntimeError(f"FP32 query logits differ from native logits by {maximum_logit_error}")
    payload = {
        "format_version": 1,
        "features": torch.cat(features), "logits": torch.cat(logits),
        "image_ids": torch.cat(image_ids), "query_ids": torch.cat(query_ids),
        "classifier_weight": model.sem_seg_head.predictor.class_embed.weight.detach().float().cpu(),
        "classifier_bias": model.sem_seg_head.predictor.class_embed.bias.detach().float().cpu(),
    }
    validate_image_features(payload["features"], payload["logits"])
    payload["metadata"] = {
        **detector_provenance(args),
        "split": args.split, "role": "known_training_queries_only",
        "images_per_split": args.images_per_split, "images": images,
        "image_count": len(images), "known_query_count": len(payload["features"]),
        "annotation_sha256": annotation_provenance(args),
        "feature_source": "last decoder FFN -> linear2 -> residual+norm3 -> decoder.norm -> decoder_norm -> class_embed input",
        "logit_source": "FP32 class_embed(query_features)",
        "query_logits_max_abs_error": maximum_logit_error,
        "seed": args.seed, "target_ood_used_for_fitting": False,
    }
    return payload


@torch.no_grad()
def extract_evaluation(model, mapper, args) -> dict:
    if args.cache is None:
        raise SystemExit("--cache is required for ood_dev query extraction")
    dataset = CandidateCache(args.cache)
    manifest = dataset.manifest
    if manifest.get("splits") != [args.split] or not manifest.get("save_gt_ids"):
        raise SystemExit("Evaluation requires a complete GT-aware cache for ood_dev")
    query_mapping = cache_query_mapping(dataset)
    records = load_records(
        args.data_root, args.split, include_unknown=True, output=args.output.parent,
        image_root=args.image_root, preserve_gt_ids=False,
    )
    if len(records) != manifest["num_images"]:
        raise SystemExit("Source records and cache image counts differ")
    classifier = model.sem_seg_head.predictor.class_embed
    feature_dimension = int(classifier.weight.shape[1])
    class_count = int(classifier.weight.shape[0])
    features = torch.full((len(dataset), feature_dimension), torch.nan, dtype=torch.float32)
    logits = torch.full((len(dataset), class_count), torch.nan, dtype=torch.float32)
    fill_count = torch.zeros(len(dataset), dtype=torch.int16)
    seen_images, images = set(), []
    maximum_logit_error = 0.0
    for record_index, record in enumerate(records, 1):
        image_id = int(record["image_id"])
        if image_id not in query_mapping:
            raise RuntimeError(f"Image {image_id} is absent from the existing cache")
        datum = mapper(record)
        extracted = extract_query_activations(model, datum, not args.no_amp)
        maximum_logit_error = max(
            maximum_logit_error, float(extracted["query_logits_max_abs_error"])
        )
        rows_by_query = query_mapping[image_id]
        queries = torch.tensor(list(rows_by_query), dtype=torch.long)
        rows = torch.tensor(list(rows_by_query.values()), dtype=torch.long)
        if bool((queries >= len(extracted["query_features"])).any()):
            raise RuntimeError(f"Cached query index exceeds detector queries for image {image_id}")
        features[rows] = extracted["query_features"].detach().float().cpu()[queries]
        logits[rows] = extracted["query_logits"].detach().float().cpu()[queries]
        fill_count[rows] += 1
        seen_images.add(image_id)
        images.append({
            "split": args.split, "image_id": image_id,
            "file_name": str(record["file_name"]),
        })
        if record_index % 10 == 0 or record_index == len(records):
            print(
                f"[vim-extract:{args.split}] {record_index}/{len(records)} "
                f"filled={int((fill_count > 0).sum())}/{len(dataset)}", flush=True,
            )
        del extracted, datum
    complete = (
        len(seen_images) == manifest["num_images"]
        and bool((fill_count == 1).all())
        and bool(torch.isfinite(features).all())
        and bool(torch.isfinite(logits).all())
    )
    if not complete:
        raise RuntimeError(
            f"Incomplete ViM query alignment: missing={int((fill_count == 0).sum())}, "
            f"duplicated={int((fill_count > 1).sum())}, "
            f"images={len(seen_images)}/{manifest['num_images']}"
        )
    maximum_logit_error = float(maximum_logit_error)
    if maximum_logit_error > 0.05:
        raise RuntimeError(f"FP32 query logits differ from native logits by {maximum_logit_error}")
    validate_image_features(features, logits)
    return {
        "format_version": 1, "features": features, "logits": logits,
        "classifier_weight": classifier.weight.detach().float().cpu(),
        "classifier_bias": classifier.bias.detach().float().cpu(),
        "metadata": {
            **detector_provenance(args),
            "split": args.split, "role": "evaluation_queries_only_no_fitting",
            "images": images, "image_count": len(images),
            "annotation_sha256": annotation_provenance(args),
            "cache": str(args.cache.resolve()),
            "cache_manifest_sha256": sha256(args.cache / "manifest.json"),
            "cache_rows": len(dataset), "rows_missing": int((fill_count == 0).sum()),
            "rows_duplicated": int((fill_count > 1).sum()), "complete": complete,
            "feature_source": "actual final MaskDINO class_embed input; not 768-D region features",
            "logit_source": "FP32 class_embed(query_features)",
            "query_logits_max_abs_error": maximum_logit_error,
            "candidate_policy": "Original cache rows and confidence-greedy GT matches unchanged",
            "seed": args.seed, "target_ood_used_for_fitting": False,
        },
    }


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing ViM queries: {args.output}")
    if args.images_per_split != 256 and args.split in ("train", "train_crop"):
        raise SystemExit("The declared ViM fit uses exactly 256 images per training split")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, cfg = build_frozen_detector(args.config, args.weights, args.device)
    mapper = build_mapper(cfg, training_augmentation=False)
    payload = (
        extract_training(model, mapper, args) if args.split in ("train", "train_crop")
        else extract_evaluation(model, mapper, args)
    )
    atomic_save(payload, args.output)
    summary = dict(payload["metadata"])
    summary.pop("images", None)
    summary.update({
        "status": "completed", "output": str(args.output.resolve()),
        "features_shape": list(payload["features"].shape),
        "logits_shape": list(payload["logits"].shape),
    })
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return payload


if __name__ == "__main__":
    main()
