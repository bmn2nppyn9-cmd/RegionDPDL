#!/usr/bin/env python3
"""Cache frozen MaskDINO candidate-region descriptors for RegionDPDL training.

Example (run from the repository root):
  python scripts/cache_region_features.py \
    --config /path/to/maskdino_r50_config.yaml \
    --weights /path/to/maskdino_r50.pth \
    --data-root data/OpenSet5 --splits train train_crop \
    --output output/region_dpdl/cache_train

For a leave-one-class-out fold, pass that fold detector and e.g.
  --known-original-ids 1 2 3 4 --holdout-original-id 0
The held class is labelled unknown; it is never a normal/background region.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.data import GT_CACHE_VERSION, ShardWriter
from mask_dpdl.detector import build_frozen_detector, extract_all_queries, query_mask_ious

KNOWN_CLASSES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]
UNKNOWN_CLASSES = ["未熔合", "夹钨", "焊瘤", "内凹"]
UNKNOWN_ORIGINAL_IDS = tuple(
    range(len(KNOWN_CLASSES), len(KNOWN_CLASSES) + len(UNKNOWN_CLASSES))
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--include-unknown", action="store_true",
                        help="Merge each split's unknown_instances.json annotations into registration")
    parser.add_argument("--image-root", type=Path, default=None,
                        help="Optional shared image directory (e.g. ood_test/images for ood_dev/ood_final)")
    parser.add_argument("--splits", nargs="+", default=["train", "train_crop"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--known-original-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="Original zero-based classes represented by this detector")
    parser.add_argument("--holdout-original-id", type=int, default=-1,
                        help="Original class treated as fold-out unknown; -1 for final B0")
    parser.add_argument("--query-mode", choices=["all", "top100"], default="all")
    parser.add_argument("--positive-iou", type=float, default=0.5)
    parser.add_argument("--ignore-iou", type=float, default=0.1)
    parser.add_argument("--max-positives-per-class", type=int, default=16,
                        help="Per-image/class matched-query cap; 0 keeps every matched query")
    parser.add_argument("--save-gt-ids", action="store_true",
                        help="Write cache v2 with source GT identity and greedy one-to-one matches")
    parser.add_argument("--negatives-per-image", type=int, default=32)
    parser.add_argument("--ring-kernel", type=int, default=9)
    parser.add_argument("--query-chunk", type=int, default=32)
    parser.add_argument("--images-per-shard", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=0, help="Evenly sampled smoke-test limit per split")
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume after complete contiguous shards; existing shards and .tmp files are left untouched",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def merge_coco_with_unknown(known_path: Path, unknown_path: Path, output_path: Path) -> Path:
    """Create registration-only COCO JSON without modifying either source file."""
    known = json.loads(known_path.read_text(encoding="utf-8"))
    unknown = json.loads(unknown_path.read_text(encoding="utf-8"))
    known_categories = sorted(
        (dict(category) for category in known.get("categories", [])),
        key=lambda category: category["id"],
    )
    unknown_categories = sorted(
        (dict(category) for category in unknown.get("categories", [])),
        key=lambda category: category["id"],
    )
    if [category["id"] for category in known_categories] != [1, 2, 3, 4, 5]:
        raise ValueError(f"Expected known COCO category ids 1..5 in {known_path}")
    if [category["id"] for category in unknown_categories] != [1, 2, 3, 4]:
        raise ValueError(f"Expected unknown COCO category ids 1..4 in {unknown_path}")

    category_mapping = {
        category["id"]: len(KNOWN_CLASSES) + index + 1
        for index, category in enumerate(unknown_categories)
    }
    remapped_categories = []
    for index, category in enumerate(unknown_categories):
        remapped_categories.append({
            **category,
            "id": category_mapping[category["id"]],
            "name": UNKNOWN_CLASSES[index],
            "supercategory": "unknown",
        })

    known_annotations = known.get("annotations", [])
    unknown_annotations = unknown.get("annotations", [])
    image_ids = {image["id"] for image in known.get("images", [])}
    missing_image_ids = sorted(
        {annotation["image_id"] for annotation in unknown_annotations} - image_ids
    )
    if missing_image_ids:
        raise ValueError(
            f"Unknown annotations reference images absent from {known_path}: {missing_image_ids}"
        )

    # Registration does not rely on source annotation ids, so sequential ids are
    # the simplest way to guarantee uniqueness across both annotation files.
    annotations = []
    for annotation_id, source in enumerate(known_annotations + unknown_annotations, 1):
        annotation = dict(source)
        annotation["id"] = annotation_id
        if annotation_id > len(known_annotations):
            annotation["category_id"] = category_mapping[annotation["category_id"]]
        annotations.append(annotation)
    merged = {
        **known,
        "images": known.get("images", []),
        "annotations": annotations,
        "categories": known_categories + remapped_categories,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    return output_path


def greedy_instance_assignment(
    ious: torch.Tensor,
    confidence: torch.Tensor,
    positive: list[int],
    iou_threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score-ordered, class-agnostic, one-to-one query-to-GT assignment."""
    matched_gt = torch.full((ious.shape[0],), -1, dtype=torch.long, device=ious.device)
    matched_iou = ious.new_zeros(ious.shape[0])
    used_gt = set()
    query_order = sorted(positive, key=lambda query: (-float(confidence[query]), int(query)))
    for query in query_order:
        gt_order = torch.argsort(ious[query], descending=True, stable=True).tolist()
        for gt_index in gt_order:
            if gt_index not in used_gt and float(ious[query, gt_index]) >= iou_threshold:
                used_gt.add(gt_index)
                matched_gt[query] = gt_index
                matched_iou[query] = ious[query, gt_index]
                break
    return matched_gt, matched_iou


def instance_source_gt_ids(record: dict, instances) -> list[str]:
    """Recover stable source IDs after mapper filtering, never by class or position."""
    if not instances.has("gt_source_ids"):
        raise RuntimeError("The mapper did not preserve gt_source_ids; cannot create a GT-aware cache")
    source_ids = instances.gt_source_ids.detach().cpu().tolist()
    if len(source_ids) != len(instances):
        raise RuntimeError("Mapper GT identity and instance counts are misaligned")
    mapping = record.get("_gt_id_map", {})
    try:
        return [mapping[int(source_id)] for source_id in source_ids]
    except KeyError as error:
        raise RuntimeError(f"Unknown transformed source annotation ID: {error}") from error


def candidate_label(
    original_class: int,
    known_to_fold: dict[int, int],
    holdout: int,
    include_unknown: bool = False,
) -> tuple[int, int, int]:
    """Return known_class_id, unknown, valid for one matched/background candidate."""
    original_class = int(original_class)
    if original_class == -1:
        return -1, 0, 0
    if include_unknown and original_class in UNKNOWN_ORIGINAL_IDS:
        return -2, 1, 1
    is_unknown = int(original_class == holdout)
    return known_to_fold.get(original_class, -2), is_unknown, 1


def restore_source_parent_ids(records: list[dict], annotation_path: Path) -> list[dict]:
    """Restore custom parent IDs omitted by Detectron2 COCO registration."""
    images = json.loads(annotation_path.read_text(encoding="utf-8"))["images"]
    source_by_id = {}
    for image in images:
        image_id = int(image["id"])
        if image_id in source_by_id:
            raise ValueError(f"Duplicate source image ID {image_id} in {annotation_path}")
        source_by_id[image_id] = image
    for record in records:
        source = source_by_id.get(int(record["image_id"]))
        if source is None or Path(record["file_name"]).name != Path(source["file_name"]).name:
            raise ValueError(f"Cannot match a registered image to its source in {annotation_path}")
        record["parent_id"] = str(
            source.get("parent_id") or Path(source["file_name"]).stem.split("__x")[0]
        )
    return records


def load_records(
    data_root: Path,
    split: str,
    include_unknown: bool = False,
    output: Path | None = None,
    image_root: Path | None = None,
    preserve_gt_ids: bool = False,
):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances

    annotation_path = data_root / split / "instances.json"
    thing_classes = KNOWN_CLASSES
    name = f"mask_dpdl_cache_{split}"
    if include_unknown:
        if output is None:
            raise ValueError("output is required when include_unknown=True")
        annotation_path = merge_coco_with_unknown(
            annotation_path,
            data_root / split / "unknown_instances.json",
            output / "registration_annotations" / f"{split}_with_unknown.json",
        )
        thing_classes = KNOWN_CLASSES + UNKNOWN_CLASSES
        identity = f"{annotation_path.resolve()}\0{Path(image_root).resolve() if image_root else ''}"
        name += f"_unknown_{hashlib.sha256(identity.encode()).hexdigest()[:12]}"
    resolved_image_root = image_root if image_root is not None else data_root / split / "images"
    if name not in MetadataCatalog.list():
        register_coco_instances(
            name, {}, str(annotation_path), str(resolved_image_root)
        )
    MetadataCatalog.get(name).set(thing_classes=thing_classes)
    records = list(DatasetCatalog.get(name))
    if not records:
        raise RuntimeError(f"Empty dataset: {data_root / split}")
    records = restore_source_parent_ids(records, annotation_path)
    if preserve_gt_ids:
        source_annotations = [
            ("known", annotation)
            for annotation in json.loads(
                (data_root / split / "instances.json").read_text(encoding="utf-8")
            )["annotations"]
        ]
        if include_unknown:
            source_annotations.extend(
                ("unknown", annotation)
                for annotation in json.loads(
                    (data_root / split / "unknown_instances.json").read_text(encoding="utf-8")
                )["annotations"]
            )
        registered = json.loads(annotation_path.read_text(encoding="utf-8"))["annotations"]
        if len(registered) != len(source_annotations):
            raise RuntimeError("Registration changed the annotation count; cannot preserve GT identity")
        identity_by_registered_id = {
            int(merged["id"]): f"{source}:{annotation['id']}"
            for merged, (source, annotation) in zip(registered, source_annotations)
        }
        registered_by_image = {}
        for annotation in registered:
            registered_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
        for record in records:
            record["_preserve_gt_ids"] = True
            record["_gt_id_map"] = {}
            record["_gt_class_by_id"] = {}
            expected = registered_by_image.get(int(record["image_id"]), [])
            annotations = record.get("annotations", [])
            if len(annotations) != len(expected):
                raise RuntimeError("Detectron2 changed annotation counts before GT identity recovery")
            for annotation, merged in zip(annotations, expected):
                if (
                    int(annotation["category_id"]) != int(merged["category_id"]) - 1
                    or not np.allclose(annotation["bbox"], merged["bbox"])
                    or annotation.get("segmentation") != merged.get("segmentation")
                ):
                    raise RuntimeError("Detectron2 annotation order or content differs from registration")
                source_id = int(merged["id"])
                annotation["gt_source_id"] = source_id
                gt_id = identity_by_registered_id[source_id]
                record["_gt_id_map"][source_id] = gt_id
                record["_gt_class_by_id"][gt_id] = int(annotation["category_id"])
    return records


def build_mapper(cfg, training_augmentation: bool):
    from detectron2.data.detection_utils import build_augmentation

    if cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_lsj":
        from maskdino.data.dataset_mappers.coco_instance_new_baseline_dataset_mapper import (
            COCOInstanceNewBaselineDatasetMapper, build_transform_gen,
        )
        generators = (
            build_transform_gen(cfg, True) if training_augmentation
            else build_augmentation(cfg, False)
        )
        # is_train=True is intentional: it preserves transformed GT for IoU matching.
        return COCOInstanceNewBaselineDatasetMapper(
            is_train=True, tfm_gens=generators, image_format=cfg.INPUT.FORMAT
        )

    from detectron2.data import DatasetMapper
    from detectron2.data import transforms as T
    mapper = DatasetMapper(cfg, is_train=True)
    mapper.use_instance_mask = True
    mapper.instance_mask_format = "bitmask"
    if not training_augmentation:
        mapper.augmentations = T.AugmentationList(build_augmentation(cfg, False))
    def map_with_identity(record):
        datum = mapper(record)
        if record.get("_preserve_gt_ids", False):
            source_ids = [
                int(annotation["gt_source_id"])
                for annotation in record.get("annotations", [])
                if annotation.get("iscrowd", 0) == 0
            ]
            instances = datum.get("instances")
            if instances is None or len(instances) != len(source_ids):
                raise RuntimeError("The generic mapper filtered GT instances; identity cannot be inferred")
            instances.set("gt_source_ids", torch.tensor(source_ids, dtype=torch.int64))
        return datum
    return map_with_identity


def select_queries(
    extracted: dict,
    instances,
    known_to_fold: dict[int, int],
    holdout: int,
    args,
    topk: int,
    return_ious: bool = False,
) -> tuple:
    ious = query_mask_ious(
        extracted["mask_logits"], instances, extracted["valid_size"], extracted["padded_size"]
    )
    if ious.shape[1]:
        best_iou, best_gt = ious.max(dim=1)
    else:
        best_iou = extracted["confidence"].new_zeros(extracted["confidence"].shape)
        best_gt = extracted["confidence"].new_zeros(extracted["confidence"].shape, dtype=torch.long)
    allowed = torch.ones_like(best_iou, dtype=torch.bool)
    if args.query_mode == "top100":
        probabilities = extracted["class_probabilities"]
        flat_indices = torch.topk(probabilities.flatten(), min(topk, probabilities.numel())).indices
        allowed[:] = False
        allowed[torch.unique(flat_indices // probabilities.shape[1])] = True
    positive = torch.nonzero(allowed & (best_iou >= args.positive_iou), as_tuple=False).flatten().tolist()
    background = torch.nonzero(allowed & (best_iou < args.ignore_iou), as_tuple=False).flatten().tolist()
    if return_ious:
        return positive, background, best_iou, best_gt, ious
    return positive, background, best_iou, best_gt


def balanced_background(background: list[int], confidence: torch.Tensor, count: int, seed: int) -> list[int]:
    if len(background) <= count:
        return background
    rng = np.random.default_rng(seed)
    values = confidence.detach().cpu().numpy()
    ranked = sorted(background, key=lambda index: -float(values[index]))
    hard_pool = ranked[: min(len(ranked), count * 4)]
    hard_count = count // 2
    hard = rng.choice(hard_pool, hard_count, replace=False).tolist() if hard_count else []
    remaining = [index for index in background if index not in set(hard)]
    random_count = count - len(hard)
    random_part = rng.choice(remaining, random_count, replace=False).tolist() if random_count else []
    return hard + random_part


def restore_shards(
    writer: ShardWriter,
    records_by_split: list[list[dict]],
    known_to_fold: dict[int, int],
    holdout: int,
    include_unknown: bool = False,
    save_gt_ids: bool = False,
) -> dict[str, int]:
    """Validate and restore a crashed cache without modifying any existing shard."""
    if writer.shards or writer.samples or writer.total_images or writer.pending_images:
        raise RuntimeError("Cannot resume into a writer that already contains data")

    shard_paths = {}
    for path in writer.output.iterdir():
        match = re.fullmatch(r"shard_(\d{5,})\.pt", path.name)
        if match:
            shard_paths[int(match.group(1))] = path
    indices = sorted(shard_paths)
    if not indices:
        raise RuntimeError(f"Cannot resume: no complete shard_XXXXX.pt files in {writer.output}")
    if indices != list(range(len(indices))):
        raise RuntimeError(
            f"Cannot resume: shard indices are not contiguous starting at zero; found {indices}"
        )

    ordered_records = [
        (split_id, record)
        for split_id, records in enumerate(records_by_split)
        for record in records
    ]
    recovered_images = len(indices) * writer.images_per_shard
    if recovered_images > len(ordered_records):
        raise RuntimeError(
            "Cannot resume: cached image count exceeds the selected dataset; check --splits, "
            "--max-images, and --images-per-shard"
        )

    tensor_fields = tuple(writer.tensor_fields)
    string_fields = tuple(writer.string_fields)
    feature_dimension = int(writer.metadata["feature_dimension"])
    totals = {"positive": 0, "unknown": 0, "background": 0, "images": recovered_images}
    if save_gt_ids:
        totals["matched_instances"] = 0
    recovered_shards = []
    resolved_file_names = {}

    def resolve_file_name(file_name: str) -> str:
        resolved = resolved_file_names.get(file_name)
        if resolved is None:
            resolved = str(Path(file_name).resolve())
            resolved_file_names[file_name] = resolved
        return resolved

    for shard_position, shard_index in enumerate(indices, 1):
        shard_start = time.monotonic()
        path = shard_paths[shard_index]
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:
            raise RuntimeError(f"Cannot resume: failed to load {path}: {error}") from error
        if not isinstance(payload, dict) or any(
            field not in payload for field in (*tensor_fields, *string_fields)
        ):
            raise RuntimeError(f"Cannot resume: incomplete or invalid shard payload in {path}")
        if any(not isinstance(payload[field], torch.Tensor) for field in tensor_fields):
            raise RuntimeError(f"Cannot resume: non-tensor sample field in {path}")
        if save_gt_ids != (writer.cache_version == GT_CACHE_VERSION):
            raise RuntimeError("Cannot resume: --save-gt-ids and cache versions are inconsistent")
        features = payload["features"]
        if features.ndim > 0 and features.shape[0] == 0:
            raise RuntimeError(f"Cannot resume: empty shard {path}")
        if features.ndim != 2 or features.shape[1] != feature_dimension:
            raise RuntimeError(
                f"Cannot resume: incompatible feature shape {tuple(features.shape)} in {path}; "
                f"expected (N, {feature_dimension})"
            )
        num_samples = int(features.shape[0])
        for field in tensor_fields:
            if field in ("features", "boxes"):
                continue
            if payload[field].ndim != 1 or int(payload[field].shape[0]) != num_samples:
                raise RuntimeError(f"Cannot resume: inconsistent {field} shape in {path}")
        for field in writer.optional_tensor_fields:
            if field in payload and (
                not isinstance(payload[field], torch.Tensor)
                or payload[field].ndim != 1
                or int(payload[field].shape[0]) != num_samples
            ):
                raise RuntimeError(f"Cannot resume: inconsistent optional {field} shape in {path}")
        if (
            payload["boxes"].ndim != 2
            or payload["boxes"].shape[0] != num_samples
            or payload["boxes"].shape[1] != 4
        ):
            raise RuntimeError(f"Cannot resume: invalid boxes shape in {path}")
        if any(
            not isinstance(payload[field], list) or len(payload[field]) != num_samples
            for field in string_fields
        ):
            raise RuntimeError(f"Cannot resume: inconsistent image metadata in {path}")

        class_id = payload["class_id"].to(dtype=torch.long)
        known_class_id = payload["known_class_id"].to(dtype=torch.long)
        unknown = payload["unknown"].to(dtype=torch.long)
        valid = payload["valid"].to(dtype=torch.long)
        if not bool(((valid == 0) | (valid == 1)).all()) or not bool(
            ((unknown == 0) | (unknown == 1)).all()
        ):
            raise RuntimeError(f"Cannot resume: invalid valid/unknown flags in {path}")
        positive = valid == 1
        external_unknown = torch.zeros_like(class_id, dtype=torch.bool)
        for unknown_class in UNKNOWN_ORIGINAL_IDS:
            external_unknown |= class_id == unknown_class
        expected_known = torch.full_like(class_id, -2)
        for original_class, fold_class in known_to_fold.items():
            expected_known[class_id == original_class] = fold_class
        if include_unknown:
            expected_known[external_unknown] = -2
        expected_known[~positive] = -1
        expected_unknown = (
            (class_id == holdout).to(dtype=torch.long)
            if holdout >= 0 else torch.zeros_like(class_id)
        )
        if include_unknown:
            expected_unknown[external_unknown] = 1
        expected_unknown[~positive] = 0
        if (
            not torch.equal(known_class_id, expected_known)
            or not torch.equal(unknown, expected_unknown)
            or bool((class_id[~positive] != -1).any())
        ):
            raise RuntimeError(
                f"Cannot resume: cached labels are incompatible with --known-original-ids, "
                f"--holdout-original-id, or --include-unknown in {path}"
            )

        first_image = shard_index * writer.images_per_shard
        expected_records = ordered_records[first_image:first_image + writer.images_per_shard]
        expected_positions = {}
        for position, (split_id, record) in enumerate(expected_records):
            parent_id = str(
                record.get("parent_id") or Path(record["file_name"]).stem.split("__x")[0]
            )
            identity = (
                split_id, int(record["image_id"]),
                resolve_file_name(str(record["file_name"])), parent_id,
            )
            if identity in expected_positions:
                raise RuntimeError(f"Cannot resume: duplicate dataset identity for {path}")
            expected_positions[identity] = position
        previous_position = -1
        split_ids = payload["split_id"].to(dtype=torch.long).tolist()
        image_ids = payload["image_id"].to(dtype=torch.long).tolist()
        matched_by_image = set()
        for row in range(num_samples):
            identity = (
                split_ids[row], image_ids[row],
                resolve_file_name(payload["file_name"][row]), payload["parent_id"][row],
            )
            if identity not in expected_positions:
                raise RuntimeError(
                    f"Cannot resume: sample {row} in {path} does not match the selected data order; "
                    "check --data-root, --splits, --max-images, and --images-per-shard"
                )
            position = expected_positions[identity]
            if position < previous_position:
                raise RuntimeError(f"Cannot resume: samples are out of image order in {path}")
            previous_position = position
            if save_gt_ids:
                class_by_id = expected_records[position][1].get("_gt_class_by_id", {})
                gt_id = payload["gt_id"][row]
                matched_id = payload["matched_gt_id"][row]
                if valid[row] and class_by_id.get(gt_id) != int(class_id[row]):
                    raise RuntimeError(f"Cannot resume: incorrect source GT identity in {path}")
                if not valid[row] and gt_id:
                    raise RuntimeError(f"Cannot resume: background has a GT identity in {path}")
                if matched_id:
                    match_key = (split_ids[row], image_ids[row], matched_id)
                    match_iou = float(payload["matched_iou"][row])
                    if (
                        not valid[row]
                        or matched_id not in class_by_id
                        or match_key in matched_by_image
                        or not writer.metadata["positive_iou"] <= match_iou <= 1.0
                        or match_iou > float(payload["iou"][row]) + 1e-6
                    ):
                        raise RuntimeError(f"Cannot resume: invalid one-to-one GT match in {path}")
                    matched_by_image.add(match_key)
                    totals["matched_instances"] += 1
                elif float(payload["matched_iou"][row]) != 0.0:
                    raise RuntimeError(f"Cannot resume: unmatched query has match IoU in {path}")

        recovered_shards.append({
            "file": path.name,
            "num_samples": num_samples,
            "known_class_id": known_class_id.tolist(),
            "unknown": unknown.tolist(),
            "valid": valid.tolist(),
            "optional_fields": [
                field for field in writer.optional_tensor_fields if field in payload
            ],
        })
        totals["positive"] += int(positive.sum())
        totals["unknown"] += int(unknown.sum())
        totals["background"] += int((~positive).sum())
        print(
            f"[resume {shard_position}/{len(indices)}] {path.name} "
            f"samples={num_samples} elapsed={time.monotonic() - shard_start:.2f}s",
            flush=True,
        )

    writer.shards = recovered_shards
    writer.total_images = recovered_images
    writer.samples = []
    writer.pending_images = 0
    return totals


def main():
    args = parse_args()
    if not (0 <= args.ignore_iou < args.positive_iou <= 1):
        raise SystemExit("Require 0 <= ignore-iou < positive-iou <= 1")
    if args.max_positives_per_class < 0:
        raise SystemExit("--max-positives-per-class must be >= 0; zero means unlimited")
    if args.output.joinpath("manifest.json").exists():
        raise SystemExit(f"Cache already exists: {args.output}; choose a new output directory")
    if args.holdout_original_id >= 0 and args.holdout_original_id in args.known_original_ids:
        raise SystemExit("The held-out class must not be listed as detector-known")
    known_to_fold = {original: index for index, original in enumerate(args.known_original_ids)}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, cfg = build_frozen_detector(args.config, args.weights, args.device)
    mapper = build_mapper(cfg, training_augmentation=False)
    metadata = {
        "config": str(args.config.resolve()),
        "weights": str(args.weights.resolve()),
        "data_root": str(args.data_root.resolve()),
        "splits": args.splits,
        "feature_dimension": 4 * cfg.MODEL.SEM_SEG_HEAD.MASK_DIM,
        "known_classes": KNOWN_CLASSES,
        "unknown_classes": UNKNOWN_CLASSES if args.include_unknown else [],
        "unknown_original_ids": list(UNKNOWN_ORIGINAL_IDS) if args.include_unknown else [],
        "include_unknown": args.include_unknown,
        "image_root": str(args.image_root.resolve()) if args.image_root else None,
        "known_original_ids": args.known_original_ids,
        "holdout_original_id": args.holdout_original_id,
        "query_mode": args.query_mode,
        "positive_iou": args.positive_iou,
        "ignore_iou": args.ignore_iou,
        "ring_kernel": args.ring_kernel,
        "max_positives_per_class": args.max_positives_per_class,
        "candidate_policy": "Matched queries; ambiguous IoU discarded; hard+random normal queries",
        "save_gt_ids": args.save_gt_ids,
        "amp_enabled": not args.no_amp,
        "seed": args.seed,
        "query_chunk": args.query_chunk,
        "negatives_per_image": args.negatives_per_image,
    }
    if args.save_gt_ids:
        metadata.update({
            "gt_id_schema": "known:<source annotation id> or unknown:<source annotation id>",
            "matching": "gt_id=best mask-IoU GT; matched_gt_id=confidence-ordered class-agnostic greedy one-to-one GT",
            "annotation_sha256": {
                split: {
                    kind: hashlib.sha256(
                        (args.data_root / split / filename).read_bytes()
                    ).hexdigest()
                    for kind, filename in [("known", "instances.json")] + (
                        [("unknown", "unknown_instances.json")] if args.include_unknown else []
                    )
                }
                for split in args.splits
            },
        })
    resume_records = None
    if args.resume:
        resume_records = []
        for split in args.splits:
            records = load_records(
                args.data_root, split, args.include_unknown, args.output, args.image_root,
                preserve_gt_ids=args.save_gt_ids,
            )
            if args.max_images and len(records) > args.max_images:
                indices = np.linspace(0, len(records) - 1, args.max_images, dtype=int)
                records = [records[index] for index in indices]
            resume_records.append(records)

    temporary_suffix = f".resume-{time.time_ns()}.tmp" if args.resume else ".tmp"
    writer = ShardWriter(
        args.output, metadata, args.images_per_shard, temporary_suffix=temporary_suffix,
        cache_version=GT_CACHE_VERSION if args.save_gt_ids else 1,
    )
    totals = {"positive": 0, "unknown": 0, "background": 0, "images": 0}
    remaining_cached_images = 0
    if args.resume:
        totals = restore_shards(
            writer, resume_records, known_to_fold, args.holdout_original_id, args.include_unknown,
            save_gt_ids=args.save_gt_ids,
        )
        remaining_cached_images = totals["images"]
        print(
            f"[resume] restored {len(writer.shards)} shards, {totals['images']} images, "
            f"{totals['positive'] + totals['background']} samples",
            flush=True,
        )
    if args.save_gt_ids:
        totals["matched_instances"] = 0
    start_time = time.monotonic()
    with torch.no_grad():
        for split_id, split in enumerate(args.splits):
            if args.resume:
                records = resume_records[split_id]
            else:
                records = load_records(
                    args.data_root, split, args.include_unknown, args.output, args.image_root,
                    preserve_gt_ids=args.save_gt_ids,
                )
                if args.max_images and len(records) > args.max_images:
                    indices = np.linspace(0, len(records) - 1, args.max_images, dtype=int)
                    records = [records[index] for index in indices]
            for record_index, record in enumerate(records, 1):
                if remaining_cached_images:
                    remaining_cached_images -= 1
                    continue
                datum = mapper(record)
                extracted = extract_all_queries(
                    model, datum, args.ring_kernel, args.query_chunk, not args.no_amp
                )
                instances = datum["instances"].to(model.device)
                selection = select_queries(
                    extracted, instances, known_to_fold, args.holdout_original_id,
                    args, model.test_topk_per_image, return_ious=args.save_gt_ids,
                )
                positive, background, best_iou, best_gt = selection[:4]
                source_gt_ids = None
                matched_gt = matched_iou = None
                if args.save_gt_ids:
                    source_gt_ids = instance_source_gt_ids(record, instances)
                    matched_gt, matched_iou = greedy_instance_assignment(
                        selection[4], extracted["confidence"], positive, args.positive_iou
                    )
                by_class: dict[int, list[int]] = {}
                labels = instances.gt_classes.detach().cpu().tolist()
                for query in positive:
                    original_class = int(labels[int(best_gt[query])])
                    by_class.setdefault(original_class, []).append(query)
                selected_positive = []
                for original_class, queries in by_class.items():
                    queries.sort(key=lambda query: -float(best_iou[query]))
                    selected_positive.extend(
                        queries if args.max_positives_per_class == 0
                        else queries[:args.max_positives_per_class]
                    )
                if args.save_gt_ids:
                    totals["matched_instances"] += sum(
                        int(matched_gt[query]) >= 0 for query in selected_positive
                    )
                selected_background = balanced_background(
                    background, extracted["confidence"], args.negatives_per_image,
                    args.seed + split_id * 1000003 + int(record["image_id"])
                )
                samples = []
                parent_id = str(record.get("parent_id") or Path(record["file_name"]).stem.split("__x")[0])
                for query in selected_positive:
                    original_class = labels[int(best_gt[query])]
                    fold_class, is_unknown, valid = candidate_label(
                        original_class, known_to_fold, args.holdout_original_id, args.include_unknown
                    )
                    samples.append((query, original_class, fold_class, is_unknown, valid))
                    totals["positive"] += 1
                    totals["unknown"] += is_unknown
                for query in selected_background:
                    fold_class, is_unknown, valid = candidate_label(
                        -1, known_to_fold, args.holdout_original_id, args.include_unknown
                    )
                    samples.append((query, -1, fold_class, is_unknown, valid))
                    totals["background"] += 1
                rows = []
                for query, original_class, fold_class, is_unknown, valid in samples:
                    row = {
                        "features": extracted["features"][query].half().cpu(),
                        "confidence": extracted["confidence"][query].float().cpu(),
                        "class_confidence": extracted["class_confidence"][query].float().cpu(),
                        "mask_quality": extracted["mask_quality"][query].float().cpu(),
                        "mask_area": extracted["mask_area"][query].float().cpu(),
                        "ring_area": extracted["ring_area"][query].float().cpu(),
                        "class_id": torch.tensor(original_class, dtype=torch.int16),
                        "known_class_id": torch.tensor(fold_class, dtype=torch.int16),
                        "unknown": torch.tensor(is_unknown, dtype=torch.uint8),
                        "valid": torch.tensor(valid, dtype=torch.uint8),
                        "query_id": torch.tensor(query, dtype=torch.int16),
                        "image_id": torch.tensor(int(record["image_id"]), dtype=torch.int64),
                        "boxes": extracted["boxes_xyxy"][query].float().cpu(),
                        "iou": best_iou[query].float().cpu(),
                        "split_id": torch.tensor(split_id, dtype=torch.int8),
                        "parent_id": parent_id,
                        "file_name": str(record["file_name"]),
                    }
                    if args.save_gt_ids:
                        best_index = int(best_gt[query]) if valid else -1
                        matched_index = int(matched_gt[query]) if valid else -1
                        row.update({
                            "gt_id": source_gt_ids[best_index] if best_index >= 0 else "",
                            "matched_gt_id": (
                                source_gt_ids[matched_index] if matched_index >= 0 else ""
                            ),
                            "matched_iou": matched_iou[query].float().cpu(),
                        })
                    rows.append(row)
                writer.add_image(rows)
                totals["images"] += 1
                if record_index % 10 == 0 or record_index == len(records):
                    print(
                        f"[cache:{split}] {record_index}/{len(records)} "
                        f"samples={totals['positive'] + totals['background']} "
                        f"unknown={totals['unknown']} elapsed={time.monotonic()-start_time:.1f}s",
                        flush=True,
                    )
                del extracted, datum, instances
    manifest = writer.close()
    summary = {
        "cache": str(args.output.resolve()), "images": totals["images"],
        "samples": manifest["num_samples"], "known_or_foldout_positive": totals["positive"],
        "foldout_unknown": totals["unknown"], "normal_background": totals["background"],
        "elapsed_seconds": time.monotonic() - start_time,
    }
    if args.save_gt_ids:
        summary.update({
            "format_version": GT_CACHE_VERSION,
            "matched_instances": totals["matched_instances"],
            "max_positives_per_class": args.max_positives_per_class,
        })
    (args.output / "cache_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
