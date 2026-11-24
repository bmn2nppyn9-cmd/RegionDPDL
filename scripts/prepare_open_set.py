#!/usr/bin/env python3
"""Prepare a five-known-class MaskDINO dataset with whole-frame unknown holdout."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:  # rasterising polygons is the only OpenCV use in this script
    import cv2
except ImportError:  # keep --help and --audit-only usable without OpenCV
    cv2 = None


KNOWN_CLASSES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]
UNKNOWN_CLASSES = ["未熔合", "夹钨", "焊瘤", "内凹"]
KNOWN_IDS = {name: i + 1 for i, name in enumerate(KNOWN_CLASSES)}
UNKNOWN_IDS = {name: i + 1 for i, name in enumerate(UNKNOWN_CLASSES)}
IGNORED_LABELS = {"焊缝", "伪缺陷"}
IMAGE_EXTENSIONS = {".tif", ".tiff"}


ROOT = Path(__file__).resolve().parents[1]


def default_paths():
    """Locate the raw SWRD release; override with CLI flags or ``SWRD_ROOT``.

    Expected layout under ``$SWRD_ROOT`` (default ``data/SWRD``):
      images/  json/             full radiographs and their labelme JSON files
      crop_images/  crop_jsons/  cropped weld-region views
    """
    root = Path(os.environ.get("SWRD_ROOT", ROOT / "data" / "SWRD"))
    return (root / "images", root / "json", root / "crop_images", root / "crop_jsons")


def parse_args():
    raw_images, raw_labels, crop_images, crop_labels = default_paths()
    output = ROOT / "data" / "OpenSet5"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-images", type=Path, default=raw_images)
    parser.add_argument("--raw-labels", type=Path, default=raw_labels)
    parser.add_argument("--crop-images", type=Path, default=crop_images)
    parser.add_argument("--crop-labels", type=Path, default=crop_labels)
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--tile-width", type=int, default=1200)
    parser.add_argument("--tile-height", type=int, default=1800)
    parser.add_argument("--overlap-x", type=int, default=160)
    parser.add_argument("--overlap-y", type=int, default=128)
    parser.add_argument("--audit-only", action="store_true", help="Scan labels and split counts without writing tiles")
    parser.add_argument("--smoke", action="store_true", help="Prepare a tiny pipeline-check dataset")
    parser.add_argument("--resume", action="store_true", help="Resume deterministic preparation in an existing output directory")
    return parser.parse_args()


def parent_key(stem: str) -> str:
    return re.sub(r"^[AB]_", "", stem, flags=re.IGNORECASE).casefold()


def load_annotation(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def polygon_from_shape(shape, width, height):
    points = shape.get("points")
    if not isinstance(points, list) or len(points) < 3:
        return None
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    points = np.rint(points).astype(np.int32)
    if len(np.unique(points, axis=0)) < 3:
        return None
    return points


def scan_records(args):
    raw_jsons = {p.stem.casefold(): p for p in args.raw_labels.glob("*.json")}
    raw_records = {}
    excluded = Counter()
    for image in sorted(p for p in args.raw_images.iterdir()
                        if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS):
        label = raw_jsons.get(image.stem.casefold())
        if label is None:
            excluded["raw_missing_json"] += 1
            continue
        try:
            annotation_data = load_annotation(label)
            shapes = annotation_data.get("shapes", [])
        except Exception:
            excluded["raw_json_parse_error"] += 1
            continue
        labels = {s.get("label") for s in shapes}
        raw_records[image.stem.casefold()] = {
            "parent_id": image.stem,
            "image": image,
            "annotation": label,
            "shapes": shapes,
            "width": annotation_data.get("imageWidth"),
            "height": annotation_data.get("imageHeight"),
            "labels": labels,
            "known_labels": labels & set(KNOWN_CLASSES),
            "unknown_labels": labels & set(UNKNOWN_CLASSES),
            "raw_unknown_labels": labels & set(UNKNOWN_CLASSES),
            "view": "raw",
        }

    crop_image_root = args.crop_images
    crop_label_root = args.crop_labels
    crop_jsons = {
        p.relative_to(crop_label_root).with_suffix("").as_posix().casefold(): p
        for p in crop_label_root.rglob("*.json")
    }
    crop_shapes = {}
    crop_dimensions = {}
    crop_records = []
    crop_unknown_parents = set()
    crop_parent_labels = defaultdict(set)
    for key, label in crop_jsons.items():
        try:
            annotation_data = load_annotation(label)
            shapes = annotation_data.get("shapes", [])
        except Exception:
            excluded["crop_json_parse_error"] += 1
            continue
        crop_shapes[key] = shapes
        crop_dimensions[key] = (annotation_data.get("imageWidth"), annotation_data.get("imageHeight"))
        parent = parent_key(label.stem)
        labels = {s.get("label") for s in shapes}
        crop_parent_labels[parent].update(labels)
        if labels & set(UNKNOWN_CLASSES):
            crop_unknown_parents.add(parent)

    for image in sorted(p for p in crop_image_root.rglob("*")
                        if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS):
        relative_key = image.relative_to(crop_image_root).with_suffix("").as_posix().casefold()
        label = crop_jsons.get(relative_key)
        shapes = crop_shapes.get(relative_key)
        if label is None or shapes is None:
            excluded["crop_missing_json"] += 1
            continue
        key = parent_key(image.stem)
        record = {
            "parent_id": key,
            "image": image,
            "annotation": label,
            "shapes": shapes,
            "width": crop_dimensions[relative_key][0],
            "height": crop_dimensions[relative_key][1],
            "labels": {s.get("label") for s in shapes},
            "known_labels": {s.get("label") for s in shapes} & set(KNOWN_CLASSES),
            "unknown_labels": {s.get("label") for s in shapes} & set(UNKNOWN_CLASSES),
            "view": "crop",
        }
        crop_records.append(record)

    raw_parent_keys = set(raw_records)
    orphan_crop_parents = {r["parent_id"] for r in crop_records} - raw_parent_keys
    for key in orphan_crop_parents:
        excluded["crop_parent_without_raw_frame"] += sum(r["parent_id"] == key for r in crop_records)

    unknown_parent_keys = set(crop_unknown_parents)
    for key, record in raw_records.items():
        if record["unknown_labels"]:
            unknown_parent_keys.add(key)
        if crop_parent_labels.get(key, set()) & set(UNKNOWN_CLASSES):
            unknown_parent_keys.add(key)

    known_records, unknown_records = [], []
    for key, record in raw_records.items():
        # The full raw frame is the split unit. Crop annotations can only move
        # its parent into the unknown holdout; they never split that parent.
        union_labels = record["labels"] | crop_parent_labels.get(key, set())
        # Known-class split targets come from the canonical raw annotation.
        # Crop annotations are additional training views, not validation truth.
        record["known_labels"] = record["labels"] & set(KNOWN_CLASSES)
        record["unknown_labels"] = union_labels & set(UNKNOWN_CLASSES)
        if key in unknown_parent_keys:
            record["split"] = "ood_test"
            unknown_records.append(record)
        elif record["known_labels"]:
            known_records.append(record)
        else:
            excluded["no_known_or_unknown_target"] += 1

    crop_records_by_parent = defaultdict(list)
    for record in crop_records:
        if record["parent_id"] in raw_parent_keys:
            crop_records_by_parent[record["parent_id"]].append(record)
    for record in unknown_records + known_records:
        record["crop_records"] = crop_records_by_parent.get(record["parent_id"].casefold(), [])
    if len(known_records) < 3:
        raise RuntimeError(f"Too few known-only raw frames for train/val/test: {len(known_records)}")
    if not unknown_records:
        raise RuntimeError("No unknown-class frames were found for OOD testing")

    crop_orphan_jsons = len(set(crop_jsons) - {
        p.relative_to(crop_image_root).with_suffix("").as_posix().casefold()
        for p in crop_image_root.rglob("*")
        if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS
    })
    excluded["crop_json_without_image"] = crop_orphan_jsons
    return raw_records, known_records, unknown_records, excluded


def stratified_split(records, seed, ratios):
    """Greedy multi-label stratification at the independent raw-frame level."""
    rng = random.Random(seed)
    class_counts = Counter(label for r in records for label in r["known_labels"])
    desired = {split: {label: class_counts[label] * ratios[i]
                       for label in KNOWN_CLASSES}
               for i, split in enumerate(("train", "val", "id_test"))}
    actual = {split: Counter() for split in ("train", "val", "id_test")}
    target_size = {split: len(records) * ratios[i]
                   for i, split in enumerate(("train", "val", "id_test"))}
    selected = list(records)
    rng.shuffle(selected)
    selected.sort(key=lambda r: sum(1 / max(class_counts[c], 1) for c in r["known_labels"]), reverse=True)
    output = {"train": [], "val": [], "id_test": []}
    for record in selected:
        labels = record["known_labels"]
        split = max(output, key=lambda name: (
            sum((desired[name][label] - actual[name][label]) / max(desired[name][label], 1)
                for label in labels) / max(len(labels), 1)
            + 0.2 * (target_size[name] - len(output[name])) / max(target_size[name], 1)
            + rng.random() * 1e-8
        ))
        output[split].append(record)
        actual[split].update(labels)
        record["split"] = split
    return output


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, max(1, length - tile + 1), stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def sample_intensity_range(records, seed, max_images=256, samples_per_image=8192):
    rng = np.random.default_rng(seed)
    by_view = defaultdict(list)
    for record in records:
        by_view[record["view"]].append(record)
    views = sorted(by_view)
    quota = max_images // max(len(views), 1)
    remainder = max_images % max(len(views), 1)
    selected = []
    for view_index, view in enumerate(views):
        pool = by_view[view]
        count = min(len(pool), quota + (view_index < remainder))
        if count:
            indices = rng.choice(len(pool), count, replace=False)
            selected.extend(pool[int(i)] for i in indices)
    if len(selected) < min(max_images, len(records)):
        selected_ids = {id(record) for record in selected}
        remaining = [record for record in records if id(record) not in selected_ids]
        count = min(max_images - len(selected), len(remaining))
        indices = rng.choice(len(remaining), count, replace=False)
        selected.extend(remaining[int(i)] for i in indices)

    values = []
    for index, record in enumerate(selected, 1):
        with Image.open(record["image"]) as image:
            array = np.asarray(image)
        flat = array.reshape(-1)
        count = min(samples_per_image, flat.size)
        picks = rng.choice(flat.size, count, replace=False)
        values.append(flat[picks].astype(np.uint16, copy=False))
        if index % 32 == 0 or index == len(selected):
            print(f"[intensity] sampled training views={index}/{len(selected)}", flush=True)
    if not values:
        raise RuntimeError("No training images are available for intensity calibration")
    samples = np.concatenate(values)
    lo, hi = np.percentile(samples, [0.5, 99.5]).tolist()
    if hi <= lo:
        raise RuntimeError("Training images have no usable intensity range")
    return int(math.floor(lo)), int(math.ceil(hi))


def to_uint8(gray, lo, hi):
    array = np.asarray(gray)
    # Some source TIFFs are already 8-bit. Applying the 16-bit window to them
    # destroys their contrast (and can turn the entire image into zeros).
    if array.dtype == np.uint8:
        return array.copy()
    array = array.astype(np.float32)
    return np.clip((array - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def polygon_in_tile(points, x0, y0, tile_w, tile_h):
    if cv2 is None:
        raise RuntimeError("OpenCV is required to rasterise polygons: pip install opencv-python-headless")
    min_x = max(x0, int(points[:, 0].min()))
    max_x = min(x0 + tile_w - 1, int(points[:, 0].max()))
    min_y = max(y0, int(points[:, 1].min()))
    max_y = min(y0 + tile_h - 1, int(points[:, 1].max()))
    if max_x < min_x or max_y < min_y:
        return None
    local = points.copy()
    local[:, 0] -= min_x
    local[:, 1] -= min_y
    mask = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [local], 1)
    area = int(mask.sum())
    if area < 4:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for contour in contours:
        contour = contour.reshape(-1, 2)
        if len(contour) >= 3:
            contour[:, 0] += min_x - x0
            contour[:, 1] += min_y - y0
            segments.append(contour.reshape(-1).astype(float).tolist())
    ys, xs = np.where(mask > 0)
    bbox = [int(xs.min() + min_x - x0), int(ys.min() + min_y - y0),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    if not segments:
        return None
    return segments, area, bbox


def view_slug(record):
    if record["view"] == "raw":
        return "raw_" + re.sub(r"[^A-Za-z0-9_.-]", "_", record["image"].stem)
    rel = record["image"].relative_to(record["image"].parents[2])
    slug = "_".join(rel.with_suffix("").parts)
    return "crop_" + re.sub(r"[^A-Za-z0-9_.-]", "_", slug)


def convert_split(records, split, out_root, lo, hi, args):
    out = out_root / split
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    known_coco = {"info": {"description": "Five known weld defect classes; unknown classes are not trained"},
                  "licenses": [], "images": [], "annotations": [],
                  "categories": [{"id": KNOWN_IDS[name], "name": name, "supercategory": "defect"}
                                 for name in KNOWN_CLASSES]}
    unknown_coco = {"info": {"description": "Held-out unknown weld defect ground truth"},
                     "licenses": [], "images": [], "annotations": [],
                     "categories": [{"id": UNKNOWN_IDS[name], "name": name, "supercategory": "unknown"}
                                    for name in UNKNOWN_CLASSES]}
    ann_id, unknown_id, image_id = 1, 1, 1
    known_instances, unknown_instances = Counter(), Counter()
    invalid_shapes = Counter()
    failed_images = []
    for index, record in enumerate(records, 1):
        try:
            width = int(record["width"])
            height = int(record["height"])
        except (TypeError, ValueError):
            width = height = 0
        if width <= 0 or height <= 0:
            record["conversion_status"] = "missing_annotation_dimensions"
            failed_images.append({"split": split, "parent_id": record["parent_id"],
                                  "image": str(record["image"]), "reason": record["conversion_status"]})
            print(f"[skip] {split} {record['image']}: missing LabelMe dimensions", flush=True)
            continue
        tile_w, tile_h = min(args.tile_width, width), min(args.tile_height, height)
        xs = tile_starts(width, tile_w, args.overlap_x)
        ys = tile_starts(height, tile_h, args.overlap_y)
        prefix = view_slug(record)
        expected_names = [f"{prefix}__x{x0}_y{y0}.png" for y0 in ys for x0 in xs]
        missing_names = [name for name in expected_names if not (image_dir / name).is_file()]
        gray8 = None
        if missing_names:
            try:
                with Image.open(record["image"]) as image:
                    gray = np.asarray(image)
            except (OSError, ValueError) as exc:
                record["conversion_status"] = "source_image_decode_error"
                failed_images.append({"split": split, "parent_id": record["parent_id"],
                                      "image": str(record["image"]), "reason": str(exc)})
                print(f"[skip] {split} {record['image']}: {exc}", flush=True)
                continue
            if gray.ndim != 2 or gray.dtype.kind not in "ui":
                record["conversion_status"] = "unexpected_image_format"
                failed_images.append({"split": split, "parent_id": record["parent_id"],
                                      "image": str(record["image"]),
                                      "reason": f"shape={gray.shape}, dtype={gray.dtype}"})
                print(f"[skip] {split} {record['image']}: expected single-channel integer TIFF", flush=True)
                continue
            if gray.shape != (height, width):
                record["conversion_status"] = "annotation_image_size_mismatch"
                failed_images.append({"split": split, "parent_id": record["parent_id"],
                                      "image": str(record["image"]),
                                      "reason": f"annotation={width}x{height}, image={gray.shape[1]}x{gray.shape[0]}"})
                print(f"[skip] {split} {record['image']}: LabelMe and TIFF dimensions differ", flush=True)
                continue
            gray8 = to_uint8(gray, lo, hi)
        parsed = []
        for shape in record["shapes"]:
            label = shape.get("label")
            if label not in KNOWN_IDS and label not in UNKNOWN_IDS:
                continue
            polygon = polygon_from_shape(shape, width, height)
            if polygon is None:
                invalid_shapes[label] += 1
                continue
            parsed.append((label, polygon))
        for y0 in ys:
            for x0 in xs:
                tile_name = f"{prefix}__x{x0}_y{y0}.png"
                tile_path = image_dir / tile_name
                if not tile_path.is_file():
                    tile = gray8[y0:y0 + tile_h, x0:x0 + tile_w]
                    Image.fromarray(tile).save(tile_path, compress_level=1)
                image_info = {"id": image_id, "file_name": tile_name,
                              "width": tile_w, "height": tile_h, "parent_id": record["parent_id"],
                              "source_view": record["view"]}
                known_coco["images"].append(image_info)
                if split == "ood_test":
                    unknown_coco["images"].append(image_info)
                for label, polygon in parsed:
                    clipped = polygon_in_tile(polygon, x0, y0, tile_w, tile_h)
                    if clipped is None:
                        continue
                    segmentation, area, bbox = clipped
                    if label in KNOWN_IDS:
                        known_coco["annotations"].append({"id": ann_id, "image_id": image_id,
                            "category_id": KNOWN_IDS[label], "segmentation": segmentation,
                            "area": area, "bbox": bbox, "iscrowd": 0})
                        known_instances[label] += 1
                        ann_id += 1
                    elif split == "ood_test":
                        unknown_coco["annotations"].append({"id": unknown_id, "image_id": image_id,
                            "category_id": UNKNOWN_IDS[label], "segmentation": segmentation,
                            "area": area, "bbox": bbox, "iscrowd": 0})
                        unknown_instances[label] += 1
                        unknown_id += 1
                image_id += 1
        if index % 50 == 0 or index == len(records):
            print(f"[{split}] {index}/{len(records)} source views -> {image_id - 1} tiles", flush=True)
    (out / "instances.json").write_text(json.dumps(known_coco, ensure_ascii=False), encoding="utf-8")
    if split == "ood_test":
        (out / "unknown_instances.json").write_text(json.dumps(unknown_coco, ensure_ascii=False), encoding="utf-8")
    converted_records = [record for record in records if record.get("conversion_status") is None]
    return {"source_frames": len({r["parent_id"] for r in converted_records}),
            "source_views": len(converted_records), "tiles": len(known_coco["images"]),
            "known_instances_after_tiling": dict(known_instances),
            "unknown_instances_after_tiling": dict(unknown_instances),
            "invalid_polygons": dict(invalid_shapes), "failed_images": failed_images}


def write_split_csv(path, known_splits, unknown_records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "parent_id", "raw_image", "raw_annotation",
                                                    "unknown_labels", "known_labels", "conversion_status"])
        writer.writeheader()
        for split, records in known_splits.items():
            for r in records:
                writer.writerow({"split": split, "parent_id": r["parent_id"],
                                 "raw_image": str(r["image"]), "raw_annotation": str(r["annotation"]),
                                 "unknown_labels": "", "known_labels": ";".join(sorted(r["known_labels"])),
                                 "conversion_status": r.get("conversion_status", "included")})
        for r in unknown_records:
            writer.writerow({"split": "ood_test", "parent_id": r["parent_id"],
                             "raw_image": str(r["image"]), "raw_annotation": str(r["annotation"]),
                             "unknown_labels": ";".join(sorted(r["unknown_labels"])),
                             "known_labels": ";".join(sorted(r["known_labels"])),
                             "conversion_status": r.get("conversion_status", "included")})


def main():
    args = parse_args()
    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1
            and args.train_ratio + args.val_ratio < 1):
        raise SystemExit("train-ratio and val-ratio must be positive and sum to less than 1")
    if args.tile_width <= args.overlap_x or args.tile_height <= args.overlap_y:
        raise SystemExit("tile dimensions must be larger than overlap")
    for path in (args.raw_images, args.raw_labels, args.crop_images, args.crop_labels):
        if not path.exists():
            raise SystemExit(f"Input path does not exist: {path}")

    print("[scan] reading raw and crop annotations", flush=True)
    raw_records, known_records, unknown_records, excluded = scan_records(args)
    ratios = [args.train_ratio, args.val_ratio, 1 - args.train_ratio - args.val_ratio]
    known_splits = stratified_split(known_records, args.seed, ratios)
    raw_unknown = {key for key, record in raw_records.items() if record["raw_unknown_labels"]}
    split_counts = {name: len(items) for name, items in known_splits.items()}
    class_frame_support = {
        name: dict(Counter(label for record in items for label in record["known_labels"]))
        for name, items in known_splits.items()
    }
    unknown_frame_support = dict(Counter(
        label for record in unknown_records for label in record["unknown_labels"]))
    unknown_without_raw_gt = sum(not record["raw_unknown_labels"] for record in unknown_records)
    print(json.dumps({"raw_frames_with_json": len(raw_records), "known_only_frames": len(known_records),
                      "unknown_holdout_frames": len(unknown_records), "known_split_frames": split_counts,
                      "raw_frames_with_unknown_labels": len(raw_unknown),
                      "known_class_frame_support": class_frame_support,
                      "unknown_class_frame_support": unknown_frame_support,
                      "unknown_frames_without_raw_unknown_ground_truth": unknown_without_raw_gt,
                      "excluded": dict(excluded)}, ensure_ascii=False, indent=2))
    if args.audit_only:
        return

    out_root = args.output.resolve()
    if out_root.exists() and any(out_root.iterdir()) and not args.resume:
        raise SystemExit(f"Output already contains files: {out_root}; choose a new output path")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        rng = random.Random(args.seed)
        known_pool = [r for r in known_records if r["known_labels"]]
        rng.shuffle(known_pool)
        unknown_pool = list(unknown_records)
        rng.shuffle(unknown_pool)
        selected_known = known_pool[:6]
        smoke_splits = {"train": selected_known[:3], "val": selected_known[3:4],
                        "id_test": selected_known[4:5]}
        unknown_records = unknown_pool[:2]
        for split, records in smoke_splits.items():
            for record in records:
                record["split"] = split
        known_splits = smoke_splits

    train_records = list(known_splits["train"])
    crop_train_records = [crop for record in train_records for crop in record.get("crop_records", [])]
    intensity_records = train_records + crop_train_records
    lo, hi = sample_intensity_range(intensity_records, args.seed)
    summary = {"seed": args.seed, "known_classes": KNOWN_CLASSES, "unknown_test_classes": UNKNOWN_CLASSES,
               "intensity_percentiles": [0.5, 99.5], "intensity_range_u16": [lo, hi],
               "intensity_mapping_policy": "Preserve uint8; apply training-derived intensity window only to uint16.",
               "tile_size_wh": [args.tile_width, args.tile_height],
               "overlap_xy": [args.overlap_x, args.overlap_y],
               "split_policy": "Split raw parent frames first. Every frame containing an unknown label in raw or crop annotations is OOD test only. Training may use both views of training parents; validation and tests use raw frames only.",
               "excluded": dict(excluded), "splits": {}}
    conversion_failures = []

    for split in ("train", "val", "id_test", "ood_test"):
        if split == "ood_test":
            records = unknown_records
        else:
            records = list(known_splits.get(split, []))
        summary["splits"][split] = convert_split(records, split, out_root, lo, hi, args)
        conversion_failures.extend(summary["splits"][split].pop("failed_images"))
        if split == "train":
            summary["splits"]["train_crop"] = convert_split(crop_train_records, "train_crop", out_root, lo, hi, args)
            conversion_failures.extend(summary["splits"]["train_crop"].pop("failed_images"))

    write_split_csv(out_root / "source_split.csv", known_splits, unknown_records)
    with (out_root / "failed_source_images.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "parent_id", "image", "reason"])
        writer.writeheader()
        writer.writerows(conversion_failures)
    summary["conversion_failures"] = conversion_failures
    summary["excluded"]["conversion_failures"] = len(conversion_failures)
    if len(unknown_records) and sum(summary["splits"]["ood_test"]["unknown_instances_after_tiling"].values()) == 0:
        print("[warning] OOD test has unknown frames but no valid unknown polygons survived conversion", flush=True)
    (out_root / "openset5_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared dataset at {out_root}", flush=True)


if __name__ == "__main__":
    main()
