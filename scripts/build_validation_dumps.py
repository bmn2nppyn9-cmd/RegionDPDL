#!/usr/bin/env python3
"""Write full-population per-image dumps for the instance-level protocol.

`train_residual_utility_v2.py` evaluates a held-out parent group on **all**
candidates, not only the ones that survived a scoring filter. It reads one npz
file per image:

    split{split_id}_{image_id:08d}.npz
      a, b_endpoint, b_delta, class_confidence, confidence,
      mask_quality, mask_area, ring_area          (Q,)
      known_distances, same_class_delta           (Q, n_known)
      boxes                                       (Q, 4) pixel xyxy
      height, width                               (2,) image size
      gt_boxes                                    (G, 4) pixel xyxy
      gt_classes                                  (G,)  category_id - 1

This script rebuilds those files from a released score cache
(`score_bridge_v2.py` / fold scores) plus the COCO annotations, and writes
`full_image_index.json` and `full_validation.json` next to them. It is a
reshaping job: scores are copied, never recomputed. `--check-only` verifies an
existing dump directory instead of writing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.reproducibility import atomic_json, file_record
from mask_dpdl.residual_v2 import canonical_parent

QUERY_FIELDS = (
    "a", "b_endpoint", "b_delta", "class_confidence", "confidence",
    "mask_quality", "mask_area", "ring_area", "known_distances",
    "same_class_delta", "boxes",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def annotation_lookup(data_root: Path, split: str) -> dict[int, dict]:
    """Map image id -> (height, width, gt_boxes, gt_classes) for one split."""
    payload = load_json(data_root / split / "instances.json")
    grouped: dict[int, list] = {}
    for annotation in payload["annotations"]:
        if annotation.get("iscrowd", 0):
            continue
        grouped.setdefault(annotation["image_id"], []).append(annotation)
    lookup = {}
    for image in payload["images"]:
        records = grouped.get(image["id"], [])
        boxes = np.asarray(
            [[x, y, x + w, y + h] for x, y, w, h in
             (record["bbox"] for record in records)],
            dtype=np.float32,
        ).reshape(-1, 4)
        classes = np.asarray([int(record["category_id"]) - 1 for record in records],
                             dtype=np.int64)
        lookup[image["id"]] = {
            "height": float(image.get("height", 0.0)),
            "width": float(image.get("width", 0.0)),
            "gt_boxes": boxes,
            "gt_classes": classes,
            "parent_id": canonical_parent(image["parent_id"]),
        }
    return lookup


def group_rows(payload: dict) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Return split ids, image ids and row indices grouped by (split, image)."""
    split_id = np.asarray(payload["split_id"], dtype=np.int64)
    image_id = np.asarray(payload["image_id"], dtype=np.int64)
    span = int(image_id.max()) + 2 if len(image_id) else 2
    keys = split_id * span + image_id
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]) if len(keys) else []
    ends = np.r_[starts[1:], len(keys)] if len(starts) else []
    grouped = {}
    for start, end in zip(starts, ends):
        key = int(sorted_keys[start])
        grouped[(key // span, key % span)] = order[start:end]
    return split_id, image_id, grouped


def write_dump(path: Path, payload: dict, rows: np.ndarray, meta: dict) -> None:
    arrays = {name: np.asarray(payload[name])[rows] for name in QUERY_FIELDS}
    arrays["height"] = np.asarray(meta["height"], dtype=np.float32)
    arrays["width"] = np.asarray(meta["width"], dtype=np.float32)
    arrays["gt_boxes"] = meta["gt_boxes"]
    arrays["gt_classes"] = meta["gt_classes"]
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def verify_dump(path: Path, payload: dict, rows: np.ndarray, meta: dict) -> None:
    with np.load(path) as data:
        for name in QUERY_FIELDS:
            expected = np.asarray(payload[name])[rows]
            actual = data[name]
            if expected.shape != actual.shape:
                raise ValueError(f"{path.name}: {name} shape {actual.shape} != {expected.shape}")
            if not np.allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True):
                raise ValueError(f"{path.name}: {name} differs from the score cache")
        if not np.array_equal(data["gt_classes"], meta["gt_classes"]):
            raise ValueError(f"{path.name}: gt_classes differs from the annotations")
        if data["gt_boxes"].shape != meta["gt_boxes"].shape:
            raise ValueError(f"{path.name}: gt_boxes shape mismatch")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True,
                        help="Score cache with per-image candidates (vccg_bridge_v2 schema)")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Annotation root the cache was built from (default: the cache's "
                             "recorded cache_data_root, else data/OpenSet5)")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Split names in score-cache split_id order (default: cache metadata)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Dump directory consumed as --full-root by the residual trainer")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify an existing dump directory without writing anything")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Smoke mode: only the first N images (disables the completeness claim)")
    parser.add_argument("--probe-images", type=int, default=32,
                        help="How many written dumps are compared back to the score cache")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    payload = torch.load(args.scores, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise SystemExit(f"Not a score cache: {args.scores}")
    metadata = payload["metadata"]
    recorded = metadata.get("cache_data_root")
    if args.data_root is None:
        args.data_root = Path(recorded) if recorded and Path(recorded).is_dir() \
            else ROOT / "data/OpenSet5"
    splits = args.splits or metadata.get("cache_splits")
    if not splits:
        raise SystemExit("Cannot infer splits; pass --splits in score-cache split_id order")
    for name in (*QUERY_FIELDS, "split_id", "image_id"):
        if name not in payload:
            raise SystemExit(f"Score cache lacks {name!r}")
    num_rows = len(payload["a"])

    split_id, image_id, grouped = group_rows(payload)
    observed_splits = sorted(set(int(value) for value in split_id.tolist()))
    if observed_splits and observed_splits[-1] >= len(splits):
        raise SystemExit(f"Score cache uses split_id {observed_splits[-1]} but only "
                         f"{len(splits)} split names were given")

    lookups = {index: annotation_lookup(args.data_root, name)
               for index, name in enumerate(splits)}
    plan = []
    for index, name in enumerate(splits):
        for image_id_value, meta in sorted(lookups[index].items()):
            plan.append((index, image_id_value, meta))
    if args.max_images:
        plan = plan[: args.max_images]

    missing_rows = sum(1 for index, image, _ in plan if (index, image) not in grouped)
    covered = {(index, image) for index, image, _ in plan}
    extra_rows = sum(1 for key in grouped if key not in covered)

    if args.check_only:
        problems = []
        for index, image_id_value, meta in plan:
            path = args.output / f"split{index}_{image_id_value:08d}.npz"
            if not path.is_file():
                problems.append(f"missing {path.name}")
                continue
            keys = set(np.load(path).files) if path.is_file() else set()
            absent = set(QUERY_FIELDS + ("height", "width", "gt_boxes", "gt_classes")) - keys
            if absent:
                problems.append(f"{path.name} lacks {sorted(absent)}")
        if problems:
            raise SystemExit("Dump verification failed:\n" + "\n".join(problems[:20]))
        print(json.dumps({"status": "verified", "images": len(plan)}, indent=2))
        return {"status": "verified", "images": len(plan)}

    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    for index, image_id_value, meta in plan:
        rows = grouped.get((index, image_id_value), np.empty(0, dtype=np.int64))
        write_dump(args.output / f"split{index}_{image_id_value:08d}.npz", payload, rows, meta)

    index_records = [[index, image_id_value, meta["parent_id"]]
                     for index, image_id_value, meta in plan]
    atomic_json(args.output / "full_image_index.json", index_records)

    probe = np.linspace(0, max(len(plan) - 1, 0), min(args.probe_images, len(plan)),
                        dtype=int) if plan else []
    for position in probe:
        index, image_id_value, meta = plan[int(position)]
        write_path = args.output / f"split{index}_{image_id_value:08d}.npz"
        verify_dump(write_path, payload, grouped.get((index, image_id_value),
                                                     np.empty(0, dtype=np.int64)), meta)

    rows_written = int(sum(len(grouped.get((index, image), np.empty(0))) for index, image, _ in plan))
    summary = {
        "images": len(plan),
        "candidates": rows_written,
        "score_rows": num_rows,
        "splits": list(splits),
        "images_without_candidates": missing_rows,
        "candidate_rows_outside_annotations": extra_rows,
        "data_root_source": "argument" if recorded is None or args.data_root != Path(recorded)
                            else "cache_metadata",
        "probe_images": len(probe),
        "limited_by_max_images": bool(args.max_images),
        "scores": file_record(args.scores),
        "data_root": str(Path(args.data_root).resolve()),
    }
    atomic_json(args.output / "full_validation.json", summary)
    # Images with no cached query keep an empty dump: the instance protocol must
    # still count their ground truth as missed. Rows outside the annotation index,
    # however, mean the data root does not match the cache.
    if extra_rows and not args.max_images:
        raise SystemExit(
            f"{extra_rows} candidate rows do not belong to any image of {args.data_root}; "
            "pass the annotation root the cache was built from"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
