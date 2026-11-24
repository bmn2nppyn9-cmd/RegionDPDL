#!/usr/bin/env python3
"""Prepare five leakage-safe leave-one-known-class-out detector datasets.

Tiles containing the held class are removed entirely from that fold's detector
training data. Merely deleting their annotations would incorrectly teach the
detector that real held-class defects are background.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN_CLASSES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--output", type=Path, default=ROOT / "data/OpenSet5_LOCO")
    parser.add_argument("--splits", nargs="+", default=["train", "train_crop"])
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for held in range(len(KNOWN_CLASSES)):
        known_ids = [index for index in range(len(KNOWN_CLASSES)) if index != held]
        id_map = {original + 1: new + 1 for new, original in enumerate(known_ids)}
        fold_root = args.output / f"fold_{held}"
        fold_summary = {
            "fold": held, "holdout_original_id": held,
            "holdout_class": KNOWN_CLASSES[held], "known_original_ids": known_ids,
            "known_classes": [KNOWN_CLASSES[index] for index in known_ids],
            "source_data": str(args.data_root.resolve()), "splits": {},
        }
        for split in args.splits:
            source = json.loads((args.data_root / split / "instances.json").read_text(encoding="utf-8"))
            by_image = {image["id"]: [] for image in source["images"]}
            for annotation in source["annotations"]:
                by_image[annotation["image_id"]].append(annotation)
            images, annotations = [], []
            counts, removed_tiles = Counter(), 0
            annotation_id = 1
            destination = fold_root / split
            destination.mkdir(parents=True, exist_ok=True)
            for image in source["images"]:
                image_annotations = by_image[image["id"]]
                if any(annotation["category_id"] == held + 1 for annotation in image_annotations):
                    removed_tiles += 1
                    continue
                relative = os.path.relpath(
                    args.data_root / split / "images" / image["file_name"], destination
                ).replace(os.sep, "/")
                images.append({**image, "file_name": relative})
                for annotation in image_annotations:
                    if annotation["category_id"] not in id_map:
                        continue
                    updated = {
                        **annotation, "id": annotation_id,
                        "category_id": id_map[annotation["category_id"]],
                    }
                    annotations.append(updated)
                    counts[KNOWN_CLASSES[annotation["category_id"] - 1]] += 1
                    annotation_id += 1
            missing = [KNOWN_CLASSES[index] for index in known_ids if counts[KNOWN_CLASSES[index]] == 0]
            if missing:
                raise RuntimeError(f"Fold {held} split {split} loses classes: {missing}")
            categories = [
                {"id": new + 1, "name": KNOWN_CLASSES[original], "supercategory": "defect"}
                for new, original in enumerate(known_ids)
            ]
            payload = {**source, "images": images, "annotations": annotations, "categories": categories}
            (destination / "instances.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            fold_summary["splits"][split] = {
                "tiles": len(images), "removed_tiles_containing_holdout": removed_tiles,
                "instances": len(annotations), "instances_by_class": dict(counts),
            }
            print(f"[fold {held}:{split}] tiles={len(images)} removed={removed_tiles} "
                  f"instances={len(annotations)}", flush=True)
        (fold_root / "fold.json").write_text(
            json.dumps(fold_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary.append(fold_summary)
    (args.output / "manifest.json").write_text(
        json.dumps({"policy": "Whole tiles containing the held class are excluded from fold-detector training.",
                    "folds": summary}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(summary)} folds at {args.output}")


if __name__ == "__main__":
    main()
