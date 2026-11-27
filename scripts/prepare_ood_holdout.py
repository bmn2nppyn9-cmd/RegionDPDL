#!/usr/bin/env python3
"""Split the open-set test parents into development and final-evaluation sets.

The partition is not sampled: it is the historical split in which 48 parents had
already been inspected during development, so publishing their identities is what
makes the split reproducible. `configs/ood_split.json` holds that parent list;
this script only writes it onto the annotation files.

Inputs (under `--data-root`): `ood_test/instances.json`, `ood_test/unknown_instances.json`.
Outputs (under `--output-root`): `ood_dev/` and `ood_final/` annotation files plus
`ood_holdout_manifest.json`. Images are not copied; both splits reuse
`ood_test/images`.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def subset(source: dict, image_ids: set) -> dict:
    images = [image for image in source["images"] if image["id"] in image_ids]
    kept = {image["id"] for image in images}
    return {
        **source,
        "images": images,
        "annotations": [ann for ann in source["annotations"] if ann["image_id"] in kept],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split-file", type=Path, default=ROOT / "configs/ood_split.json")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Where ood_dev/ood_final are written (defaults to --data-root)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Holdout manifest path (defaults to <output-root>/ood_holdout_manifest.json)")
    parser.add_argument("--check", action="store_true",
                        help="Validate the split and print counts without writing files")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing annotation files even if they differ")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    data_root = args.data_root
    output_root = args.output_root or data_root
    manifest_path = args.manifest or (output_root / "ood_holdout_manifest.json")

    if not args.split_file.is_file():
        raise SystemExit(f"Missing split file {args.split_file}")
    known_path = data_root / "ood_test" / "instances.json"
    unknown_path = data_root / "ood_test" / "unknown_instances.json"
    for path in (known_path, unknown_path):
        if not path.is_file():
            raise SystemExit(
                f"Missing {path}; run scripts/prepare_open_set.py first or pass --data-root"
            )
    configuration = load(args.split_file)
    development = {str(parent) for parent in configuration["development_parents"]}
    if not development:
        raise SystemExit("The split file contains no development parents")

    known = load(known_path)
    unknown = load(unknown_path)
    unknown_names = {category["id"]: category["name"] for category in unknown["categories"]}
    available = {image["parent_id"] for image in known["images"]}
    if not available:
        raise SystemExit(f"No images found in {data_root / 'ood_test' / 'instances.json'}")

    missing = development - available
    if missing:
        raise SystemExit(
            f"{len(missing)} development parents are absent from the open-set split, "
            f"first: {sorted(missing)[0]}"
        )
    final = available - development
    if not final:
        raise SystemExit("The split leaves no final-evaluation parents")
    if development & final:  # by construction, kept as an explicit guard
        raise SystemExit("Development and final parents overlap")

    summary = {
        "policy": configuration["policy"],
        "development_parents": sorted(development),
        "final_test_parents": sorted(final),
        "counts": {},
    }
    splits = {}
    for name, parents in (("ood_dev", development), ("ood_final", final)):
        image_ids = {image["id"] for image in known["images"] if image["parent_id"] in parents}
        known_part = subset(known, image_ids)
        unknown_part = subset(unknown, image_ids)
        splits[name] = (known_part, unknown_part)
        per_class = Counter(
            unknown_names[ann["category_id"]] for ann in unknown_part["annotations"]
        )
        summary["counts"][name] = {
            "parents": len(parents),
            "tiles": len(image_ids),
            "known_instances": len(known_part["annotations"]),
            "unknown_instances": len(unknown_part["annotations"]),
            "unknown_by_class": dict(sorted(per_class.items())),
        }
        print(f"[{name}] parents={len(parents)} tiles={len(image_ids)} "
              f"known={len(known_part['annotations'])} unknown={len(unknown_part['annotations'])}")

    covered = {image["parent_id"] for part in splits.values() for image in part[0]["images"]}
    if covered != available:
        raise SystemExit(f"Split does not cover every open-set parent: {len(available - covered)} missing")

    if args.check:
        print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
        return summary

    output_root.mkdir(parents=True, exist_ok=True)
    for name, (known_part, unknown_part) in splits.items():
        destination = output_root / name
        destination.mkdir(parents=True, exist_ok=True)
        for filename, payload in (
            ("instances.json", known_part),
            ("unknown_instances.json", unknown_part),
        ):
            path = destination / filename
            text = json.dumps(payload, ensure_ascii=False)
            if path.is_file() and path.read_text(encoding="utf-8") != text and not args.force:
                raise SystemExit(
                    f"{path} already exists with different content; pass --force to overwrite"
                )
            path.write_text(text, encoding="utf-8")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_root}/ood_dev, {output_root}/ood_final and {manifest_path}")
    return summary


if __name__ == "__main__":
    main()
