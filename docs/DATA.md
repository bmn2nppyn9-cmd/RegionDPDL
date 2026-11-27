# Data and protocol

The benchmark is built from the public **SWRD — A Dataset of Radiographic Image
of Seam Weld for Defect Detection** (Zhao et al., *Journal of Nondestructive
Evaluation* 44(2):50, 2025, [doi:10.1007/s10921-025-01186-w](https://doi.org/10.1007/s10921-025-01186-w)).
Download it from the official page <http://www.tz-ndt.com/#/download>; the raw
radiographs and annotations are **not redistributed** with this repository.

Please cite the SWRD paper when using the data. No explicit dataset licence is
published on the official page, so check the terms with the providers before
redistributing anything derived from it. `OpenSet5` is the protocol defined in
this repository, not an external benchmark.

> **Label inventory warning.** The SWRD publication describes six defect classes.
> The copy this code was developed on annotates nine defect labels — the five
> known classes below plus 未熔合, 夹钨, 焊瘤, 内凹 — and additionally marks
> weld-bead and pseudo-defect areas for exclusion. Run
> `prepare_open_set.py --audit-only` on your copy and check `KNOWN_CLASSES` /
> `UNKNOWN_CLASSES` in `scripts/prepare_open_set.py` before assuming a specific
> label set is present.

## Classes

| role | id | label (source) | English |
| --- | --- | --- | --- |
| known | 1 | 气孔 | porosity |
| known | 2 | 夹渣 | slag inclusion |
| known | 3 | 裂纹 | crack |
| known | 4 | 未焊透 | incomplete penetration |
| known | 5 | 咬边 | undercut |
| unknown | – | 未熔合 | lack of fusion |
| unknown | – | 夹钨 | tungsten inclusion |
| unknown | – | 焊瘤 | weld overlap |
| unknown | – | 内凹 | root concavity |
| background | – | 焊缝 / 伪缺陷 | weld bead / pseudo-defect annotations |

Unknown labels never enter detector or region-model training. Weld-bead and
pseudo-defect polygons are treated as background regions, not as defects.

## Raw input layout

`prepare_open_set.py` reads four directories:

```
$SWRD_ROOT (default data/SWRD)
├── images/         full radiographs (16-bit .tif, some 8-bit)
├── json/           labelme-style polygon annotations, one JSON per image
├── crop_images/    cropped weld-region views of the same radiographs
└── crop_jsons/     their annotations
```

Override with `--raw-images/--raw-labels/--crop-images/--crop-labels` or by
exporting `SWRD_ROOT`. Cropped views are optional but improve coverage: they are
extra views of training parents, not extra parents.

## Tiling and splits

* Tiles are **1200 × 1800** pixels with **160 × 128** overlap.
* 16-bit tiles are windowed to `[115, 65535]` (0.5/99.5 percentile estimated on
  training views); 8-bit images keep their original intensities.
* Splitting happens on **source radiographs (parents) before tiling**, so
  overlapping tiles of one radiograph never straddle two splits.
* Every parent with any unknown-class annotation goes to the open-set test
  split; its original and cropped views stay together.
* Training uses both views; validation and tests use original views only.

| split | parents | views | tiles | known instances | unknown instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 2,293 | 2,293 | 18,539 | 28,328 | 0 |
| train_crop | – | 2,982 | 15,978 | 25,164 | 0 |
| val | 492 | 492 | 3,891 | 5,887 | 0 |
| id_test | 492 | 492 | 3,888 | 5,752 | 0 |
| ood_test (open-set) | 400 | 400 | 3,196 | 4,180 | 1,542 |

The 1,542 unknown instances (after tiling) are 1,456 lack of fusion, 39 tungsten
inclusion, 28 weld overlap, and 19 root concavity. One source image could not be
decoded and was excluded.

## On-disk layout of `data/OpenSet5`

```
data/OpenSet5/
├── train/{images/, instances.json}
├── train_crop/{images/, instances.json}
├── val/{images/, instances.json}
├── id_test/{images/, instances.json}
├── ood_test/
│   ├── images/                     # tiles of the open-set parents
│   ├── instances.json              # known-class annotations only
│   └── unknown_instances.json      # the four unknown classes
├── ood_dev/{instances.json, unknown_instances.json}
├── ood_final/{instances.json, unknown_instances.json}
├── source_split.csv                # parent -> split assignment
├── failed_source_images.csv
└── openset5_manifest.json          # counts, window, class list, exclusions
```

`ood_dev` and `ood_final` partition the open-set parents and **reuse
`ood_test/images`**; they only carry their own annotation files. The development
set (48 parents, 378 tiles, 514 instances: 341 known / 173 unknown) was used for
every model and threshold decision. The final set (352 parents, 2,818 tiles,
1,369 unknown instances) was scored once with all rules frozen.

The partition is **historical, not seeded**: it consists of the 48 parents that
had already been inspected during development. The list therefore ships as
`configs/ood_split.json`, and `scripts/prepare_ood_holdout.py` reproduces the four
annotation files from it byte for byte.

Prepare and verify:

```bash
python scripts/prepare_open_set.py --audit-only --raw-images ... --raw-labels ... \
  --crop-images ... --crop-labels ...
python scripts/prepare_open_set.py --raw-images ... --raw-labels ... \
  --crop-images ... --crop-labels ... --output data/OpenSet5
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5 --check
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5
```

## Candidate cache format

`cache_region_features.py` writes a sharded cache, never one file per image:

```
cache/
├── manifest.json
├── shard_00000.pt …
└── registration_annotations/       # COCO file with unknown rows merged (audit only)
```

`manifest.json` records the format version, feature dimension, known class names
and ids, the held-out class, per-shard sample counts and optional fields.

Every row is one MaskDINO query:

| field | meaning |
| --- | --- |
| `features` | 1024-d `[f_mask, f_ring, f_mask − f_ring, f_box]` (float16 on disk) |
| `confidence` | `maxclass × mask_quality` |
| `class_confidence`, `mask_quality`, `mask_area`, `ring_area` | candidate-quality signals |
| `class_id`, `known_class_id` | predicted class; training label (`-1` normal, `-2` fold-out unknown) |
| `unknown`, `valid`, `iou` | pseudo-unknown flag, valid-defect flag, IoU with matched GT |
| `query_id`, `image_id`, `split_id` | provenance indices |
| `boxes` | detector box (normalised cxcywh) |
| `gt_id`, `matched_gt_id`, `matched_iou` | cache v2 only, written with `--save-gt-ids` |
| `parent_id`, `file_name` | source radiograph and tile (strings) |

Cache v2 (`--save-gt-ids`) is required by the instance protocol and by
`train_residual_utility_v2.py`; v1 caches still load for region-level scoring.

## Leakage rules enforced in code

1. Thresholds, normalizers, empirical-CDF references, prototype distances and
   conformal calibrators are fitted on **known-class training regions only**.
2. Leave-one-class-out folds turn a known class into a pseudo-unknown; the four
   real unknown classes are never read during model selection.
3. Group splitting is by parent id (`stable_group_split`, `parent_group`), with
   CRC32 hashing so original and cropped views share a group.
4. The evaluation scripts assert that a score cache comes from the same detector
   and region model as the fit it is compared with (hash checks in
   `mask_dpdl/reproducibility.py`).
