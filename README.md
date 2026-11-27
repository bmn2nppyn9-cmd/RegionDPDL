# RegionDPDL

Reference implementation of **Pseudo-Defect Rejection and Unknownness Modeling
in Weld Radiographs**: region-level, open-set scoring of every candidate produced
by a frozen MaskDINO instance segmenter.

[![tests](https://img.shields.io/badge/tests-143%20passed-brightgreen)](#tests)
![python](https://img.shields.io/badge/python-3.10-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Given a weld radiograph, a closed-set detector makes two different mistakes: it
raises false alarms on normal weld structures and noise, and it labels a defect
that was never in its training set with one of its known classes (or drops it as
low-confidence). RegionDPDL keeps **all** detector queries and decides, for each
candidate region, whether it is a defect at all (`V`) and whether it belongs to a
known class (`B`). Unknownness is the *change* in compatibility with learned
known-class prototypes across a stochastic bridge, not the endpoint distance.

![Scoring pipeline](docs/figures/scoring_pipeline.svg)

**Headline result (paper, final evaluation set, 75,494 valid candidates).**
At 95 % recall of unknown candidates, 44.72 % of known candidates are flagged as
unknown (FPR95), compared with 84.77 % for a KNN baseline on an independently
trained bridge-free embedding and 85.84 % for standard MSP. AUROC rises from
69.92 % to 83.71 %. On the development set the validity gate rejects 74.24 % of
background candidates while retaining 96.76 % of known defects.

## What can be reproduced

The method, the split, and the evaluation protocol are complete in this
repository. Exact agreement of every table additionally needs the detector and
scoring checkpoints, which are not distributed (see *Reproduction scope* below).

* every candidate is scored **before** the detector's top-k filtering, so low
  confidence unknown defects are not silently removed;
* splits are made over **source radiographs**, never over tiles, and the
  development/final partition ships as a parent list (`configs/ood_split.json`),
  because it is historical rather than seeded;
* instance-level results keep unmatched ground truth (scored 1), so candidate
  coverage cannot be hidden behind a ranking metric;
* thresholds and empirical-CDF references are calibrated on known-class data
  only, with leave-one-class-out pseudo-unknowns standing in for real unknown
  defects;
* confidence intervals and paired differences use a parent-image cluster
  bootstrap (`scripts/analyze_paired_bootstrap.py`).

## Repository layout

```
mask_dpdl/                 library: pooling, prototypes, bridge, gates, metrics
  region.py                mask / ring / box pooling from a frozen forward pass
  detector.py              all-query extraction from MaskDINO
  models.py                RegionDPDL, DistributionPrototypes, BridgeVelocity
  bridge_v2.py             BBv2 change-in-compatibility score
  utility_gate.py          validity + learned-utility three-way decision
  vccg.py                  validity head and class-conditional conformal gate
  residual_v2.py           instance-balanced sampling and residual loss
  residual_utility.py      bounded residual head (S = B + lambda * tanh(h))
  instance_eval_v2.py      fixed-protocol instance evaluation, FROC
  distance_baselines.py    KNN, Mahalanobis, empirical-CDF distance scores
  strong_baselines.py      MSP, energy, ReAct, ASH-S
  posthoc_detector.py      query-level activation access for the baselines
  vim.py                   Virtual-logit matching
  data.py                  sharded candidate caches, samplers, group splits
  metrics.py               AUROC / AUPR-Out / FPR95
  reproducibility.py       hashing and provenance records

scripts/                   one executable per pipeline stage
configs/                   published development/final parent split
tests/                     143 CPU tests (synthetic caches, no dataset needed)
docs/                      method, data, reproduction, installation notes
patches/                   MaskDINO patch: source-GT ids + MSDeformAttn compatibility
```

## Quick start

```bash
pip install -r requirements.txt && pip install -e .

# 1. OpenSet5 tiles + COCO annotations from the raw SWRD release
python scripts/prepare_open_set.py --raw-images data/SWRD/images --raw-labels data/SWRD/json \
  --crop-images data/SWRD/crop_images --crop-labels data/SWRD/crop_jsons --output data/OpenSet5

# 1b. development / final split of the open-set parents
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5 --check
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5

# 2. frozen-detector candidate cache (all 300 queries per tile)
python scripts/cache_region_features.py --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth --data-root data/OpenSet5 \
  --splits train train_crop --output output/cache_train

# 3. region model: encoder + prototypes + stochastic bridge
python scripts/train_region_dpdl.py --cache output/cache_train --output output/region_dpdl

# 4. BBv2 unknownness score with training-only empirical-CDF references
python scripts/score_bridge_v2.py fit --region-model output/region_dpdl/region_dpdl.pt \
  --reference-cache output/cache_train --cache output/cache_dev --output output/bbv2_dev

# 5. 95% intervals and paired differences over source radiographs
python scripts/analyze_paired_bootstrap.py --cache output/bbv2_dev/scores.pt \
  --method BBv2=b_delta --method endpoint=b_endpoint --method MSP=msp \
  --compare BBv2:endpoint --output output/bootstrap
```

### Data

Experiments use the public **SWRD** dataset of Zhao et al.,
*J. Nondestruct. Eval.* 44(2):50, 2025
([doi](https://doi.org/10.1007/s10921-025-01186-w)), available from
<http://www.tz-ndt.com/#/download>. It is not redistributed here. `OpenSet5` is the
protocol defined in [docs/DATA.md](docs/DATA.md), not an external benchmark.

The full chain (validity gate, conformal calibration, three-way decisions,
bounded residual, baselines, instance evaluation) is in
[docs/REPRODUCE.md](docs/REPRODUCE.md); the method is described in
[docs/METHOD.md](docs/METHOD.md), and the dataset protocol in
[docs/DATA.md](docs/DATA.md).

## What is in the release

| included | not included |
| --- | --- |
| all scoring modules, gates, baselines, and evaluation protocols | dataset tiles and raw radiographs |
| detector fine-tuning and candidate-caching scripts | trained MaskDINO / RegionDPDL checkpoints |
| synthetic-cache unit tests | manuscript sources and paper figures |
| installation and reproduction docs | one-off plotting scripts used for the figures |

The plotting scripts are omitted because they consumed local experiment dumps;
every number they drew, however, comes from the stages in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## Reproduction scope

| level | requirements | status |
| --- | --- | --- |
| method and protocol | this repository, CPU only | complete and tested |
| tables, from scratch | SWRD data, GPU, MaskDINO fine-tuning | every stage is provided; single-seed values will differ in the last decimals |
| tables, exactly | the paper's detector and scoring checkpoints | **not released**; the stages that consume them are identical |

Checkpoints are the only missing artifact for bit-level agreement. Without
them a reproducer retrains the detector (10k iterations, then 20k) and the
scoring models, so differences of a few tenths of a point are expected. Every
quantity that must be *fixed* to compare fairly — the parent split, the
empirical-CDF references, the calibrated thresholds — is serialized by the
scripts rather than recomputed at evaluation time.

## Tests

```bash
pytest -q        # 143 passed, CPU only, ~1 min
```

The suite builds synthetic candidate caches, trains a tiny RegionDPDL, fits BBv2,
trains the validity gate, calibrates the conformal gate, runs the residual
pipeline, and checks the evaluation protocols and resume paths. No dataset and no
GPU is required. Detectron2 is optional: without it, 141 tests pass and the two
COCO-registration checks are skipped.

## Citation

```bibtex
@article{gu2026regiondpdl,
  title   = {Pseudo-Defect Rejection and Unknownness Modeling in Weld Radiographs},
  author  = {Gu, Gaotong},
  year    = {2026},
  note    = {Code: RegionDPDL}
}
```

See [CITATION.cff](CITATION.cff). The venue entry will be updated when the paper
is published.

## Acknowledgements

The candidate generator and the query-level baselines build on
[MaskDINO](https://github.com/IDEA-Research/MaskDINO) and
[Detectron2](https://github.com/facebookresearch/detectron2). The distribution
prototype idea follows *Distribution Prototype Diffusion Learning* (Wang et al.,
CVPR 2025); this is a region-level adaptation, not the official DPDL code.

## License

MIT (see [LICENSE](LICENSE)). MaskDINO and Detectron2 keep their own licenses;
this repository only patches them via `patches/maskdino_local.patch`. The SWRD
dataset is distributed by its providers under their own terms.
