# Reproducing the paper

Every stage is a separate executable with `--help` and writes a self-describing
artifact directory (JSON provenance + hashes). The stages are numbered 0–7 below;
stage 0b (the development/final parent split) and the bootstrap of stage 7 are
what make the reported tables checkable. Commands below assume the repository root as working directory
and `data/OpenSet5` prepared by `scripts/prepare_open_set.py`.

```
raw SWRD  ──prepare_open_set──►  data/OpenSet5
                                     │
              train_open_set ──► detector checkpoint
                                     │
          cache_region_features ──►  candidate cache (shards)
                                     │
            train_region_dpdl ──►  region_dpdl.pt
                                     │
             score_bridge_v2  ──►  BBv2 scores (scores.pt + provenance)
                                     │
     ┌───────────────────────────────┼──────────────────────────────┐
 train_vccg_gate            train_utility_gate           train_residual_utility_v2
 fit_vccg_conformal         train_utility_parent_gate
 evaluate_vccg              lock_utility_gate / evaluate_utility_gate
     └───────────────────────────────┼──────────────────────────────┘
                     evaluate_region_gt_instances  (instance protocol)
                     evaluate_strong_baselines     (Table II baselines)
```

## 0. Data

```bash
python scripts/prepare_open_set.py \
  --raw-images data/SWRD/images --raw-labels data/SWRD/json \
  --crop-images data/SWRD/crop_images --crop-labels data/SWRD/crop_jsons \
  --output data/OpenSet5
python scripts/prepare_open_set.py ... --audit-only   # counts only, no tiles written
```

Outputs `train/ train_crop/ val/ id_test/ ood_test/` with `instances.json`
(known classes only) and, for the open-set split, `unknown_instances.json`, plus
`source_split.csv` and `openset5_manifest.json`. See [docs/DATA.md](DATA.md) for
the tiling and split rules.

## 0b. Development / final split

```bash
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5 --check   # counts only
python scripts/prepare_ood_holdout.py --data-root data/OpenSet5
```

`configs/ood_split.json` lists the 48 development parents. On the OpenSet5
data the four written files are byte-identical to the ones used in the paper
(48 parents / 378 tiles / 341 known / 173 unknown for development, 352 / 2,818 /
3,839 / 1,369 for the final set).

## 1. Detector

```bash
python scripts/train_open_set.py --check-data \
  --data-root data/OpenSet5 --weights /path/to/maskdino_r50_50ep_instance.pth
python scripts/train_open_set.py \
  --config-file MaskDINO/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml \
  --data-root data/OpenSet5 --output output/OpenSet5_R50 \
  --weights /path/to/maskdino_r50_50ep_instance.pth \
  --num-gpus 1 --batch-size 1 --lr 1e-4 --max-iter 10000 --eval-period 5000
```

## 2. Candidate cache (all 300 queries, before top-k)

```bash
python scripts/cache_region_features.py \
  --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth \
  --data-root data/OpenSet5 --splits train train_crop \
  --output output/cache_train
python scripts/cache_region_features.py \
  --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth \
  --data-root data/OpenSet5 --splits ood_dev --image-root data/OpenSet5/ood_test/images \
  --include-unknown --save-gt-ids --output output/cache_ood_dev
```

`--save-gt-ids` writes cache format v2 (source annotation ids and greedy
one-to-one matches); it is required by the instance-level protocol and by the
residual training. `--include-unknown` merges the open-set annotations into the
registration file only; the detector never sees labels.

## 3. Region model

```bash
python scripts/train_region_dpdl.py \
  --cache output/cache_train --output output/region_dpdl \
  --epochs 20 --steps-per-epoch 200 --batch-size 256 \
  --embedding-dim 128 --normal-prototypes 8 --known-prototypes-per-class 1 \
  --region-mode mask_ring --bridge-hidden 256 --bridge-blocks 3 --bridge-noise 0.1 \
  --train-bridge-steps 2 --eval-bridge-steps 4 \
  --bridge-weight 0.2 --margin 2.0 --margin-weight 0.5 --class-weight 0.2 --dfl-weight 0.05 \
  --lr 3e-4 --weight-decay 1e-4 --seed 20261102
```

Use `--bridge-mode none` for the independently trained bridge-free control, and
`--architecture residual_mlp` for the capacity-matched control (both are
reported ablations). `--resume` continues the same run from `last.pt`; a
resume with different data, architecture, or budget is refused.

## 4. BBv2 unknownness score

```bash
# fit training-only empirical-CDF references, then score the development cache
python scripts/score_bridge_v2.py fit \
  --region-model output/region_dpdl/region_dpdl.pt \
  --reference-cache output/cache_train \
  --cache output/cache_ood_dev --output output/bbv2_dev

# reuse the frozen references on the final cache
python scripts/score_bridge_v2.py score \
  --bridge-model output/bbv2_dev/bridge_b_v2.pt \
  --cache output/cache_ood_final --output output/bbv2_final
```

Each score cache contains `A/B/a/b`, the class distance vectors, source GT ids,
and a provenance record (checkpoint hash, cache hashes, environment).

## 5. Validity gate and three-way decisions

Leave-one-class-out fold scores. The gate is trained on folds in which one known
class is treated as pseudo-unknown:

```bash
# fold datasets that remove the held class from detector training tiles
python scripts/prepare_loco_folds.py            # data/OpenSet5_LOCO/fold_0..4

# per fold: train the fold detector (or reuse the 5-class detector and relabel),
# build the fold cache, train the fold region model, then score it
python scripts/cache_region_features.py --config ... --weights ... \
  --data-root data/OpenSet5_LOCO/fold_0 --known-original-ids 1 2 3 4 \
  --holdout-original-id 0 --save-gt-ids --output output/fold_0/cache
python scripts/train_region_dpdl.py --cache output/fold_0/cache --output output/fold_0/region
python scripts/score_bridge_v2.py fit --region-model output/fold_0/region/region_dpdl.pt \
  --reference-cache output/fold_0/cache --cache output/fold_0/cache \
  --output output/fold_0/scores
```

With the five `output/fold_k/scores/scores.pt` files:

```bash
python scripts/train_vccg_gate.py \
  --scores output/fold_0/scores/scores.pt ... output/fold_4/scores/scores.pt \
  --output output/validity --expected-fold-count 5 \
  --feature-set full --epochs 20 --steps-per-epoch 200 --batch-size 256 --seed 20261102

python scripts/fit_vccg_conformal.py \
  --validity-model output/validity/validity.pt \
  --scores output/val_scores/scores.pt --calibration-split val \
  --alpha 0.05 --output output/gate

python scripts/evaluate_vccg.py \
  --gate-model output/gate/gate.pt --scores output/bbv2_dev/scores.pt \
  --output output/eval_vccg
```

Learned utility (Table V) replaces the conformal step:

```bash
python scripts/train_utility_gate.py \
  --scores output/fold_0/scores/scores.pt ... \
  --calibration-scores output/val_scores/scores.pt \
  --validity-model output/validity/validity.pt --output output/utility
python scripts/lock_utility_gate.py \
  --candidate output/utility/gate.pt \
  --calibration-scores output/val_scores/scores.pt --output output/utility_locked
python scripts/evaluate_utility_gate.py \
  --gate-model output/utility_locked/gate.pt --scores output/bbv2_dev/scores.pt \
  --output output/eval_utility
```

`train_utility_parent_gate.py` is the parent-image-disjoint variant (it selects
the blend weight between the learned utility and the calibrated baseline).

The validity-feature ablation of Table VI:

```bash
python scripts/run_validity_feature_ablation.py \
  --experiment-root output/validity_ablation --experiments A B C D --device cuda
```

## 6. Bounded residual

The trainer evaluates a held-out parent group on **all** candidates, so it reads
one per-image dump per fold instead of a filtered score file. Rebuild those dumps
from each fold's score cache (a reshaping job, scores are copied not recomputed):

```bash
python scripts/build_validation_dumps.py \
  --scores output/fold_0/scores/scores.pt --data-root data/OpenSet5_LOCO/fold_0 \
  --output output/folds/full_fold_0
```

Then run the trainer:

```bash
python scripts/train_residual_utility_v2.py \
  --fold-root output/folds --legacy-gate output/utility_locked/gate.pt \
  --output output/residual --smoke          # wiring check first

python scripts/train_residual_utility_v2.py \
  --fold-root output/folds --legacy-gate output/utility_locked/gate.pt \
  --output output/residual \
  --calibration output/val_scores/scores.pt \
  --deployment-reference output/bbv2_train/scores.pt --finalize
```

Selection uses internal calibration parents; `--finalize` refits on all training
parents and writes `residual_gate_v2.pt` plus `threshold_lock.json`.

## 7. Evaluation

Candidate-level metrics:

```bash
python scripts/evaluate_region_dpdl.py --model output/region_dpdl/region_dpdl.pt \
  --cache output/cache_ood_final --output output/eval_region --mode ood
```

95% intervals and paired differences (Tables II and III). The sampling unit is
the source radiograph; every method is recomputed on the same parent
multiplicities, so differences stay paired:

```bash
python scripts/analyze_paired_bootstrap.py \
  --cache output/bbv2_final/scores.pt \
  --method BBv2=b_delta --method endpoint=b_endpoint --method MSP=msp \
  --compare BBv2:endpoint --resamples 5000 --seed 20261115 \
  --output output/bootstrap_final
```

When the table comes from several evaluators, build one `table.npz` with
`parent`, `parent_names`, `unknown` and one float column per method, then pass
`--table table.npz` instead of `--cache`.

Instance level, including candidate coverage and unmatched ground truth:

```bash
python scripts/fit_region_distances.py --model output/region_dpdl/region_dpdl.pt \
  --train-cache output/cache_train --output output/distance_fit
python scripts/evaluate_region_gt_instances.py \
  --model output/region_dpdl/region_dpdl.pt --fit output/distance_fit/distance_fit.json \
  --cache output/cache_ood_dev --data-root data/OpenSet5 --split ood_dev \
  --output output/instance_ood_dev
```

Baselines (Table II / Table VII):

```bash
python scripts/fit_knn_baselines.py --model output/region_dpdl/region_dpdl.pt \
  --train-cache output/cache_train --output output/knn_fit
python scripts/fit_posthoc_baselines.py --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth --output output/posthoc_fit
python scripts/score_posthoc_baselines.py --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth --fit output/posthoc_fit \
  --cache output/cache_ood_dev --output output/posthoc_scores
python scripts/extract_vim_queries.py --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth --split train --output output/vim_train_q.pt
python scripts/extract_vim_queries.py --config output/OpenSet5_R50/config.yaml \
  --weights output/OpenSet5_R50/model_0009999.pth --split ood_dev --output output/vim_dev_q.pt
python scripts/fit_vim.py --train-queries output/vim_train_q.pt ... \
  --posthoc-fit output/posthoc_fit/posthoc_fit.pt --output output/vim_fit
python scripts/score_vim.py --fit output/vim_fit/vim_fit.pt \
  --queries output/vim_dev_q.pt --output output/vim_scores
python scripts/evaluate_strong_baselines.py \
  --model output/region_dpdl/region_dpdl.pt --knn-fit output/knn_fit/knn_fit.pt \
  --posthoc-fit output/posthoc_fit/posthoc_fit.pt \
  --posthoc-scores output/posthoc_scores/scores.pt \
  --cache output/cache_ood_dev --output output/strong_baselines
```

`evaluate_capacity_vim.py` merges the capacity-matched MLP and query-ViM arms
into the same table when all of them were produced for the same population.

## Mapping from paper tables to stages

| paper artifact | produced by |
| --- | --- |
| Table I (splits) | `prepare_open_set.py --audit-only`, `prepare_ood_holdout.py --check`, `configs/ood_split.json` |
| Table II (candidate AUROC / AUPR-Out / FPR95) | `score_bridge_v2.py` + `evaluate_strong_baselines.py` + `evaluate_capacity_vim.py` |
| Table II confidence intervals | `analyze_paired_bootstrap.py` (parent-cluster percentile bootstrap) |
| Table III (paired differences) | `analyze_paired_bootstrap.py --compare` |
| Table III residual gains | `train_residual_utility_v2.py` + `analyze_paired_bootstrap.py` on `b_delta` and `S` |
| Table IV (score components) | `train_region_dpdl.py` (endpoint / `--bridge-mode none`) + `score_bridge_v2.py --mode` |
| Table V (three-way decisions) | `train_vccg_gate.py` / `fit_vccg_conformal.py` / `train_utility_gate.py` + `evaluate_utility_gate.py` |
| Table VI (validity features) | `run_validity_feature_ablation.py` |
| Table VII (instance level) | `evaluate_region_gt_instances.py` |
| coverage / AP numbers | `evaluate_region_gt_instances.py` summary |

## Determinism

Seeds are fixed per stage (region model 20261102, gate 20261102, residual
20261117, posthoc fit 20261107, bootstrap 20261115). `score_bridge_v2.py`,
`train_residual_utility_v2.py`, and the evaluation scripts enable deterministic
cuBLAS/cuDNN behaviour. Exact bitwise equality across different GPU models is not
guaranteed by PyTorch; the paper's numbers come from a single seed per stage.
