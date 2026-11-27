# Installation

Two installation levels are supported. The **scoring path** (cached regions →
RegionDPDL → BBv2 → validity gate → residual → evaluation) is pure PyTorch. The
**detector path** (candidate caching, query-level baselines, end-to-end
inference) additionally needs Detectron2 and a MaskDINO checkout.

## Requirements

| item | version used for the paper |
| --- | --- |
| OS | Linux (Ubuntu 22.04), or WSL2 on Windows |
| Python | 3.10 |
| PyTorch | 2.7.1 + CUDA 12.8 |
| GPU | one 24 GB card is enough for R50 inference and the scoring models |
| Detectron2 | commit `1e3e13bbf607b54f62205c4c33922521822fb298` |
| MaskDINO | commit `3831d8514a3728535ace8d4ecc7d28044c42dd14` |

The scoring models are small (a 3-residual-block velocity field with 256 hidden
units plus MLP heads); they train in minutes on a few hundred thousand cached
descriptors. GPU use for MaskDINO inference is the expensive part.

## 1. Core install (scoring path)

```bash
git clone <this-repository> RegionDPDL
cd RegionDPDL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q            # 143 tests, CPU only, ~1 minute
```

`data/OpenSet5` is only needed for the evaluation scripts that read annotations;
the unit tests build their own synthetic caches.

## 2. Detector path: MaskDINO + Detectron2

MaskDINO and Detectron2 are upstream projects and are **not** vendored here.
Clone them next to this package (or somewhere else and set `MASKDINO_ROOT`):

```bash
# torch and torchvision must be installed together, matching your CUDA build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

git clone https://github.com/IDEA-Research/MaskDINO.git
git -C MaskDINO checkout 3831d8514a3728535ace8d4ecc7d28044c42dd14
git -C MaskDINO apply ../patches/maskdino_local.patch
pip install -r MaskDINO/requirements.txt

git clone https://github.com/facebookresearch/detectron2.git
git -C detectron2 checkout 1e3e13bbf607b54f62205c4c33922521822fb298
pip install -e detectron2
```

Detectron2 also needs `pycocotools` for the COCO evaluators used by the detector
scripts (`pip install pycocotools`). MaskDINO's optional `panopticapi` and
`cityscapesScripts` dependencies are not needed for instance segmentation.

The patch in `patches/maskdino_local.patch` contains exactly two changes:

1. `coco_instance_new_baseline_dataset_mapper.py` keeps the source annotation id
   on `Instances` (`gt_source_ids`), so a candidate can be traced back to the
   ground-truth defect it came from. The instance-level protocol depends on it.
2. `ms_deform_attn` compatibility with current PyTorch/CUDA (`is_cuda()` instead
   of the removed `type().is_cuda()`, contiguous gradient input).

Then build the MSDeformAttn extension once:

```bash
cd MaskDINO/maskdino/modeling/pixel_decoder/ops
sh make.sh
```

## 3. Detector checkpoint

Fine-tune from the official COCO MaskDINO R50 weights. The checkpoint used for the
paper's detector is the instance-segmentation MaskDINO R50 release:

```bash
mkdir -p checkpoints
wget -c -O checkpoints/maskdino_r50_50ep_300q_hid1024_3sd1_instance.pth \
  "https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth"

python scripts/train_open_set.py \
  --config-file MaskDINO/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml \
  --data-root data/OpenSet5 --output output/OpenSet5_R50 \
  --weights checkpoints/maskdino_r50_50ep_300q_hid1024_3sd1_instance.pth \
  --num-gpus 1 --batch-size 1 --lr 1e-4 --max-iter 10000 --eval-period 5000
```

A continued run to 20,000 iterations produces the checkpoint behind the final
evaluation cache; the development cache uses the 10,000-iteration checkpoint.

`scripts/train_open_set.py --check-data` only registers the COCO splits and
verifies that every image path exists; run it first after preparing the data.

The paper reports the scoring cache built from the 10,000-iteration checkpoint
(development) and from the 20,000-iteration checkpoint of the continued run
(final evaluation). Checkpoints and detector weights are **not** distributed with
this repository; produce them with the command above, or plug in your own
MaskDINO R50 weights.

## Troubleshooting

* `ImportError: cannot import name 'maskdino'` — the MaskDINO directory is not on
  `sys.path`. Clone it to `./MaskDINO` or export `MASKDINO_ROOT=/abs/path/MaskDINO`.
* `ModuleNotFoundError: detectron2` — only the detector path needs it; the
  scoring path and the test suite run without Detectron2 installed (the imports
  are function-local on purpose).
* `nvidia-smi` shows an idle GPU during RegionDPDL training — that is expected:
  the cache is already precomputed and the scoring models are tiny.
* `--memory-mode resident` is Linux-only (it locks tensors and refuses to run with
  active swap). The default `--memory-mode lazy` works everywhere.
