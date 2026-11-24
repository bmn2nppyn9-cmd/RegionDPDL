"""Frozen MaskDINO access before class-query top-k (Detectron2 imports are local)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from .region import pool_region_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# MaskDINO is an upstream repository; clone it next to this package or point
# MASKDINO_ROOT at an existing checkout. Detectron2 must be importable too.
MASKDINO_ROOT = Path(os.environ.get("MASKDINO_ROOT", PROJECT_ROOT / "MaskDINO"))


def build_frozen_detector(config_file: Path, weights: Path, device: str = "cuda"):
    repo = MASKDINO_ROOT
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from maskdino import add_maskdino_config
    from train_net import Trainer

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file(str(config_file))
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.DEVICE = device
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.freeze()
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(weights))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, cfg


@torch.no_grad()
def extract_all_queries(
    model,
    datum: dict,
    ring_kernel: int = 9,
    query_chunk: int = 32,
    autocast: bool = True,
) -> dict:
    """Run one image and retain every query's pooled descriptor before top-k."""
    from detectron2.structures import ImageList

    image = datum["image"].to(model.device)
    normalized = (image - model.pixel_mean) / model.pixel_std
    images = ImageList.from_tensors([normalized], model.size_divisibility)
    use_amp = autocast and model.device.type == "cuda"
    with torch.autocast(device_type=model.device.type, dtype=torch.float16, enabled=use_amp):
        backbone_features = model.backbone(images.tensor)
        mask_features, _, multi_scale = model.sem_seg_head.pixel_decoder.forward_features(
            backbone_features, None
        )
        outputs, _ = model.sem_seg_head.predictor(multi_scale, mask_features, None)
        pooled = pool_region_features(
            mask_features,
            outputs["pred_masks"],
            outputs["pred_boxes"],
            [tuple(image.shape[-2:])],
            tuple(images.tensor.shape[-2:]),
            ring_kernel=ring_kernel,
            query_chunk=query_chunk,
        )
    probabilities = outputs["pred_logits"][0].float().sigmoid()
    class_confidence, predicted_class = probabilities.max(dim=-1)
    confidence = class_confidence * pooled["mask_quality"][0].float()
    original_height = int(datum.get("height", image.shape[-2]))
    original_width = int(datum.get("width", image.shape[-1]))
    padded_height, padded_width = images.tensor.shape[-2:]
    box_height = padded_height / image.shape[-2] * original_height
    box_width = padded_width / image.shape[-1] * original_width
    boxes_xyxy = model.box_postprocess(
        outputs["pred_boxes"][0].float(), box_height, box_width
    )
    return {
        "features": pooled["features"][0].float(),
        "confidence": confidence,
        "class_confidence": class_confidence,
        "mask_quality": pooled["mask_quality"][0].float(),
        "mask_area": pooled["mask_area"][0].float(),
        "ring_area": pooled["ring_area"][0].float(),
        "mask_logits": outputs["pred_masks"][0].float(),
        "pred_boxes": outputs["pred_boxes"][0].float(),
        "boxes_xyxy": boxes_xyxy,
        "predicted_class": predicted_class,
        "class_probabilities": probabilities,
        "valid_size": tuple(int(value) for value in image.shape[-2:]),
        "padded_size": (int(padded_height), int(padded_width)),
    }


def query_mask_ious(mask_logits: torch.Tensor, instances, valid_size, padded_size) -> torch.Tensor:
    """Binary mask IoU at stride-4 resolution, QxG, including no padded pixels."""
    if len(instances) == 0:
        return mask_logits.new_zeros((mask_logits.shape[0], 0))
    height, width = mask_logits.shape[-2:]
    valid_h = max(1, min(height, int(round(valid_size[0] * height / padded_size[0]))))
    valid_w = max(1, min(width, int(round(valid_size[1] * width / padded_size[1]))))
    gt_masks = instances.gt_masks
    if hasattr(gt_masks, "tensor"):
        gt_masks = gt_masks.tensor
    gt_masks = torch.as_tensor(gt_masks, device=mask_logits.device)
    gt_masks = F.interpolate(
        gt_masks.unsqueeze(1).float(), size=(valid_h, valid_w), mode="nearest"
    ).squeeze(1)
    gt_flat = gt_masks.flatten(1)
    prediction = (mask_logits[:, :valid_h, :valid_w] > 0).float().flatten(1)
    intersection = prediction @ gt_flat.transpose(0, 1)
    union = prediction.sum(1)[:, None] + gt_flat.sum(1)[None, :] - intersection
    return intersection / union.clamp_min(1e-6)
