"""Differentiable mask/box/ring pooling without storing full-resolution masks."""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


def _weighted_mean(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Pool BxCxHxW features with BxQxHxW weights into BxQxC."""
    numerator = torch.einsum("bqhw,bchw->bqc", weights, features)
    denominator = weights.flatten(2).sum(-1).unsqueeze(-1).clamp_min(1e-6)
    return numerator / denominator


def _valid_mask(
    batch_size: int,
    height: int,
    width: int,
    valid_sizes: Sequence[Tuple[int, int]],
    padded_size: Tuple[int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return Bx1xHxW valid support and Bx2 valid lengths in feature pixels."""
    valid = torch.zeros((batch_size, 1, height, width), dtype=torch.bool, device=device)
    lengths = []
    for index, (valid_h, valid_w) in enumerate(valid_sizes):
        h = max(1, min(height, int(round(valid_h * height / padded_size[0]))))
        w = max(1, min(width, int(round(valid_w * width / padded_size[1]))))
        valid[index, :, :h, :w] = True
        lengths.append((h, w))
    return valid, torch.as_tensor(lengths, dtype=torch.float32, device=device)


def pool_region_features(
    mask_features: torch.Tensor,
    mask_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    valid_sizes: Sequence[Tuple[int, int]],
    padded_size: Tuple[int, int],
    ring_kernel: int = 9,
    mask_temperature: float = 1.0,
    query_chunk: int = 32,
) -> dict[str, torch.Tensor]:
    """Extract candidate-region descriptors from a frozen MaskDINO forward pass.

    Args:
        mask_features: Pixel embeddings, BxCxHxW (normally 256 channels, stride 4).
        mask_logits: All decoder queries before top-k, BxQxhxhw.
        pred_boxes: Decoder boxes in normalized cxcywh format, BxQx4.
        valid_sizes: Unpadded image sizes after Detectron2 augmentation, (H, W).
        padded_size: Padded network input size, (H, W).

    Returns:
        features: BxQx4C = [mask interior, exterior ring, interior-ring, box].
        mask_quality: MaskDINO's mean positive-mask probability, BxQ.
        mask_area: Soft interior mass divided by valid image area, BxQ.
        ring_area: Ring mass divided by valid image area, BxQ.

    The box is used only for pooling/ablation. MaskDINO's own mask is not modified.
    """
    if mask_features.ndim != 4 or mask_logits.ndim != 4 or pred_boxes.ndim != 3:
        raise ValueError("Expected mask_features BCHW, mask_logits BQHW, pred_boxes BQ4")
    batch, channels, height, width = mask_features.shape
    queries = mask_logits.shape[1]
    if pred_boxes.shape[:2] != (batch, queries):
        raise ValueError("pred_boxes and mask_logits have inconsistent batch/query dimensions")
    if len(valid_sizes) != batch:
        raise ValueError("valid_sizes must contain one (H, W) pair per image")
    if ring_kernel < 1 or ring_kernel % 2 == 0:
        raise ValueError("ring_kernel must be a positive odd integer")
    if mask_logits.shape[-2:] != (height, width):
        mask_logits = F.interpolate(
            mask_logits, size=(height, width), mode="bilinear", align_corners=False
        )
    valid, valid_lengths = _valid_mask(
        batch, height, width, valid_sizes, padded_size, mask_features.device
    )
    valid_float = valid.to(mask_features.dtype)
    valid_area = (valid_lengths[:, 0] * valid_lengths[:, 1]).clamp_min(1.0)

    feature_chunks, quality_chunks, area_chunks, ring_area_chunks = [], [], [], []
    x_grid = (torch.arange(width, device=mask_features.device, dtype=pred_boxes.dtype) + 0.5) / width
    y_grid = (torch.arange(height, device=mask_features.device, dtype=pred_boxes.dtype) + 0.5) / height
    for start in range(0, queries, query_chunk):
        end = min(start + query_chunk, queries)
        logits = mask_logits[:, start:end]
        probabilities = (logits / mask_temperature).sigmoid()
        interior = probabilities * valid_float
        binary_interior = (logits > 0).to(probabilities.dtype) * valid_float
        quality = (
            (probabilities * binary_interior).flatten(2).sum(-1)
            / binary_interior.flatten(2).sum(-1).clamp_min(1e-6)
        )

        flat_interior = interior.flatten(0, 1).unsqueeze(1)
        dilated = F.max_pool2d(
            flat_interior,
            kernel_size=ring_kernel,
            stride=1,
            padding=ring_kernel // 2,
        ).view_as(interior)
        ring = (dilated - interior).clamp(0.0, 1.0) * valid_float

        cx, cy, bw, bh = pred_boxes[:, start:end].unbind(-1)
        x0, x1 = cx - bw / 2, cx + bw / 2
        y0, y1 = cy - bh / 2, cy + bh / 2
        box = (
            (x_grid.view(1, 1, 1, width) >= x0.unsqueeze(-1).unsqueeze(-1))
            & (x_grid.view(1, 1, 1, width) <= x1.unsqueeze(-1).unsqueeze(-1))
            & (y_grid.view(1, 1, height, 1) >= y0.unsqueeze(-1).unsqueeze(-1))
            & (y_grid.view(1, 1, height, 1) <= y1.unsqueeze(-1).unsqueeze(-1))
        ).to(mask_features.dtype) * valid_float

        inside_descriptor = _weighted_mean(mask_features, interior)
        ring_descriptor = _weighted_mean(mask_features, ring)
        box_descriptor = _weighted_mean(mask_features, box)
        descriptor = torch.cat(
            [inside_descriptor, ring_descriptor, inside_descriptor - ring_descriptor, box_descriptor],
            dim=-1,
        )
        feature_chunks.append(descriptor)
        quality_chunks.append(quality)
        area_chunks.append(interior.flatten(2).sum(-1) / valid_area.unsqueeze(1))
        ring_area_chunks.append(ring.flatten(2).sum(-1) / valid_area.unsqueeze(1))

    return {
        "features": torch.cat(feature_chunks, dim=1),
        "mask_quality": torch.cat(quality_chunks, dim=1),
        "mask_area": torch.cat(area_chunks, dim=1),
        "ring_area": torch.cat(ring_area_chunks, dim=1),
    }
