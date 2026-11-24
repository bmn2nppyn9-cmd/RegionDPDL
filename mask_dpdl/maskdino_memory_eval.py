"""Bound instance-mask postprocessing memory without changing selection or resolution."""

from types import MethodType

import torch
from torch.nn import functional as F

from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import Boxes, ImageList, Instances


def instance_results(model, logits, masks, boxes, padded_size, image_size, output_size,
                     chunk_size=8):
    """Keep MaskDINO's top-k and mask score, resizing selected masks in chunks.

    Both bilinear resizes match the repository forward pass. Only masks retained
    by the original class-score top-k are materialized at the output resolution.
    CPU boolean masks satisfy COCOEvaluator's mask contract and avoid holding
    100 full-resolution float masks on the GPU during transfer/encoding.
    """
    scores = logits.sigmoid()
    scores_per_image, indices = scores.flatten().topk(model.test_topk_per_image, sorted=False)
    labels = torch.arange(model.sem_seg_head.num_classes, device=logits.device)
    labels = labels.unsqueeze(0).repeat(model.num_queries, 1).flatten()[indices]
    queries = indices // model.sem_seg_head.num_classes
    height, width = output_size
    result = Instances(output_size)
    result.pred_masks = torch.empty((len(queries), height, width), dtype=torch.bool, device='cpu')
    mask_scores = torch.empty_like(scores_per_image)
    for start in range(0, len(queries), chunk_size):
        stop = min(start + chunk_size, len(queries))
        resized = F.interpolate(masks[queries[start:stop]][None], size=padded_size,
                                mode='bilinear', align_corners=False)[0]
        resized = sem_seg_postprocess(resized, image_size, height, width)
        binary = resized > 0
        # Preserve the original float32 reduction and mask-confidence formula.
        floats = binary.to(resized.dtype)
        mask_scores[start:stop] = (resized.sigmoid().flatten(1) * floats.flatten(1)).sum(1) / (
            floats.flatten(1).sum(1) + 1e-6)
        result.pred_masks[start:stop] = binary.cpu()
        del resized, binary, floats
    if model.focus_on_box:
        mask_scores = 1.0
    scaled = model.box_postprocess(boxes, padded_size[0] / image_size[0] * height,
                                  padded_size[1] / image_size[1] * width)
    result.pred_boxes = Boxes(scaled[queries].cpu())
    result.scores = (scores_per_image * mask_scores).cpu()
    result.pred_classes = labels.cpu()
    return result


def enable_memory_efficient_eval(model, chunk_size=8):
    """Patch only this model instance; preserve its training forward and weights."""
    if model.semantic_on or model.panoptic_on or not model.instance_on:
        raise ValueError('Chunked evaluation supports instance-only MaskDINO')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    original_forward = model.forward

    def forward(self, batched_inputs):
        if self.training:
            return original_forward(batched_inputs)
        images = [(item['image'].to(self.device) - self.pixel_mean) / self.pixel_std
                  for item in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)
        features = self.backbone(images.tensor)
        outputs, _ = self.sem_seg_head(features)
        logits, masks, boxes = outputs['pred_logits'], outputs['pred_masks'], outputs['pred_boxes']
        del outputs, features
        results = []
        for i, (item, size) in enumerate(zip(batched_inputs, images.image_sizes)):
            result = instance_results(
                self, logits[i], masks[i], boxes[i], tuple(images.tensor.shape[-2:]), size,
                (item.get('height', size[0]), item.get('width', size[1])), chunk_size)
            results.append({'instances': result})
        return results

    model.forward = MethodType(forward, model)
    return model
