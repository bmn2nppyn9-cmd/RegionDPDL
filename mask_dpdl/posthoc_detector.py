"""MaskDINO query access for Energy, ReAct, and ASH-S without changing candidates."""
from __future__ import annotations

import torch

from .detector import build_frozen_detector  # noqa: F401  (shared public entry point)


def _use_amp(model, requested: bool) -> bool:
    return bool(requested and model.device.type == "cuda")


@torch.no_grad()
def query_features_from_ffn_activation(
    model, ffn_input: torch.Tensor, ffn_activation: torch.Tensor,
) -> torch.Tensor:
    """Return the actual final class-head input, including both decoder norms."""
    predictor = model.sem_seg_head.predictor
    layer = predictor.decoder.layers[-1]
    transformed = layer.linear2(layer.dropout3(ffn_activation.float()))
    layer_output = layer.norm3(ffn_input.float() + layer.dropout4(transformed))
    intermediate = predictor.decoder.norm(layer_output)
    return predictor.decoder_norm(intermediate).transpose(0, 1)[0].float()


@torch.no_grad()
def extract_query_activations(model, datum: dict, autocast: bool = True) -> dict:
    """Run frozen MaskDINO and capture only the last decoder FFN activation.

    The returned tensors use the original all-query order. No top-k, region pooling,
    candidate matching, or mask modification is performed here.
    """
    from detectron2.structures import ImageList

    image = datum["image"].to(model.device)
    normalized = (image - model.pixel_mean) / model.pixel_std
    images = ImageList.from_tensors([normalized], model.size_divisibility)
    predictor = model.sem_seg_head.predictor
    last_layer = predictor.decoder.layers[-1]
    original_forward_ffn = last_layer.forward_ffn
    captured = {}

    def capture_forward_ffn(tgt):
        activation = last_layer.activation(last_layer.linear1(tgt))
        output = original_forward_ffn(tgt)
        captured["ffn_input"] = tgt.detach()
        captured["ffn_activation"] = activation.detach()
        return output

    last_layer.forward_ffn = capture_forward_ffn
    try:
        with torch.autocast(
            device_type=model.device.type, dtype=torch.float16,
            enabled=_use_amp(model, autocast),
        ):
            backbone_features = model.backbone(images.tensor)
            mask_features, _, multi_scale = model.sem_seg_head.pixel_decoder.forward_features(
                backbone_features, None
            )
            outputs, _ = predictor(multi_scale, mask_features, None)
    finally:
        last_layer.forward_ffn = original_forward_ffn
    if set(captured) != {"ffn_input", "ffn_activation"}:
        raise RuntimeError("Failed to capture the final MaskDINO decoder FFN activation")
    query_features = query_features_from_ffn_activation(
        model, captured["ffn_input"], captured["ffn_activation"]
    )
    query_logits = predictor.class_embed(query_features).float()
    pred_logits = outputs["pred_logits"][0].float()
    probabilities = pred_logits.sigmoid()
    confidence, predicted_class = probabilities.max(dim=-1)
    return {
        "pred_logits": pred_logits,
        "query_features": query_features,
        "query_logits": query_logits,
        "query_logits_max_abs_error": float((query_logits - pred_logits).abs().max()),
        "class_probabilities": probabilities,
        "confidence": confidence,
        "predicted_class": predicted_class,
        "mask_logits": outputs["pred_masks"][0].float(),
        "valid_size": tuple(int(value) for value in image.shape[-2:]),
        "padded_size": tuple(int(value) for value in images.tensor.shape[-2:]),
        **captured,
    }


@torch.no_grad()
def logits_from_ffn_activation(
    model,
    ffn_input: torch.Tensor,
    ffn_activation: torch.Tensor,
    autocast: bool = True,
) -> torch.Tensor:
    """Propagate a shaped final-layer ReLU through the untouched MaskDINO heads.

    MaskDINO applies decoder_norm in TransformerDecoder and again in
    forward_prediction_heads. Reproducing both norms is required for exact
    equivalence with the original final pred_logits. Passing the unmodified
    activation is the identity path; ASH-S itself need not be an identity when
    its pruning threshold is zero because its original scaling is exp(s1/s2).
    """
    predictor = model.sem_seg_head.predictor
    last_layer = predictor.decoder.layers[-1]
    if predictor.decoder.norm is not predictor.decoder_norm:
        raise RuntimeError("Unexpected MaskDINO decoder normalization structure")
    if ffn_input.ndim != 3 or ffn_activation.ndim != 3:
        raise ValueError("Expected [num_queries, batch, channels] FFN tensors")
    if ffn_input.shape[:2] != ffn_activation.shape[:2]:
        raise ValueError("FFN input and activation query/batch dimensions differ")
    transformed = last_layer.linear2(last_layer.dropout3(ffn_activation.float()))
    layer_output = last_layer.norm3(ffn_input.float() + last_layer.dropout4(transformed))
    intermediate = predictor.decoder.norm(layer_output)
    with torch.autocast(
        device_type=model.device.type, dtype=torch.float16,
        enabled=_use_amp(model, autocast),
    ):
        logits, _ = predictor.forward_prediction_heads(
            intermediate, mask_features=None, pred_mask=False
        )
    return logits[0].float()
