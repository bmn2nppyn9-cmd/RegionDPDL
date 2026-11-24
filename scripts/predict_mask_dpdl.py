#!/usr/bin/env python3
"""Run frozen MaskDINO + RegionDPDL + ABC/VCCG/utility_v1 inference.

ABC retains its legacy threshold rule. VCCG uses class-conditional conformal
acceptance. utility_v1 combines frozen validity with LOCO-trained unknownness
and a known-only calibrated operating point. Original masks are always retained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.bridge_v2 import BridgeBv2
from mask_dpdl.detector import build_frozen_detector, extract_all_queries
from mask_dpdl.models import ABCGate, RegionDPDL
from mask_dpdl.reproducibility import sha256
from mask_dpdl.utility_gate import load_utility_gate
from mask_dpdl.vccg import load_vccg_gate
from cache_region_features import build_mapper

KNOWN_CLASSES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--region-model", type=Path, required=True)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument(
        "--bridge-model", type=Path, default=None,
        help="Fitted bridge_b_v2.pt; required by vccg_bridge_v2 and utility_v1",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", default="ood_dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-mode", choices=["all", "top100"], default="all")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--nms-iou", type=float, default=0.8)
    parser.add_argument("--bridge-steps", type=int, default=4)
    parser.add_argument("--ring-kernel", type=int, default=9)
    parser.add_argument("--query-chunk", type=int, default=32)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def load_records(data_root: Path, split: str):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances

    name = f"mask_dpdl_predict_{split}"
    image_root = data_root / "ood_test" / "images" if split in {"ood_dev", "ood_final"} \
        else data_root / split / "images"
    if name not in MetadataCatalog.list():
        register_coco_instances(
            name, {}, str(data_root / split / "instances.json"), str(image_root)
        )
    MetadataCatalog.get(name).set(thing_classes=KNOWN_CLASSES)
    return list(DatasetCatalog.get(name))


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    detector, cfg = build_frozen_detector(args.config, args.weights, args.device)
    region_checkpoint = torch.load(args.region_model, map_location="cpu", weights_only=False)
    region = RegionDPDL(**region_checkpoint["model_config"]).to(device)
    region.load_state_dict(region_checkpoint["model"])
    region.eval()
    if not bool(region.normalizer.fitted):
        raise RuntimeError("Region model has no fitted A/B normalizer")
    gate_checkpoint = torch.load(args.gate_model, map_location="cpu", weights_only=False)
    gate_kind = gate_checkpoint.get("gate_type", "abc")
    tau_u, alpha, bridge = None, None, None
    if gate_kind in {"vccg", "vccg_bridge_v2", "utility_v1"}:
        if gate_kind == "utility_v1":
            gate, gate_checkpoint = load_utility_gate(args.gate_model, device)
            gate_classes = gate.num_classes
        else:
            gate, gate_checkpoint = load_vccg_gate(args.gate_model, device)
            gate_classes = gate.conformal.num_classes
            alpha = gate.conformal.alpha
        if gate_classes != region.num_known:
            raise RuntimeError("Gate and RegionDPDL known-class counts differ")
        if gate_kind in {"vccg_bridge_v2", "utility_v1"}:
            if args.bridge_model is None:
                raise RuntimeError(f"{gate_kind} requires --bridge-model")
            bridge_payload = torch.load(args.bridge_model, map_location="cpu", weights_only=False)
            expected = (bridge_payload.get("provenance") or {}).get("region_model") or {}
            if expected.get("sha256") != sha256(args.region_model):
                raise RuntimeError("BB-v2 provenance and --region-model hashes differ")
            sources = gate_checkpoint.get("calibration", {}).get("score_sources") or []
            audit = sources[0].get("audit") if len(sources) == 1 else None
            if not audit or audit.get("region_model_sha256") != expected.get("sha256"):
                raise RuntimeError("Gate calibration and inference RegionDPDL hashes differ")
            if audit.get("bridge_model_sha256") != sha256(args.bridge_model):
                raise RuntimeError("Gate calibration and inference BB-v2 hashes differ")
            bridge = BridgeBv2.load(args.bridge_model, device)
            if int(args.bridge_steps) != int(bridge.steps):
                raise RuntimeError(
                    f"--bridge-steps={args.bridge_steps} differs from fitted bridge steps={bridge.steps}"
                )
            for name, value in region.state_dict().items():
                if not torch.equal(value, bridge.base.state_dict()[name]):
                    raise RuntimeError(f"BB-v2 base parameter differs from RegionDPDL: {name}")
    elif gate_kind == "abc":
        gate = ABCGate(**gate_checkpoint["gate_config"]).to(device)
        gate.load_state_dict(gate_checkpoint["model"])
        gate.eval()
        tau_u = float(gate_checkpoint["thresholds"]["tau_u"])
    else:
        raise RuntimeError(
            f"Unsupported or uncalibrated gate type {gate_kind!r}; use an ABC gate.pt "
            "or the calibrated VCCG gate.pt"
        )
    thresholds = gate_checkpoint["thresholds"]
    tau_v = float(thresholds["tau_v"])
    known_original_ids = region_checkpoint["metadata"]["known_original_ids"]
    if known_original_ids != [0, 1, 2, 3, 4]:
        raise RuntimeError("Final inference requires the five-known-class B0 RegionDPDL model")
    records = load_records(args.data_root, args.split)
    if args.max_images:
        indices = np.linspace(0, len(records) - 1, min(args.max_images, len(records)), dtype=int)
        records = [records[index] for index in indices]
    mapper = build_mapper(cfg, training_augmentation=False)
    args.output.mkdir(parents=True, exist_ok=True)
    from pycocotools import mask as mask_util
    from torchvision.ops import nms

    results = []
    totals = {"known": 0, "unknown": 0}
    start_time = time.monotonic()
    for number, record in enumerate(records, 1):
        datum = mapper(record)
        extracted = extract_all_queries(
            detector, datum, args.ring_kernel, args.query_chunk, not args.no_amp
        )
        if args.query_mode == "top100":
            probabilities = extracted["class_probabilities"]
            flat = torch.topk(probabilities.flatten(), min(100, probabilities.numel())).indices
            selected = torch.unique(flat // probabilities.shape[1])
        else:
            selected = torch.arange(len(extracted["confidence"]), device=device)
        features = extracted["features"][selected].to(device)
        if gate_kind in {"vccg_bridge_v2", "utility_v1"}:
            region_outputs = bridge.gate_scores(features)
            a, b = region_outputs["a"], region_outputs["b_delta"]
        else:
            region_outputs = region(features, bridge_steps=args.bridge_steps)
            a, b = region.normalizer(region_outputs["A"], region_outputs["B"])
        confidence = extracted["confidence"][selected].to(device)
        if gate_kind in {"vccg", "vccg_bridge_v2", "utility_v1"}:
            if gate_kind == "utility_v1":
                gate_inputs = {
                    name: region_outputs[name] for name in (
                        "a", "b_endpoint", "b_delta", "known_distances", "same_class_delta"
                    )
                }
                gate_inputs.update({
                    name: extracted[name][selected].to(device) for name in (
                        "class_confidence", "mask_quality", "confidence", "mask_area", "ring_area"
                    )
                })
                gate_outputs = gate(gate_inputs)
            elif gate_kind == "vccg_bridge_v2":
                gate_outputs = gate(
                    a, region_outputs["b_endpoint"], region_outputs["b_delta"],
                    extracted["class_confidence"][selected].to(device),
                    extracted["mask_quality"][selected].to(device),
                    region_outputs["known_distances"], region_outputs["class_delta"],
                    region_outputs["same_class_delta"],
                )
            else:
                gate_outputs = gate(
                    a, b, extracted["class_confidence"][selected].to(device),
                    extracted["mask_quality"][selected].to(device),
                    region_outputs["known_distances"],
                )
            decisions = gate.decide(
                gate_outputs, tau_v,
                known_distances=region_outputs["known_distances"] if gate_kind == "utility_v1" else None,
                class_probabilities=None if gate_kind == "utility_v1" else extracted["class_probabilities"][selected].to(device),
            )
            is_unknown = decisions["is_unknown"]
            predicted_known = decisions["known_class"]
            keep = (decisions["decision"] != 0) & (
                (confidence >= args.min_confidence) | is_unknown
            )
        else:
            gate_outputs = gate(
                a, b, confidence, extracted["mask_quality"][selected].to(device),
            )
            is_unknown = gate_outputs["U"] >= tau_u
            predicted_known = extracted["predicted_class"][selected]
            keep = (gate_outputs["V"] >= tau_v) & (
                (confidence >= args.min_confidence) | is_unknown
            )
        unknown_probability, validity = gate_outputs["U"], gate_outputs["V"]
        unknown_ranking = unknown_probability * validity if gate_kind != "abc" else unknown_probability
        scores = torch.where(is_unknown, unknown_ranking, confidence)
        kept_local = torch.nonzero(keep, as_tuple=False).flatten()
        kept_queries = selected[kept_local]
        if len(kept_queries) > args.max_detections:
            order = torch.argsort(scores[kept_local], descending=True)
            kept_local, kept_queries = kept_local[order], kept_queries[order]
            if args.nms_iou < 1.0:
                nms_keep = nms(
                    extracted["boxes_xyxy"][kept_queries].float(), scores[kept_local].float(),
                    args.nms_iou,
                )
                kept_local, kept_queries = kept_local[nms_keep], kept_queries[nms_keep]
            kept_local, kept_queries = kept_local[:args.max_detections], kept_queries[:args.max_detections]
        predictions = []
        if len(kept_queries):
            mask_logits = extracted["mask_logits"][kept_queries]
            height, width = mask_logits.shape[-2:]
            valid_h = max(1, min(height, int(round(extracted["valid_size"][0] * height /
                                                   extracted["padded_size"][0]))))
            valid_w = max(1, min(width, int(round(extracted["valid_size"][1] * width /
                                                   extracted["padded_size"][1]))))
            original_size = (int(record["height"]), int(record["width"]))
            upsampled = F.interpolate(
                mask_logits[:, :valid_h, :valid_w].unsqueeze(1), size=original_size,
                mode="bilinear", align_corners=False,
            ).squeeze(1)
            binary_masks = upsampled > 0
            for output_index, (local, query) in enumerate(zip(kept_local, kept_queries)):
                binary = binary_masks[output_index].cpu().numpy().astype(np.uint8)
                if not binary.any():
                    continue
                unknown = bool(is_unknown[local])
                if unknown:
                    category_id = 5
                else:
                    fold_class = int(predicted_known[local])
                    category_id = int(known_original_ids[fold_class])
                box = extracted["boxes_xyxy"][query].cpu().numpy()
                x0, y0 = max(float(box[0]), 0.0), max(float(box[1]), 0.0)
                x1 = min(float(box[2]), original_size[1])
                y1 = min(float(box[3]), original_size[0])
                encoded = mask_util.encode(np.asfortranarray(binary))
                encoded["counts"] = encoded["counts"].decode("ascii")
                prediction = {
                    "image_id": int(record["image_id"]), "query_id": int(query),
                    "category_id": category_id,
                    "category_name": "unknown" if unknown else KNOWN_CLASSES[category_id],
                    "score": float(scores[local]), "C": float(confidence[local]),
                    "class_confidence": float(extracted["class_confidence"][query]),
                    "A": float(region_outputs["A"][local]),
                    "B": float((region_outputs["legacy_endpoint"] if gate_kind in {"vccg_bridge_v2", "utility_v1"}
                                else region_outputs["B"])[local]),
                    "a": float(a[local]), "b": float(b[local]),
                    "V": float(validity[local]), "U": float(unknown_probability[local]),
                    "gate_type": gate_kind,
                    "bbox": [x0, y0, max(x1 - x0, 0.0), max(y1 - y0, 0.0)],
                    "segmentation": encoded,
                }
                if gate_kind in {"vccg", "vccg_bridge_v2", "utility_v1"}:
                    accepted_values = decisions["accepted"] if gate_kind == "utility_v1" else gate_outputs["accepted"]
                    accepted = torch.nonzero(
                        accepted_values[local], as_tuple=False
                    ).flatten().tolist()
                    prediction.update({
                        "accepted_classes": [int(known_original_ids[index]) for index in accepted],
                        "conformal_p": [float(value) for value in gate_outputs["conformal_p"][local]],
                    })
                if gate_kind in {"vccg_bridge_v2", "utility_v1"}:
                    prediction.update({
                        "b_endpoint": float(region_outputs["b_endpoint"][local]),
                        "b_delta": float(region_outputs["b_delta"][local]),
                    })
                if gate_kind == "vccg_bridge_v2":
                    prediction["nonconformity"] = gate.nonconformity
                if gate_kind == "utility_v1":
                    prediction.update({
                        "unknown_threshold": float(decisions["unknown_threshold"][local]),
                        "baseline_unknown_score": float(gate_outputs["baseline_unknown_score"][local]),
                        "utility_blend_weight": gate.blend_weight,
                    })
                predictions.append(prediction)
                totals["unknown" if unknown else "known"] += 1
        image_metadata = {
            key: record[key] for key in ("id", "image_id", "file_name", "height", "width", "parent_id")
            if key in record
        }
        image_metadata.setdefault("id", int(record["image_id"]))
        results.append({"image": image_metadata, "predictions": predictions})
        if number % 10 == 0 or number == len(records):
            print(f"[predict] {number}/{len(records)} known={totals['known']} "
                  f"unknown={totals['unknown']} elapsed={time.monotonic()-start_time:.1f}s", flush=True)
        del extracted
    (args.output / "predictions.json").write_text(
        json.dumps(results, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "split": args.split, "images": len(records), **totals,
        "query_mode": args.query_mode, "gate_type": gate_kind,
        "tau_v": tau_v, "tau_u": gate.tau_u if gate_kind == "utility_v1" else tau_u,
        "tau_u_by_class": gate.tau_u_by_class if gate_kind == "utility_v1" else None,
        "utility_blend_weight": gate.blend_weight if gate_kind == "utility_v1" else None,
        "alpha": alpha, "unknown_category_id": 5, "detector_frozen": True,
        "weights": str(args.weights), "region_model": str(args.region_model),
        "region_model_sha256": sha256(args.region_model),
        "bridge_model": str(args.bridge_model) if args.bridge_model else None,
        "bridge_model_sha256": sha256(args.bridge_model) if args.bridge_model else None,
        "gate_model": str(args.gate_model), "gate_model_sha256": sha256(args.gate_model),
        "nonconformity": "learned_loco_utility" if gate_kind == "utility_v1" else getattr(gate, "nonconformity", None),
        "elapsed_seconds": time.monotonic() - start_time,
    }
    (args.output / "inference_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
