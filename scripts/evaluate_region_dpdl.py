#!/usr/bin/env python3
"""Evaluate a trained RegionDPDL on a candidate cache without refitting normalization.

ID example:
  python scripts/evaluate_region_dpdl.py --model output/region_dpdl/b0/region_dpdl.pt \
    --cache output/region_dpdl/cache_b0 --output output/region_dpdl/eval_id --mode id

OOD example:
  python scripts/evaluate_region_dpdl.py --model output/region_dpdl/b0/region_dpdl.pt \
    --cache output/region_dpdl/cache_ood --output output/region_dpdl/eval_ood --mode ood
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.data import CandidateCache
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.models import RegionDPDL
from mask_dpdl.scoring import export_scores, score_candidate_cache


SELECTION_RULES = {
    "id": "known_class_id >= 0 (known) or known_class_id == -1 (background); unknown regions excluded",
    "ood": "valid == 1 and (unknown == 1 or known_class_id >= 0); background regions excluded",
}
TARGET_RULES = {
    "id": "known = 1, background = 0",
    "ood": "unknown = 1, known = 0",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="RegionDPDL region_dpdl.pt checkpoint")
    parser.add_argument("--cache", type=Path, required=True, help="CandidateCache directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for metrics.json and scores.pt")
    parser.add_argument("--mode", choices=["id", "ood"], required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def _label_tensor(values, name: str) -> torch.Tensor:
    tensor = values.detach().cpu() if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional region label tensor")
    return tensor.long()


def select_regions(
    known_class_id,
    unknown,
    valid,
    mode: str,
    num_known: int,
    class_id=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Validate cache labels and return a selection mask, targets, and region counts."""
    if mode not in SELECTION_RULES:
        raise ValueError(f"Unsupported evaluation mode: {mode}")
    known_class_id = _label_tensor(known_class_id, "known_class_id")
    unknown = _label_tensor(unknown, "unknown")
    valid = _label_tensor(valid, "valid")
    count = known_class_id.numel()
    if unknown.numel() != count or valid.numel() != count:
        raise ValueError("known_class_id, unknown, and valid must have the same number of regions")
    if class_id is not None:
        class_id = _label_tensor(class_id, "class_id")
        if class_id.numel() != count:
            raise ValueError("class_id must have the same number of regions as the other labels")

    if not bool(((unknown == 0) | (unknown == 1)).all()):
        raise ValueError("unknown labels must contain only 0 or 1")
    if not bool(((valid == 0) | (valid == 1)).all()):
        raise ValueError("valid labels must contain only 0 or 1")
    if bool((known_class_id < -2).any()):
        raise ValueError("known_class_id values below -2 are not valid cache labels")
    if num_known < 1 or bool((known_class_id >= num_known).any()):
        raise ValueError(f"Known class ids must be smaller than the model's num_known={num_known}")

    background = valid == 0
    if bool(((known_class_id[background] != -1) | (unknown[background] != 0)).any()):
        raise ValueError("Background regions must have valid=0, known_class_id=-1, and unknown=0")
    positive = ~background
    valid_known = positive & (known_class_id >= 0) & (unknown == 0)
    valid_unknown = positive & (known_class_id == -2) & (unknown == 1)
    if not bool((valid_known | valid_unknown | background).all()):
        raise ValueError(
            "Valid regions must be either known (known_class_id>=0, unknown=0) "
            "or fold-out unknown (known_class_id=-2, unknown=1)"
        )
    if class_id is not None:
        if bool((class_id[background] != -1).any()) or bool((class_id[positive] < 0).any()):
            raise ValueError("class_id must be -1 for background and nonnegative for valid regions")

    if mode == "id":
        selected = (known_class_id >= 0) | (known_class_id == -1)
        target = (known_class_id >= 0).long()
        counts = {
            "cache_regions": count,
            "selected_regions": int(selected.sum()),
            "known": int((selected & (known_class_id >= 0)).sum()),
            "background": int((selected & (known_class_id == -1)).sum()),
            "excluded_unknown": int((unknown == 1).sum()),
        }
        counts["excluded_other"] = count - counts["selected_regions"] - counts["excluded_unknown"]
        if counts["known"] == 0 or counts["background"] == 0:
            raise ValueError(
                "ID mode requires non-empty known and background classes; "
                f"found known={counts['known']}, background={counts['background']}"
            )
    else:
        selected = positive & ((unknown == 1) | (known_class_id >= 0))
        target = (unknown == 1).long()
        counts = {
            "cache_regions": count,
            "selected_regions": int(selected.sum()),
            "known": int((selected & (unknown == 0)).sum()),
            "unknown": int((selected & (unknown == 1)).sum()),
            "excluded_background": int(background.sum()),
        }
        counts["excluded_other"] = count - counts["selected_regions"] - counts["excluded_background"]
        if counts["known"] == 0 or counts["unknown"] == 0:
            raise ValueError(
                "OOD mode requires non-empty known and unknown classes; "
                f"found known={counts['known']}, unknown={counts['unknown']}"
            )
    return selected, target[selected], counts


def evaluate_scores(scores: dict, mode: str, num_known: int) -> dict:
    """Compute region-level metrics with high scores always indicating the positive class."""
    selected, target, counts = select_regions(
        scores["known_class_id"], scores["unknown"], scores["valid"],
        mode, num_known, scores.get("class_id"),
    )
    if mode == "id":
        score_map = {"A": scores["A"], "minus_B": -scores["B"]}
    else:
        score_map = {
            "minus_A": -scores["A"],
            "B": scores["B"],
            "minus_a": -scores["a"],
            "b": scores["b"],
            "1-confidence": 1.0 - scores["confidence"],
        }
    metrics = {}
    for name, values in score_map.items():
        values = values.detach().float().cpu()
        if values.ndim != 1 or values.numel() != counts["cache_regions"]:
            raise ValueError(f"Score {name} must contain one value per cached region")
        chosen = values[selected]
        if not bool(torch.isfinite(chosen).all()):
            raise ValueError(f"Score {name} contains non-finite values in selected regions")
        metrics[name] = binary_metrics(chosen, target)
    return {
        "level": "region",
        "mode": mode,
        "selection_rule": SELECTION_RULES[mode],
        "target": TARGET_RULES[mode],
        "counts": counts,
        "metrics": metrics,
    }


def _normalizer_state(model: RegionDPDL) -> dict[str, torch.Tensor]:
    return {
        "median": model.normalizer.median.detach().clone(),
        "iqr": model.normalizer.iqr.detach().clone(),
        "fitted": model.normalizer.fitted.detach().clone(),
    }


def load_region_model(path: Path, device: torch.device) -> RegionDPDL:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_config" not in checkpoint or "model" not in checkpoint:
        raise ValueError(f"RegionDPDL checkpoint must contain model_config and model: {path}")
    architecture = checkpoint["model_config"].get("architecture", "region_dpdl")
    if architecture == "residual_mlp":
        from mask_dpdl.ablations import ResidualMLPRegionDPDL
        model = ResidualMLPRegionDPDL(**checkpoint["model_config"])
    elif architecture == "region_dpdl":
        model = RegionDPDL(**checkpoint["model_config"])
    else:
        raise ValueError(f"Unsupported RegionDPDL architecture: {architecture}")
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    model = load_region_model(args.model, device)
    dataset = CandidateCache(args.cache)
    # Fail before expensive scoring when labels or required binary classes are invalid.
    select_regions(dataset.known_class_id, dataset.unknown, dataset.valid, args.mode, model.num_known)
    normalizer_before = _normalizer_state(model)
    scores = score_candidate_cache(
        model, dataset, device, batch_size=args.batch_size, fit_normalizer=False,
    )
    for name, value in _normalizer_state(model).items():
        if not torch.equal(value, normalizer_before[name]):
            raise RuntimeError(f"Evaluation changed the fitted normalizer state: {name}")
    for name in ("known_class_id", "unknown", "valid"):
        if not torch.equal(_label_tensor(scores[name], name), getattr(dataset, name).long()):
            raise RuntimeError(f"Scored {name} labels do not match the candidate cache")

    report = evaluate_scores(scores, args.mode, model.num_known)
    report.update({
        "model": str(args.model.resolve()),
        "cache": str(args.cache.resolve()),
        "normalizer": {
            "fit_normalizer": False,
            "fitted": bool(model.normalizer.fitted),
            "median": model.normalizer.median.detach().cpu().tolist(),
            "iqr": model.normalizer.iqr.detach().cpu().tolist(),
        },
    })
    metadata = {
        "model": report["model"],
        "cache": report["cache"],
        "mode": args.mode,
        "level": "region",
        "selection_rule": report["selection_rule"],
        "target": report["target"],
        "counts": report["counts"],
        "fit_normalizer": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    export_scores(args.output / "scores.pt", scores, metadata)
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
