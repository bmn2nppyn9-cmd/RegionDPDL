#!/usr/bin/env python3
"""Paired parent-image bootstrap for frozen candidate scores.

The sampling unit is the **source radiograph** (parent), never the candidate: each
resample draws parents with replacement and every method is recomputed on exactly
the same multiplicities, so between-method differences stay paired.

Two input modes:

* `--cache scores.pt` builds the table from a released score cache
  (`score_bridge_v2.py` / `score_vccg_bridge.py`) and one `--method NAME=KEY`
  per score, where KEY is any one-dimensional tensor of that cache (for example
  `b_delta, b_endpoint, a, class_confidence`) or the derived `msp`
  (= 1 - class_confidence);
* `--table table.npz` reads a prepared table with `parent` (int index),
  `parent_names`, `unknown` (1 = unknown-class candidate) and one float array
  per method. Build one yourself if your scores come from elsewhere.

Metrics are exact for tied scores (half credit for AUROC, ties retained by
FPR95) and are computed over all candidates of the selected rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mask_dpdl.reproducibility import atomic_json, environment_record, file_record

METRIC_KEYS = ("auroc", "auprc", "fpr95")
METRIC_LABELS = {"auroc": "AUROC", "auprc": "AUPR-Out", "fpr95": "FPR95"}
DIFFERENCE_KEYS = {
    "auroc": ("auroc_gain", "first_minus_second"),
    "auprc": ("auprc_gain", "first_minus_second"),
    "fpr95": ("fpr95_reduction", "second_minus_first"),
}


class WeightedMetrics:
    """Exact weighted AUROC / AUPR-Out / FPR95 over grouped (tied) scores."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray, parents: np.ndarray):
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        labels = np.asarray(labels).astype(bool).reshape(-1)
        parents = np.asarray(parents).astype(np.int64).reshape(-1)
        if not (len(scores) == len(labels) == len(parents)):
            raise ValueError("scores, labels and parents must be aligned")
        if not np.isfinite(scores).all():
            raise ValueError("scores must be finite")
        self.values, inverse = np.unique(scores, return_inverse=True)
        self.bins = len(self.values)
        self.positive_bin, self.negative_bin = inverse[labels], inverse[~labels]
        self.positive_parent, self.negative_parent = parents[labels], parents[~labels]

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        positive = np.bincount(self.positive_bin, weights=weights[self.positive_parent],
                               minlength=self.bins)
        negative = np.bincount(self.negative_bin, weights=weights[self.negative_parent],
                               minlength=self.bins)
        total_positive, total_negative = positive.sum(), negative.sum()
        if total_positive <= 0 or total_negative <= 0:
            return np.full(len(METRIC_KEYS), np.nan)
        # AUROC: negatives strictly below + half of the negatives tied at the score.
        negatives_below = np.cumsum(negative) - negative
        auroc = float((positive * (negatives_below + 0.5 * negative)).sum()
                      / (total_positive * total_negative))
        # AUPR-Out: step integration while descending through score groups.
        tp = np.cumsum(positive[::-1])
        fp = np.cumsum(negative[::-1])
        recall = tp / total_positive
        precision = tp / np.maximum(tp + fp, 1e-12)
        previous_recall = np.r_[0.0, recall[:-1]]
        auprc = float(((recall - previous_recall) * precision).sum())
        # FPR95: first threshold (from the top) reaching >=95% unknown recall, ties kept.
        reached = np.flatnonzero(recall >= 0.95 - 1e-12)
        index = int(reached[0]) if reached.size else self.bins - 1
        false_positive_rate = fp / total_negative
        return np.array([auroc, auprc, float(false_positive_rate[index])])


def build_table(cache_path: Path, methods: list[str], filter_valid: bool) -> dict:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Not a score cache: {cache_path}")
    for required in ("parent_id", "unknown"):
        if required not in payload:
            raise ValueError(f"Score cache lacks {required!r}; not a candidate score cache")
    valid = payload.get("valid")
    keep = np.ones(len(payload["unknown"]), dtype=bool)
    if filter_valid:
        if valid is None:
            raise ValueError("Score cache has no 'valid' field; pass --include-invalid")
        keep = np.asarray(valid).astype(bool)
    if not keep.any():
        raise ValueError("No candidates selected")
    parent_names = sorted({str(p) for p, k in zip(payload["parent_id"], keep) if k})
    index_of = {name: index for index, name in enumerate(parent_names)}
    table = {
        "parent": np.array([index_of[str(p)] for p, k in zip(payload["parent_id"], keep) if k],
                           dtype=np.int64),
        "parent_names": np.array(parent_names),
        "unknown": np.asarray(payload["unknown"])[keep].astype(np.uint8),
    }
    class_confidence = np.asarray(payload["class_confidence"]) if "class_confidence" in payload else None
    for spec in methods:
        if "=" not in spec:
            raise ValueError(f"--method expects NAME=KEY, got {spec!r}")
        name, key = spec.split("=", 1)
        if name in table:
            raise ValueError(f"Duplicate method name {name!r}")
        if key == "msp":
            if class_confidence is None:
                raise ValueError("msp needs 'class_confidence' in the score cache")
            table[name] = (1.0 - class_confidence[keep]).astype(np.float64)
            continue
        if key not in payload:
            raise ValueError(
                f"Method key {key!r} not in the cache; available: "
                f"{sorted(k for k, v in payload.items() if torch.is_tensor(v))}"
            )
        values = np.asarray(payload[key])
        if values.ndim != 1 or len(values) != len(keep):
            raise ValueError(f"Method key {key!r} is not a per-candidate vector")
        table[name] = values[keep].astype(np.float64)
    return table


def load_table(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        table = {key: data[key] for key in data.files}
    for required in ("parent", "parent_names", "unknown"):
        if required not in table:
            raise ValueError(f"Table {path} lacks {required!r}")
    return table


def resolve_comparisons(specs: list[str], methods: list[str]) -> list[tuple[str, str, str]]:
    comparisons = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"--compare expects FIRST:SECOND, got {spec!r}")
        first, second = spec.split(":", 1)
        for name in (first, second):
            if name not in methods:
                raise ValueError(f"Unknown method {name!r} in --compare; known: {methods}")
        comparisons.append((first, second, f"{first} vs {second}"))
    return comparisons


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path, help="Released score cache (.pt)")
    source.add_argument("--table", type=Path, help="Prepared table (.npz)")
    parser.add_argument("--method", action="append", default=[], metavar="NAME=KEY",
                        help="Score to include from --cache; repeatable")
    parser.add_argument("--include-invalid", action="store_true",
                        help="Keep background candidates (default: valid == 1 only)")
    parser.add_argument("--compare", action="append", default=[], metavar="FIRST:SECOND",
                        help="Paired contrast; positive values favour FIRST")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-resamples", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.resamples < 1:
        raise SystemExit("--resamples must be positive")
    if not 0.0 < args.alpha < 1.0:
        raise SystemExit("--alpha must be in (0, 1)")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    inputs = {}
    if args.cache is not None:
        if not args.method:
            raise SystemExit("--cache requires at least one --method NAME=KEY")
        table = build_table(args.cache, args.method, filter_valid=not args.include_invalid)
        inputs["cache"] = file_record(args.cache)
    else:
        table = load_table(args.table)
        inputs["table"] = file_record(args.table)

    parent = table["parent"].astype(np.int64)
    labels = table["unknown"].astype(np.uint8)
    parent_names = [str(name) for name in table["parent_names"]]
    methods = [key for key in table if key not in {"parent", "parent_names", "unknown", "valid"}]
    if not methods:
        raise SystemExit("No score columns found in the input")
    if labels.min() == labels.max():
        raise SystemExit("Both known and unknown candidates are required")
    if parent.min() < 0 or parent.max() >= len(parent_names):
        raise SystemExit("parent indices exceed parent_names")
    comparisons = resolve_comparisons(args.compare, methods)

    group = len(parent_names)
    present = np.unique(parent)
    metrics = {name: WeightedMetrics(table[name], labels, parent) for name in methods}
    point = {name: metrics[name](np.ones(group)) for name in methods}
    for name, values in point.items():
        if not np.isfinite(values).all():
            raise SystemExit(f"Method {name!r} has no finite estimate; check its labels")

    rng = np.random.default_rng(args.seed)
    weights = rng.multinomial(group, np.full(group, 1.0 / group), size=args.resamples)
    draws = {name: np.empty((args.resamples, len(METRIC_KEYS))) for name in methods}
    for name in methods:
        for index, row in enumerate(weights):
            draws[name][index] = metrics[name](row)
        if not np.isfinite(draws[name]).all():
            raise ValueError(
                f"A resample of {name!r} lost one outcome class; cannot form a percentile interval"
            )

    low_q, high_q = 100 * args.alpha / 2, 100 * (1 - args.alpha / 2)
    intervals = []
    for name in methods:
        low, high = np.quantile(draws[name], [args.alpha / 2, 1 - args.alpha / 2], axis=0)
        for key_index, key in enumerate(METRIC_KEYS):
            intervals.append({
                "method": name,
                "metric": METRIC_LABELS[key],
                "estimate_pct": round(100 * float(point[name][key_index]), 4),
                "ci_low_pct": round(100 * float(low[key_index]), 4),
                "ci_high_pct": round(100 * float(high[key_index]), 4),
                "valid_resamples": len(draws[name]),
            })
    write_csv(args.output / "metric_intervals.csv", intervals)

    differences = []
    for first, second, label in comparisons:
        for key_index, key in enumerate(METRIC_KEYS):
            estimate = point[first][key_index] - point[second][key_index]
            delta = draws[first][:, key_index] - draws[second][:, key_index]
            if key == "fpr95":  # a reduction is an improvement
                estimate, delta = -estimate, -delta
            low, high = np.quantile(delta, [args.alpha / 2, 1 - args.alpha / 2])
            key_name, direction = DIFFERENCE_KEYS[key]
            differences.append({
                "comparison": label,
                "metric": key_name,
                "direction": direction,
                "estimate_pp": round(100 * float(estimate), 4),
                "ci_low_pp": round(100 * float(low), 4),
                "ci_high_pp": round(100 * float(high), 4),
                "ci_excludes_zero": bool(low > 0 or high < 0),
            })
    if differences:
        write_csv(args.output / "paired_differences.csv", differences)

    counts = []
    for index, name in enumerate(parent_names):
        selected = parent == index
        counts.append({
            "parent_id": name,
            "known": int((selected & (labels == 0)).sum()),
            "unknown": int((selected & (labels == 1)).sum()),
        })
    write_csv(args.output / "parent_counts.csv", counts)

    protocol = {
        "split": "all candidates passed through --cache/--table, no further filtering",
        "resamples": args.resamples,
        "seed": args.seed,
        "alpha": args.alpha,
        "unit": "source radiograph (parent_id)",
        "parents": group,
        "parents_with_candidates": int(present.size),
        "candidates": int(len(labels)),
        "known": int((labels == 0).sum()),
        "unknown": int((labels == 1).sum()),
        "methods": methods,
        "estimator": ("Pooled candidate-weighted metrics; unstratified resampling of all parents "
                      "with replacement, retaining every candidate row of each drawn parent."),
        "interval": (f"Two-sided {100 * (1 - args.alpha):g}% percentile interval "
                     f"({low_q:g}%, {high_q:g}%; numpy linear quantiles)."),
        "pairing": "Identical parent multiplicities for every method; differences within each resample.",
        "tie_policy": ("AUROC gives half credit to tied pairs; FPR95 keeps ties and uses the first "
                       "threshold from the top that attains 95% unknown recall."),
        "difference_direction": {"auroc": "first - second", "auprc": "first - second",
                                 "fpr95": "second - first (reduction)"},
        "limitations": [
            "Conditional on the frozen models and the candidate population in the input.",
            "Parent independence is assumed.",
            "Not a formal null-hypothesis test; no multiplicity adjustment.",
        ],
        "inputs": inputs,
        "environment": environment_record(),
    }
    atomic_json(args.output / "bootstrap_protocol.json", protocol)
    if args.save_resamples:
        np.savez_compressed(args.output / "parent_resamples.npz",
                            weights=weights, parent_names=np.array(parent_names))
    atomic_json(args.output / "status.json", {"stage": "bootstrap_complete",
                                              "methods": len(methods),
                                              "resamples": args.resamples})
    print(json.dumps({
        "output": str(args.output),
        "parents": group,
        "candidates": int(len(labels)),
        "estimates": {name: {METRIC_LABELS[key]: round(100 * float(point[name][i]), 2)
                             for i, key in enumerate(METRIC_KEYS)} for name in methods},
        "comparisons": differences,
    }, ensure_ascii=False, indent=2))
    return protocol


if __name__ == "__main__":
    main()
