#!/usr/bin/env python3
"""Run the locked A-D Validity Head feature ablation without refitting upstream models.

A/B/C use the legacy five-dimensional construction (or its declared subset); D uses
all BB-v2 endpoint/delta inputs. Every arm uses the same LOCO scores, seed, known-
only calibration cache, known_distances nonconformity, and ood_dev score cache.
The existing validated D run is reused by default. Target OOD is evaluation-only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXPERIMENTS = {
    "A": {
        "directory": "A_legacy_full",
        "score_schema": "legacy",
        "feature_set": "full",
        "input_features": ["a", "b", "1-class_confidence", "a-b", "mask_quality"],
        "purpose": "Current five-dimensional legacy baseline",
    },
    "B": {
        "directory": "B_legacy_no_class_confidence",
        "score_schema": "legacy",
        "feature_set": "no_class_confidence",
        "input_features": ["a", "b", "a-b", "mask_quality"],
        "purpose": "Test whether detector class confidence suppresses unknown defects",
    },
    "C": {
        "directory": "C_legacy_structure_only",
        "score_schema": "legacy",
        "feature_set": "structure_only",
        "input_features": ["a", "mask_quality"],
        "purpose": "Test structural/region evidence alone",
    },
    "D": {
        "directory": "D_bridge_full",
        "score_schema": "bridge_v2",
        "feature_set": "full",
        "input_features": [
            "a", "b_endpoint", "b_delta", "1-class_confidence", "mask_quality",
        ],
        "purpose": "Test the complete BB-v2 endpoint/delta evidence",
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-root", type=Path,
        default=ROOT / "output/region_dpdl/vccg_bridge",
        help="Existing vccg_bridge root containing fold/final/dev score caches",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--validity-retention", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--reuse-bridge-baseline", action=argparse.BooleanOptionalAction, default=True,
        help="Reuse the locked D validity/gate/evaluation artifacts when available",
    )
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args(argv)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\nCOMMAND " + json.dumps(command, ensure_ascii=False) + "\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f"Command failed with exit code {code}; see {log_path}")


def complete_validity(directory: Path) -> bool:
    status = directory / "status.json"
    if not (directory / "validity.pt").is_file() or not (directory / "validity_metrics.json").is_file():
        return False
    return status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("status") == "completed"


def complete_evaluation(directory: Path) -> bool:
    return (directory / "metrics.json").is_file() and (directory / "predictions.pt").is_file()


def artifact_paths(args, name: str) -> dict:
    spec = EXPERIMENTS[name]
    experiment = args.experiment_root.resolve()
    output = args.output.resolve()
    packaged_baseline = experiment / "validity"
    reused = bool(
        name == "D" and args.reuse_bridge_baseline
        and (packaged_baseline / "validity.pt").is_file()
        and (packaged_baseline / "validity_metrics.json").is_file()
        and (packaged_baseline / "training_provenance.json").is_file()
    )
    if reused:
        return {
            "reused_locked_baseline": True,
            "root": experiment,
            "validity": experiment / "validity",
            "gate": experiment / "gate_known_distances",
            "evaluation": experiment / "evaluation_ood_dev_known_distances",
        }
    root = output / spec["directory"]
    return {
        "reused_locked_baseline": False,
        "root": root,
        "validity": root / "validity",
        "gate": root / "gate_known_distances",
        "evaluation": root / "evaluation_ood_dev_known_distances",
    }


def require_complete_or_empty(directory: Path, complete: bool) -> None:
    if directory.exists() and any(directory.iterdir()) and not complete:
        raise RuntimeError(
            f"Refusing to mix a partial run with a new configuration: {directory}. "
            "Move the partial directory aside or complete it with its original command."
        )


def run_arm(args, name: str, paths: dict, scores: list[Path], calibration: Path, dev: Path) -> None:
    spec = EXPERIMENTS[name]
    output = args.output.resolve()
    validity, gate, evaluation = paths["validity"], paths["gate"], paths["evaluation"]
    if not complete_validity(validity):
        require_complete_or_empty(validity, False)
        command = [
            sys.executable, str(HERE / "train_vccg_gate.py"),
            "--score-schema", spec["score_schema"], "--feature-set", spec["feature_set"],
            "--expected-fold-count", "5", "--scores", *[str(path) for path in scores],
            "--output", str(validity), "--epochs", str(args.epochs),
            "--steps-per-epoch", str(args.steps_per_epoch), "--batch-size", str(args.batch_size),
            "--hidden-dim", str(args.hidden_dim), "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay),
            "--validity-retention", str(args.validity_retention),
            "--seed", str(args.seed), "--device", args.device,
        ]
        run_command(command, output / "logs" / f"{name}_train.log")
    if not (gate / "gate.pt").is_file():
        require_complete_or_empty(gate, False)
        run_command([
            sys.executable, str(HERE / "fit_vccg_conformal.py"),
            "--validity-model", str(validity / "validity.pt"),
            "--scores", str(calibration), "--output", str(gate),
            "--nonconformity", "known_distances", "--calibration-split", "val",
            "--alpha", str(args.alpha), "--min-class-samples", "20", "--min-class-parents", "5",
        ], output / "logs" / f"{name}_calibrate.log")
    if not complete_evaluation(evaluation):
        require_complete_or_empty(evaluation, False)
        run_command([
            sys.executable, str(HERE / "evaluate_vccg.py"),
            "--gate-model", str(gate / "gate.pt"), "--scores", str(dev),
            "--output", str(evaluation), "--device", args.device,
        ], output / "logs" / f"{name}_evaluate_ood_dev.log")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_metrics(validity: dict, development: dict | None) -> dict:
    operating = validity["operating_point"]
    result = {
        "oof_validity": validity["out_of_fold_validity"],
        "final_epochs": validity["final_epochs"],
        "tau_v": operating["tau_v"],
        "oof_valid_retention_at_tau": operating["valid_retention"],
        "oof_background_rejection_at_tau": operating["background_rejection"],
        "oof_operating_groups": operating["groups"],
        "best_epoch_by_fold": [fold["best_epoch"] for fold in validity["cv"]],
    }
    if development is not None:
        three_way = development["three_way"]
        result["ood_dev"] = {
            "validity": development["validity"],
            "unknown_validity_ranking_among_valid": development[
                "unknown_validity_ranking_among_valid"
            ],
            "three_way_accuracy": three_way["accuracy"],
            "background_rejection": three_way["background"]["retention_or_rejection"],
            "known_retention": three_way["known"]["retention_or_rejection"],
            "unknown_retention": three_way["unknown"]["retention_or_rejection"],
            "known_class_accuracy_all_known": three_way["known_class_accuracy_all_known"],
            "confusion_matrix_target_rows": three_way["confusion_matrix_target_rows"],
            "per_original_class": three_way.get("per_original_class"),
            "regions": three_way["count"],
            "parents": development["parent_count"],
            "fit_performed": development["fit_performed"],
        }
    return result


def comparison_values(metrics: dict) -> dict:
    development = metrics.get("ood_dev")
    if development is None:
        return {}
    return {
        "dev_validity_auroc": development["validity"]["auroc"],
        "dev_validity_auprc": development["validity"]["auprc"],
        "dev_unknown_ranking_auroc": development[
            "unknown_validity_ranking_among_valid"
        ]["auroc"],
        "dev_three_way_accuracy": development["three_way_accuracy"],
        "dev_background_rejection": development["background_rejection"],
        "dev_known_retention": development["known_retention"],
        "dev_unknown_retention": development["unknown_retention"],
    }


def summarize(args, paths_by_name: dict) -> dict:
    started = time.monotonic()
    experiments = {}
    for name in args.experiments:
        spec, paths = EXPERIMENTS[name], paths_by_name[name]
        validity_path = paths["validity"] / "validity_metrics.json"
        evaluation_path = paths["evaluation"] / "metrics.json"
        if not validity_path.is_file():
            fold_scores_present = all(
                (args.experiment_root / f"fold_scores/fold_{fold}/scores.pt").is_file()
                for fold in range(5)
            )
            experiments[name] = {
                **spec,
                "status": "missing_validity" if fold_scores_present else "blocked_missing_fold_scores",
            }
            continue
        validity = read_json(validity_path)
        development = read_json(evaluation_path) if evaluation_path.is_file() else None
        if development is not None:
            if development["nonconformity"] != "known_distances" or development["fit_performed"]:
                raise RuntimeError(f"Invalid downstream evaluation protocol for {name}")
            if development["excluded_target_ood_regions"] != 0:
                raise RuntimeError(f"Target OOD was incorrectly excluded from {name} evaluation")
        if validity.get("feature_set", "full") != spec["feature_set"]:
            raise RuntimeError(f"Feature-set metadata mismatch in {name}")
        provenance_path = paths["validity"] / "training_provenance.json"
        provenance = read_json(provenance_path) if provenance_path.is_file() else {}
        experiments[name] = {
            **spec,
            "status": "completed" if development is not None else "validity_only",
            "reused_locked_baseline": paths["reused_locked_baseline"],
            "validity_model": str(paths["validity"] / "validity.pt"),
            "gate_model": str(paths["gate"] / "gate.pt"),
            "evaluation_metrics": str(evaluation_path) if development is not None else None,
            "fold_score_sha256": [
                item["sha256"] for item in provenance.get("inputs", [])
            ],
            "metrics": compact_metrics(validity, development),
        }
    complete = {
        name: item for name, item in experiments.items() if item.get("status") == "completed"
    }
    hashed_names = {
        name for name, item in experiments.items() if item.get("fold_score_sha256")
    }
    hash_sets = {
        tuple(experiments[name]["fold_score_sha256"]) for name in hashed_names
    }
    shared_fold_score_hashes = (
        hashed_names == set(args.experiments) and len(hash_sets) == 1
    )
    comparisons = {}
    for name in ("B", "C", "D"):
        if "A" not in complete or name not in complete:
            continue
        left = comparison_values(complete[name]["metrics"])
        baseline = comparison_values(complete["A"]["metrics"])
        comparisons[f"{name}_minus_A"] = {
            key: left[key] - baseline[key] for key in left
        }
    summary = {
        "status": "completed" if len(complete) == len(args.experiments) else "partial",
        "selected_experiments": args.experiments,
        "protocol": {
            "training": "Five strict LOCO score files; no target OOD classes; identical batches and seed",
            "calibration": "Same known-only val scores; known_distances; alpha=0.05",
            "evaluation": "Same ood_dev score cache; no fitting or target-OOD exclusion",
            "reuse_d": "The existing locked D artifacts are reused when available",
            "scope": "Single-seed development ablation, not an independent final test",
        },
        "shared_fold_score_hashes": shared_fold_score_hashes,
        "experiments": experiments,
        "comparisons": comparisons,
        "elapsed_summarization_seconds": time.monotonic() - started,
    }
    atomic_json(args.output.resolve() / "ablation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main(argv=None):
    args = parse_args(argv)
    args.experiment_root = args.experiment_root.resolve()
    args.output = (args.output or args.experiment_root / "validity_feature_ablation").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = [args.experiment_root / f"fold_scores/fold_{fold}/scores.pt" for fold in range(5)]
    calibration = args.experiment_root / "final_calibration/scores.pt"
    dev = args.experiment_root / "ood_dev_scores/scores.pt"
    paths_by_name = {name: artifact_paths(args, name) for name in args.experiments}
    manifest = {
        "experiment_root": str(args.experiment_root), "output": str(args.output),
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        "fold_scores": [str(path) for path in scores],
        "calibration_scores": str(calibration), "ood_dev_scores": str(dev),
        "experiments": {
            name: {
                **EXPERIMENTS[name],
                **{key: str(value) if isinstance(value, Path) else value
                   for key, value in paths_by_name[name].items()},
            } for name in args.experiments
        },
    }
    atomic_json(args.output / "experiment_manifest.json", manifest)
    if not args.summarize_only:
        missing = [str(path) for path in scores if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing LOCO score caches: " + ", ".join(missing))
        if not calibration.is_file():
            raise FileNotFoundError(f"Missing known-only calibration scores: {calibration}")
        if not dev.is_file():
            raise FileNotFoundError(f"Missing frozen ood_dev scores: {dev}")
        for name in args.experiments:
            print(f"===== Validity feature ablation {name} =====", flush=True)
            run_arm(args, name, paths_by_name[name], scores, calibration, dev)
            atomic_json(args.output / "status" / f"{name}.json", {
                "status": "completed", "paths": manifest["experiments"][name],
            })
    summary = summarize(args, paths_by_name)
    return 0 if args.summarize_only or summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
