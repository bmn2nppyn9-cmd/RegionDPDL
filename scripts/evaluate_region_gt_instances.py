#!/usr/bin/env python3
"""Evaluate a complete GT-aware v2 cache without detector inference or training.

The cache must contain every image in one split, all queries, uncapped positive
candidates, source GT identities, and confidence-greedy one-to-one matches.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_region_dpdl import load_region_model
from evaluate_region_instances import (
    METHOD_LABELS, atomic_torch_save, coverage_summary, instance_population,
    load_json, metric_subsets, per_unknown_class_metrics, region_rows, select_valid_regions,
)
from mask_dpdl.data import CandidateCache, GT_CACHE_VERSION
from mask_dpdl.distance_baselines import (
    DISTANCE_METHODS, SCORE_METHODS, empirical_ood_score, feature_distances, validate_fit,
)
from mask_dpdl.metrics import binary_metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True,
                        help="Existing known-training-only distance fit; no refitting here")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", default="ood_dev")
    parser.add_argument("--holdout-original-id", type=int, default=-1,
                        help="LOCO held source class; -1 preserves the B0 known/external-unknown table")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validated_population(known: dict, unknown: dict | None) -> list[dict]:
    if unknown is None:
        raise ValueError("GT-aware OOD evaluation requires unknown_instances.json")
    for document in (known, unknown):
        if any("id" not in annotation for annotation in document["annotations"]):
            raise ValueError("Every source annotation must have a persistent id")
    population = instance_population(known, unknown)
    identities = [record["gt_id"] for record in population]
    if len(identities) != len(set(identities)):
        raise ValueError("Source GT identities are not unique within known/unknown namespaces")
    return population


def validate_gt_manifest(manifest: dict, known: dict, unknown: dict,
                         data_root: Path, split: str) -> None:
    if manifest.get("format_version") != GT_CACHE_VERSION or not manifest.get("save_gt_ids"):
        raise ValueError("Complete instance evaluation requires a GT-aware cache v2")
    if manifest.get("splits") != [split] or manifest.get("num_images") != len(known["images"]):
        raise ValueError("The cache must contain every image in the requested split, without sampling")
    if manifest.get("query_mode") != "all" or manifest.get("max_positives_per_class") != 0:
        raise ValueError("Complete matching requires all queries and zero (unlimited) positive cap")
    if not manifest.get("include_unknown"):
        raise ValueError("The GT-aware OOD cache must include unknown annotations")
    expected = manifest.get("annotation_sha256", {}).get(split, {})
    actual = {
        "known": file_sha256(data_root / split / "instances.json"),
        "unknown": file_sha256(data_root / split / "unknown_instances.json"),
    }
    if expected != actual:
        raise ValueError("Source annotations differ from the GT-aware cache manifest")


def validate_loco_manifest(manifest: dict, holdout_original_id: int) -> None:
    """A fold cache must describe exactly four known classes and the requested holdout."""
    known_classes = manifest.get("known_classes", [])
    if not 0 <= holdout_original_id < len(known_classes):
        raise ValueError("LOCO holdout_original_id is outside the source known-class range")
    expected_known = [
        index for index in range(len(known_classes)) if index != holdout_original_id
    ]
    if manifest.get("known_original_ids") != expected_known:
        raise ValueError(
            "LOCO cache known_original_ids must contain exactly the other four classes: "
            f"expected {expected_known}, found {manifest.get('known_original_ids')}"
        )
    if manifest.get("holdout_original_id") != holdout_original_id:
        raise ValueError(
            "LOCO cache holdout differs from --holdout-original-id: "
            f"{manifest.get('holdout_original_id')} != {holdout_original_id}"
        )


def select_primary_population(source_population: list[dict],
                              holdout_original_id: int = -1) -> tuple[list[dict], int]:
    """Keep B0 unchanged, or map LOCO source-known GT to four known plus one holdout."""
    if holdout_original_id < 0:
        return source_population, 0
    population = []
    external_excluded = 0
    for source_record in source_population:
        if source_record["source"] != "known":
            external_excluded += 1
            continue
        record = dict(source_record)
        record["target"] = int(record["original_class"] == holdout_original_id)
        population.append(record)
    return population, external_excluded


def select_evaluation_regions(scores: dict, population: list[dict],
                              holdout_original_id: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Select best-GT regions separately from candidates relevant to instance matching."""
    default_selected = select_valid_regions(scores)
    if holdout_original_id < 0:
        return default_selected, default_selected.clone()
    primary_ids = {record["gt_id"] for record in population}
    valid = scores["valid"].long() == 1
    best_primary = torch.tensor(
        [identity in primary_ids for identity in scores["gt_id"]], dtype=torch.bool
    )
    matched_primary = torch.tensor(
        [identity in primary_ids for identity in scores["matched_gt_id"]], dtype=torch.bool
    )
    region_selected = valid & best_primary
    instance_selected = valid & (best_primary | matched_primary)
    return region_selected, instance_selected


def primary_region_targets(scores: dict, selected: torch.Tensor,
                           population: list[dict]) -> torch.Tensor:
    by_identity = {record["gt_id"]: record for record in population}
    targets = []
    for index in selected.nonzero(as_tuple=False).flatten().tolist():
        identity = scores["gt_id"][index]
        if identity not in by_identity:
            raise ValueError(f"A selected region has no primary source GT: {identity}")
        targets.append(by_identity[identity]["target"])
    return torch.tensor(targets, dtype=torch.long)


def population_summary(population: list[dict], class_names: list[str],
                       expected_unknown_original_ids: list[int] | None = None) -> dict:
    multi_groups = {
        (record["image_id"], record["original_class"])
        for record in population if record["same_class_annotations_in_image"] > 1
    }
    if expected_unknown_original_ids is None:
        expected_unknown = set(range(max(0, len(class_names) - 4), len(class_names)))
    else:
        expected_unknown = set(expected_unknown_original_ids)
    if any(not 0 <= index < len(class_names) for index in expected_unknown):
        raise ValueError("Expected unknown class ids exceed class metadata")
    observed_targets = {}
    for record in population:
        original_class = record["original_class"]
        target = int(record["target"])
        if original_class in observed_targets and observed_targets[original_class] != target:
            raise ValueError(f"Inconsistent targets for source class {original_class}")
        observed_targets[original_class] = target
    present_unknown = {
        record["class_name"] for record in population if record["target"] == 1
    }
    return {
        "annotations": len(population),
        "known": sum(record["target"] == 0 for record in population),
        "unknown": sum(record["target"] == 1 for record in population),
        "same_class_multi_annotation_groups": len(multi_groups),
        "per_class": {
            name: {
                "target": observed_targets.get(index, int(index in expected_unknown)),
                "instances": sum(record["original_class"] == index for record in population),
            }
            for index, name in enumerate(class_names)
        },
        "present_unknown_classes": sorted(present_unknown),
        "absent_unknown_classes": sorted(
            {class_names[index] for index in expected_unknown} - present_unknown
        ),
    }


@torch.no_grad()
def score_gt_cache(model, dataset: CandidateCache, fit: dict,
                   device: torch.device, batch_size: int) -> dict:
    collected = {name: [] for name in DISTANCE_METHODS}
    tensor_names = (
        "confidence", "class_id", "known_class_id", "unknown", "valid", "query_id",
        "image_id", "iou", "matched_iou", "split_id",
    )
    metadata = {name: [] for name in tensor_names}
    strings = {name: [] for name in ("gt_id", "matched_gt_id", "parent_id", "file_name")}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch in loader:
        distances = feature_distances(
            model, batch["features"].to(device), fit, include_bridge=True
        )
        for name in DISTANCE_METHODS:
            collected[name].append(distances[name].cpu())
        for name in tensor_names:
            metadata[name].append(batch[name].cpu())
        for name in strings:
            strings[name].extend(batch[name])
    result = {name: torch.cat(values) for name, values in collected.items()}
    result.update({name: torch.cat(values) for name, values in metadata.items()})
    result.update(strings)
    result["1-confidence"] = 1.0 - result["confidence"].float()
    for name in SCORE_METHODS:
        if not bool(torch.isfinite(result[name]).all()):
            raise ValueError(f"Non-finite cached score: {name}")
    return result


def recover_gt_instance_scores(population: list[dict], scores: dict, selected: torch.Tensor,
                               region_scores: dict, fit: dict, positive_iou: float,
                               source_population: list[dict] | None = None) -> list[dict]:
    """Recover primary GT rows while validating identities against the full source population."""
    by_identity = {record["gt_id"]: record for record in population}
    source_by_identity = {
        record["gt_id"]: record for record in (
            source_population if source_population is not None else population
        )
    }
    selected_positions = {
        int(global_index): position for position, global_index in enumerate(
            selected.nonzero(as_tuple=False).flatten().tolist()
        )
    }
    candidates = defaultdict(list)
    seen_queries, seen_matches = set(), set()
    for index, matched_id in enumerate(scores["matched_gt_id"]):
        image_id = int(scores["image_id"][index])
        query_identity = (image_id, int(scores["query_id"][index]))
        if query_identity in seen_queries:
            raise ValueError(f"Duplicate cached query: {query_identity}")
        seen_queries.add(query_identity)
        best_id = scores["gt_id"][index]
        valid = int(scores["valid"][index])
        if not valid:
            if best_id or matched_id:
                raise ValueError("Background candidates must not carry GT identities")
            continue
        best_record = source_by_identity.get(best_id)
        if (
            best_record is None
            or best_record["image_id"] != image_id
            or best_record["original_class"] != int(scores["class_id"][index])
        ):
            raise ValueError(f"Best-GT identity is inconsistent with cache labels: {best_id}")
        primary_related = best_id in by_identity or matched_id in by_identity
        if not matched_id:
            if float(scores["matched_iou"][index]) != 0.0:
                raise ValueError("Unmatched candidates must have zero matched_iou")
            if best_id in by_identity and index not in selected_positions:
                raise ValueError("A primary GT candidate was excluded from instance selection")
            continue
        matched_record = source_by_identity.get(matched_id)
        matched_iou = float(scores["matched_iou"][index])
        if (
            matched_record is None
            or matched_record["image_id"] != image_id
            or matched_id in seen_matches
            or not positive_iou <= matched_iou <= float(scores["iou"][index]) + 1e-6
        ):
            raise ValueError(f"Invalid or duplicate one-to-one match: {matched_id}")
        seen_matches.add(matched_id)
        if primary_related and index not in selected_positions:
            raise ValueError("A primary GT candidate was excluded from instance selection")
        if index not in selected_positions:
            # Fully external matches are validated but need no primary-table score lookup.
            continue
        if matched_id in by_identity:
            candidates[matched_id].append(selected_positions[index])
    unknown_scores = {
        name: empirical_ood_score(region_scores[name], fit["references"][name])
        for name in DISTANCE_METHODS
    }
    unknown_scores["1-confidence"] = region_scores["1-confidence"].cpu()
    selected_indices = selected.nonzero(as_tuple=False).flatten()
    rows = []
    for record in population:
        matched = candidates.get(record["gt_id"], [])
        if len(matched) > 1:
            raise ValueError(f"A source GT has multiple greedy matches: {record['gt_id']}")
        for name in SCORE_METHODS:
            if matched:
                position = matched[0]
                global_index = int(selected_indices[position])
                ood_score = float(unknown_scores[name][position])
                query_id = int(scores["query_id"][global_index])
                matched_iou = float(scores["matched_iou"][global_index])
                best_iou = float(scores["iou"][global_index])
            else:
                ood_score, query_id, matched_iou, best_iou = 1.0, -1, 0.0, 0.0
            rows.append({
                **record, "method": name, "ood_score": ood_score,
                "covered": bool(matched), "selected_query_id": query_id,
                "selected_mask_iou": matched_iou, "best_mask_iou": best_iou,
            })
    return rows


def format_metric(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def nullable_deltas(metrics: dict) -> dict:
    """Preserve deltas when defined; a one-class diagnostic has no binary metric."""
    result = {}
    for name in SCORE_METHODS:
        if name == "B":
            continue
        result[f"B_minus_{name}"] = {
            key: (
                metrics["B"][key] - metrics[name][key]
                if metrics["B"][key] is not None and metrics[name][key] is not None
                else None
            )
            for key in ("auroc", "auprc", "fpr95")
        }
    return result


def write_summary(report: dict, output: Path) -> None:
    population = report["instance"]["population"]
    coverage = report["instance"]["coverage"]
    evaluation = report["evaluation"]
    model_info = report["model_info"]
    labels = dict(METHOD_LABELS)
    labels["B"] = model_info["primary_method_label"]
    loco = evaluation["mode"] == "loco"
    if loco:
        mode_description = (
            f"LOCO，留出类为 {evaluation['holdout_class']}，已知原始类 ID 为 "
            f"{evaluation['known_original_ids']}；排除 {evaluation['external_unknown_excluded']} 个外部未知源真值"
        )
    else:
        mode_description = "B0 已知类／外部未知类完整评估"
    lines = [
        f"# RegionDPDL：完整 {report['split']} 真值一对一评估", "",
        "本评估读取 GT-aware v2 缓存与已保存模型，没有启动训练或重新拟合普通距离。"
        "普通距离的统计量及经验 CDF 均来自既有训练已知区域拟合文件。", "",
        f"评估模式：{mode_description}。主方法字段 B：{labels['B']}；"
        f"模型 use_bridge={model_info['use_bridge']}。", "",
        f"完整 {report['split']} 集包含 {report['images']} 个图块和 {population['annotations']} 个主表源真值："
        f"已知 {population['known']}、未知 {population['unknown']}。"
        f"其中 {population['same_class_multi_annotation_groups']} 组同类多标注也全部保留，不再使用可回溯子集。", "",
        "候选按置信度降序，在缓存构建时以掩码 IoU≥0.50 做类别无关贪心一对一匹配。"
        "实例标签来自源真值而非预测类别；未匹配真值保留并记 OOD=1。"
        "匹配 IoU 使用缓存构建时的 stride-4 掩码分辨率，这不是 COCO AP。", "",
        "## 主表相关有效缓存区域", "",
        "区域标签仍来自最佳 IoU 真值；LOCO 的区域与实例候选集合分开，避免跨外部未知匹配被误排除。"
        "本缓存取消每类候选上限，区域分布不能与旧的 16 候选缓存直接作数值比较。", "",
        "| 方法 | AUROC | AUPR-Out | FPR95 |", "| --- | ---: | ---: | ---: |",
    ]
    for name in SCORE_METHODS:
        metric = report["region"]["metrics"][name]
        lines.append(f"| {labels[name]} | {format_metric(metric['auroc'])} | "
                     f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |")
    lines.extend([
        "", "## 完整源真值实例主表", "",
        f"一对一匹配覆盖 {coverage['covered']}/{coverage['instances']}；所有未匹配真值均保留。", "",
        "| 方法 | AUROC | AUPR-Out | FPR95 |", "| --- | ---: | ---: | ---: |",
    ])
    for name in SCORE_METHODS:
        metric = report["instance"]["metrics"][name]
        lines.append(f"| {labels[name]} | {format_metric(metric['auroc'])} | "
                     f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |")
    lines.extend([
        "", "## 各类别一对一匹配覆盖", "",
        "| 类别 | 已知／未知 | 实例数 | 匹配数 | 覆盖率 |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for name, value in coverage["per_class"].items():
        lines.append(f"| {name} | {'未知' if value['target'] else '已知'} | "
                     f"{value['instances']} | {value['covered']} | {value['coverage']:.2%} |")
    lines.extend([
        "", "## 已匹配实例的敏感性诊断", "",
        "仅保留有一对一匹配的真值；这是辅助诊断，不替代保留未匹配真值的主表。", "",
        "| 方法 | 已知／未知 | AUROC | AUPR-Out | FPR95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, metric in report["instance"]["covered_only_diagnostics"]["metrics"].items():
        lines.append(f"| {labels[name]} | {metric['negatives']}／{metric['positives']} | "
                     f"{format_metric(metric['auroc'])} | {format_metric(metric['auprc'])} | "
                     f"{format_metric(metric['fpr95'])} |")
    present = "、".join(population["present_unknown_classes"]) or "无"
    absent = "、".join(population["absent_unknown_classes"]) or "无"
    lines.extend([
        "", "## 解释限制", "",
        f"- 本评估出现的未知类：{present}；预期但未出现：{absent}。",
    ])
    if loco:
        lines.append(
            f"- 外部未知的 {evaluation['external_unknown_excluded']} 个源真值已排除；"
            "本表只衡量当前留出类，不能代替五折宏平均。"
        )
    else:
        lines.append("- 该留出类实例极少，不能据此作稳定的逐类或全类泛化结论。")
    architecture = model_info.get("architecture", "region_dpdl")
    architecture_note = (
        "- 容量匹配残差 MLP 用普通确定性残差网络直接回归原型采样目标；"
        "B 使用相同的高斯原型评分，不执行 ODE，也不等于独立无桥接 NB。"
        if architecture == "residual_mlp" else
        "- 无桥接是冻结已训练编码器和原型后的后验消融，不是独立重训模型。"
        if model_info["use_bridge"] else
        "- 独立无桥接 NB 是单独训练的对照；其 B 与 source_prototype 按定义一致。"
    )
    lines.extend([
        architecture_note,
        f"- `{report['split']}` 是开发证据，不能替代五折宏平均或未触碰的最终确认。", "",
    ])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    known = load_json(args.data_root / args.split / "instances.json")
    unknown_path = args.data_root / args.split / "unknown_instances.json"
    unknown = load_json(unknown_path) if unknown_path.exists() else None
    source_population = validated_population(known, unknown)
    manifest = load_json(args.cache / "manifest.json")
    validate_gt_manifest(manifest, known, unknown, args.data_root, args.split)
    if args.holdout_original_id >= 0:
        validate_loco_manifest(manifest, args.holdout_original_id)
    population, external_excluded = select_primary_population(
        source_population, args.holdout_original_id
    )
    class_names = list(manifest["known_classes"] + manifest.get("unknown_classes", []))
    if any(record["original_class"] >= len(class_names) for record in source_population):
        raise ValueError("Annotation classes exceed cache metadata")
    model = load_region_model(args.model, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fit = torch.load(args.fit, map_location="cpu", weights_only=False)
    validate_fit(model, fit, args.model)
    scores = score_gt_cache(model, CandidateCache(args.cache), fit, device, args.batch_size)
    region_selected, instance_selected = select_evaluation_regions(
        scores, population, args.holdout_original_id
    )
    region_scores = {
        name: scores[name][region_selected].float().cpu() for name in SCORE_METHODS
    }
    instance_region_scores = {
        name: scores[name][instance_selected].float().cpu() for name in SCORE_METHODS
    }
    targets = primary_region_targets(scores, region_selected, population)
    rows = recover_gt_instance_scores(
        population, scores, instance_selected, instance_region_scores, fit,
        manifest["positive_iou"], source_population=source_population,
    )
    region_metadata = dict(scores)
    region_targets = scores["unknown"].long().clone()
    region_targets[region_selected] = targets
    region_metadata["unknown"] = region_targets
    primary_class_names = (
        class_names if args.holdout_original_id < 0
        else class_names[:len(manifest["known_classes"])]
    )
    expected_unknown = (
        None if args.holdout_original_id < 0 else [args.holdout_original_id]
    )
    use_bridge = bool(model.use_bridge)
    architecture = model.config.get("architecture", "region_dpdl")
    residual_mlp = architecture == "residual_mlp"
    primary_method_label = (
        "容量匹配残差 MLP B" if residual_mlp
        else "桥接 B" if use_bridge else "独立无桥接 NB"
    )
    loco = args.holdout_original_id >= 0
    holdout_class = manifest["known_classes"][args.holdout_original_id] if loco else None
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "level": "region_and_gt_matched_instance",
        "split": args.split,
        "images": manifest["num_images"],
        "model": str(args.model.resolve()),
        "model_info": {
            "architecture": architecture,
            "use_bridge": use_bridge,
            "primary_method_key": "B",
            "primary_method_label": primary_method_label,
            "transformation": (
                "Deterministic pre-norm residual MLP; direct sampled-prototype target regression; no ODE"
                if residual_mlp else
                "Time-conditioned BridgeVelocity with ODE integration"
                if use_bridge else "Identity source-to-target transformation"
            ),
            "prototype_scoring": "Same DistributionPrototypes and transformed known-class Gaussian B distance",
        },
        "evaluation": {
            "mode": "loco" if loco else "b0_known_vs_external_unknown",
            "holdout_original_id": args.holdout_original_id,
            "holdout_class": holdout_class,
            "known_original_ids": manifest["known_original_ids"],
            "external_unknown_excluded": external_excluded,
            "source_annotations": len(source_population),
            "instance_selected_regions": int(instance_selected.sum()),
        },
        "cache": str(args.cache.resolve()),
        "cache_manifest_sha256": file_sha256(args.cache / "manifest.json"),
        "fit": {key: value for key, value in fit.items()
                if key not in ("raw", "source", "references")},
        "protocol": {
            "scope": (
                f"Every {args.split} source-known GT; held class is unknown and external unknown GT are excluded."
                if loco else
                f"Every image and every source GT in {args.split}; no recoverability subset."
            ),
            "matching": "Cached confidence-ordered class-agnostic greedy one-to-one mask-IoU matching at stride 4.",
            "instance_target": (
                "LOCO held source class=1, other four source-known classes=0; never predicted class."
                if loco else
                "Known/unknown target comes from the matched source GT, not the predicted class."
            ),
            "unmatched": "OOD score 1; every unmatched source GT remains in the primary table.",
            "distance_scaling": "Existing known-training empirical CDF only; no OOD fitting or calibration.",
            "bridge_ablation": (
                "Capacity-matched deterministic residual MLP; direct sampled-prototype target regression replaces velocity matching; identical Gaussian B scoring."
                if residual_mlp else
                "Post-hoc frozen encoder/prototype comparison; not a separately retrained model."
                if use_bridge else
                "Independent no-bridge checkpoint; B is direct source-prototype scoring without a bridge call."
            ),
            "region": (
                "Only best-IoU GT in the LOCO primary population; instance matching uses its own wider selection."
                if loco else
                "Best-IoU region labels with uncapped positive candidates; not directly comparable to capped caches."
            ),
        },
        "region": {
            "counts": {
                "selected": int(region_selected.sum()),
                "known": int((targets == 0).sum()),
                "unknown": int((targets == 1).sum()),
            },
            "metrics": {name: binary_metrics(region_scores[name], targets) for name in SCORE_METHODS},
            "per_unknown_class": per_unknown_class_metrics(
                region_rows(region_scores, region_metadata, region_selected, class_names), "region"
            ),
        },
        "instance": {
            "population": population_summary(population, primary_class_names, expected_unknown),
            "coverage": coverage_summary(rows),
            "metrics": metric_subsets(rows),
            "per_unknown_class": per_unknown_class_metrics(rows, "instance"),
            "covered_only_diagnostics": {
                "selection_rule": "Only one-to-one matched source GT; secondary sensitivity diagnostic.",
                "metrics": metric_subsets([row for row in rows if row["covered"]]),
            },
        },
        "limitations": [],
    }
    if loco:
        report["limitations"] = [
            "External unknown_instances.json annotations are excluded from this LOCO primary table.",
            f"Only {holdout_class} is unknown in this fold; rare-class estimates may be unstable.",
            "This is development evidence, not a full-class or untouched ood_final confirmation.",
        ]
    else:
        report["limitations"] = [
            "ood_dev contains only unfused and two tungsten-inclusion unknown instances.",
            "This is development evidence, not a full-class or untouched ood_final confirmation.",
        ]
    report["limitations"].append(
        "The residual MLP directly regresses sampled prototype targets without time conditioning or ODE; its B uses the same Gaussian prototype scoring."
        if residual_mlp else
        "The no-bridge comparison is post-hoc, not an independently retrained control."
        if use_bridge else
        "Independent NB is separately trained; its B and source_prototype scores are identical by construction."
    )
    report["region"]["B_deltas"] = nullable_deltas(report["region"]["metrics"])
    report["instance"]["B_deltas"] = nullable_deltas(report["instance"]["metrics"])
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "gt_id", "image_id", "parent_id", "source", "original_class", "class_name",
        "target", "same_class_annotations_in_image", "method", "ood_score", "covered",
        "selected_query_id", "selected_mask_iou", "best_mask_iou",
    ]
    with (args.output / "instance_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    selected_indices = region_selected.nonzero(as_tuple=False).flatten()
    atomic_torch_save({
        "region_scores": region_scores,
        "selected_indices": selected_indices,
        "instance_selected_indices": instance_selected.nonzero(as_tuple=False).flatten(),
        "gt_id": [scores["gt_id"][int(index)] for index in selected_indices],
        "matched_gt_id": [scores["matched_gt_id"][int(index)] for index in selected_indices],
        "distance_fit": str(args.fit.resolve()),
    }, args.output / "region_scores.pt")
    write_summary(report, args.output)
    print(json.dumps({
        "evaluation": report["evaluation"],
        "model_info": report["model_info"],
        "region": report["region"]["metrics"],
        "population": report["instance"]["population"],
        "coverage": report["instance"]["coverage"],
        "instance": report["instance"]["metrics"],
        "covered_only": report["instance"]["covered_only_diagnostics"]["metrics"],
        "B_deltas": report["instance"]["B_deltas"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
