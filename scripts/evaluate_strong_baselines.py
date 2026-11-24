#!/usr/bin/env python3
"""Evaluate KNN/Energy/ReAct/ASH-S on the complete cached ood_dev GT population."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_region_dpdl import load_region_model
from evaluate_region_gt_instances import (
    population_summary, select_evaluation_regions, validated_population,
    validate_gt_manifest,
)
from evaluate_region_instances import atomic_torch_save, load_json
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import empirical_ood_score, sha256
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.strong_baselines import (
    ASH_S_METHODS, KNN_FEATURE_SPACES, METHOD_LABELS, POSTHOC_METHODS,
    STRONG_BASELINE_METHODS, NormalizedKNNIndex,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Independent use_bridge=false RegionDPDL checkpoint")
    parser.add_argument("--knn-fit", type=Path, required=True)
    parser.add_argument("--posthoc-fit", type=Path, required=True)
    parser.add_argument("--posthoc-scores", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", default="ood_dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bridge-report", type=Path, default=None)
    parser.add_argument("--nb-report", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def load_gt_metadata(dataset: CandidateCache) -> dict:
    tensor_names = (
        "confidence", "class_id", "known_class_id", "unknown", "valid", "query_id",
        "image_id", "iou", "matched_iou", "split_id",
    )
    metadata = {name: [] for name in tensor_names}
    strings = {name: [] for name in ("gt_id", "matched_gt_id", "parent_id", "file_name")}
    loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=0)
    for batch in loader:
        for name in tensor_names:
            metadata[name].append(batch[name].cpu())
        for name in strings:
            strings[name].extend(batch[name])
    result = {name: torch.cat(values) for name, values in metadata.items()}
    result.update(strings)
    result["1-confidence"] = 1.0 - result["confidence"].float()
    return result


@torch.no_grad()
def score_selected_knn(model, dataset, selected, fit, device, batch_size) -> dict:
    indices = selected.nonzero(as_tuple=False).flatten()
    loader = DataLoader(
        Subset(dataset, indices.tolist()), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    raw_values, source_values = [], []
    for batch in loader:
        features = batch["features"].to(device).float()
        start, stop = fit["feature_slice"]
        raw_values.append(features[..., start:stop].cpu())
        source_values.append(model.encoder(features).cpu())
    values_by_space = {"raw": torch.cat(raw_values), "source": torch.cat(source_values)}
    result = {}
    for space in KNN_FEATURE_SPACES:
        index = NormalizedKNNIndex(fit[f"{space}_features"], device)
        scores = index.score(
            values_by_space[space], ks=fit["ks"], batch_size=batch_size
        )
        for k, values in scores.items():
            result[f"{space}_knn_k{k}"] = values
        del index
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


def recover_instance_scores(population, scores, selected, region_scores, references,
                            positive_iou, methods=None) -> list[dict]:
    """Generic equivalent of the established full-GT one-to-one recovery protocol."""
    methods = tuple(STRONG_BASELINE_METHODS if methods is None else methods)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Evaluation methods must be nonempty and unique")
    if set(methods) != set(region_scores) or set(methods) != set(references):
        raise ValueError("Methods, region scores, and ID references must have identical keys")
    by_identity = {record["gt_id"]: record for record in population}
    selected_positions = {
        int(global_index): position
        for position, global_index in enumerate(selected.nonzero(as_tuple=False).flatten())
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
        if not int(scores["valid"][index]):
            if best_id or matched_id:
                raise ValueError("Background candidates must not carry GT identities")
            continue
        best_record = by_identity.get(best_id)
        if (
            best_record is None or best_record["image_id"] != image_id
            or best_record["original_class"] != int(scores["class_id"][index])
        ):
            raise ValueError(f"Best-GT identity is inconsistent: {best_id}")
        if not matched_id:
            if best_id in by_identity and index not in selected_positions:
                raise ValueError("A primary GT candidate was excluded")
            continue
        matched_record = by_identity.get(matched_id)
        matched_iou = float(scores["matched_iou"][index])
        if (
            matched_record is None or matched_record["image_id"] != image_id
            or matched_id in seen_matches
            or not positive_iou <= matched_iou <= float(scores["iou"][index]) + 1e-6
        ):
            raise ValueError(f"Invalid or duplicate one-to-one match: {matched_id}")
        seen_matches.add(matched_id)
        if index not in selected_positions:
            raise ValueError("A matched primary candidate was excluded")
        candidates[matched_id].append(selected_positions[index])
    unknown_scores = {
        method: empirical_ood_score(region_scores[method], references[method])
        for method in methods
    }
    selected_indices = selected.nonzero(as_tuple=False).flatten()
    rows = []
    for record in population:
        matched = candidates.get(record["gt_id"], [])
        if len(matched) > 1:
            raise ValueError(f"A source GT has multiple matches: {record['gt_id']}")
        for method in methods:
            if matched:
                position = matched[0]
                global_index = int(selected_indices[position])
                ood_score = float(unknown_scores[method][position])
                query_id = int(scores["query_id"][global_index])
                matched_iou = float(scores["matched_iou"][global_index])
                best_iou = float(scores["iou"][global_index])
            else:
                ood_score, query_id, matched_iou, best_iou = 1.0, -1, 0.0, 0.0
            rows.append({
                **record, "method": method, "ood_score": ood_score,
                "covered": bool(matched), "selected_query_id": query_id,
                "selected_mask_iou": matched_iou, "best_mask_iou": best_iou,
            })
    return rows


def metrics_by_method(rows, methods=None) -> dict:
    methods = tuple(STRONG_BASELINE_METHODS if methods is None else methods)
    result = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        result[method] = binary_metrics(
            torch.tensor([row["ood_score"] for row in subset]),
            torch.tensor([row["target"] for row in subset]),
        )
    return result


def per_unknown_class(rows, methods=None) -> dict:
    methods = tuple(STRONG_BASELINE_METHODS if methods is None else methods)
    result = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        known = [row for row in subset if row["target"] == 0]
        result[method] = {}
        for class_name in sorted({row["class_name"] for row in subset if row["target"] == 1}):
            unknown = [row for row in subset if row["target"] == 1 and row["class_name"] == class_name]
            combined = known + unknown
            result[method][class_name] = binary_metrics(
                torch.tensor([row["ood_score"] for row in combined]),
                torch.tensor([row["target"] for row in combined]),
            )
    return result


def coverage(rows) -> dict:
    unique = [row for row in rows if row["method"] == STRONG_BASELINE_METHODS[0]]
    by_class = {}
    for class_name in sorted({row["class_name"] for row in unique}):
        subset = [row for row in unique if row["class_name"] == class_name]
        covered = sum(row["covered"] for row in subset)
        by_class[class_name] = {
            "target": subset[0]["target"], "instances": len(subset),
            "covered": covered, "coverage": covered / len(subset),
        }
    return {
        "instances": len(unique), "covered": sum(row["covered"] for row in unique),
        "coverage": sum(row["covered"] for row in unique) / len(unique),
        "per_class": by_class,
    }


def family_report(metrics) -> dict:
    families = {
        "raw_knn": [name for name in STRONG_BASELINE_METHODS if name.startswith("raw_knn")],
        "source_knn": [name for name in STRONG_BASELINE_METHODS if name.startswith("source_knn")],
        "energy": ["energy"],
        "react": [name for name in STRONG_BASELINE_METHODS if name.startswith("react")],
        "ash_s": [name for name in STRONG_BASELINE_METHODS if name.startswith("ash_s")],
    }
    result = {}
    for family, methods in families.items():
        result[family] = {
            "best_auroc": max(methods, key=lambda name: metrics[name]["auroc"]),
            "best_auprc": max(methods, key=lambda name: metrics[name]["auprc"]),
            "best_fpr95": min(methods, key=lambda name: metrics[name]["fpr95"]),
        }
    return result


def format_metric(value):
    return "—" if value is None else f"{value:.4f}"


def write_summary(report, output) -> None:
    population = report["instance"]["population"]
    posthoc = report["posthoc_score_metadata"]
    ash = report["posthoc_query_diagnostics"]["ash_s_relative_to_p60"]
    advantages = report.get("bridge_advantage", {})
    lines = [
        "# 强基线压力测试：完整 ood_dev 真值实例", "",
        "本报告只使用开发集。KNN、Energy、ReAct、ASH-S 均不改变原候选、掩码或一对一匹配；"
        "未匹配真值继续记 OOD=1。所有预先声明的参数组合均完整报告，未运行 ood_final。", "",
        f"总体：{population['annotations']} 个实例，已知 {population['known']}、未知 {population['unknown']}；"
        f"匹配覆盖 {report['instance']['coverage']['covered']}/"
        f"{report['instance']['coverage']['instances']}。", "",
        "## 开发集结论（探索性）", "",
    ]
    for scope, label in (("full", "完整 GT"), ("covered_only", "已匹配实例")):
        if scope not in advantages:
            continue
        advantage = advantages[scope]
        delta = advantage["bridge_delta_pp"]
        lines.append(
            f"- {label}：按 AUROC 选出的最强新增基线是 {METHOD_LABELS[advantage['baseline_method']]}。"
            f"Bridge B 相对它的 AUROC 高 {delta['auroc']:.2f} 个百分点、AUPR-Out 高 "
            f"{delta['auprc']:.2f} 个百分点、FPR95 低 {delta['fpr95_reduction']:.2f} 个百分点。"
        )
    lines.extend([
        "- 这说明补强基线后 Bridge B 的开发集优势尚未消失，但不等于统计显著或已证明跨未知类泛化。", "",
        "## 完整源真值实例主表", "",
        "| 方法 | AUROC ↑ | AUPR-Out ↑ | FPR95 ↓ |", "| --- | ---: | ---: | ---: |",
    ])
    for label, metric in report["reference_metrics"].items():
        lines.append(
            f"| {label} | {format_metric(metric['auroc'])} | "
            f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |"
        )
    for method in STRONG_BASELINE_METHODS:
        metric = report["instance"]["metrics"][method]
        lines.append(
            f"| {METHOD_LABELS[method]} | {format_metric(metric['auroc'])} | "
            f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |"
        )
    lines.extend([
        "", "## 已匹配实例敏感性诊断", "",
        f"仅含一对一匹配的 {report['instance']['covered_only_metrics']['energy']['count']} 个实例"
        f"（已知 {report['instance']['covered_only_metrics']['energy']['negatives']}、"
        f"未知 {report['instance']['covered_only_metrics']['energy']['positives']}）；"
        "不将未匹配真值补为 1。", "",
        "| 方法 | AUROC ↑ | AUPR-Out ↑ | FPR95 ↓ |", "| --- | ---: | ---: | ---: |",
    ])
    for label, metric in report.get("reference_covered_only_metrics", {}).items():
        lines.append(
            f"| {label} | {format_metric(metric['auroc'])} | "
            f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |"
        )
    for method in STRONG_BASELINE_METHODS:
        metric = report["instance"]["covered_only_metrics"][method]
        lines.append(
            f"| {METHOD_LABELS[method]} | {format_metric(metric['auroc'])} | "
            f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |"
        )
    identical_instance_scores = all(
        item["instance_scores_identical_to_p60"] for item in ash.values()
    )
    lines.extend([
        "", "## ASH-S 适配诊断", "",
        "捕获位置确为最后一层 decoder FFN 的 ReLU。ASH-S 按原论文 Algorithm 3 执行 "
        "`pruned * exp(s1/s2)`；因此零剪枝阈值并不必然是恒等变换，不能把这里的 `exp(1)` 当成程序错误。"
        "原论文 Algorithm 3：https://openreview.net/pdf?id=ndYXTEL6cZz",
        f"- 未 shaping 的重算 logits 与原 MaskDINO logits 的开发集最大绝对误差为 "
        f"{posthoc['baseline_recomputed_logit_max_abs_error']:.6g}；Energy 使用该未 shaping 输出。",
        f"- 在全部 {posthoc['cache_rows']} 条缓存查询上，相对 ASH-S p60，p70／p80／p90／p95 的原始分数不同行数分别为 "
        + "／".join(str(ash[f"ash_s_p{p}"]["raw_score_rows_different_from_p60"]) for p in (70, 80, 90, 95))
        + f"；p60–p80 的原始分数完全相同。五档最终实例分数{'完全相同' if identical_instance_scores else '不完全相同'}。",
        "- 这是当前查询级 FFN 适配下的退化现象，不应解释为各剪枝比例在其他层也必然无效。", "",
        "## 口径与限制", "",
        f"- KNN：L2 归一化特征的第 k 近邻欧氏距离；已知训练区域按类最多采样 "
        f"{report['knn_fit']['maximum_per_class']} 个，共 {report['knn_fit']['selected_known_regions']} 个。"
        "ID 参考采用留一近邻，排除零距离自身；Raw 为 mask+ring 768 维，NB 为独立模型编码的 128 维。",
        f"- 后处理：{report['posthoc_fit']['placement']}。Energy 为 5 个已知类 logits 的 "
        "`-logsumexp`（T=1），随后接同样的查询到头传播与实例恢复协议。",
        f"- ReAct 阈值由 {len(report['posthoc_fit']['images'])} 张训练图的激活采样估计；ID 参考分数来自其中 "
        f"{report['posthoc_fit']['known_query_count']} 个已知 GT 匹配查询。ASH-S 的剪枝分位数逐查询计算，不需要 OOD 拟合。",
        "- 实例分数使用各方法在 ID 训练参考分数上的经验 CDF，仅用于统一方向及未匹配记分，不是校准概率。"
        "完整 GT 与已匹配子集结论须分别报告，不能混用。",
        "- ReAct／ASH-S 是 MaskDINO 查询级适配，不是原论文图像分类架构上的逐层复现；当前只考察一个预先声明的 FFN 位置。",
        "- 未知实例只来自少数留出类，部分留出类没有任何一对一匹配。所有结果均为单次开发集探索性证据，"
        "不能据此宣称对未见未知类普遍有效，也不能把开发集调参结果当作最终集无偏结果。", "",
        f"缓存对齐：{posthoc['images_scored']} 张图、{posthoc['cache_rows']} 行；"
        f"缺失 {posthoc['rows_missing']}，重复 {posthoc['rows_duplicated']}。未运行 ood_final。", "",
    ])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.split == "ood_final":
        raise SystemExit("This pressure-test command intentionally refuses ood_final")
    if args.batch_size < 1:
        raise SystemExit("batch-size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    known = load_json(args.data_root / args.split / "instances.json")
    unknown = load_json(args.data_root / args.split / "unknown_instances.json")
    population = validated_population(known, unknown)
    dataset = CandidateCache(args.cache)
    manifest = dataset.manifest
    validate_gt_manifest(manifest, known, unknown, args.data_root, args.split)
    class_names = list(manifest["known_classes"] + manifest.get("unknown_classes", []))
    model = load_region_model(args.model, device).eval()
    if model.use_bridge:
        raise SystemExit("Source KNN evaluation requires the independent use_bridge=false model")
    knn_fit = torch.load(args.knn_fit, map_location="cpu", weights_only=False)
    if knn_fit["model_sha256"] != sha256(args.model):
        raise SystemExit("KNN fit and RegionDPDL model differ")
    if knn_fit["feature_slice"] != [model.encoder.feature_slice.start, model.encoder.feature_slice.stop]:
        raise SystemExit("KNN feature slice differs from the model")
    posthoc_fit = torch.load(args.posthoc_fit, map_location="cpu", weights_only=False)
    posthoc_payload = torch.load(args.posthoc_scores, map_location="cpu", weights_only=False)
    posthoc_metadata = posthoc_payload["metadata"]
    if not posthoc_metadata["complete"] or posthoc_metadata["split"] != args.split:
        raise SystemExit("Complete posthoc scores for the requested split are required")
    if posthoc_metadata["cache_manifest_sha256"] != sha256(args.cache / "manifest.json"):
        raise SystemExit("Posthoc scores refer to a different evaluation cache")
    if posthoc_metadata["fit_sha256"] != sha256(args.posthoc_fit):
        raise SystemExit("Posthoc scores refer to a different ID fit")
    scores = load_gt_metadata(dataset)
    region_selected, instance_selected = select_evaluation_regions(scores, population, -1)
    if not torch.equal(region_selected, instance_selected):
        raise RuntimeError("B0 evaluation expects identical region and instance selections")
    selected = region_selected
    region_scores = score_selected_knn(
        model, dataset, selected, knn_fit, device, args.batch_size
    )
    selected_indices = selected.nonzero(as_tuple=False).flatten()
    for method in POSTHOC_METHODS:
        values = posthoc_payload["scores"][method][selected_indices].float().cpu()
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"Non-finite posthoc scores: {method}")
        region_scores[method] = values
    references = dict(knn_fit["references"])
    references.update(posthoc_fit["references"])
    if set(references) != set(STRONG_BASELINE_METHODS):
        raise ValueError("ID references do not cover exactly the strong-baseline methods")
    for method, reference in references.items():
        if (
            reference.ndim != 1 or not len(reference)
            or not bool(torch.isfinite(reference).all())
            or not torch.equal(reference, reference.sort().values)
        ):
            raise ValueError(f"Invalid ID reference scores: {method}")
    if set(posthoc_payload["scores"]) != set(POSTHOC_METHODS):
        raise ValueError("Posthoc scores do not cover exactly the declared methods")
    for method, values in posthoc_payload["scores"].items():
        if values.shape != (len(dataset),) or not bool(torch.isfinite(values).all()):
            raise ValueError(f"Invalid or non-finite full-cache posthoc scores: {method}")
    rows = recover_instance_scores(
        population, scores, selected, region_scores, references, manifest["positive_iou"]
    )
    targets = scores["unknown"][selected].long()
    reference_metrics = {}
    reference_covered_only_metrics = {}
    if args.bridge_report:
        bridge = load_json(args.bridge_report)
        reference_metrics["Bridge B (existing)"] = bridge["instance"]["metrics"]["B"]
        reference_covered_only_metrics["Bridge B (existing)"] = (
            bridge["instance"]["covered_only_diagnostics"]["metrics"]["B"]
        )
    if args.nb_report:
        nb = load_json(args.nb_report)
        reference_metrics["Independent NB + prototypes (existing)"] = nb["instance"]["metrics"]["B"]
        reference_metrics["1-confidence (existing)"] = nb["instance"]["metrics"]["1-confidence"]
        for label, key in (
            ("Independent NB + prototypes (existing)", "B"),
            ("1-confidence (existing)", "1-confidence"),
        ):
            reference_covered_only_metrics[label] = (
                nb["instance"]["covered_only_diagnostics"]["metrics"][key]
            )
    population_stats = population_summary(population, class_names)
    coverage_stats = coverage(rows)
    for report_path in (args.bridge_report, args.nb_report):
        if report_path is None:
            continue
        reference = load_json(report_path)
        if (
            reference["split"] != args.split
            or reference["cache_manifest_sha256"] != sha256(args.cache / "manifest.json")
            or reference["instance"]["population"] != population_stats
            or reference["instance"]["coverage"] != coverage_stats
        ):
            raise ValueError(f"Reference report uses a different GT population or cache: {report_path}")
    instance_scores = {
        method: torch.tensor([
            row["ood_score"] for row in rows if row["method"] == method
        ])
        for method in ASH_S_METHODS
    }
    report = {
        "level": "complete_gt_matched_instance_strong_baselines",
        "split": args.split,
        "cache": str(args.cache.resolve()),
        "cache_manifest_sha256": sha256(args.cache / "manifest.json"),
        "knn_fit": {
            **{key: value for key, value in knn_fit.items()
               if key not in ("raw_features", "source_features", "references", "selected_indices",
                              "per_class_counts")},
            "per_class_counts": knn_fit["per_class_counts"].tolist(),
        },
        "posthoc_fit": {key: value for key, value in posthoc_fit.items() if key != "references"},
        "posthoc_score_metadata": posthoc_metadata,
        "posthoc_query_diagnostics": {
            "cached_rows": len(dataset),
            "all_scores_finite": True,
            "ash_s_relative_to_p60": {
                method: {
                    "raw_score_rows_different_from_p60": int((
                        posthoc_payload["scores"][method] != posthoc_payload["scores"]["ash_s_p60"]
                    ).sum()),
                    "raw_score_max_abs_difference_from_p60": float((
                        posthoc_payload["scores"][method] - posthoc_payload["scores"]["ash_s_p60"]
                    ).abs().max()),
                    "instance_scores_identical_to_p60": bool(torch.equal(
                        instance_scores[method], instance_scores["ash_s_p60"]
                    )),
                }
                for method in ASH_S_METHODS
            },
        },
        "protocol": {
            "scope": "Every ood_dev source GT; no recoverability subset; ood_final refused.",
            "matching": "Original cached confidence-ordered class-agnostic one-to-one mask-IoU matching.",
            "unmatched": "OOD score 1 for every method; all unmatched GT remain.",
            "instance_scaling": "ID-training empirical CDF per method; monotonic, not calibrated probability.",
            "knn_reference": "Leave-one-out kth-NN distances on the same known-training feature index.",
            "parameter_policy": "All predeclared variants are reported on development data; none selected on ood_final.",
            "react_ash_scope": "Query-level MaskDINO adaptation on final decoder FFN ReLU, not a claim of identical image-classification architecture.",
        },
        "region": {
            "counts": {"selected": int(selected.sum()), "known": int((targets == 0).sum()),
                       "unknown": int((targets == 1).sum())},
            "metrics": {method: binary_metrics(region_scores[method], targets)
                        for method in STRONG_BASELINE_METHODS},
        },
        "instance": {
            "population": population_stats,
            "coverage": coverage_stats,
            "metrics": metrics_by_method(rows),
            "per_unknown_class": per_unknown_class(rows),
            "covered_only_metrics": metrics_by_method([row for row in rows if row["covered"]]),
        },
        "reference_metrics": reference_metrics,
        "reference_covered_only_metrics": reference_covered_only_metrics,
    }
    report["instance"]["development_best_by_family"] = family_report(report["instance"]["metrics"])
    bridge_label = "Bridge B (existing)"
    if bridge_label in reference_metrics:
        advantages = {}
        for scope, metrics, reference in (
            ("full", report["instance"]["metrics"], reference_metrics[bridge_label]),
            ("covered_only", report["instance"]["covered_only_metrics"],
             reference_covered_only_metrics[bridge_label]),
        ):
            baseline = max(metrics, key=lambda name: metrics[name]["auroc"])
            if metrics[baseline]["count"] != reference["count"]:
                raise ValueError(f"Reference count differs on {scope}: {reference}")
            advantages[scope] = {
                "baseline_method": baseline,
                "baseline_metrics": metrics[baseline],
                "bridge_metrics": reference,
                "bridge_delta_pp": {
                    "auroc": 100.0 * (reference["auroc"] - metrics[baseline]["auroc"]),
                    "auprc": 100.0 * (reference["auprc"] - metrics[baseline]["auprc"]),
                    "fpr95_reduction": 100.0 * (metrics[baseline]["fpr95"] - reference["fpr95"]),
                },
            }
        report["bridge_advantage"] = advantages
    args.output.mkdir(parents=True, exist_ok=True)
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
    atomic_torch_save({
        "region_scores": region_scores, "selected_indices": selected_indices,
        "gt_id": [scores["gt_id"][int(index)] for index in selected_indices],
        "matched_gt_id": [scores["matched_gt_id"][int(index)] for index in selected_indices],
        "knn_fit": str(args.knn_fit.resolve()), "posthoc_fit": str(args.posthoc_fit.resolve()),
        "posthoc_scores": str(args.posthoc_scores.resolve()),
    }, args.output / "region_scores.pt")
    write_summary(report, args.output)
    print(json.dumps({
        "population": report["instance"]["population"],
        "coverage": report["instance"]["coverage"],
        "reference_metrics": reference_metrics,
        "instance_metrics": report["instance"]["metrics"],
        "development_best_by_family": report["instance"]["development_best_by_family"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
