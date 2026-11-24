#!/usr/bin/env python3
"""Unify capacity-matched residual MLP and query ViM with existing ood_dev baselines.

Existing KNN/posthoc region scores are reused exactly. No KNN is recomputed, no
normalizer/statistic is fitted on ood_dev, and ood_final is not accepted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_region_gt_instances import (
    population_summary, select_evaluation_regions, validated_population, validate_gt_manifest,
)
from evaluate_region_instances import atomic_torch_save, load_json
from evaluate_strong_baselines import (
    coverage, family_report, load_gt_metadata, metrics_by_method, per_unknown_class,
    recover_instance_scores,
)
from mask_dpdl.ablations import ResidualMLPRegionDPDL
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import sha256
from mask_dpdl.metrics import binary_metrics
from mask_dpdl.models import RegionDPDL
from mask_dpdl.strong_baselines import METHOD_LABELS, STRONG_BASELINE_METHODS


METHODS = (
    "bridge_B", "residual_mlp_B", "independent_nb_B",
    *STRONG_BASELINE_METHODS, "vim", "query_residual",
)
LABELS = {
    "bridge_B": "Bridge B（原方法）",
    "residual_mlp_B": "容量匹配普通残差 MLP + 相同原型 B",
    "independent_nb_B": "独立 NB + 原型 B",
    **METHOD_LABELS,
    "vim": "Query ViM（Residual + Energy）",
    "query_residual": "Query Residual（仅零空间范数）",
}
KEY_METHODS = (
    "bridge_B", "residual_mlp_B", "vim", "query_residual",
    "independent_nb_B", "source_knn_k100", "energy", "react_p99", "ash_s_p60",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--strong-evaluation", type=Path, required=True)
    parser.add_argument("--bridge-evaluation", type=Path, required=True)
    parser.add_argument("--nb-evaluation", type=Path, required=True)
    parser.add_argument("--mlp-evaluation", type=Path, required=True)
    parser.add_argument("--vim-fit", type=Path, required=True)
    parser.add_argument("--vim-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def assert_metrics_close(actual: dict, expected: dict, context: str) -> None:
    for key in ("count", "positives", "negatives"):
        if actual[key] != expected[key]:
            raise ValueError(f"{context}: {key} differs from the reference report")
    for key in ("auroc", "auprc", "fpr95"):
        if not math.isclose(actual[key], expected[key], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{context}: {key} differs from the reference report")


def format_metric(value) -> str:
    return "—" if value is None else f"{value:.4f}"


def metric_table(methods, metrics) -> list[str]:
    lines = ["| 方法 | AUROC ↑ | AUPR-Out ↑ | FPR95 ↓ |", "| --- | ---: | ---: | ---: |"]
    for method in methods:
        metric = metrics[method]
        lines.append(
            f"| {LABELS[method]} | {format_metric(metric['auroc'])} | "
            f"{format_metric(metric['auprc'])} | {format_metric(metric['fpr95'])} |"
        )
    return lines


def comparison(bridge: dict, baseline: dict) -> dict:
    return {
        "auroc": 100.0 * (bridge["auroc"] - baseline["auroc"]),
        "auprc": 100.0 * (bridge["auprc"] - baseline["auprc"]),
        "fpr95_reduction": 100.0 * (baseline["fpr95"] - bridge["fpr95"]),
    }


def conclusion_sentence(label: str, bridge: dict, baseline: dict, capacity=False) -> str:
    delta = comparison(bridge, baseline)
    if capacity:
        if delta["auroc"] > 0:
            return (
                f"**容量对照**：Bridge B 的 AUROC 比{label}高 {delta['auroc']:.2f} 个百分点，"
                "因此增加容量和普通非线性变换本身不足以解释全部开发集差距；这不是统计显著性证明。"
            )
        return (
            f"**容量对照**：Bridge B 的 AUROC 未超过{label}（差值 {delta['auroc']:.2f} 个百分点），"
            "当前结果不支持 Bridge 相对同容量普通残差变换具有额外优势。"
        )
    if delta["auroc"] > 0:
        return (
            f"**ViM 对照**：ViM 的 AUROC 比 Bridge B 低 {delta['auroc']:.2f} 个百分点，"
            "在当前检测器 query 适配和开发集上没有达到 Bridge B 的 AUROC。"
        )
    return (
        f"**ViM 对照**：ViM 的 AUROC 达到或超过 Bridge B（Bridge 减 ViM 为 "
        f"{delta['auroc']:.2f} 个百分点）；需结合 AUPR-Out、FPR95 和未知类构成共同解释。"
    )


def public_provenance(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output: {args.output}")
    cache_hash = sha256(args.cache / "manifest.json")
    strong_report = load_json(args.strong_evaluation / "metrics.json")
    bridge_report = load_json(args.bridge_evaluation / "metrics.json")
    nb_report = load_json(args.nb_evaluation / "metrics.json")
    mlp_report = load_json(args.mlp_evaluation / "metrics.json")
    for name, report in (
        ("strong", strong_report), ("bridge", bridge_report),
        ("independent NB", nb_report), ("residual MLP", mlp_report),
    ):
        if report["split"] != "ood_dev" or report["cache_manifest_sha256"] != cache_hash:
            raise ValueError(f"{name} report uses a different split or evaluation cache")
    if mlp_report["model_info"].get("architecture") != "residual_mlp":
        raise ValueError("The MLP evaluation is not marked as residual_mlp")

    known = load_json(args.data_root / "ood_dev/instances.json")
    unknown = load_json(args.data_root / "ood_dev/unknown_instances.json")
    population = validated_population(known, unknown)
    dataset = CandidateCache(args.cache)
    manifest = dataset.manifest
    validate_gt_manifest(manifest, known, unknown, args.data_root, "ood_dev")
    scores = load_gt_metadata(dataset)
    selected, instance_selected = select_evaluation_regions(scores, population, -1)
    if not torch.equal(selected, instance_selected):
        raise ValueError("B0 region and instance selections must be identical")
    selected_indices = selected.nonzero(as_tuple=False).flatten()

    strong_payload = torch.load(
        args.strong_evaluation / "region_scores.pt", map_location="cpu", weights_only=False
    )
    if not torch.equal(strong_payload["selected_indices"], selected_indices):
        raise ValueError("Strong-baseline selected regions differ from the GT cache")
    region_scores = {
        method: values.float().cpu()
        for method, values in strong_payload["region_scores"].items()
    }
    if set(region_scores) != set(STRONG_BASELINE_METHODS):
        raise ValueError("Existing region scores do not contain exactly the 19 strong baselines")
    knn_fit = torch.load(strong_payload["knn_fit"], map_location="cpu", weights_only=False)
    posthoc_fit = torch.load(strong_payload["posthoc_fit"], map_location="cpu", weights_only=False)
    references = dict(knn_fit["references"])
    references.update(posthoc_fit["references"])
    fit_provenance = {
        "knn_fit": public_provenance(Path(strong_payload["knn_fit"])),
        "posthoc_fit": public_provenance(Path(strong_payload["posthoc_fit"])),
    }

    for method, evaluation, score_key in (
        ("bridge_B", args.bridge_evaluation, "B"),
        ("independent_nb_B", args.nb_evaluation, "B"),
        ("residual_mlp_B", args.mlp_evaluation, "B"),
    ):
        payload = torch.load(evaluation / "region_scores.pt", map_location="cpu", weights_only=False)
        if not torch.equal(payload["selected_indices"], selected_indices):
            raise ValueError(f"{method}: selected regions differ")
        if payload["gt_id"] != strong_payload["gt_id"] or payload["matched_gt_id"] != strong_payload["matched_gt_id"]:
            raise ValueError(f"{method}: GT identities differ")
        region_scores[method] = payload["region_scores"][score_key].float().cpu()
        fit_path = Path(payload["distance_fit"])
        fit = torch.load(fit_path, map_location="cpu", weights_only=False)
        references[method] = fit["references"][score_key]
        fit_provenance[method] = public_provenance(fit_path)

    vim_fit = torch.load(args.vim_fit, map_location="cpu", weights_only=False)
    vim_payload = torch.load(args.vim_scores, map_location="cpu", weights_only=False)
    vim_metadata = vim_payload["metadata"]
    if (
        not vim_metadata["complete"] or vim_metadata["split"] != "ood_dev"
        or vim_metadata["cache_manifest_sha256"] != cache_hash
        or vim_metadata["fit_sha256"] != sha256(args.vim_fit)
        or vim_fit.get("target_ood_used") is not False
    ):
        raise ValueError("ViM scores/fit have incorrect provenance or incomplete cache coverage")
    for method in ("vim", "query_residual"):
        values = vim_payload["scores"][method][selected_indices].float().cpu()
        region_scores[method] = values
        references[method] = vim_fit["references"][method]
        fit_provenance[method] = public_provenance(args.vim_fit)

    if set(region_scores) != set(METHODS) or set(references) != set(METHODS):
        raise ValueError("Unified methods, scores, and references are inconsistent")
    for method in METHODS:
        values, reference = region_scores[method], references[method]
        if values.shape != (len(selected_indices),) or not bool(torch.isfinite(values).all()):
            raise ValueError(f"Invalid selected region scores: {method}")
        if (
            reference.ndim != 1 or not len(reference)
            or not bool(torch.isfinite(reference).all())
            or not torch.equal(reference, reference.sort().values)
        ):
            raise ValueError(f"Invalid ID score reference: {method}")

    rows = recover_instance_scores(
        population, scores, selected, region_scores, references,
        manifest["positive_iou"], methods=METHODS,
    )
    targets = scores["unknown"][selected].long()
    population_stats = population_summary(
        population, list(manifest["known_classes"] + manifest.get("unknown_classes", []))
    )
    coverage_stats = coverage(rows)
    metrics = metrics_by_method(rows, METHODS)
    covered_metrics = metrics_by_method([row for row in rows if row["covered"]], METHODS)
    region_metrics = {method: binary_metrics(region_scores[method], targets) for method in METHODS}
    for method in STRONG_BASELINE_METHODS:
        assert_metrics_close(metrics[method], strong_report["instance"]["metrics"][method], method)
        assert_metrics_close(
            covered_metrics[method], strong_report["instance"]["covered_only_metrics"][method],
            f"covered {method}",
        )
    for method, report in (("bridge_B", bridge_report), ("independent_nb_B", nb_report),
                           ("residual_mlp_B", mlp_report)):
        assert_metrics_close(metrics[method], report["instance"]["metrics"]["B"], method)
        assert_metrics_close(
            covered_metrics[method], report["instance"]["covered_only_diagnostics"]["metrics"]["B"],
            f"covered {method}",
        )

    bridge_checkpoint = torch.load(bridge_report["model"], map_location="cpu", weights_only=False)
    mlp_checkpoint = torch.load(mlp_report["model"], map_location="cpu", weights_only=False)
    bridge_model = RegionDPDL(**bridge_checkpoint["model_config"])
    mlp_model = ResidualMLPRegionDPDL(**mlp_checkpoint["model_config"])
    bridge_network = sum(p.numel() for p in bridge_model.bridge.parameters())
    mlp_network = sum(p.numel() for p in mlp_model.residual_mlp.parameters())
    shared = sum(p.numel() for p in mlp_model.encoder.parameters()) + sum(
        p.numel() for p in mlp_model.prototypes.parameters()
    )
    if (bridge_network, mlp_network, shared) != (859200, 856704, 233856):
        raise ValueError("Capacity check does not match the declared architecture")
    history_path = args.mlp_evaluation.parent / "history.jsonl"
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
    if len(history) != 20 or [record["epoch"] for record in history] != list(range(1, 21)):
        raise ValueError("The capacity control must contain exactly 20 completed epochs")
    capacity = {
        "shared_encoder_prototypes": shared,
        "bridge": {
            "transformation_parameters": bridge_network,
            "total_parameters": sum(p.numel() for p in bridge_model.parameters()),
        },
        "residual_mlp": {
            "transformation_parameters": mlp_network,
            "total_parameters": sum(p.numel() for p in mlp_model.parameters()),
            "hidden_dimension": mlp_model.config["residual_hidden"],
            "blocks": mlp_model.config["bridge_blocks"],
            "completed_epochs": len(history),
            "seed": mlp_checkpoint["training_args"]["seed"],
        },
        "network_parameter_difference_mlp_minus_bridge": mlp_network - bridge_network,
        "network_parameter_relative_difference_percent": 100.0 * (mlp_network - bridge_network) / bridge_network,
        "unused_frozen_bridge_retained_in_mlp": False,
    }
    comparisons = {}
    for scope, values in (("full", metrics), ("covered_only", covered_metrics)):
        baseline_names = [name for name in METHODS if name != "bridge_B"]
        strongest = max(baseline_names, key=lambda name: values[name]["auroc"])
        strongest_existing = max(
            STRONG_BASELINE_METHODS, key=lambda name: values[name]["auroc"]
        )
        comparisons[scope] = {
            "strongest_non_bridge": strongest,
            "strongest_existing_strong_baseline": strongest_existing,
            "bridge_minus": {
                method: comparison(values["bridge_B"], values[method])
                for method in ("residual_mlp_B", "vim", "query_residual", strongest_existing, strongest)
            },
        }

    report = {
        "level": "complete_gt_capacity_and_query_vim_evaluation",
        "split": "ood_dev", "method_order": list(METHODS),
        "cache": str(args.cache.resolve()), "cache_manifest_sha256": cache_hash,
        "population": population_stats, "coverage": coverage_stats,
        "capacity": capacity,
        "vim": {
            "fit": public_provenance(args.vim_fit),
            "scores": public_provenance(args.vim_scores),
            "training_queries": vim_fit["training_queries"],
            "training_images": len(vim_fit["images"]),
            "feature_dimension": vim_fit["feature_dimension"],
            "principal_dimension": vim_fit["principal_dimension"],
            "nullspace_dimension": int(vim_fit["nullspace"].shape[1]),
            "alpha": vim_fit["alpha"],
            "training_residual_mean": vim_fit["training_residual_mean"],
            "training_max_logit_mean": vim_fit["training_max_logit_mean"],
            "features_shape": vim_metadata["features_shape"],
            "logits_shape": vim_metadata["logits_shape"],
            "cache_rows": vim_metadata["cache_rows"],
            "rows_missing": vim_metadata["rows_missing"],
            "rows_duplicated": vim_metadata["rows_duplicated"],
            "query_logits_max_abs_error": vim_metadata["query_logits_max_abs_error"],
            "target_ood_used": False,
        },
        "protocol": {
            "scope": "Every ood_dev source GT; all unmatched GT retained; no ood_final.",
            "matching": "Original confidence-ordered class-agnostic one-to-one mask-IoU >=0.5 matching.",
            "unmatched": "OOD score 1 for every method.",
            "instance_scaling": "Method-specific ID-training empirical CDF; monotonic, not calibrated probability.",
            "residual_mlp": "Same RegionEncoder/DistributionPrototypes/B distance; direct sampled-target SmoothL1 regression replaces velocity matching; no time/gate/ODE.",
            "vim": "Actual 256-D class_embed query input and five FP32 logits; origin=-pinv(W)b; covariance without mean recentering; P=128; alpha*residual-logsumexp.",
            "reuse": "Existing 19 KNN/Energy/ReAct/ASH-S region scores are reused; no KNN or detector posthoc baseline is rerun.",
        },
        "region": {
            "counts": {"selected": len(selected_indices), "known": int((targets == 0).sum()),
                       "unknown": int((targets == 1).sum())},
            "metrics": region_metrics,
        },
        "instance": {
            "population": population_stats, "coverage": coverage_stats,
            "metrics": metrics, "covered_only_metrics": covered_metrics,
            "per_unknown_class": per_unknown_class(rows, METHODS),
            "development_best_existing_by_family": family_report({
                method: metrics[method] for method in STRONG_BASELINE_METHODS
            }),
        },
        "comparisons": comparisons,
        "provenance": {
            "strong_evaluation": public_provenance(args.strong_evaluation / "metrics.json"),
            "bridge_evaluation": public_provenance(args.bridge_evaluation / "metrics.json"),
            "independent_nb_evaluation": public_provenance(args.nb_evaluation / "metrics.json"),
            "residual_mlp_evaluation": public_provenance(args.mlp_evaluation / "metrics.json"),
            "residual_mlp_model": public_provenance(Path(mlp_report["model"])),
            "bridge_model": public_provenance(Path(bridge_report["model"])),
            "fits": fit_provenance,
        },
        "limitations": [
            "One development split and one training seed; no confidence intervals or significance claim.",
            "Unknown GT comprise 171 unfused and two tungsten-inclusion instances; class generalization is unresolved.",
            "ViM is a detector-query adaptation, not an image-classification reproduction.",
            "ood_final was not read, fitted, scored, or evaluated.",
        ],
    }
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
        "gt_id": strong_payload["gt_id"], "matched_gt_id": strong_payload["matched_gt_id"],
        "method_order": METHODS,
        "strong_evaluation": str(args.strong_evaluation.resolve()),
        "mlp_evaluation": str(args.mlp_evaluation.resolve()),
        "vim_fit": str(args.vim_fit.resolve()), "vim_scores": str(args.vim_scores.resolve()),
    }, args.output / "region_scores.pt")
    write_summary(report, args.output)
    print(json.dumps({
        "population": population_stats, "coverage": coverage_stats,
        "key_full_metrics": {method: metrics[method] for method in KEY_METHODS},
        "key_covered_metrics": {method: covered_metrics[method] for method in KEY_METHODS},
        "comparisons": comparisons, "capacity": capacity,
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2), flush=True)
    return report


def write_summary(report: dict, output: Path) -> None:
    population = report["instance"]["population"]
    coverage_stats = report["instance"]["coverage"]
    metrics = report["instance"]["metrics"]
    covered = report["instance"]["covered_only_metrics"]
    capacity = report["capacity"]
    lines = [
        "# 容量匹配残差 MLP 与 Query ViM：完整 ood_dev 评估", "",
        f"本报告保留全部 {population['known'] + population['unknown']} 个源真值及原一对一匹配，"
        "未匹配真值仍记 OOD=1。"
        "新增统计量只由训练集拟合；既有 19 种强基线分数原样复用，未运行 `ood_final`。", "",
        f"总体：已知 {population['known']}、未知 {population['unknown']}；"
        f"一对一匹配 {coverage_stats['covered']}/{coverage_stats['instances']}。", "",
        "## 开发集结论（探索性）", "",
        conclusion_sentence("同容量普通残差 MLP", metrics["bridge_B"], metrics["residual_mlp_B"], capacity=True), "",
        conclusion_sentence("Query ViM", metrics["bridge_B"], metrics["vim"]), "",
        "完整 GT 与已匹配子集分开报告；AUROC 之外还需同时看 AUPR-Out 和 FPR95。", "",
        "## 关键方法：完整源真值实例", "",
        *metric_table(KEY_METHODS, metrics), "",
        "## 关键方法：已匹配实例敏感性诊断", "",
        f"仅含 {covered['bridge_B']['count']} 个一对一匹配实例，不将未匹配真值补为 1。", "",
        *metric_table(KEY_METHODS, covered), "",
        "## 容量匹配核验", "",
        "| 模型 | 变换网络参数量 | 含共享编码器与原型的总参数量 |",
        "| --- | ---: | ---: |",
        f"| BridgeVelocity | {capacity['bridge']['transformation_parameters']:,} | {capacity['bridge']['total_parameters']:,} |",
        f"| 普通残差 MLP | {capacity['residual_mlp']['transformation_parameters']:,} | {capacity['residual_mlp']['total_parameters']:,} |",
        "",
        f"MLP 变换网络比 Bridge 少 {-capacity['network_parameter_difference_mlp_minus_bridge']} 个参数"
        f"（{-capacity['network_parameter_relative_difference_percent']:.3f}%）；共享部分为 "
        f"{capacity['shared_encoder_prototypes']:,} 个参数。对照模型不保留重复的旧 Bridge。", "",
        "两者使用相同 `RegionEncoder`、`DistributionPrototypes` 和 B 高斯距离；MLP 仅将速度场回归替换为"
        "对同一原型采样目标的 Smooth L1 直接回归，无时间条件、门控或 ODE。训练预算与 RegionDPDL "
        "主模型一致（见其 training_config.json），其他损失和权重保持一致。", "",
        "## Query ViM 口径", "",
        f"- 使用分类头前真实 256 维 query feature 和 5 个 FP32 logits；训练查询 {report['vim']['training_queries']:,} 个，"
        f"来自 {report['vim']['training_images']} 张训练图。",
        f"- principal dimension={report['vim']['principal_dimension']}，null space={report['vim']['nullspace_dimension']}；"
        f"alpha={report['vim']['alpha']:.8g}。协方差在 `feature-u` 上计算，不再减均值。",
        f"- 训练集平均最大 logit={report['vim']['training_max_logit_mean']:.8g}，按原式得到负 alpha；"
        "不取绝对值，也不在开发集重新调符号。负 alpha 使残差增大时该项反而降低 OOD 分数，"
        "所以完整 ViM 必须与单独 Residual 分开解释。",
        "- OOD 分数为 `alpha * residual - logsumexp(logits)`；同时单列仅零空间范数的 Query Residual，"
        "用于区分残差本身与 ViM 组合的贡献。",
        f"- 开发缓存 {report['vim']['cache_rows']} 行，缺失 {report['vim']['rows_missing']}、"
        f"重复 {report['vim']['rows_duplicated']}；query logits 最大重建误差 "
        f"{report['vim']['query_logits_max_abs_error']:.6g}。", "",
        "## 全部方法：完整源真值实例", "",
        *metric_table(report["method_order"], metrics), "",
        "## 全部方法：已匹配实例", "",
        *metric_table(report["method_order"], covered), "",
        "## 限制", "",
        "- 当前是单次开发集、单训练种子的探索性证据，没有置信区间或统计显著性结论。",
        "- 未知实例仅由少数留出类构成，不能据此宣称跨未知类普遍有效。",
        "- ViM 是检测器 query 适配，不是图像分类架构的逐项复现；实例经验 CDF 只统一方向，不是校准概率。",
        "- 已匹配子集仅作敏感性诊断，不能替代保留所有未匹配真值的主表；未运行最终集。", "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
