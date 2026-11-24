#!/usr/bin/env python3
"""Evaluate cached RegionDPDL scores at region and recoverable instance levels.

The existing v1 caches have no GT id. Exact instance recovery is therefore
restricted to images with one annotation of that original class. No target-OOD
fitting, detector inference, or model training is performed by this script.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_region_dpdl import load_region_model
from mask_dpdl.data import CandidateCache
from mask_dpdl.distance_baselines import (
    DISTANCE_METHODS, SCORE_METHODS, empirical_ood_score, feature_distances,
    fit_distance_baselines, validate_fit,
)
from mask_dpdl.metrics import binary_metrics


METHOD_LABELS = {
    "B": "桥接 B",
    "source_prototype": "无桥接＋已学习原型",
    "raw_centroid": "原始特征＋类质心",
    "raw_mahalanobis": "原始特征＋共享马氏",
    "source_centroid": "无桥接＋类质心",
    "source_mahalanobis": "无桥接＋共享马氏",
    "1-confidence": "1－置信度",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/OpenSet5")
    parser.add_argument("--split", default="ood_dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-output", type=Path, required=True)
    parser.add_argument("--max-fit-per-class", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def instance_population(known: dict, unknown: dict | None = None) -> list[dict]:
    """Keep only GT whose original class is unique within its image."""
    images = {int(image["id"]): image for image in known["images"]}
    grouped = defaultdict(list)
    for source, document, offset in (
        ("known", known, 0),
        ("unknown", unknown, len(known["categories"])),
    ):
        if document is None:
            continue
        expected_ids = list(range(1, len(document["categories"]) + 1))
        actual_ids = sorted(int(category["id"]) for category in document["categories"])
        if actual_ids != expected_ids:
            raise ValueError(f"Expected contiguous category ids in {source} annotations")
        category_names = {int(category["id"]): category["name"]
                          for category in document["categories"]}
        for annotation in document["annotations"]:
            original_class = offset + int(annotation["category_id"]) - 1
            image_id = int(annotation["image_id"])
            grouped[(image_id, original_class)].append({
                "gt_id": f"{source}:{annotation.get('id', len(grouped[(image_id, original_class)]))}",
                "image_id": image_id,
                "parent_id": str(images[image_id].get("parent_id", image_id)),
                "original_class": original_class,
                "class_name": category_names[int(annotation["category_id"])],
                "target": int(source == "unknown"),
                "source": source,
            })
    population = []
    for (image_id, original_class), annotations in grouped.items():
        for annotation in annotations:
            annotation["same_class_annotations_in_image"] = len(annotations)
            annotation["recoverable"] = len(annotations) == 1
            population.append(annotation)
    return population


def population_summary(population: list[dict]) -> dict:
    recoverable = [record for record in population if record["recoverable"]]
    return {
        "all_annotations": len(population),
        "all_known": sum(record["target"] == 0 for record in population),
        "all_unknown": sum(record["target"] == 1 for record in population),
        "recoverable_annotations": len(recoverable),
        "recoverable_known": sum(record["target"] == 0 for record in recoverable),
        "recoverable_unknown": sum(record["target"] == 1 for record in recoverable),
        "ambiguous_annotations": len(population) - len(recoverable),
        "recoverable_per_class": {
            name: {
                "total": sum(record["class_name"] == name for record in population),
                "recoverable": sum(record["class_name"] == name for record in recoverable),
            }
            for name in sorted({record["class_name"] for record in population})
        },
    }


def select_valid_regions(scores: dict) -> torch.Tensor:
    valid = scores["valid"].long() == 1
    known = (scores["known_class_id"].long() >= 0) & (scores["unknown"].long() == 0)
    unknown = (scores["known_class_id"].long() == -2) & (scores["unknown"].long() == 1)
    selected = valid & (known | unknown)
    if not bool((scores["class_id"][selected] >= 0).all()):
        raise ValueError("Selected regions must have nonnegative original class ids")
    return selected


@torch.no_grad()
def score_selected_features(model, scores: dict, cache: Path, selected: torch.Tensor,
                            fit: dict, device: torch.device, batch_size: int) -> dict:
    indices = selected.nonzero(as_tuple=False).flatten()
    dataset = CandidateCache(cache)
    if len(dataset) != len(selected):
        raise ValueError("Score cache and feature cache have different region counts")
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    collected = {name: [] for name in DISTANCE_METHODS if name != "B"}
    offset = 0
    for batch in loader:
        count = len(batch["features"])
        expected = indices[offset:offset + count]
        for name in ("image_id", "query_id", "class_id", "known_class_id", "unknown", "valid"):
            if not torch.equal(batch[name].cpu(), scores[name][expected].cpu()):
                raise RuntimeError(f"Feature cache and scores are misaligned for {name}")
        distances = feature_distances(model, batch["features"].to(device), fit, include_bridge=False)
        for name in collected:
            collected[name].append(distances[name].cpu())
        offset += count
    result = {name: torch.cat(values) for name, values in collected.items()}
    result["B"] = scores["B"][selected].float().cpu()
    result["1-confidence"] = 1.0 - scores["confidence"][selected].float().cpu()
    return result


def recover_instance_scores(population: list[dict], scores: dict, selected: torch.Tensor,
                            region_scores: dict, fit: dict) -> list[dict]:
    """Choose the most known-like query per exact GT; unmatched GT gets OOD=1."""
    by_key = defaultdict(list)
    image_ids = scores["image_id"][selected].cpu().tolist()
    class_ids = scores["class_id"][selected].cpu().tolist()
    seen_queries = set()
    for index, (image_id, class_id) in enumerate(zip(image_ids, class_ids)):
        query_identity = (image_id, int(scores["query_id"][selected][index]))
        if query_identity in seen_queries:
            raise ValueError(f"A query occurs more than once in the evaluation cache: {query_identity}")
        seen_queries.add(query_identity)
        by_key[(image_id, class_id)].append(index)
    unknown_scores = {}
    for name in DISTANCE_METHODS:
        unknown_scores[name] = empirical_ood_score(region_scores[name], fit["references"][name])
    unknown_scores["1-confidence"] = region_scores["1-confidence"].cpu()
    rows = []
    for record in population:
        if not record["recoverable"]:
            continue
        candidates = by_key.get((record["image_id"], record["original_class"]), [])
        for name in SCORE_METHODS:
            if candidates:
                candidate_scores = unknown_scores[name][candidates]
                best_position = int(candidate_scores.argmin())
                selected_index = candidates[best_position]
                ood_score = float(candidate_scores[best_position])
                query_id = int(scores["query_id"][selected][selected_index])
                mask_iou = float(scores["iou"][selected][selected_index])
            else:
                ood_score, query_id, mask_iou = 1.0, -1, 0.0
            rows.append({
                **record,
                "method": name,
                "ood_score": ood_score,
                "covered": bool(candidates),
                "selected_query_id": query_id,
                "selected_mask_iou": mask_iou,
            })
    return rows


def metric_subsets(rows: list[dict]) -> dict:
    metrics = {}
    for name in SCORE_METHODS:
        method_rows = [row for row in rows if row["method"] == name]
        targets = torch.tensor([row["target"] for row in method_rows])
        values = torch.tensor([row["ood_score"] for row in method_rows])
        metrics[name] = binary_metrics(values, targets)
    return metrics


def per_unknown_class_metrics(rows: list[dict], level: str) -> dict:
    result = {}
    for name in SCORE_METHODS:
        method_rows = [row for row in rows if row["method"] == name]
        known_rows = [row for row in method_rows if row["target"] == 0]
        result[name] = {}
        for class_name in sorted({row["class_name"] for row in method_rows if row["target"] == 1}):
            unknown_rows = [row for row in method_rows
                            if row["target"] == 1 and row["class_name"] == class_name]
            subset = known_rows + unknown_rows
            result[name][class_name] = binary_metrics(
                torch.tensor([row["ood_score"] for row in subset]),
                torch.tensor([row["target"] for row in subset]),
            )
    return result


def coverage_summary(rows: list[dict]) -> dict:
    # Coverage is method-independent; B is only a convenient unique row copy.
    unique = [row for row in rows if row["method"] == "B"]
    by_class = {}
    for class_name in sorted({row["class_name"] for row in unique}):
        subset = [row for row in unique if row["class_name"] == class_name]
        covered = sum(row["covered"] for row in subset)
        by_class[class_name] = {
            "target": subset[0]["target"], "instances": len(subset), "covered": covered,
            "coverage": covered / len(subset) if subset else None,
        }
    return {
        "instances": len(unique),
        "covered": sum(row["covered"] for row in unique),
        "coverage": sum(row["covered"] for row in unique) / len(unique) if unique else None,
        "per_class": by_class,
    }


def region_rows(region_scores: dict, scores: dict, selected: torch.Tensor,
                class_names: list[str]) -> list[dict]:
    rows = []
    for name in SCORE_METHODS:
        values = region_scores[name].cpu()
        for index in range(len(values)):
            original_class = int(scores["class_id"][selected][index])
            rows.append({
                "method": name,
                "target": int(scores["unknown"][selected][index]),
                "class_name": class_names[original_class],
                "ood_score": float(values[index]),
                "covered": True,
            })
    return rows


def deltas(metrics: dict) -> dict:
    result = {}
    for name in SCORE_METHODS:
        if name == "B":
            continue
        result[f"B_minus_{name}"] = {
            "auroc": metrics["B"]["auroc"] - metrics[name]["auroc"],
            "auprc": metrics["B"]["auprc"] - metrics[name]["auprc"],
            "fpr95": metrics["B"]["fpr95"] - metrics[name]["fpr95"],
        }
    return result


def write_report(report: dict, output: Path) -> None:
    lines = [
        "# RegionDPDL 逐实例与特征距离对照", "",
        "## 口径与边界", "",
        "本次只读取现有特征缓存和已保存模型，没有启动检测器推理或任何训练。"
        "普通距离仅在训练缓存的已知区域上拟合；测试 OOD 不参与拟合、阈值选择或协方差估计。", "",
        "现有 v1 缓存没有 `gt_id`。只有同一图块内该原始类别恰有一个真值时，才能精确恢复缓存的 `best_gt`；"
        "其余同类多标注实例不进入逐实例主表。因此逐实例结果是**可精确回溯子集**，不是完整全量端到端评估。", "",
        "每个真值取最偏已知的一个缓存 query，避免重复 query 放大样本数；没有缓存候选的真值记未知分数 1。"
        "距离分数用训练已知区域的经验 CDF 变换，只统一方向和覆盖处理，不代表校准概率。", "",
        "## 全部有效缓存区域", "",
        f"同一集合包含 {report['region']['counts']['known']:,} 个已知区域和 "
        f"{report['region']['counts']['unknown']:,} 个未知区域；这张表仍有重复 query，仅作对照。", "",
        "| 方法 | AUROC | AUPR-Out | FPR95 |", "| --- | ---: | ---: | ---: |",
    ]
    for name in SCORE_METHODS:
        metric = report["region"]["metrics"][name]
        lines.append(f"| {METHOD_LABELS[name]} | {metric['auroc']:.4f} | "
                     f"{metric['auprc']:.4f} | {metric['fpr95']:.4f} |")
    counts = report["instance"]["population"]
    lines.extend([
        "", "## 可精确回溯真值实例", "",
        f"全量 {counts['all_annotations']:,} 个标注中，可精确回溯 {counts['recoverable_annotations']:,} 个："
        f"已知 {counts['recoverable_known']:,}、未知 {counts['recoverable_unknown']:,}。"
        f"候选覆盖 {report['instance']['coverage']['covered']:,}/"
        f"{report['instance']['coverage']['instances']:,}，未覆盖实例已保留。", "",
        "| 方法 | AUROC | AUPR-Out | FPR95 |", "| --- | ---: | ---: | ---: |",
    ])
    for name in SCORE_METHODS:
        metric = report["instance"]["metrics"][name]
        lines.append(f"| {METHOD_LABELS[name]} | {metric['auroc']:.4f} | "
                     f"{metric['auprc']:.4f} | {metric['fpr95']:.4f} |")
    lines.extend([
        "", "## 未知类别覆盖", "",
        "| 类别 | 可回溯实例 | 缓存覆盖 | 覆盖率 |", "| --- | ---: | ---: | ---: |",
    ])
    for name, value in report["instance"]["coverage"]["per_class"].items():
        if value["target"] == 1:
            lines.append(f"| {name} | {value['instances']} | {value['covered']} | "
                         f"{value['coverage']:.2%} |")
    lines.extend([
        "", "## 已覆盖实例的敏感性诊断", "",
        "仅保留有缓存候选的可回溯实例；这是检查未覆盖记分影响的辅助结果，不替代上方保留全部实例的主表。", "",
        "| 方法 | 已知／未知 | AUROC | AUPR-Out | FPR95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, metric in report["instance"]["covered_only_diagnostics"]["metrics"].items():
        lines.append(f"| {METHOD_LABELS[name]} | {metric['negatives']}／{metric['positives']} | "
                     f"{metric['auroc']:.4f} | {metric['auprc']:.4f} | {metric['fpr95']:.4f} |")
    lines.extend([
        "", "## 解释限制", "",
        "- 缓存覆盖极低的未知类，其主表指标主要反映未覆盖记分，不能作为逐类识别能力证据。",
        "- 无桥接对照是冻结已训练编码器和原型后的后验消融，不是从头训练的无桥接模型。",
        "- 可回溯子集改变了各类别占比，不能把该表直接替代全量实例指标；完整口径需在新缓存中保存 `gt_id`。",
        "- 每图块每类的正 query 上限由缓存生成参数决定（默认 16），覆盖率不是检测器的完整召回率。",
        "- 若该 split 曾参与模型选择，其结果只能作为开发证据，不应称为未触碰的最终确认。",
        "- 稀有未知类单列指标见 `metrics.json`，样本过少时不作稳定结论。", "",
    ])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    args.fit_output.parent.mkdir(parents=True, exist_ok=True)
    model = load_region_model(args.model, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if args.fit_output.exists():
        fit = torch.load(args.fit_output, map_location="cpu", weights_only=False)
    else:
        fit = fit_distance_baselines(
            model, args.train_cache, args.model, args.max_fit_per_class,
            args.seed, str(device), args.batch_size,
        )
        atomic_torch_save(fit, args.fit_output)
    validate_fit(model, fit, args.model)
    payload = torch.load(args.scores, map_location="cpu", weights_only=False, mmap=True)
    metadata = payload.get("metadata", {})
    if metadata.get("fit_normalizer") is not False:
        raise ValueError("Expected an evaluation score cache without normalizer refitting")
    if Path(metadata.get("cache", "")) != args.cache.resolve():
        raise ValueError("The saved scores refer to a different feature cache")
    if Path(metadata.get("model", "")) != args.model.resolve():
        raise ValueError("The saved scores refer to a different RegionDPDL model")
    scores = {key: value for key, value in payload.items() if key != "metadata"}
    selected = select_valid_regions(scores)
    region_scores = score_selected_features(
        model, scores, args.cache, selected, fit, device, args.batch_size
    )
    known_document = load_json(args.data_root / args.split / "instances.json")
    unknown_path = args.data_root / args.split / "unknown_instances.json"
    unknown_document = load_json(unknown_path) if unknown_path.exists() else None
    population = instance_population(known_document, unknown_document)
    class_names = list(CandidateCache(args.cache).manifest["known_classes"] +
                       CandidateCache(args.cache).manifest.get("unknown_classes", []))
    if max(record["original_class"] for record in population) >= len(class_names):
        raise ValueError("Annotation classes exceed cache class metadata")
    rows = recover_instance_scores(population, scores, selected, region_scores, fit)
    flat_region_rows = region_rows(region_scores, scores, selected, class_names)
    targets = scores["unknown"][selected].long()
    report = {
        "level": "region_and_recoverable_instance",
        "split": args.split,
        "model": str(args.model.resolve()),
        "training_cache": str(args.train_cache.resolve()),
        "evaluation_cache": str(args.cache.resolve()),
        "score_cache": str(args.scores.resolve()),
        "fit": {
            key: value for key, value in fit.items()
            if key not in ("raw", "source", "references")
        },
        "protocol": {
            "region": "All valid known/unknown cached regions; repeated queries remain.",
            "instance_recovery": "Only one GT of the same original class in the image; exact best_gt recovery without gt_id.",
            "instance_aggregation": "Minimum OOD score (most known-like query) per recoverable GT; no duplicate queries per GT.",
            "unmatched": "OOD score 1; unmatched instances remain in both known and unknown populations.",
            "distance_scaling": "Empirical CDF fitted on known training regions only; monotonic, not calibrated probability.",
            "ordinary_fit": "Known training regions only; no OOD fitting or threshold tuning; no optimizer/training.",
            "bridge_ablation": "Post-hoc source=encoder(features) with bridge bypassed; not a separately retrained model.",
        },
        "region": {
            "counts": {
                "selected": int(selected.sum()),
                "known": int((targets == 0).sum()),
                "unknown": int((targets == 1).sum()),
            },
            "metrics": {name: binary_metrics(region_scores[name], targets) for name in SCORE_METHODS},
            "per_unknown_class": per_unknown_class_metrics(flat_region_rows, "region"),
        },
        "instance": {
            "population": population_summary(population),
            "coverage": coverage_summary(rows),
            "metrics": metric_subsets(rows),
            "per_unknown_class": per_unknown_class_metrics(rows, "instance"),
            "covered_only_diagnostics": {
                "selection_rule": "Only covered recoverable GT; secondary sensitivity diagnostic, not the primary metric.",
                "metrics": metric_subsets([row for row in rows if row["covered"]]),
            },
        },
        "limitations": [
            "Recoverable-instance results are not full-population end-to-end metrics because v1 caches lack gt_id.",
            "Class composition differs between all annotations and the recoverable subset.",
            "Coverage is conditioned on at most 16 positive queries per original class per image.",
            "ood_final has already been inspected and is development evidence, not an untouched final confirmation.",
        ],
    }
    report["region"]["B_deltas"] = deltas(report["region"]["metrics"])
    report["instance"]["B_deltas"] = deltas(report["instance"]["metrics"])
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = ["gt_id", "image_id", "parent_id", "source", "original_class", "class_name",
              "target", "recoverable", "same_class_annotations_in_image", "method",
              "ood_score", "covered", "selected_query_id", "selected_mask_iou"]
    with (args.output / "instance_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atomic_torch_save({"region_scores": region_scores, "selected_indices": selected.nonzero().flatten(),
                       "fit_output": str(args.fit_output.resolve())}, args.output / "region_scores.pt")
    write_report(report, args.output)
    print(json.dumps({"fit": report["fit"], "region": report["region"]["metrics"],
                      "instance_population": report["instance"]["population"],
                      "coverage": report["instance"]["coverage"],
                      "instance": report["instance"]["metrics"],
                      "B_deltas": report["instance"]["B_deltas"],
                      "output": str(args.output)}, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
