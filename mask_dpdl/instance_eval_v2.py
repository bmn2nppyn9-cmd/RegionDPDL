"""Fixed-protocol instance-level evaluation over full-population compact dumps.

Mirrors the instance_final evaluation semantics: clip boxes to the image,
class-agnostic box NMS (IoU 0.5) ordered by composite confidence, frozen
validity gate V >= tau_v, then a score threshold splits the survivors into an
unknown branch (greedy matched against all GT; holdout-class matches are TP,
others FP) and a known branch (per-class confidence-ordered greedy matching
against known GT of the same predicted class; class-correct TP only).

The per-image geometry (boxes, NMS keep set, V-valid rows, IoU vs transformed
GT) is precomputed once per validation set, so any scalar score vector S can
be evaluated cheaply: one FROC pass plus one fixed operating point pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 4 or b.shape[1] != 4:
        raise ValueError("boxes must be (N,4) xyxy")
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:])
                    - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(2)
    union = (np.maximum(a[:, 2:] - a[:, :2], 0).prod(1)[:, None]
             + np.maximum(b[:, 2:] - b[:, :2], 0).prod(1)[None, :] - inter)
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def class_agnostic_nms(boxes, confidence, threshold=0.5):
    boxes = np.asarray(boxes, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if len(boxes) != len(confidence):
        raise ValueError("boxes and confidence must align")
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    order = np.lexsort((np.arange(len(boxes)), -confidence))
    order = order[area[order] > 0]
    kept = []
    while len(order):
        q = int(order[0])
        kept.append(q)
        rest = order[1:]
        order = rest[iou_matrix(boxes[q:q + 1], boxes[rest])[0] <= threshold]
    return np.asarray(kept, dtype=int)


class ValidationGeometry:
    """Per-image precomputed geometry for one validation set (all folds pooled)."""

    def __init__(self, images, holdout, known_original_ids):
        """images: list of per-image dump dicts (already loaded). Each dump may
        carry its own "holdout" (fold-specific) and "known_map" (original ->
        fold-local class) keys; otherwise the constructor-wide values are used."""
        self.images = []
        self.unknown_gt_total = 0
        self.known_gt_total = 0
        self.num_images = 0
        for dump in images:
            boxes = np.asarray(dump["boxes"], dtype=np.float64).copy()
            h = float(dump["height"])
            w = float(dump["width"])
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
            confidence = np.asarray(dump["confidence"], dtype=np.float64)
            nearest = np.asarray(dump["known_distances"], dtype=np.float32).argmin(1)
            gt_boxes = np.asarray(dump["gt_boxes"], dtype=np.float64).reshape(-1, 4)
            gt_classes = np.asarray(dump["gt_classes"], dtype=np.int64)
            per_holdout = int(dump.get("holdout", holdout))
            known_map = dump.get("known_map")
            if known_map is None and known_original_ids is not None:
                known_map = {int(o): i for i, o in enumerate(known_original_ids)}
            entry = {
                "boxes": boxes, "confidence": confidence, "nearest": nearest,
                "gt_boxes": gt_boxes, "gt_classes": gt_classes,
                "holdout": per_holdout, "known_map": known_map,
                "n": len(boxes), "keep": None, "valid": None, "mat": None,
                "mat_unk": None, "unk_gt_positions": None,
                "best_gt": None, "best_iou": None,
            }
            self.images.append(entry)
            self.unknown_gt_total += int((gt_classes == per_holdout).sum())
            if known_map:
                self.known_gt_total += int(np.isin(gt_classes, list(known_map)).sum())
            self.num_images += 1

    def set_validity(self, validity_vectors, *, prefiltered=False):
        """validity_vectors: list aligned to images of float arrays (V per row)."""
        for entry, v in zip(self.images, validity_vectors):
            v = np.asarray(v, dtype=np.float64)
            keep = (np.arange(entry["n"]) if prefiltered else
                    class_agnostic_nms(entry["boxes"], entry["confidence"], 0.5))
            valid = np.sort(keep[v[keep] >= float(self.tau_v)])
            mat = iou_matrix(entry["boxes"][valid], entry["gt_boxes"])
            is_unk_gt = entry["gt_classes"] == entry["holdout"]
            unk_mat = mat[:, is_unk_gt]
            unk_positions = np.flatnonzero(is_unk_gt)
            if unk_mat.shape[1]:
                best_idx = unk_mat.argmax(1)
                best_iou = unk_mat[np.arange(len(valid)), best_idx]
                best_gt = unk_positions[best_idx]
            else:
                best_idx = np.full(len(valid), -1, dtype=np.int64)
                best_iou = np.zeros(len(valid))
                best_gt = np.full(len(valid), -1, dtype=np.int64)
            entry["keep"] = keep
            entry["valid"] = valid
            entry["mat"] = mat
            entry["mat_unk"] = unk_mat
            entry["unk_gt_positions"] = unk_positions
            entry["best_gt"] = best_gt
            entry["best_iou"] = best_iou

    def set_tau_v(self, tau_v):
        self.tau_v = float(tau_v)


def _fixed_operating_point(geometry, scores, threshold):
    """Scores: list aligned to images (per-row arrays); threshold scalar or
    per-image arrays. Returns aggregate dict.

    Unknown branch matches against unknown GT only (mirroring instance_final);
    every unknown-branch prediction that fails to claim an unknown GT is FP.
    Known branch matches per predicted class against known GT of the same
    fold-local class, ordered by confidence; only class-correct matches are TP.
    """
    scalar = np.isscalar(threshold)
    unknown_tp = unknown_fp = 0
    known_correct_tp = known_fp = 0
    unknown_pred = known_pred = 0
    for i, (entry, s) in enumerate(zip(geometry.images, scores)):
        s = np.asarray(s, dtype=np.float64)
        t = threshold if scalar else np.asarray(threshold[i], dtype=np.float64)
        valid = entry["valid"]
        mat = entry["mat"]
        mat_unk = entry["mat_unk"]
        gt_classes = entry["gt_classes"]
        holdout = entry["holdout"]
        fold_local = entry["known_map"] or {}
        cutoff = t if scalar else t[valid]
        unknown_q = valid[s[valid] >= cutoff]
        known_q = valid[s[valid] < cutoff]
        unknown_pred += len(unknown_q)
        known_pred += len(known_q)
        used_unknown = set()
        uq_sorted = unknown_q[np.lexsort((unknown_q, -s[unknown_q]))]
        unk_positions = entry["unk_gt_positions"]
        for q in uq_sorted:
            row_unk = mat_unk[np.searchsorted(valid, q)]
            allowed = [p for p in range(len(unk_positions)) if unk_positions[p] not in used_unknown]
            best = int(allowed[int(np.argmax(row_unk[allowed]))] if allowed else -1)
            if best >= 0 and row_unk[best] >= 0.5:
                used_unknown.add(int(unk_positions[best]))
                unknown_tp += 1
            else:
                unknown_fp += 1
        used_known = set()
        for local_class in sorted(set(fold_local.values())):
            class_gt = [g for g in range(len(gt_classes))
                        if int(gt_classes[g]) != holdout
                        and fold_local.get(int(gt_classes[g])) == local_class]
            class_q = [int(q) for q in known_q
                       if int(entry["nearest"][q]) == local_class]
            if not class_gt:
                known_fp += len(class_q)
                continue
            class_q.sort(key=lambda q: -float(entry["confidence"][q]))
            for q in class_q:
                row = mat[np.searchsorted(valid, q)]
                allowed = [g for g in class_gt if g not in used_known]
                best = int(allowed[int(np.argmax(row[allowed]))] if allowed else -1)
                if best >= 0 and row[best] >= 0.5:
                    used_known.add(best)
                    known_correct_tp += 1
                else:
                    known_fp += 1
    n_images = geometry.num_images
    unknown_gt = geometry.unknown_gt_total
    known_gt = geometry.known_gt_total
    return dict(
        unknown_tp=unknown_tp, unknown_fp=unknown_fp, unknown_predictions=unknown_pred,
        known_correct_tp=known_correct_tp, known_fp=known_fp, known_predictions=known_pred,
        unknown_recall=unknown_tp / unknown_gt if unknown_gt else 0.0,
        unknown_precision=unknown_tp / unknown_pred if unknown_pred else 0.0,
        unknown_fp_per_tile=unknown_fp / n_images if n_images else 0.0,
        known_correct_recall=known_correct_tp / known_gt if known_gt else 0.0,
        known_fp_per_tile=known_fp / n_images if n_images else 0.0,
        total_fp_per_tile=(unknown_fp + known_fp) / n_images if n_images else 0.0,
        unknown_gt=unknown_gt, known_gt=known_gt, images=n_images,
    )


def _froc_curve(geometry, scores):
    """Incremental greedy FROC over V-valid rows sorted by score desc.

    scores: list aligned to images. Events keep tied-score groups together and
    only emit curve endpoints after a full tied group, mirroring instance_final.
    """
    events = []
    for idx, (entry, s) in enumerate(zip(geometry.images, scores)):
        s = np.asarray(s, dtype=np.float64)
        valid = entry["valid"]
        for pos, q in enumerate(valid):
            events.append((float(s[q]), idx, pos))
    if not events:
        return []
    events.sort(key=lambda z: (-z[0], z[1], z[2]))
    used = [set() for _ in geometry.images]
    tp = fp = 0
    curve = []
    g_total = geometry.unknown_gt_total
    n_images = geometry.num_images
    for j, (score, idx, pos) in enumerate(events):
        entry = geometry.images[idx]
        best_g = int(entry["best_gt"][pos])
        best_i = float(entry["best_iou"][pos])
        if best_i >= 0.5 and best_g in used[idx]:
            available = [k for k, g in enumerate(entry["unk_gt_positions"]) if g not in used[idx]]
            if available:
                overlap = entry["mat_unk"][pos, available]
                k = int(np.argmax(overlap))
                best_g = int(entry["unk_gt_positions"][available[k]])
                best_i = float(overlap[k])
        if best_i >= 0.5 and best_g not in used[idx]:
            used[idx].add(best_g)
            tp += 1
        else:
            fp += 1
        if j + 1 == len(events) or events[j + 1][0] != score:
            curve.append(dict(threshold=score, tp=tp, fp=fp,
                              recall=tp / g_total if g_total else 0.0,
                              fp_per_tile=fp / n_images if n_images else 0.0))
    return curve


def recall_at_budget(curve, budget):
    eligible = [r for r in curve if r["fp_per_tile"] <= budget]
    return eligible[-1]["recall"] if eligible else 0.0


def evaluate_scoring(geometry, scores, threshold, budgets=(0.1, 0.5, 1.0, 2.0, 5.0)):
    fixed = _fixed_operating_point(geometry, scores, threshold)
    curve = _froc_curve(geometry, scores)
    budget_recall = {str(b): recall_at_budget(curve, b) for b in budgets}
    return dict(fixed=fixed, budget_recall=budget_recall, curve_length=len(curve))
