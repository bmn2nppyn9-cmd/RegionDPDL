"""Instance-aware v2 residual-head training with parent CV and internal
calibration/validation, pre-registered instance-level selection and stop-loss.

Training signal: LOCO pseudo-unknown classes only. Instance-level sampling uses
one representative query per source GT (greedy one-to-one winner preferred).
The loss adds a pseudo-unknown vs background pairwise ranking term. Thresholds
are fitted on internal calibration parents (every k-th training parent); the
held-out 1/5 parent group is evaluated under the fixed instance protocol on the
full-population compact dumps. Target OOD classes and final labels are never
read by this script.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from mask_dpdl.residual_utility import ResidualUtilityHead
from mask_dpdl.residual_v2 import (
    InstanceBalancedSampler,
    instance_representatives,
    load_fold_scores_v2,
    parent_group,
    canonical_parent,
    residual_v2_loss,
)
from mask_dpdl.utility_gate import (
    fit_feature_calibration,
    load_utility_gate,
    retention_threshold,
    utility_features,
)
from mask_dpdl.instance_eval_v2 import ValidationGeometry, class_agnostic_nms, evaluate_scoring
from mask_dpdl.reproducibility import atomic_json, environment_record, file_record

LAMBDAS = [0.025, 0.05, 0.1]
BETAS = [0.0, 0.25, 0.5, 1.0]
RANK_SCHEDULE = [5, 10, 15, 20, 25]
INSTANCE_SCHEDULE = [10, 25]
BUDGETS = (0.1, 0.5, 1.0, 2.0, 5.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-root", type=Path, required=True,
                        help="Directory holding fold_0..fold_4 score dumps written by fit_vccg_conformal.py")
    parser.add_argument("--full-root", type=Path, default=None,
                        help="Directory containing full_fold_* dump subdirs (defaults to fold-root)")
    parser.add_argument("--legacy-gate", type=Path, required=True,
                        help="Locked utility-gate checkpoint providing the validity head and tau_v")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="Validation score cache used to calibrate the final head (--finalize only)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deployment-reference", type=Path, default=None,
                        help="Training-population score cache for deployment references (--finalize only)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=768,
                        help="Multiple of 3; split equally known/unknown/background")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--parent-cap-fraction", type=float, default=0.05)
    parser.add_argument("--cal-parents-every", type=int, default=5,
                        help="Every k-th training parent is internal calibration (default one fifth)")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--num-seeds", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Continue after the last completed CV group")
    parser.add_argument("--finalize", action="store_true",
                        help="After selection, refit on all training parents and calibrate on the val calibration cache")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny end-to-end smoke: group 0 only, 2 epochs, 2 steps, 1 seed")
    return parser.parse_args()


def fast_ranking(scores, targets):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    npos = int(y.sum())
    nneg = len(y) - npos
    if not npos or not nneg:
        raise ValueError("Both known and pseudo-unknown required for ranking")
    order = np.argsort(-s, kind="stable")
    s = s[order]
    y = y[order]
    end = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(y)[end]
    fp = 1 + end - tp
    tpr = tp / npos
    fpr = fp / nneg
    return dict(auroc=float(np.sum(np.diff(np.r_[0.0, fpr]) * (np.r_[0.0, tpr[:-1]] + tpr) / 2)),
                ap=float(np.sum(np.diff(np.r_[0.0, tpr]) * tp / (tp + fp))),
                fpr95=float(fpr[np.flatnonzero(tpr >= 0.95)[0]]),
                count=len(y))


def thresholds_by_predicted_class(scores, predicted, retention):
    fallback = retention_threshold(scores, retention)
    result = []
    for class_id in range(5):
        selected = scores[predicted == class_id]
        result.append(retention_threshold(selected, retention)
                      if len(selected) >= 20 else fallback)
    return result


def dedupe(seq):
    return list(dict.fromkeys(seq))


@torch.no_grad()
def legacy_scores(gate, features, p_known):
    outputs = []
    for batch, prob in zip(features.split(32768), p_known.split(32768)):
        norm = (batch.to(gate.feature_center.device) - gate.feature_center) / gate.feature_scale
        learned = gate.unknown_head(norm).sigmoid().cpu()
        baseline = 1.0 - prob.max(dim=1).values
        outputs.append((1.0 - gate.blend_weight) * baseline + gate.blend_weight * learned)
    return torch.cat(outputs)


def prepare_fold(payload, group, cal_parents_every, common_parents=None):
    valid = payload["valid"].numpy().astype(bool)
    unknown = payload["unknown"].numpy().astype(bool)
    parents = np.asarray([canonical_parent(p) for p in payload["parent_id"]], dtype=object)
    groups = parent_group(parents)
    known_valid = valid & ~unknown
    universe = sorted(set(parents) if common_parents is None else common_parents)
    train_parents = [p for p, g in zip(universe, parent_group(universe)) if g != group]
    cal_set = set(train_parents[::cal_parents_every])
    in_cal = np.fromiter((p in cal_set for p in parents), dtype=bool, count=len(parents))
    is_train = known_valid & (groups != group) & ~in_cal
    is_utrain = valid & unknown & (groups != group) & ~in_cal
    is_cal = known_valid & (groups != group) & in_cal
    is_val = valid & (groups == group)
    bg_rows = np.flatnonzero(~valid & (groups != group) & ~in_cal)
    val_images = sorted({(int(s), int(i))
                         for s, i, g in zip(payload["split_id"].numpy(),
                                            payload["image_id"].numpy(), groups)
                         if g == group})
    return is_train, is_utrain, is_cal, is_val, bg_rows, val_images, cal_set


def split_by_images(fold_arrays, fold_counts):
    """Flatten per-fold concatenated arrays into per-image arrays (fold order)."""
    out = []
    for arr, counts in zip(fold_arrays, fold_counts):
        start = 0
        for c in counts:
            out.append(arr[start:start + c])
            start += c
    return out


@torch.no_grad()
def load_validation_images(payload, val_images, full_dir, gate=None):
    query_fields = ("a", "b_endpoint", "b_delta", "class_confidence", "confidence",
                    "mask_quality", "mask_area", "ring_area", "known_distances",
                    "same_class_delta", "boxes")
    dumps = []
    for start in range(0, len(val_images), 64):
        batch = []
        for split_id, image_id in val_images[start:start + 64]:
            path = Path(full_dir) / f"split{split_id}_{int(image_id):08d}.npz"
            with np.load(path) as z:
                batch.append({k: z[k] for k in (*query_fields, "height", "width", "gt_boxes", "gt_classes")})
        if gate is not None:
            device = gate.feature_center.device
            inputs = [torch.from_numpy(np.concatenate([d[k] for d in batch])).float().to(device)
                      for k in ("a", "b_endpoint", "b_delta", "class_confidence", "mask_quality")]
            valid = (gate.validity(*inputs).sigmoid() >= gate.tau_v).cpu().numpy()
            offset = 0
            for dump in batch:
                boxes = dump["boxes"].copy()
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, int(dump["width"]))
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, int(dump["height"]))
                keep = class_agnostic_nms(boxes, dump["confidence"], 0.5)
                keep = np.sort(keep[valid[offset + keep]])
                offset += len(boxes)
                for k in query_fields:
                    dump[k] = dump[k][keep]
        dumps.extend(batch)
    concat = {}
    for name in ["a", "b_endpoint", "b_delta", "class_confidence", "confidence",
                 "mask_quality", "mask_area", "ring_area", "known_distances",
                 "same_class_delta"]:
        concat[name] = np.concatenate([d[name] for d in dumps], axis=0)
    for dump in dumps:
        dump["gt_boxes"] = dump["gt_boxes"].reshape(-1, 4)
    return dumps, concat


def dump_features(concat, refs):
    payload = {
        "a": torch.from_numpy(concat["a"]),
        "b_endpoint": torch.from_numpy(concat["b_endpoint"]),
        "b_delta": torch.from_numpy(concat["b_delta"]),
        "class_confidence": torch.from_numpy(concat["class_confidence"]),
        "confidence": torch.from_numpy(concat["confidence"]),
        "mask_quality": torch.from_numpy(concat["mask_quality"]),
        "mask_area": torch.from_numpy(concat["mask_area"]),
        "ring_area": torch.from_numpy(concat["ring_area"]),
        "known_distances": torch.from_numpy(concat["known_distances"]),
        "same_class_delta": torch.from_numpy(concat["same_class_delta"]),
        "valid": torch.ones(len(concat["a"]), dtype=torch.uint8),
        "unknown": torch.zeros(len(concat["a"]), dtype=torch.uint8),
        "known_class_id": torch.zeros(len(concat["a"]), dtype=torch.long),
    }
    features, pvals = utility_features(payload, refs)
    return features, pvals


def correction_scores(head, features, b, strength, device):
    """S = B + lambda * tanh(h(z)) over a feature matrix."""
    with torch.no_grad():
        head.eval()
        pieces = []
        for start in range(0, len(features), 32768):
            f = features[start:start + (32768)].to(device)
            bb = b[start:start + (32768)].to(device)
            corr = head.head(f).tanh()
            pieces.append((bb + strength * corr).cpu())
        return torch.cat(pieces).numpy() if pieces else np.empty(0, dtype=np.float32)


def train_head_on_pools(head, optimizer, sampler, specs_counts, fold_feats, fold_b,
                        device, beta, steps_per_epoch):
    third = specs_counts
    for _ in range(steps_per_epoch):
        specs, tokens = sampler.sample_batch(third, third, third)
        scores = torch.empty(len(tokens), device=device)
        corrections = torch.empty(len(tokens), device=device)
        for fold_idx in range(len(fold_feats)):
            pos = [i for i, (fk, _) in enumerate(tokens) if fk == fold_idx]
            if not pos:
                continue
            rows = torch.tensor([row for (fk, row) in tokens if fk == fold_idx],
                                device=device)
            sc, corr = head(fold_feats[fold_idx][rows], fold_b[fold_idx][rows])
            pi = torch.tensor(pos, device=device)
            scores[pi] = sc
            corrections[pi] = corr
        known_idx = [i for i, (k, _) in enumerate(specs) if k == "known"]
        unk_idx = [i for i, (k, _) in enumerate(specs) if k == "unknown"]
        bg_idx = [i for i, (k, _) in enumerate(specs) if k == "background"]
        loss = residual_v2_loss(scores[known_idx], scores[unk_idx], scores[bg_idx],
                                corrections[unk_idx], beta=beta)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite residual loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def passing_background(gate, payload, rows):
    selected = []
    device = gate.feature_center.device
    for start in range(0, len(rows), 32768):
        ix = rows[start:start + 32768]
        args = [payload[key][ix].float().to(device)
                for key in ("a", "b_endpoint", "b_delta", "class_confidence", "mask_quality")]
        keep = gate.validity(*args).sigmoid().cpu().numpy() >= float(gate.tau_v)
        selected.extend(ix[keep])
    return np.asarray(selected, dtype=np.int64)


def build_pools(payload, fold, row_mask, extra_bg_rows):
    rows = np.flatnonzero(row_mask)
    reps = instance_representatives(payload["gt_id"], payload["matched_gt_id"],
                                    payload["confidence"], rows)
    # Model tables contain just representatives and eligible background. All
    # sampler tokens address this compact table, including background tokens.
    table = np.asarray(sorted(set(reps.values()).union(extra_bg_rows)), dtype=np.int64)
    positions = {int(row): (fold, i) for i, row in enumerate(table)}
    reps_tokens = {(fold, gt): positions[row] for gt, row in reps.items()}
    known_instances = {}
    unknown_instances = []
    for gt, row in reps.items():
        if int(payload["unknown"][row]):
            unknown_instances.append((fold, gt))
        else:
            known_instances.setdefault(int(payload["class_id"][row]), []).append((fold, gt))
    parent_of = {positions[row]: payload["parent_id"][row] for row in table}
    bg_tokens = [positions[row] for row in extra_bg_rows]
    return known_instances, unknown_instances, bg_tokens, parent_of, reps_tokens, table


def main():
    args = parse_args()
    if args.output.exists() and not args.resume:
        raise RuntimeError("Refusing to overwrite existing output")
    if args.batch_size < 3 or args.batch_size % 3:
        raise ValueError("batch-size must be a multiple of 3")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    full_root = args.full_root or args.fold_root
    device = torch.device(args.device)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def write(name, obj):
        atomic_json(args.output / name, obj)

    signature = dict(args={key: str(value) for key, value in vars(args).items()
                           if key not in ("resume", "output")},
                     code=[file_record(path)["sha256"] for path in (
                         Path(__file__), ROOT / "mask_dpdl/residual_v2.py",
                         ROOT / "mask_dpdl/instance_eval_v2.py", ROOT / "mask_dpdl/residual_utility.py")],
                     inputs=[file_record(path)["sha256"] for path in [
                         *(args.fold_root / f"fold_{k}" / "scores.pt" for k in range(5)),
                         *([args.legacy_gate] if args.legacy_gate.is_file() else []),
                         *(p for p in (args.fold_root / f"fold_{k}" / "full_validation.json" for k in range(5))
                           if p.is_file())]])
    signature_path = args.output / "run_signature.json"
    if args.resume and signature_path.exists():
        if json.loads(signature_path.read_text()) != signature:
            raise RuntimeError("Cannot resume with changed model, data or settings")
    elif args.resume and any(args.output.iterdir()):
        raise RuntimeError("Existing run lacks a resume signature")
    write("run_signature.json", signature)
    write("protocol.json", dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        formula="S=B+lambda*tanh(h(z)); zero final-layer init",
        lambdas=LAMBDAS, betas=BETAS, epochs=args.epochs,
        rank_schedule=RANK_SCHEDULE, instance_schedule=INSTANCE_SCHEDULE,
        steps_per_epoch=args.steps_per_epoch, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay,
        parent_cap_fraction=args.parent_cap_fraction,
        cal_parents_every=args.cal_parents_every, seed=args.seed, num_seeds=args.num_seeds,
        loss="pairwise(known<unknown) + beta*pairwise(background<unknown) + 0.01*mean(tanh(h)^2); temperature 0.1",
        sampling="one representative query per source GT (winner preferred); per-class instance balance; per-parent step share cap",
        splits="whole-parent group crc32(parent)%5; internal calibration = every k-th training parent; validation = held-out group; folds unchanged",
        primary_selection="mean internal-validation unknown instance recall at FP<=1/tile (fixed protocol, box IoU .5); then worst group; then mean FPR95; then smaller lambda; fewer epochs",
        stop_loss="learned best must beat BBv2 baseline recall at FP<=1/tile by +3pp with known-correct recall >=95% of baseline and known/total FP <= baseline+0.1",
        data_boundaries=["target OOD classes and final labels never read",
                         "ood_dev unread until internal validation locked",
                         "no split changes; LOCO folds unchanged"],
        environment=environment_record(),
    ))
    write("status.json", dict(phase="loading"))
    gate, gate_ck = load_utility_gate(args.legacy_gate, "cpu")
    gate.to(device).eval()
    tau_v = float(gate.tau_v)
    folds = [load_fold_scores_v2(args.fold_root / f"fold_{k}" / "scores.pt", k)[0]
             for k in range(5)]
    indices = []
    for k in range(5):
        path = full_root / f"fold_{k}" / "full_image_index.json"
        index = json.loads(path.read_text()) if path.is_file() else None
        indices.append(index)
    common_parents = set().union(*(set(p["parent_id"]) for p in folds))
    for index in indices:
        if index is not None:
            common_parents.update(row[2] for row in index)
    known_ids = [[c for c in range(5) if c != k] for k in range(5)]
    epochs = 2 if args.smoke else args.epochs
    steps_per_epoch = 2 if args.smoke else args.steps_per_epoch
    batch_size = 24 if args.smoke else args.batch_size
    num_seeds = 1 if args.smoke else args.num_seeds
    rank_schedule = [2] if args.smoke else RANK_SCHEDULE
    instance_schedule = [2] if args.smoke else INSTANCE_SCHEDULE
    groups = [0] if args.smoke else range(5)
    write("run_config.json", dict(smoke=args.smoke, epochs=epochs,
                                  steps_per_epoch=steps_per_epoch, batch_size=batch_size,
                                  num_seeds=num_seeds, rank_schedule=rank_schedule,
                                  instance_schedule=instance_schedule))
    cv = []
    baselines = []
    fpr_by_config = {}
    parents_sorted = sorted(common_parents)
    group_by_parent = dict(zip(parents_sorted, parent_group(parents_sorted)))
    for group in groups:
        completed = args.output / f"group_{group}.json"
        if args.resume and completed.is_file():
            saved = json.loads(completed.read_text())
            cv.extend(saved["candidates"])
            baselines.extend(saved["baselines"])
            for row in saved["candidates"]:
                if "mean_fpr95" in row:
                    key = (row["strength"], row["beta"], row["seed_index"], row["epoch"])
                    fpr_by_config.setdefault(key, []).append(row["mean_fpr95"])
            continue
        started = time.monotonic()
        write("status.json", dict(phase="group", group=group))
        validation_parents = {p for p, g in group_by_parent.items() if g == group}
        fold_data = []
        for k, payload in enumerate(folds):
            is_train, is_utrain, is_cal, is_val, bg_rows, val_images, _ = prepare_fold(
                payload, group, args.cal_parents_every, common_parents)
            train_all = is_train | is_utrain
            bg_rows = passing_background(gate, payload, bg_rows)
            known_instances, unknown_instances, bg_tokens, parent_of, reps_tokens, train_rows = build_pools(
                payload, k, train_all, bg_rows)
            masked = dict(payload)
            masked["valid"] = torch.from_numpy(is_train.astype(np.uint8))
            refs = fit_feature_calibration(masked)
            features, _ = utility_features(payload, refs, train_rows)
            val_rows = np.flatnonzero(is_val)
            val_features, _ = utility_features(payload, refs, val_rows)
            cal_reps = instance_representatives(
                payload["gt_id"], payload["matched_gt_id"], payload["confidence"],
                np.flatnonzero(is_cal))
            winners = np.asarray(list(cal_reps.values()), dtype=np.int64)
            cal_feat, cal_p = utility_features(payload, refs, winners)
            image_index = indices[k]
            if image_index is not None:
                val_images = [(split, image) for split, image, parent in image_index
                              if parent in validation_parents]
            dumps, concat = load_validation_images(payload, val_images,
                                                   full_root / f"full_fold_{k}", gate)
            vfeat, vpvals = dump_features(concat, refs)
            fold_data.append(dict(
                payload=payload, refs=refs, features=features, train_rows=train_rows,
                val_rows=val_rows, val_features=val_features,
                known_instances=known_instances, unknown_instances=unknown_instances,
                bg_tokens=bg_tokens, parent_of=parent_of, reps=reps_tokens,
                winners=winners, cal_feat=cal_feat, cal_p=cal_p["known_distances"], dumps=dumps, concat=concat,
                vfeat=vfeat, vpvals=vpvals, val_images=val_images, fold=k,
                image_counts=[len(d["boxes"]) for d in dumps],
            ))
        known_mask = torch.cat([(fd["payload"]["known_class_id"][fd["train_rows"]] >= 0)
                                for fd in fold_data])
        cat_feat = torch.cat([fd["features"] for fd in fold_data])
        center = cat_feat[known_mask].mean(0)
        scale = cat_feat[known_mask].std(0).clamp_min(1e-3)
        for fd in fold_data:
            fd["center"] = center
            fd["scale"] = scale
            fd["features"] = (fd["features"] - center) / scale
            fd["val_features"] = (fd["val_features"] - center) / scale
            fd["vfeat_raw"] = fd["vfeat"]
            fd["vfeat"] = (fd["vfeat"] - center) / scale
        # ---- geometry for the held-out group (fold order) ----
        images_list = []
        for fd in fold_data:
            local_map = {orig: i for i, orig in enumerate(known_ids[fd["fold"]])}
            for d in fd["dumps"]:
                d2 = dict(d)
                d2["holdout"] = fd["fold"]
                d2["known_map"] = local_map
                images_list.append(d2)
        geometry = ValidationGeometry(images_list, holdout=None, known_original_ids=None)
        geometry.set_tau_v(tau_v)
        geometry.set_validity([np.ones(d["n"], dtype=np.float32) for d in geometry.images],
                              prefiltered=True)
        # ---- baselines: BBv2 (B) and legacy Utility (U) ----
        b_per_fold = [fd["concat"]["b_delta"] for fd in fold_data]
        u_per_fold = []
        u_group_per_fold = []
        for fd in fold_data:
            probs = fd["vpvals"]["known_distances"]
            u_per_fold.append(legacy_scores(gate, fd.pop("vfeat_raw"), probs).numpy())
            u_group_per_fold.append(probs.argmax(1).numpy())
        bb_group_per_fold = [fd["vpvals"]["known_distances"].argmax(1).numpy()
                             for fd in fold_data]
        counts = [fd["image_counts"] for fd in fold_data]
        b_images = split_by_images(b_per_fold, counts)
        u_images = split_by_images(u_per_fold, counts)
        bb_group_images = split_by_images(bb_group_per_fold, counts)
        u_group_images = split_by_images(u_group_per_fold, counts)
        # calibration winner scores
        b_win, u_win, win_pred = [], [], []
        for fd in fold_data:
            p = fd["payload"]
            b_win.append(p["b_delta"][fd["winners"]])
            win_pred.append(fd["cal_p"].argmax(1))
            u_win.append(legacy_scores(gate, fd["cal_feat"], fd["cal_p"]))
        b_win, u_win, win_pred = map(torch.cat, (b_win, u_win, win_pred))
        b_tau_g = retention_threshold(b_win, 0.95)
        b_tau_c = thresholds_by_predicted_class(b_win, win_pred, 0.95)
        u_tau_g = retention_threshold(u_win, 0.95)
        u_tau_c = thresholds_by_predicted_class(u_win, win_pred, 0.95)
        for name, scores, tau_g, tau_c, group_images in [
                ("BBv2", b_images, b_tau_g, b_tau_c, bb_group_images),
                ("Utility", u_images, u_tau_g, u_tau_c, u_group_images)]:
            res_g = evaluate_scoring(geometry, scores, tau_g, BUDGETS)
            res_c = evaluate_scoring(geometry, scores,
                                     [np.asarray(tau_c)[g] for g in group_images],
                                     BUDGETS)
            for policy, res in [("global", res_g), ("predicted_class", res_c)]:
                baselines.append(dict(
                    group=group, method=name, threshold_policy=policy,
                    **{f"budget_{b}": res["budget_recall"][str(b)] for b in BUDGETS},
                    **{f"fixed_{k}": v for k, v in res["fixed"].items()}))
        val_b = torch.cat([fd["payload"]["b_delta"][fd["val_rows"]]
                           for fd in fold_data]).numpy()
        offsets = np.cumsum([0] + [len(fd["val_rows"]) for fd in fold_data])
        baseline_fpr_by_fold = {}
        for k, fd in enumerate(fold_data):
            sl = slice(offsets[k], offsets[k + 1])
            baseline_fpr_by_fold[str(k)] = fast_ranking(
                val_b[sl], fd["payload"]["unknown"][fd["val_rows"]].numpy())["fpr95"]
        # ---- candidate training ----
        for strength in (LAMBDAS[:1] if args.smoke else LAMBDAS):
            for beta in (BETAS[-1:] if args.smoke else BETAS):
                for seed_index in range(num_seeds):
                    seed = args.seed + 1009 * group + 7919 * seed_index
                    torch.manual_seed(seed)
                    rng = np.random.default_rng(seed)
                    head = ResidualUtilityHead(strength).to(device)
                    optimizer = torch.optim.AdamW(
                        head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                    sampler = InstanceBalancedSampler(
                        known_instances={c: [key for fd in fold_data
                                             for key in fd["known_instances"].get(c, [])]
                                         for c in range(5)},
                        unknown_instances=[key for fd in fold_data
                                           for key in fd["unknown_instances"]],
                        background_rows=[t for fd in fold_data for t in fd["bg_tokens"]],
                        reps={key: val for fd in fold_data
                              for key, val in fd["reps"].items()},
                        parent_of={key: val for fd in fold_data
                                   for key, val in fd["parent_of"].items()},
                        rng=rng, parent_cap_fraction=args.parent_cap_fraction)
                    fold_feats = [fd["features"].to(device) for fd in fold_data]
                    fold_b = [fd["payload"]["b_delta"][fd["train_rows"]].float().to(device)
                              for fd in fold_data]
                    third = batch_size // 3
                    for epoch in range(1, epochs + 1):
                        train_head_on_pools(head, optimizer, sampler, third,
                                            fold_feats, fold_b, device, beta,
                                            steps_per_epoch)
                        if epoch in rank_schedule:
                            s = correction_scores(
                                head, torch.cat([fd["val_features"] for fd in fold_data]),
                                torch.tensor(val_b), strength, device)
                            fpr_by_fold = {}
                            for k, fd in enumerate(fold_data):
                                sl = slice(offsets[k], offsets[k + 1])
                                fpr_by_fold[str(k)] = fast_ranking(
                                    s[sl],
                                    fd["payload"]["unknown"][fd["val_rows"]].numpy())["fpr95"]
                            row = dict(group=group, strength=strength, beta=beta,
                                       seed_index=seed_index, epoch=epoch,
                                       mean_fpr95=float(np.mean(list(fpr_by_fold.values()))),
                                       by_fold_fpr95=fpr_by_fold)
                            cv.append(row)
                            key = (strength, beta, seed_index, epoch)
                            fpr_by_config.setdefault(key, []).append(row["mean_fpr95"])
                            write("cv_results.json",
                                  dict(baselines=baselines, candidates=cv))
                            print(json.dumps(dict(stage="cv", group=group,
                                                  strength=strength, beta=beta,
                                                  seed=seed_index, epoch=epoch,
                                                  mean_fpr95=row["mean_fpr95"])), flush=True)
                        if epoch in instance_schedule:
                            thr_g, thr_c = _candidate_thresholds(fold_data, head,
                                                                 strength, device)
                            score_per_fold = []
                            group_per_fold = []
                            for fd in fold_data:
                                s = correction_scores(
                                    head, fd["vfeat"],
                                    torch.from_numpy(fd["concat"]["b_delta"]),
                                    strength, device)
                                score_per_fold.append(s)
                                group_per_fold.append(
                                    fd["vpvals"]["known_distances"].argmax(1).numpy())
                            score_images = split_by_images(score_per_fold, counts)
                            group_images = split_by_images(group_per_fold, counts)
                            res_g = evaluate_scoring(geometry, score_images, thr_g, BUDGETS)
                            res_c = evaluate_scoring(
                                geometry, score_images,
                                [np.asarray(thr_c)[g] for g in group_images], BUDGETS)
                            for policy, res in [("global", res_g),
                                                ("predicted_class", res_c)]:
                                row = dict(group=group, strength=strength, beta=beta,
                                           seed_index=seed_index, epoch=epoch,
                                           threshold_policy=policy,
                                           **{f"budget_{b}": res["budget_recall"][str(b)]
                                              for b in BUDGETS},
                                           **{f"fixed_{k}": v for k, v in res["fixed"].items()})
                                cv.append(row)
                                write("cv_results.json",
                                      dict(baselines=baselines, candidates=cv))
                                print(json.dumps(dict(
                                    stage="instance_cv", group=group, strength=strength,
                                    beta=beta, seed=seed_index, epoch=epoch, policy=policy,
                                    budget_1=res["budget_recall"]["1.0"],
                                    fixed_recall=res["fixed"]["unknown_recall"])), flush=True)
                    del head, optimizer, fold_feats, fold_b
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        write(completed.name, dict(candidates=[r for r in cv if r["group"] == group],
                                   baselines=[r for r in baselines if r["group"] == group]))
        write("status.json", dict(phase="group_done", group=group,
                                  seconds=time.monotonic() - started,
                                  baseline_fpr_by_fold=baseline_fpr_by_fold))
    # ---- selection ----
    instance_rows = [r for r in cv if "budget_1.0" in r]
    aggregates = []
    seen = set()
    for r in instance_rows:
        key = (r["strength"], r["beta"], r["seed_index"], r["epoch"],
               r["threshold_policy"])
        if key in seen:
            continue
        seen.add(key)
        rows = [x for x in instance_rows
                if (x["strength"], x["beta"], x["seed_index"], x["epoch"],
                    x["threshold_policy"]) == key]
        if len(rows) == 5:
            aggregates.append(dict(
                strength=r["strength"], beta=r["beta"], seed_index=r["seed_index"],
                epoch=r["epoch"], threshold_policy=r["threshold_policy"],
                mean_budget_recall=float(np.mean([x["budget_1.0"] for x in rows])),
                worst_budget_recall=min(x["budget_1.0"] for x in rows),
                mean_fixed_known_recall=float(np.mean([x["fixed_known_correct_recall"]
                                                       for x in rows])),
                mean_unknown_fp=float(np.mean([x["fixed_unknown_fp_per_tile"] for x in rows])),
                mean_known_fp=float(np.mean([x["fixed_known_fp_per_tile"] for x in rows])),
                mean_total_fp=float(np.mean([x["fixed_total_fp_per_tile"] for x in rows]))))
    best = None
    if aggregates:
        best = max(aggregates, key=lambda r: (
            r["mean_budget_recall"], r["worst_budget_recall"],
            -np.mean(fpr_by_config[(r["strength"], r["beta"], r["seed_index"], r["epoch"])]),
            -r["strength"], -r["epoch"]))
    bbv2_rows = [r for r in baselines
                 if r["method"] == "BBv2" and r["threshold_policy"] == (
                     best["threshold_policy"] if best else "global")]
    baseline_recall = float(np.mean([r["budget_1.0"] for r in bbv2_rows])) if bbv2_rows else 0.0
    baseline_known = float(np.mean([r["fixed_known_correct_recall"] for r in bbv2_rows]))         if bbv2_rows else 0.0
    baseline_known_fp = float(np.mean([r["fixed_known_fp_per_tile"] for r in bbv2_rows]))         if bbv2_rows else 0.0
    baseline_total_fp = float(np.mean([r["fixed_total_fp_per_tile"] for r in bbv2_rows]))         if bbv2_rows else 0.0
    passed = bool(best and
                  best["mean_budget_recall"] >= baseline_recall + 0.03 and
                  best["mean_fixed_known_recall"] >= 0.95 * baseline_known and
                  best["mean_known_fp"] <= baseline_known_fp + 0.1 and
                  best["mean_total_fp"] <= baseline_total_fp + 0.1)
    if passed:
        peers = [r for r in aggregates if all(r[k] == best[k] for k in (
            "strength", "beta", "epoch", "threshold_policy"))]
        passed = (len({r["seed_index"] for r in peers}) == num_seeds and
                  all(r["mean_budget_recall"] > baseline_recall for r in peers))
    selection = dict(
        best_learned=best,
        baseline_mean_budget_recall=baseline_recall,
        baseline_mean_known_recall=baseline_known,
        baseline_mean_known_fp=baseline_known_fp,
        baseline_mean_total_fp=baseline_total_fp,
        success_criteria_met=passed,
        verdict="smoke_complete" if args.smoke else ("residual_v2" if passed else "keep_BBv2_stop_loss"),
        all_candidates=aggregates,
        locked_before_target_evaluation=True)
    write("selection_lock.json", selection)
    write("status.json", dict(phase="selection_done", verdict=selection["verdict"]))
    print(json.dumps(dict(stage="selected", verdict=selection["verdict"],
                          best=best,
                          baseline_mean_budget_recall=baseline_recall)), flush=True)
    if args.smoke:
        write("status.json", dict(phase="smoke_complete"))
        return
    if not (passed and args.finalize):
        if not passed:
            write("status.json", dict(phase="stop_loss",
                                      verdict=selection["verdict"]))
        return
    if args.calibration is None or args.deployment_reference is None:
        raise SystemExit("--finalize requires --calibration and --deployment-reference")
    # ---- final refit on all parents, then val calibration ----
    write("status.json", dict(phase="final_training",
                              config={k: best[k] for k in
                                      ["strength", "beta", "seed_index", "epoch"]}))
    per_fold = []
    for k, payload in enumerate(folds):
        valid = payload["valid"].numpy().astype(bool)
        refs = fit_feature_calibration(payload)
        bg_rows = passing_background(gate, payload, np.flatnonzero(~valid))
        known_instances, unknown_instances, bg_tokens, parent_of, reps_tokens, rows = build_pools(
            payload, k, valid, bg_rows)
        feats, _ = utility_features(payload, refs, rows)
        per_fold.append(dict(rows=rows, feats=feats, b=payload["b_delta"][rows].float(),
                             known_instances=known_instances,
                             unknown_instances=unknown_instances,
                             bg_tokens=bg_tokens, parent_of=parent_of,
                             reps=reps_tokens, refs=refs))
    cat_feat = torch.cat([fd["feats"] for fd in per_fold])
    final_known = torch.cat([(folds[k]["known_class_id"][per_fold[k]["rows"]] >= 0)
                             for k in range(5)])
    final_center = cat_feat[final_known].mean(0)
    final_scale = cat_feat[final_known].std(0).clamp_min(1e-3)
    for fd in per_fold:
        fd["feats"] = (fd["feats"] - final_center) / final_scale
    torch.manual_seed(args.seed + 7919)
    rng = np.random.default_rng(args.seed + 7919)
    head = ResidualUtilityHead(best["strength"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    sampler = InstanceBalancedSampler(
        known_instances={c: [key for fd in per_fold
                             for key in fd["known_instances"].get(c, [])]
                         for c in range(5)},
        unknown_instances=[key for fd in per_fold for key in fd["unknown_instances"]],
        background_rows=[t for fd in per_fold for t in fd["bg_tokens"]],
        reps={key: val for fd in per_fold for key, val in fd["reps"].items()},
        parent_of={key: val for fd in per_fold for key, val in fd["parent_of"].items()},
        rng=rng, parent_cap_fraction=args.parent_cap_fraction)
    third = args.batch_size // 3
    gpu_feats = [fd["feats"].to(device) for fd in per_fold]
    gpu_b = [fd["b"].to(device) for fd in per_fold]
    for epoch in range(1, best["epoch"] + 1):
        train_head_on_pools(head, optimizer, sampler, third, gpu_feats, gpu_b,
                            device, best["beta"], args.steps_per_epoch)
    cal = torch.load(args.calibration, map_location="cpu", weights_only=False)
    ix = torch.nonzero(cal["valid"] == 1).squeeze(1)
    reference = torch.load(args.deployment_reference, map_location="cpu", weights_only=False, mmap=True)
    if reference["metadata"]["bridge_model_sha256"] != cal["metadata"]["bridge_model_sha256"]:
        raise ValueError("B0 training reference and validation scores use different bridges")
    deployment_refs = fit_feature_calibration(reference)
    feats_cal, pvals_cal = utility_features(cal, deployment_refs, ix)
    xx = ((feats_cal - final_center) / final_scale).to(device)
    bb = cal["b_delta"][ix].to(device)
    scores_cal = correction_scores(head, xx, bb, best["strength"], device)
    group_cal = pvals_cal["known_distances"].argmax(1)
    thresholds = dict(
        global_threshold=retention_threshold(torch.tensor(scores_cal), 0.95),
        predicted_class=thresholds_by_predicted_class(
            torch.tensor(scores_cal), group_cal, 0.95),
        tau_v=tau_v)
    checkpoint = dict(
        gate_type="bounded_bb_residual_v2",
        head_state={k: v.cpu() for k, v in head.state_dict().items()},
        strength=best["strength"], beta=best["beta"], hidden_dimension=64,
        center=final_center, scale=final_scale,
        feature_calibration=deployment_refs,
        thresholds=thresholds, selection=selection,
        provenance=dict(
            legacy_gate=file_record(args.legacy_gate),
            calibration=file_record(args.calibration),
            residual_module=file_record(
                Path(__file__).resolve().parent / "mask_dpdl" / "residual_utility.py"),
            trainer=file_record(Path(__file__)),
            fold_scores={str(k): file_record(args.fold_root / f"fold_{k}" / "scores.pt")
                         for k in range(5)}))
    tmp = args.output / "residual_gate_v2.pt.tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, args.output / "residual_gate_v2.pt")
    write("threshold_lock.json", dict(thresholds=thresholds, count=len(ix)))
    write("status.json", dict(phase="training_complete", verdict=selection["verdict"]))


def _candidate_thresholds(fold_data, head, strength, device):
    """Fit global and predicted-class thresholds on internal calibration winners."""
    win_scores = []
    win_pred = []
    for fd in fold_data:
        p = fd["payload"]
        norm = (fd["cal_feat"] - fd["center"]) / fd["scale"]
        b = p["b_delta"][fd["winners"]]
        win_scores.append(torch.from_numpy(correction_scores(head, norm, b, strength, device)))
        win_pred.append(fd["cal_p"].argmax(1))
    win_scores, win_pred = torch.cat(win_scores), torch.cat(win_pred)
    return (retention_threshold(win_scores, 0.95),
            thresholds_by_predicted_class(win_scores, win_pred, 0.95))


if __name__ == "__main__":
    main()
