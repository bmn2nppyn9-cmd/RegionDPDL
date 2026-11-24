"""Integration regression for raw/crop identity, background rows and scalar image geometry."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_residual_utility_v2 as train
from mask_dpdl.residual_v2 import load_fold_scores_v2, parent_group
from mask_dpdl.utility_gate import UtilityGate


def make_fold(root, fold):
    rng = np.random.default_rng(100 + fold)
    count, queries = 80, 7
    known = [c for c in range(5) if c != fold]
    labels = np.tile([0, 1, 2, 3, -2, -1, -1], count)
    original = np.tile([*known, fold, -1, -1], count)
    n = len(labels)
    payload = {k: torch.from_numpy(rng.random(n).astype("float32"))
               for k in ("a", "b_endpoint", "b_delta", "class_confidence", "confidence",
                         "mask_quality", "mask_area", "ring_area", "matched_iou")}
    for key in ("known_distances", "same_class_delta"):
        payload[key] = torch.from_numpy(rng.normal(size=(n, 4)).astype("float32"))
    payload.update(known_class_id=torch.tensor(labels), unknown=torch.tensor(labels == -2),
                   valid=torch.tensor(labels != -1), class_id=torch.tensor(original),
                   metadata={"score_schema": "vccg_bridge_v2", "holdout_original_id": fold},
                   parent_id=[], file_name=[], gt_id=[], matched_gt_id=[])
    split = np.repeat(np.arange(count) // (count // 2), queries)
    image = np.repeat(np.arange(count) % (count // 2), queries)
    payload.update(split_id=torch.from_numpy(split), image_id=torch.from_numpy(image))
    full = root / f"full_fold_{fold}"
    full.mkdir()
    out = root / f"fold_{fold}"
    out.mkdir()
    for i in range(count):
        s, im = divmod(i, count // 2)
        parent = ("CROP" if s else "crop") + str(im)
        ids = [f"known:{im * 5 + k}" for k in range(5)] + ["", ""]
        payload["gt_id"].extend(ids)
        payload["matched_gt_id"].extend(ids)
        payload["file_name"].extend([f"{s}/{im}.png"] * queries)
        payload["parent_id"].extend([parent] * queries)
        sl = slice(i * queries, (i + 1) * queries)
        dump = {k: payload[k][sl].numpy() for k in ("a", "b_endpoint", "b_delta",
                "class_confidence", "confidence", "mask_quality", "mask_area",
                "ring_area", "known_distances", "same_class_delta")}
        x = np.arange(queries, dtype=np.float32) * 10
        boxes = np.stack([x, x, x + 7, x + 7], axis=1)
        gt = 0 if im == 0 else 5
        np.savez(full / f"split{s}_{im:08d}.npz", **dump, boxes=boxes,
                 gt_boxes=boxes[:gt] if gt else np.array([]), gt_classes=np.array(original[sl][:gt]),
                 height=np.int64(100), width=np.int64(100))
    torch.save(payload, out / "scores.pt")


class TestResidualPipeline(unittest.TestCase):
    def test_five_fold_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in range(5):
                make_fold(root, fold)
            scores, _ = load_fold_scores_v2(root / "fold_0/scores.pt", 0)
            self.assertEqual(parent_group(["CROP0"]).item(), parent_group(["crop0"]).item())
            self.assertNotEqual(scores["gt_id"][0], scores["gt_id"][280])
            valid = scores["valid"].numpy().astype(bool)
            pools = train.build_pools(scores, 0, valid, np.flatnonzero(~valid))
            table = pools[-1]
            self.assertTrue(all(not valid[table[j]] for _, j in pools[2]))
            gate = UtilityGate()
            gate.tau_v = 0.0
            argv = ["trainer", "--fold-root", str(root), "--output", str(root / "result"),
                    "--legacy-gate", str(root / "gate.pt"), "--device", "cpu", "--smoke"]
            with patch.object(sys, "argv", argv), patch.object(train, "load_utility_gate",
                    return_value=(gate, {})), patch.object(train, "LAMBDAS", [.05]), patch.object(
                    train, "BETAS", [.5]), contextlib.redirect_stdout(io.StringIO()):
                train.main()
                completed = root / "result/group_0.json"
                timestamp = completed.stat().st_mtime_ns
                with patch.object(sys, "argv", [*argv, "--resume"]):
                    train.main()
                self.assertEqual(timestamp, completed.stat().st_mtime_ns)
            result = json.loads((root / "result/cv_results.json").read_text())
            self.assertEqual(len(result["baselines"]), 4)
            self.assertEqual(len(result["candidates"]), 3)
            self.assertTrue((root / "result/selection_lock.json").is_file())

