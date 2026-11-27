import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import build_validation_dumps as dumps
import train_residual_utility_v2 as residual
from mask_dpdl.instance_eval_v2 import ValidationGeometry, evaluate_scoring


def write_coco(root: Path, split: str, images):
    payload = {
        "images": [{"id": image_id, "file_name": f"{parent}.png", "parent_id": parent,
                    "height": 64, "width": 48} for image_id, parent in images],
        "annotations": [
            {"id": index + 1, "image_id": image_id, "category_id": 1,
             "bbox": [4.0, 6.0, 20.0, 16.0], "segmentation": [[4, 6, 24, 6, 24, 22]]}
            for index, (image_id, _) in enumerate(images)
        ],
        "categories": [{"id": 1, "name": "porosity"}],
    }
    (root / split).mkdir(parents=True, exist_ok=True)
    (root / split / "instances.json").write_text(json.dumps(payload), encoding="utf-8")


def build_scores(images, queries=4):
    rows, split_ids, image_ids = [], [], []
    rng = np.random.default_rng(4)
    for image_id, _ in images:
        for query in range(queries):
            rows.append(rng.normal(size=3))
            split_ids.append(0)  # split_id indexes the cache split, not the image
            image_ids.append(image_id)
    count = len(rows)
    payload = {
        "a": torch.tensor(rng.normal(size=count), dtype=torch.float32),
        "b_endpoint": torch.tensor(rng.random(count), dtype=torch.float32),
        "b_delta": torch.tensor(rng.random(count), dtype=torch.float32),
        "class_confidence": torch.tensor(rng.random(count), dtype=torch.float32),
        "confidence": torch.tensor(rng.random(count), dtype=torch.float32),
        "mask_quality": torch.tensor(rng.random(count), dtype=torch.float32),
        "mask_area": torch.tensor(rng.random(count), dtype=torch.float32),
        "ring_area": torch.tensor(rng.random(count), dtype=torch.float32),
        "known_distances": torch.tensor(np.asarray(rows), dtype=torch.float32),
        "same_class_delta": torch.tensor(np.asarray(rows) * 0.5, dtype=torch.float32),
        "boxes": torch.tensor([[3.0, 5.0, 25.0, 23.0]] * count, dtype=torch.float32),
        "split_id": torch.tensor(split_ids, dtype=torch.int8),
        "image_id": torch.tensor(image_ids, dtype=torch.int64),
        "parent_id": [parent for _, parent in images for _ in range(queries)],
        "file_name": [f"{image_id}.png" for image_id, _ in images for _ in range(queries)],
        "metadata": {"score_schema": "vccg_bridge_v2", "cache_splits": ["ood_dev"]},
    }
    return payload


class ValidationDumpsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.images = [(1000, "p0"), (1001, "p1"), (1002, "p2")]
        write_coco(self.data, "ood_dev", self.images)
        self.scores = self.root / "scores.pt"
        torch.save(build_scores(self.images), self.scores)
        self.out = self.root / "full_fold_0"

    def tearDown(self):
        self.tmp.cleanup()

    def run_builder(self, *extra):
        return dumps.main(["--scores", str(self.scores), "--data-root", str(self.data),
                           "--output", str(self.out), *extra])

    def test_dumps_round_trip_through_the_trainer_loader(self):
        summary = self.run_builder()
        self.assertEqual(summary["images"], 3)
        self.assertEqual(summary["candidates"], 12)
        self.assertTrue((self.out / "split0_00001000.npz").is_file())
        self.assertTrue((self.out / "full_image_index.json").is_file())
        state = torch.load(self.scores, map_location="cpu", weights_only=False)
        loaded, concat = residual.load_validation_images(
            state, [(0, image_id) for image_id, _ in self.images], self.out, None)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(concat["a"].shape, (12,))
        self.assertEqual(concat["known_distances"].shape, (12, 3))
        self.assertTrue(all(d["gt_boxes"].shape == (1, 4) for d in loaded))
        self.assertTrue(all(d["gt_classes"].tolist() == [0] for d in loaded))
        geometry = ValidationGeometry(loaded, holdout=99, known_original_ids=[0, 1])
        geometry.set_tau_v(0.0)
        geometry.set_validity([np.ones(len(d["boxes"])) for d in loaded])
        scores = [np.linspace(0, 1, len(d["boxes"])) for d in loaded]
        result = evaluate_scoring(geometry, scores, threshold=0.5)
        self.assertIn("fixed", result)
        self.assertIn("unknown_gt", result["fixed"])

    def test_image_without_candidates_keeps_an_empty_dump(self):
        write_coco(self.data, "ood_dev", [*self.images, (1003, "p3")])
        summary = self.run_builder()
        self.assertEqual(summary["images"], 4)
        self.assertEqual(summary["images_without_candidates"], 1)
        with np.load(self.out / "split0_00001003.npz") as data:
            self.assertEqual(len(data["a"]), 0)
            self.assertEqual(data["gt_classes"].tolist(), [0])
            self.assertEqual(data["gt_boxes"].shape, (1, 4))

    def test_check_only_accepts_complete_dumps(self):
        self.run_builder()
        result = dumps.main(["--scores", str(self.scores), "--data-root", str(self.data),
                             "--output", str(self.out), "--check-only"])
        self.assertEqual(result["status"], "verified")

    def test_check_only_reports_missing_dumps(self):
        self.run_builder()
        (self.out / "split0_00001001.npz").unlink()
        with self.assertRaises(SystemExit):
            dumps.main(["--scores", str(self.scores), "--data-root", str(self.data),
                        "--output", str(self.out), "--check-only"])

    def test_refuses_to_overwrite(self):
        self.run_builder()
        with self.assertRaises(SystemExit):
            self.run_builder()

    def test_max_images_limits_and_flags_the_summary(self):
        summary = self.run_builder("--max-images", "2")
        self.assertEqual(summary["images"], 2)
        self.assertTrue(summary["limited_by_max_images"])


if __name__ == "__main__":
    unittest.main()
