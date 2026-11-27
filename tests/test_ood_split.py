import json
from pathlib import Path
import tempfile
import unittest

import prepare_ood_holdout as split


def write_coco(path: Path, parents, unknown=False):
    images, annotations = [], []
    annotation_id = 1
    for index, parent in enumerate(parents):
        image_id = 100 + index
        images.append({"id": image_id, "file_name": f"{parent}.png", "parent_id": parent,
                       "height": 64, "width": 64})
        for _ in range(2):
            annotations.append({"id": annotation_id, "image_id": image_id, "category_id": 1,
                                "bbox": [1, 1, 8, 8], "segmentation": [[1, 1, 9, 1, 9, 9]]})
            annotation_id += 1
    payload = {"images": images, "annotations": annotations,
               "categories": [{"id": 1, "name": "lack of fusion" if unknown else "porosity"}]}
    path.write_text(json.dumps(payload), encoding="utf-8")


class OodSplitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        (self.data / "ood_test").mkdir(parents=True)
        parents = [f"parent-{index}" for index in range(6)]
        write_coco(self.data / "ood_test" / "instances.json", parents)
        write_coco(self.data / "ood_test" / "unknown_instances.json", parents, unknown=True)
        self.split_file = self.root / "split.json"
        self.split_file.write_text(json.dumps({
            "policy": "test policy", "development_parents": parents[:2]}), encoding="utf-8")
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_is_disjoint_complete_and_counted(self):
        summary = split.main([
            "--data-root", str(self.data), "--split-file", str(self.split_file),
            "--output-root", str(self.out),
        ])
        self.assertEqual(summary["counts"]["ood_dev"]["parents"], 2)
        self.assertEqual(summary["counts"]["ood_final"]["parents"], 4)
        self.assertEqual(summary["counts"]["ood_dev"]["tiles"], 2)
        self.assertEqual(summary["counts"]["ood_dev"]["known_instances"], 4)
        self.assertEqual(summary["counts"]["ood_dev"]["unknown_instances"], 4)
        dev = json.loads((self.out / "ood_dev" / "instances.json").read_text(encoding="utf-8"))
        final = json.loads((self.out / "ood_final" / "instances.json").read_text(encoding="utf-8"))
        self.assertEqual({image["parent_id"] for image in dev["images"]}, {"parent-0", "parent-1"})
        self.assertEqual({image["parent_id"] for image in final["images"]},
                         {"parent-2", "parent-3", "parent-4", "parent-5"})
        manifest = json.loads((self.out / "ood_holdout_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["development_parents"], ["parent-0", "parent-1"])
        self.assertEqual(len(manifest["final_test_parents"]), 4)

    def test_unknown_annotations_follow_their_images(self):
        split.main(["--data-root", str(self.data), "--split-file", str(self.split_file),
                    "--output-root", str(self.out)])
        unknown = json.loads(
            (self.out / "ood_dev" / "unknown_instances.json").read_text(encoding="utf-8"))
        dev_images = {image["id"] for image in
                      json.loads((self.out / "ood_dev" / "instances.json").read_text())["images"]}
        self.assertTrue({ann["image_id"] for ann in unknown["annotations"]} <= dev_images)

    def test_check_mode_writes_nothing(self):
        split.main(["--data-root", str(self.data), "--split-file", str(self.split_file),
                    "--output-root", str(self.out), "--check"])
        self.assertFalse(self.out.exists())

    def test_unknown_parent_is_rejected(self):
        self.split_file.write_text(json.dumps({
            "policy": "test", "development_parents": ["parent-0", "ghost"]}), encoding="utf-8")
        with self.assertRaises(SystemExit):
            split.main(["--data-root", str(self.data), "--split-file", str(self.split_file),
                        "--output-root", str(self.out), "--check"])


if __name__ == "__main__":
    unittest.main()
