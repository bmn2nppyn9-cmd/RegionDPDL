#!/usr/bin/env python3
"""Fine-tune the five-known-class MaskDINO detector used by RegionDPDL.

The detector is trained on the OpenSet5 COCO annotations produced by
``prepare_open_set.py``; unknown classes never enter this stage. RegionDPDL
later freezes this checkpoint and scores its queries.
"""

import os
import sys
from pathlib import Path

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import default_argument_parser, default_setup, launch


# Source radiograph labels of the SWRD release; category ids are 1..5.
CLASSES = ["气孔", "夹渣", "裂纹", "未焊透", "咬边"]
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def register_dataset(name, annotation, image_root):
    if name not in MetadataCatalog.list():
        register_coco_instances(name, {}, str(annotation), str(image_root))
    MetadataCatalog.get(name).set(thing_classes=CLASSES)


def register_datasets(data_root, eval_split):
    root = Path(data_root).resolve()
    train_names = []
    raw_train = root / "train"
    register_dataset("weld_os5_train_raw", raw_train / "instances.json", raw_train / "images")
    train_names.append("weld_os5_train_raw")

    crop_train = root / "train_crop"
    crop_annotations = crop_train / "instances.json"
    if crop_annotations.is_file():
        crop_data = __import__("json").loads(crop_annotations.read_text(encoding="utf-8"))
        if crop_data.get("images"):
            register_dataset("weld_os5_train_crop", crop_annotations, crop_train / "images")
            train_names.append("weld_os5_train_crop")

    eval_root = root / eval_split
    image_root = root / "ood_test" / "images" if eval_split in {"ood_dev", "ood_final"} else eval_root / "images"
    register_dataset(f"weld_os5_{eval_split}", eval_root / "instances.json", image_root)
    return tuple(train_names), f"weld_os5_{eval_split}"


def check_datasets(data_root, eval_split):
    train_names, eval_name = register_datasets(data_root, eval_split)
    for name in (*train_names, eval_name):
        records = DatasetCatalog.get(name)
        if not records:
            raise RuntimeError(f"Dataset is empty: {name}")
        missing = [r["file_name"] for r in records if not Path(r["file_name"]).is_file()]
        if missing:
            raise RuntimeError(f"{name} has missing image files, first: {missing[0]}")
        class_ids = {ann["category_id"] for r in records for ann in r.get("annotations", [])}
        if not class_ids.issubset(set(range(len(CLASSES)))):
            raise RuntimeError(f"Unexpected training category id in {name}: {sorted(class_ids)}")
        invalid_masks = [ann for r in records for ann in r.get("annotations", [])
                         if not ann.get("segmentation")]
        if invalid_masks:
            raise RuntimeError(f"{name} has annotations without a valid polygon mask: {len(invalid_masks)}")
        print(f"[data-check] {name}: {len(records)} images, category_ids={sorted(class_ids)}", flush=True)


def setup(args):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from maskdino import add_maskdino_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file(args.config_file)
    train_names, eval_name = register_datasets(args.data_root, args.eval_split)
    cfg.DATASETS.TRAIN = train_names
    cfg.DATASETS.TEST = (eval_name,)
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.max_iter
    cfg.SOLVER.CHECKPOINT_PERIOD = args.checkpoint_period or args.eval_period
    cfg.SOLVER.STEPS = tuple(sorted({step for step in (
        int(args.max_iter * 0.8), int(args.max_iter * 0.9)
    ) if 0 < step < args.max_iter}))
    cfg.TEST.EVAL_PERIOD = args.eval_period
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(CLASSES)
    cfg.MODEL.MaskDINO.NUM_OBJECT_QUERIES = args.queries
    cfg.INPUT.FORMAT = "RGB"
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = args.output
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def main(args):
    if args.check_data:
        check_datasets(args.data_root, args.eval_split)
        return
    from mask_dpdl.detector import MASKDINO_ROOT

    repo_root = MASKDINO_ROOT
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from train_net import Trainer as MaskDINOTrainer
    from mask_dpdl.maskdino_memory_eval import enable_memory_efficient_eval

    class Trainer(MaskDINOTrainer):
        @classmethod
        def build_model(cls, cfg):
            model = super().build_model(cfg)
            if not args.standard_eval:
                enable_memory_efficient_eval(model)
            return model

    cfg = setup(args)
    default_setup(cfg, args)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    if args.eval_only:
        import json
        from detectron2.checkpoint import DetectionCheckpointer
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume)
        results = Trainer.test(cfg, model)
        (Path(cfg.OUTPUT_DIR) / "evaluation_results.json").write_text(
            json.dumps({"split": args.eval_split, "weights": cfg.MODEL.WEIGHTS,
                        "metrics": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        return results
    trainer = Trainer(cfg)
    if hasattr(trainer._trainer, "log_grad_scaler"):
        trainer._trainer.log_grad_scaler = True
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--data-root", default=str(ROOT / "data" / "OpenSet5"))
    parser.add_argument("--eval-split", choices=("val", "id_test", "ood_dev", "ood_final"), default="val")
    parser.add_argument("--check-data", action="store_true", help="Load COCO records and verify image paths only")
    parser.add_argument("--output", default=str(ROOT / "output" / "OpenSet5_R50"))
    parser.add_argument("--weights", required=True)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--eval-period", type=int, default=5000)
    parser.add_argument("--checkpoint-period", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--standard-eval", action="store_true",
                        help="Use the repository's full-tensor evaluation instead of chunked masks")
    args = parser.parse_args()
    launch(main, args.num_gpus, num_machines=args.num_machines,
           machine_rank=args.machine_rank, dist_url=args.dist_url, args=(args,))
