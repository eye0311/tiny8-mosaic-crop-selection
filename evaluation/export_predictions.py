"""Export one model at one resolution for the VisDrone protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops


class StopOnNMSTimeout(logging.Handler):
    """Incomplete NMS output must not become a successful diagnostic export."""

    def emit(self, record):
        if "NMS time limit" in record.getMessage():
            raise RuntimeError(record.getMessage())


class ExportValidator(DetectionValidator):
    """DetectionValidator that always records per-image preds+GT in original pixel xyxy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_records: List[Dict[str, Any]] = []

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            self.seen += 1
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)

            cls = pbatch["cls"].cpu().numpy()
            no_pred = len(predn["cls"]) == 0
            self.metrics.update_stats(
                {
                    **self._process_batch(predn, pbatch),
                    "target_cls": cls,
                    "target_img": np.unique(cls),
                    "conf": np.zeros(0) if no_pred else predn["conf"].cpu().numpy(),
                    "pred_cls": np.zeros(0) if no_pred else predn["cls"].cpu().numpy(),
                }
            )
            if self.args.plots:
                self.confusion_matrix.process_batch(predn, pbatch, conf=self.args.conf)

            # Scale pred + GT to original image coordinates
            ori_h, ori_w = [int(x) for x in pbatch["ori_shape"]]
            imgsz = pbatch["imgsz"]
            ratio_pad = pbatch["ratio_pad"]
            im_file = str(pbatch["im_file"])
            stem = Path(im_file).stem

            if no_pred:
                pred_xyxy = np.zeros((0, 4), dtype=np.float32)
                pred_conf = np.zeros((0,), dtype=np.float32)
                pred_cls = np.zeros((0,), dtype=np.int32)
            else:
                scaled = self.scale_preds(predn, pbatch)
                pred_xyxy = scaled["bboxes"].detach().cpu().numpy().astype(np.float32)
                pred_conf = scaled["conf"].detach().cpu().numpy().astype(np.float32)
                pred_cls = scaled["cls"].detach().cpu().numpy().astype(np.int32)

            if len(cls):
                gt_boxed = ops.scale_boxes(
                    imgsz,
                    pbatch["bboxes"].detach().clone(),
                    pbatch["ori_shape"],
                    ratio_pad=ratio_pad,
                )
                gt_xyxy = gt_boxed.cpu().numpy().astype(np.float32)
                gt_cls = cls.astype(np.int32)
            else:
                gt_xyxy = np.zeros((0, 4), dtype=np.float32)
                gt_cls = np.zeros((0,), dtype=np.int32)

            # ratio_pad may be nested tensors/lists
            rp = ratio_pad
            if isinstance(rp, (list, tuple)):
                rp_ser = [[float(x) for x in rp[0]], [float(x) for x in rp[1]]]
            else:
                rp_ser = rp

            self.image_records.append(
                {
                    "image_id": stem,
                    "file_name": Path(im_file).name,
                    "im_file": im_file,
                    "ori_width": ori_w,
                    "ori_height": ori_h,
                    "letterbox_imgsz": [int(imgsz[0]), int(imgsz[1])],
                    "ratio_pad": rp_ser,
                    "n_pred": int(len(pred_cls)),
                    "n_gt": int(len(gt_cls)),
                    "predictions": [
                        {
                            "xyxy": [float(a) for a in box],
                            "cls": int(c),
                            "score": float(s),
                            "cls_name": CLASS_NAMES.get(int(c), str(int(c))),
                        }
                        for box, c, s in zip(pred_xyxy, pred_cls, pred_conf)
                    ],
                    "gt": [
                        {
                            "xyxy": [float(a) for a in box],
                            "cls": int(c),
                            "cls_name": CLASS_NAMES.get(int(c), str(int(c))),
                        }
                        for box, c in zip(gt_xyxy, gt_cls)
                    ],
                }
            )

            if no_pred:
                continue
            if self.args.save_json:
                predn_scaled = self.scale_preds(predn, pbatch)
                self.pred_to_json(predn_scaled, pbatch)
            if self.args.save_txt:
                predn_scaled = self.scale_preds(predn, pbatch)
                self.save_one_txt(
                    predn_scaled,
                    self.args.save_conf,
                    pbatch["ori_shape"],
                    self.save_dir / "labels" / f"{Path(pbatch['im_file']).stem}.txt",
                )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--half", action="store_true", default=True)
    p.add_argument("--no-half", action="store_true")
    p.add_argument("--rect", action="store_true", default=True)
    p.add_argument("--no-rect", action="store_true")


    return p.parse_args()


def main():
    args = parse_args()
    half = False if args.no_half else True
    rect = False if args.no_rect else True
    global CLASS_NAMES
    names = yaml.safe_load(Path(args.data).read_text(encoding="utf8"))["names"]
    CLASS_NAMES = dict(enumerate(names)) if isinstance(names, list) else names
    if not args.tag or Path(args.tag).name != args.tag or args.tag in {".", ".."}:
        raise ValueError("Expected a single export tag")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    # Build validator args matching training-time val
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG

    overrides = dict(
        model=str(args.weights),
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=str(args.device),
        workers=args.workers,
        half=half,
        rect=rect,
        plots=False,
        save_json=True,
        save_txt=False,
        save_conf=True,
        augment=False,
        agnostic_nms=False,
        single_cls=False,
        verbose=True,
        project=str(out_dir),
        name="val_run",
        exist_ok=True,
        task="detect",
        mode="val",
        split="val",
    )
    cfg = get_cfg(DEFAULT_CFG, overrides)

    validator = ExportValidator(args=cfg, save_dir=out_dir / "ultralytics_val")
    weights_sha256 = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
    nms_guard = StopOnNMSTimeout()
    LOGGER.addHandler(nms_guard)
    started = time.perf_counter()
    stats = validator(model=str(args.weights))
    elapsed = time.perf_counter() - started
    LOGGER.removeHandler(nms_guard)

    # Per-class metrics
    metrics = validator.metrics
    names = validator.names
    per_class = []
    if hasattr(metrics, "box") and metrics.box.nc:
        # ap_class_index maps to class ids
        for i, c in enumerate(metrics.box.ap_class_index):
            per_class.append(
                {
                    "cls": int(c),
                    "cls_name": names.get(int(c), CLASS_NAMES.get(int(c), str(c))) if isinstance(names, dict) else str(names[int(c)]),
                    "precision": float(metrics.box.p[i]) if len(metrics.box.p) else None,
                    "recall": float(metrics.box.r[i]) if len(metrics.box.r) else None,
                    "ap50": float(metrics.box.ap50[i]) if hasattr(metrics.box, "ap50") else float(metrics.box.all_ap[i][0]),
                    "ap": float(metrics.box.ap[i]),
                }
            )

    overall = {
        "tag": args.tag,
        "weights": str(Path(args.weights).resolve()),
        "weights_sha256": weights_sha256,
        "data": str(Path(args.data).resolve()),
        "n_images_seen": int(validator.seen),
        "n_image_records": len(validator.image_records),
        "metrics_stats": {k: (float(v) if hasattr(v, "item") else v) for k, v in (stats or {}).items() if not isinstance(v, (list, dict))},
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()} if hasattr(metrics, "results_dict") else {},
        "per_class": per_class,
        "protocol": {
            "imgsz": args.imgsz,
            "batch": validator.args.batch,
            "rect": validator.args.rect,
            "half": validator.args.half,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "augment": False,
            "agnostic_nms": False,
            "workers": args.workers,
            "device": str(args.device),
            "fitness_def": "0.1*mAP50 + 0.9*mAP50-95",
            "note": "Explicit validation protocol; compare the recorded fields, not training defaults.",
        },
        "runtime": {
            "validation_wall_seconds_including_setup": elapsed,
            "stage_ms_per_image_excluding_warmup": dict(validator.speed),
            "device": str(validator.device),
            "gpu_name": torch.cuda.get_device_name(validator.device) if validator.device.type == "cuda" else None,
            "torch_peak_allocated_MiB_process": torch.cuda.max_memory_allocated(validator.device) / 2**20 if validator.device.type == "cuda" else None,
            "torch_peak_reserved_MiB_process": torch.cuda.max_memory_reserved(validator.device) / 2**20 if validator.device.type == "cuda" else None,
            "nms_time_limit_exceeded": False,
        },
        "class_names_0based": CLASS_NAMES,
        "json_category_id_note": "native pred_to_json uses 1-based class_map; this export uses 0-based cls matching YOLO labels",
        "bbox_format": "xyxy original-pixel coordinates",
        "ultralytics_version": __import__("ultralytics").__version__,
        "import_path": __import__("ultralytics").__file__,
    }

    # Sanity: zero-pred images kept
    n_empty = sum(1 for r in validator.image_records if r["n_pred"] == 0)
    overall["n_zero_pred_images"] = n_empty
    overall["n_pred_boxes_total"] = int(sum(r["n_pred"] for r in validator.image_records))
    overall["n_gt_boxes_total"] = int(sum(r["n_gt"] for r in validator.image_records))

    # Reject duplicate image_id before write
    ids = [r["image_id"] for r in validator.image_records]
    if len(ids) != len(set(ids)):
        from collections import Counter
        dups = [k for k, v in Counter(ids).items() if v > 1]
        raise SystemExit(f"duplicate image_id in export records: {dups[:10]}")
    if len(validator.image_records) != int(validator.seen):
        raise SystemExit(
            f"image_records ({len(validator.image_records)}) != seen ({validator.seen})"
        )

    records_path = out_dir / f"{args.tag}_per_image.jsonl"
    with records_path.open("w", encoding="utf-8", newline='\n') as f:
        for r in validator.image_records:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write('\n')

    # Verify JSONL: one JSON object per line, round-trip readable
    n_lines = 0
    with records_path.open("r", encoding="utf-8", newline=None) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            json.loads(line)
            n_lines += 1
    if n_lines != len(validator.image_records):
        raise SystemExit(f"JSONL line count {n_lines} != records {len(validator.image_records)}")

    metrics_path = out_dir / f"{args.tag}_metrics.json"
    metrics_path.write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact image inventory (always includes zero-pred)
    inv = [
        {
            "image_id": r["image_id"],
            "file_name": r["file_name"],
            "ori_width": r["ori_width"],
            "ori_height": r["ori_height"],
            "n_pred": r["n_pred"],
            "n_gt": r["n_gt"],
            "gt_cls": [g["cls"] for g in r["gt"]],
        }
        for r in validator.image_records
    ]
    if len(inv) != int(validator.seen):
        raise SystemExit(f"inventory size {len(inv)} != seen {validator.seen}")
    (out_dir / f"{args.tag}_image_inventory.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== EXPORT DONE ===")
    print(f"records: {records_path}")
    print(f"metrics: {metrics_path}")
    print(f"images:  {validator.seen}  zero_pred: {n_empty}")
    print(f"preds:   {overall['n_pred_boxes_total']}  gt: {overall['n_gt_boxes_total']}")
    rd = overall.get("results_dict", {})
    for k in sorted(rd):
        if "mAP" in k or "fitness" in k:
            print(f"  {k}: {rd[k]:.6f}")


if __name__ == "__main__":
    main()
