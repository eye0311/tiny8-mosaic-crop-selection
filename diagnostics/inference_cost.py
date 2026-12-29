"""Measure a single full-image or tiled validation run with explicit weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

CLASS_NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}
STRIDE = 32
PAD = 0.5


def val_rect_hw(h: int, w: int, imgsz: int, stride: int = STRIDE, pad: float = PAD):
    """Match YOLODataset.set_rectangle batch shape for a single image."""
    ar = h / float(w)
    if ar < 1:
        shape = np.array([ar, 1.0])
    elif ar > 1:
        shape = np.array([1.0, 1.0 / ar])
    else:
        shape = np.array([1.0, 1.0])
    hw = np.ceil(shape * imgsz / stride + pad).astype(int) * stride
    return int(hw[0]), int(hw[1])


def plan_windows(width: int, height: int, n_tiles: int, overlap: float):
    """Horizontal covering windows. No GT. Returns list of (x0,y0,x1,y1)."""
    if n_tiles < 1:
        raise ValueError("n_tiles must be >= 1")
    if n_tiles == 1:
        return [(0, 0, width, height)]
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    win_w = int(round(width / ((n_tiles - 1) * (1.0 - overlap) + 1.0)))
    win_w = min(max(win_w, 1), width)
    xs = []
    for i in range(n_tiles):
        if i == n_tiles - 1:
            x0 = width - win_w
        else:
            x0 = int(round(i * win_w * (1.0 - overlap)))
        x0 = max(0, min(x0, width - win_w))
        xs.append(x0)
    ordered = []
    for x0 in xs:
        box = (x0, 0, x0 + win_w, height)
        if box not in ordered:
            ordered.append(box)
    if ordered[0][0] != 0 or ordered[-1][2] != width:
        raise ValueError(f"windows do not cover width: {ordered}")
    return ordered


def choose_tile_imgsz(crop_h: int, crop_w: int, n_tiles: int, budget_px: int, cap: int = 640):
    """Largest stride-aligned imgsz<=cap with n_tiles * letterbox_px <= budget_px."""
    for imgsz in range(cap, STRIDE - 1, -STRIDE):
        th, tw = val_rect_hw(crop_h, crop_w, imgsz)
        if n_tiles * th * tw <= budget_px:
            return imgsz, (th, tw)
    return None, None


def plan_image(width: int, height: int, max_tiles: int, overlap: float, include_global: bool, cap: int = 640):
    """Plan windows + imgsz under equal-pixel budget vs full@960 val letterbox."""
    budget_hw = val_rect_hw(height, width, 960)
    budget_px = budget_hw[0] * budget_hw[1]
    global_hw = val_rect_hw(height, width, 640)
    global_px = global_hw[0] * global_hw[1] if include_global else 0

    n = max_tiles
    while n >= 1:
        windows = plan_windows(width, height, n, overlap)
        x0, y0, x1, y1 = windows[0]
        crop_w, crop_h = x1 - x0, y1 - y0
        remain = budget_px - global_px
        imgsz, tile_hw = choose_tile_imgsz(crop_h, crop_w, len(windows), remain, cap=cap)
        if imgsz is not None:
            tile_px = tile_hw[0] * tile_hw[1]
            sum_px = len(windows) * tile_px + global_px
            return {
                "windows": windows,
                "n_tiles": len(windows),
                "tile_imgsz": imgsz,
                "tile_letterbox_hw": tile_hw,
                "include_global": include_global,
                "global_letterbox_hw": global_hw if include_global else None,
                "budget_960_hw": budget_hw,
                "budget_960_px": budget_px,
                "sum_input_px": sum_px,
                "within_budget": sum_px <= budget_px,
                "n_network_calls": len(windows) + (1 if include_global else 0),
            }
        n -= 1
    raise RuntimeError(f"cannot fit any tile plan under budget for {width}x{height}")


def letterbox_val_style(im_bgr: np.ndarray, imgsz: int, scaleup: bool = True):
    """Letterbox to val rect shape; scaleup=True so small crops can magnify."""
    import cv2

    h, w = im_bgr.shape[:2]
    nh, nw = val_rect_hw(h, w, imgsz)
    r = min(nh / h, nw / w)
    if not scaleup:
        r = min(r, 1.0)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(im_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = nw - new_w, nh - new_h
    left = int(round(dw / 2 - 0.1))
    right = int(round(dw / 2 + 0.1))
    top = int(round(dh / 2 - 0.1))
    bottom = int(round(dh / 2 + 0.1))
    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if out.shape[0] != nh or out.shape[1] != nw:
        raise RuntimeError(f"letterbox shape {out.shape[:2]} != planned {(nh, nw)}")
    return out, r, left, top, (nh, nw)


def merge_xyxy(boxes, scores, classes, iou_thres: float, max_det: int):
    """Class-aware NMS on original-pixel xyxy; keep descending score order."""
    import torch
    from torchvision.ops import nms

    if len(boxes) == 0:
        return (
            np.zeros((0, 4), np.float32),
            np.zeros((0,), np.float32),
            np.zeros((0,), np.int32),
        )
    boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    classes_t = torch.as_tensor(classes, dtype=torch.int64)
    keep = []
    for c in classes_t.unique():
        idx = (classes_t == c).nonzero(as_tuple=False).view(-1)
        k = nms(boxes_t[idx], scores_t[idx], iou_thres)
        keep.append(idx[k])
    keep = torch.cat(keep)
    order = keep[scores_t[keep].argsort(descending=True)]
    order = order[:max_det]
    return (
        boxes_t[order].numpy().astype(np.float32),
        scores_t[order].numpy().astype(np.float32),
        classes_t[order].numpy().astype(np.int32),
    )


def infer_one_image_full(im_bgr, model_net, device, imgsz, half, conf, iou, max_det, cap, sync_stages=False):
    import torch
    from ultralytics.utils import ops

    height, width = im_bgr.shape[:2]
    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pre0 = time.perf_counter()

    # Ultralytics val uses scaleup=False for full-image letterbox
    lb, ratio, pad_x, pad_y, (nh, nw) = letterbox_val_style(
        im_bgr, imgsz, scaleup=False
    )
    tensor = torch.from_numpy(lb[:, :, ::-1].transpose(2, 0, 1).copy()).contiguous()
    tensor = tensor.to(device, non_blocking=False)
    tensor = (tensor.half() if half and device.type == "cuda" else tensor.float()) / 255.0
    tensor = tensor.unsqueeze(0)

    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    t_fwd0 = time.perf_counter()

    with torch.no_grad():
        preds = model_net(tensor)

    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    t_post0 = time.perf_counter()

    pred = preds[0] if isinstance(preds, (list, tuple)) else preds
    det = ops.non_max_suppression(
        pred,
        conf_thres=conf,
        iou_thres=iou,
        agnostic=False,
        max_det=max_det,
        nc=len(CLASS_NAMES),
    )[0]
    if det is not None and len(det):
        det = det.float().cpu()
        boxes = det[:, :4].clone()
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes[:, :4] /= ratio
        boxes[:, [0, 2]].clamp_(0, width)
        boxes[:, [1, 3]].clamp_(0, height)
        if len(boxes) > cap:
            boxes = boxes[:cap]
            scores = det[:cap, 4].numpy()
            classes = det[:cap, 5].numpy().astype(np.int32)
        else:
            scores = det[:, 4].numpy()
            classes = det[:, 5].numpy().astype(np.int32)
        boxes = boxes.numpy()
    else:
        boxes = np.zeros((0, 4), np.float32)
        scores = np.zeros((0,), np.float32)
        classes = np.zeros((0,), np.int32)

    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    t_end = time.perf_counter()

    return {
        "input_px": int(nh * nw),
        "n_calls": 1,
        "n_boxes": int(len(classes)),
        "pre_ms": (t_fwd0 - t_pre0) * 1000.0,
        "fwd_ms": (t_post0 - t_fwd0) * 1000.0,
        "post_ms": (t_end - t_post0) * 1000.0,
    }


def infer_one_image_tile(
    im_bgr, model_net, device, half, conf, iou, max_det, cap, overlap=0.2, sync_stages=False, batched=False
):
    import torch
    from ultralytics.utils import ops

    height, width = im_bgr.shape[:2]
    pre_acc = 0.0
    fwd_acc = 0.0
    post_acc = 0.0

    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    plan = plan_image(
        width, height, max_tiles=2, overlap=overlap, include_global=False, cap=640
    )

    all_boxes, all_scores, all_cls = [], [], []
    if batched:
        tensors = []
        meta = []
        for x0, y0, x1, y1 in plan["windows"]:
            crop = im_bgr[y0:y1, x0:x1]
            lb, ratio, pad_x, pad_y, (nh, nw) = letterbox_val_style(
                crop, plan["tile_imgsz"], scaleup=True
            )
            tensors.append(lb[:, :, ::-1].transpose(2, 0, 1))
            meta.append((x0, y0, ratio, pad_x, pad_y))
        batch_np = np.ascontiguousarray(np.stack(tensors, axis=0))
        tensor = torch.from_numpy(batch_np).to(device, non_blocking=False)
        tensor = (tensor.half() if half and device.type == "cuda" else tensor.float()) / 255.0
        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        tf0 = time.perf_counter()
        pre_acc = (tf0 - t0) * 1000.0

        with torch.no_grad():
            preds = model_net(tensor)

        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        tpo0 = time.perf_counter()
        fwd_acc = (tpo0 - tf0) * 1000.0

        pred = preds[0] if isinstance(preds, (list, tuple)) else preds
        dets = ops.non_max_suppression(
            pred,
            conf_thres=conf,
            iou_thres=iou,
            agnostic=False,
            max_det=max_det,
            nc=len(CLASS_NAMES),
        )
        for det, (x0, y0, ratio, pad_x, pad_y) in zip(dets, meta):
            if det is not None and len(det):
                det = det.float().cpu()
                boxes = det[:, :4].clone()
                boxes[:, [0, 2]] -= pad_x
                boxes[:, [1, 3]] -= pad_y
                boxes[:, :4] /= ratio
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
                boxes[:, [0, 2]].clamp_(0, width)
                boxes[:, [1, 3]].clamp_(0, height)
                all_boxes.append(boxes.numpy())
                all_scores.append(det[:, 4].numpy())
                all_cls.append(det[:, 5].numpy().astype(np.int32))
        if all_boxes:
            boxes = np.concatenate(all_boxes, 0)
            scores = np.concatenate(all_scores, 0)
            classes = np.concatenate(all_cls, 0)
        else:
            boxes = np.zeros((0, 4), np.float32)
            scores = np.zeros((0,), np.float32)
            classes = np.zeros((0,), np.int32)
        boxes, scores, classes = merge_xyxy(boxes, scores, classes, iou, max_det)
        if len(classes) > cap:
            boxes, scores, classes = boxes[:cap], scores[:cap], classes[:cap]
        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        post_acc = (time.perf_counter() - tpo0) * 1000.0
        return {
            "input_px": int(plan["sum_input_px"]),
            "n_calls": 1,
            "n_boxes": int(len(classes)),
            "pre_ms": pre_acc,
            "fwd_ms": fwd_acc,
            "post_ms": post_acc,
        }

    if sync_stages:
        pre_acc += (time.perf_counter() - t0) * 1000.0

    for x0, y0, x1, y1 in plan["windows"]:
        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        tp0 = time.perf_counter()
        crop = im_bgr[y0:y1, x0:x1]
        lb, ratio, pad_x, pad_y, (nh, nw) = letterbox_val_style(
            crop, plan["tile_imgsz"], scaleup=True
        )
        tensor = torch.from_numpy(lb[:, :, ::-1].transpose(2, 0, 1).copy()).contiguous()
        tensor = tensor.to(device, non_blocking=False)
        tensor = (tensor.half() if half and device.type == "cuda" else tensor.float()) / 255.0
        tensor = tensor.unsqueeze(0)
        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        tf0 = time.perf_counter()
        pre_acc += (tf0 - tp0) * 1000.0

        with torch.no_grad():
            preds = model_net(tensor)

        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        tpo0 = time.perf_counter()
        fwd_acc += (tpo0 - tf0) * 1000.0

        pred = preds[0] if isinstance(preds, (list, tuple)) else preds
        det = ops.non_max_suppression(
            pred,
            conf_thres=conf,
            iou_thres=iou,
            agnostic=False,
            max_det=max_det,
            nc=len(CLASS_NAMES),
        )[0]
        if det is not None and len(det):
            det = det.float().cpu()
            boxes = det[:, :4].clone()
            boxes[:, [0, 2]] -= pad_x
            boxes[:, [1, 3]] -= pad_y
            boxes[:, :4] /= ratio
            boxes[:, [0, 2]] += x0
            boxes[:, [1, 3]] += y0
            boxes[:, [0, 2]].clamp_(0, width)
            boxes[:, [1, 3]].clamp_(0, height)
            all_boxes.append(boxes.numpy())
            all_scores.append(det[:, 4].numpy())
            all_cls.append(det[:, 5].numpy().astype(np.int32))
        if sync_stages and device.type == "cuda":
            torch.cuda.synchronize(device)
        post_acc += (time.perf_counter() - tpo0) * 1000.0

    tm0 = time.perf_counter()
    if all_boxes:
        boxes = np.concatenate(all_boxes, 0)
        scores = np.concatenate(all_scores, 0)
        classes = np.concatenate(all_cls, 0)
    else:
        boxes = np.zeros((0, 4), np.float32)
        scores = np.zeros((0,), np.float32)
        classes = np.zeros((0,), np.int32)

    boxes, scores, classes = merge_xyxy(boxes, scores, classes, iou, max_det)
    if len(classes) > cap:
        boxes, scores, classes = boxes[:cap], scores[:cap], classes[:cap]
    if sync_stages and device.type == "cuda":
        torch.cuda.synchronize(device)
    post_acc += (time.perf_counter() - tm0) * 1000.0

    return {
        "input_px": int(plan["sum_input_px"]),
        "n_calls": int(plan["n_network_calls"]),
        "n_boxes": int(len(classes)),
        "pre_ms": pre_acc,
        "fwd_ms": fwd_acc,
        "post_ms": post_acc,
    }


def run_single(args):
    import cv2
    import torch
    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"missing weights: {weights}")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    images = sorted((args.visdrone_root / "images/val").glob("*.jpg"))
    assert len(images) == 548, len(images)

    device = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
    model = YOLO(str(weights))
    model.to(device)
    if args.fuse:
        model.model.fuse()
    if args.half and device.type == "cuda":
        model.model.half()
    model.model.eval()
    net = model.model

    def step(im_bgr, sync_stages=False):
        if args.mode == "full_640":
            return infer_one_image_full(
                im_bgr, net, device, 640, args.half, args.conf, args.iou, args.max_det, args.cap, sync_stages
            )
        elif args.mode == "full_960":
            return infer_one_image_full(
                im_bgr, net, device, 960, args.half, args.conf, args.iou, args.max_det, args.cap, sync_stages
            )
        elif args.mode == "tile_2x480":
            return infer_one_image_tile(
                im_bgr, net, device, args.half, args.conf, args.iou, args.max_det, args.cap, 0.2, sync_stages, batched=False
            )
        elif args.mode == "tile_2x480_batched":
            return infer_one_image_tile(
                im_bgr, net, device, args.half, args.conf, args.iou, args.max_det, args.cap, 0.2, sync_stages, batched=True
            )
        raise ValueError(args.mode)

    # Pre-read warmup images and run unified warmup (>=warmup iters AND >=1.5s to stabilize GPU boost clock)
    warmup_ims = [cv2.imread(str(images[i % len(images)])) for i in range(min(30, len(images)))]
    w_t0 = time.perf_counter()
    w_iters = 0
    while w_iters < args.warmup or (time.perf_counter() - w_t0) < 1.5:
        step(warmup_ims[w_iters % len(warmup_ims)], sync_stages=False)
        w_iters += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Pass 1: unperturbed end-to-end timing (outer sync only) + clean peak VRAM
    e2e_ms = []
    px_list = []
    calls_list = []
    boxes_list = []
    for img_path in images:
        im = cv2.imread(str(img_path))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        info = step(im, sync_stages=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        e2e_ms.append(dt)
        px_list.append(info["input_px"])
        calls_list.append(info["n_calls"])
        boxes_list.append(info["n_boxes"])

    peak_alloc_mib = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if device.type == "cuda" else None
    )
    peak_reserved_mib = (
        torch.cuda.max_memory_reserved(device) / (1024.0 ** 2) if device.type == "cuda" else None
    )

    # Pass 2: stage breakdown timing (synchronized between stages)
    pre_ms, fwd_ms, post_ms = [], [], []
    for img_path in images:
        im = cv2.imread(str(img_path))
        info = step(im, sync_stages=True)
        pre_ms.append(info["pre_ms"])
        fwd_ms.append(info["fwd_ms"])
        post_ms.append(info["post_ms"])

    e2e = np.asarray(e2e_ms, dtype=np.float64)
    pre = np.asarray(pre_ms, dtype=np.float64)
    fwd = np.asarray(fwd_ms, dtype=np.float64)
    post = np.asarray(post_ms, dtype=np.float64)

    res = {
        "label": args.label or args.mode,
        "mode": args.mode,
        "weights": str(weights.resolve()),
        "weights_sha256": sha,
        "protocol": {
            "batch": 1,
            "half": bool(args.half),
            "fused": bool(args.fuse),
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "cap": args.cap,
            "warmup_images": w_iters,
            "n_images": len(images),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "ultralytics_version": __import__("ultralytics").__version__,
            "platform": platform.platform(),
        },
        "input_cost": {
            "mean_input_px": float(np.mean(px_list)),
            "min_input_px": int(np.min(px_list)),
            "max_input_px": int(np.max(px_list)),
            "mean_network_calls": float(np.mean(calls_list)),
            "mean_output_boxes": float(np.mean(boxes_list)),
        },
        "latency_e2e_ms": {
            "median": float(np.median(e2e)),
            "mean": float(np.mean(e2e)),
            "p90": float(np.percentile(e2e, 90)),
            "p95": float(np.percentile(e2e, 95)),
            "p99": float(np.percentile(e2e, 99)),
            "min": float(np.min(e2e)),
            "max": float(np.max(e2e)),
            "fps_from_mean": float(1000.0 / np.mean(e2e)),
            "fps_from_median": float(1000.0 / np.median(e2e)),
        },
        "stage_breakdown_ms": {
            "preprocess_median": float(np.median(pre)),
            "preprocess_mean": float(np.mean(pre)),
            "forward_median": float(np.median(fwd)),
            "forward_mean": float(np.mean(fwd)),
            "postprocess_merge_median": float(np.median(post)),
            "postprocess_merge_mean": float(np.mean(post)),
        },
        "vram_mib": {
            "peak_allocated": peak_alloc_mib,
            "peak_reserved": peak_reserved_mib,
        },
    }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.out_json).open("x", encoding="utf8") as stream:
            json.dump(res, stream, ensure_ascii=False, indent=2)

    print(
        f"[{res['label']}] px={res['input_cost']['mean_input_px']:.0f} "
        f"e2e med={res['latency_e2e_ms']['median']:.2f}ms mean={res['latency_e2e_ms']['mean']:.2f}ms "
        f"P95={res['latency_e2e_ms']['p95']:.2f}ms | "
        f"pre={res['stage_breakdown_ms']['preprocess_median']:.2f} "
        f"fwd={res['stage_breakdown_ms']['forward_median']:.2f} "
        f"post={res['stage_breakdown_ms']['postprocess_merge_median']:.2f} | "
        f"VRAM alloc={peak_alloc_mib:.1f}MiB res={peak_reserved_mib:.1f}MiB",
        flush=True,
    )

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visdrone-root", type=Path, required=True)
    p.add_argument("--mode", required=True, choices=["full_640", "full_960", "tile_2x480", "tile_2x480_batched"])
    p.add_argument("--weights", required=True, type=str)
    p.add_argument("--label", type=str, default=None)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--cap", type=int, default=300)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--device", default="0")
    p.add_argument("--half", action="store_true", default=True)
    p.add_argument("--no-half", action="store_true")
    p.add_argument("--fuse", action="store_true", default=True)
    p.add_argument("--no-fuse", action="store_true")
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if args.no_half:
        args.half = False
    if args.no_fuse:
        args.fuse = False
    if args.out_json.exists():
        raise FileExistsError(args.out_json)
    run_single(args)


if __name__ == "__main__":
    main()
