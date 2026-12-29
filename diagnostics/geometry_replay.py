"""Paired 640/960 Mosaic geometry with a 50-image parity check at each scale."""
import argparse
from PIL import Image
import json
import math
import os
import random
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["YOLO_OFFLINE"] = "True"
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
import yaml

from ultralytics.data.dataset import YOLODataset  # noqa: E402
from ultralytics.utils import IterableSimpleNamespace  # noqa: E402
from ultralytics.utils.ops import xywh2xyxy  # noqa: E402

DATALOADER_GEN_SEED = 6148914691236517205
SELFCHECK_RNG_SEED = 20261219
REPLAY_RNG_SEED = 20261219

AUG_KEYS = (
    "imgsz",
    "batch",
    "rect",
    "cache",
    "mosaic",
    "close_mosaic",
    "scale",
    "translate",
    "degrees",
    "shear",
    "perspective",
    "fliplr",
    "flipud",
    "mixup",
    "cutmix",
    "copy_paste",
    "copy_paste_mode",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "bgr",
)

SREF_BINS = (
    ("le2", "≤2 px", 0.0, 2.0),
    ("b2_3", "(2,3] px", 2.0, 3.0),
    ("b3_4", "(3,4] px", 3.0, 4.0),
    ("le4", "≤4 px", 0.0, 4.0),
    ("b4_8", "(4,8] px", 4.0, 8.0),
    ("b8_16", "(8,16] px", 8.0, 16.0),
    ("b16_24", "(16,24] px", 16.0, 24.0),
    ("gt24", ">24 px", 24.0, float("inf")),
    ("all", "All", 0.0, float("inf")),
)

SIN_BINS = (
    ("le4", "≤4 px", 0.0, 4.0),
    ("b4_6", "(4,6] px", 4.0, 6.0),
    ("b6_8", "(6,8] px", 6.0, 8.0),
    ("b8_12", "(8,12] px", 8.0, 12.0),
    ("b12_16", "(12,16] px", 12.0, 16.0),
    ("gt16", ">16 px", 16.0, float("inf")),
)

MIG_BINS = (
    ("le4", "≤4"),
    ("b4_8", "(4,8]"),
    ("b8_16", "(8,16]"),
    ("b16_24", "(16,24]"),
    ("gt24", ">24"),
)

YNORM_BINS = (
    ("[0,0.25)", 0.0, 0.25),
    ("[0.25,0.50)", 0.25, 0.50),
    ("[0.50,0.75)", 0.50, 0.75),
    ("[0.75,1.0]", 0.75, 1.000001),
)


def _bin_mask(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if lo <= 0.0:
        if math.isinf(hi):
            return np.ones(len(arr), dtype=bool)
        return arr <= hi
    if math.isinf(hi):
        return arr > lo
    return (arr > lo) & (arr <= hi)



CONFIG = Path(__file__).resolve().parents[1] / "configs"


def train_labels(root):
    images = sorted((root / "images/train").glob("*.jpg"))
    if len(images) != 6471:
        raise ValueError("Expected 6471 VisDrone training images")
    labels = []
    for image in images:
        with Image.open(image) as im:
            w, h = im.size
        path = root / "labels/train" / image.with_suffix(".txt").name
        rows = [line.split() for line in path.read_text("utf8").splitlines() if line.strip()]
        data = np.array(rows, np.float32) if rows else np.empty((0, 5), np.float32)
        if (data.shape[1] != 5 or not np.isfinite(data).all() or (data < 0).any()
                or (data[:, 1:] > 1).any() or (data[:, 0] >= 10).any() or (data[:, 0] % 1).any()):
            raise ValueError(f"Invalid labels in {path}")
        _, keep = np.unique(data, axis=0, return_index=True)
        if len(keep) < len(data):
            data = data[keep]
        labels.append(dict(im_file=str(image), shape=(h, w), cls=data[:, :1], bboxes=data[:, 1:],
                           segments=[], keypoints=None, normalized=True, bbox_format="xywh"))
    return labels


def config():
    common = json.loads((CONFIG / "experiments.json").read_text("utf8"))["common"]
    return dict(common, imgsz=640, batch=8)


def class_names():
    return dict(enumerate(yaml.safe_load((CONFIG / "visdrone.example.yaml").read_text("utf8"))["names"]))


def _load_hyp_and_data(root):
    e16_cfg = config()
    aug_e16 = {k: e16_cfg[k] for k in AUG_KEYS}
    assert aug_e16["imgsz"] == 640
    assert aug_e16["batch"] == 8
    assert aug_e16["mosaic"] == 1.0
    assert aug_e16["scale"] == 0.5
    assert aug_e16["translate"] == 0.1
    assert aug_e16["degrees"] == 0.0
    assert aug_e16["shear"] == 0.0
    assert aug_e16["perspective"] == 0.0
    assert aug_e16["fliplr"] == 0.5
    assert aug_e16["flipud"] == 0.0
    assert aug_e16["mixup"] == 0.0
    assert aug_e16["cutmix"] == 0.0
    assert aug_e16["copy_paste"] == 0.0


    return e16_cfg, aug_e16, dict(names=class_names(), nc=10, channels=3, root=root)


class ReplayDataset(YOLODataset):
    def get_labels(self):
        return train_labels(self.data["root"])


def _make_real_dataset(cfg_dict: dict, data_dict: dict) -> YOLODataset:
    hyp = IterableSimpleNamespace(**cfg_dict)
    return ReplayDataset(
        img_path=str(data_dict["root"] / "images/train"),
        imgsz=int(cfg_dict["imgsz"]),
        batch_size=int(cfg_dict["batch"]),
        augment=True,
        hyp=hyp,
        rect=False,
        cache=False,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix="train: ",
        task="detect",
        classes=None,
        data=data_dict,
        fraction=1.0,
    )


def _resized_hw(h0: int, w0: int, load_imgsz: int) -> tuple[int, int]:
    """Exact replica of BaseDataset.load_image rect_mode=True resizing (base.py L241-244)."""
    r = load_imgsz / max(h0, w0)
    if r != 1:
        w = min(math.ceil(w0 * r), load_imgsz)
        h = min(math.ceil(h0 * r), load_imgsz)
        return h, w
    return h0, w0


def _sample_one_mosaic_geometry(
    idx0: int,
    raw_items: list[dict],
    buf_list: list[int],
    buf_set: set[int],
    max_buffer_length: int,
    load_imgsz: int,
    hyp: dict,
    return_final_boxes: bool = False,
):
    """Execute exact Mosaic4 + RandomPerspective + box_candidates + RNG lockstep for 1 sample.

    Matches ultralytics/data/augment.py (Mosaic, CopyPaste, RandomPerspective, MixUp, CutMix,
    Albumentations=None, RandomHSV[no python random], RandomFlip, Format._format_img) step-for-step.
    """
    s = int(hyp["imgsz"])  # 640
    border = (-s // 2, -s // 2)  # (-320, -320)

    def _touch_buffer(i: int):
        if i not in buf_set:
            buf_set.add(i)
            buf_list.append(i)
            if 1 < len(buf_list) >= max_buffer_length:
                j = buf_list.pop(0)
                buf_set.remove(j)

    # 1. BaseDataset.get_image_and_label(idx0) -> load_image(idx0)
    _touch_buffer(idx0)

    # 2. Mosaic.__call__: random.uniform(0, 1) > p
    p_mosaic = float(hyp["mosaic"])
    u_mos = random.uniform(0, 1)
    assert u_mos <= p_mosaic, "Expected mosaic=1.0 to always fire"

    # 3. Mosaic.get_indexes(): random.choices(list(buffer), k=3)
    other_idxs = random.choices(list(buf_list), k=3)
    for oi in other_idxs:
        _touch_buffer(oi)
    quad_idxs = [idx0, other_idxs[0], other_idxs[1], other_idxs[2]]

    # 4. Mosaic._mosaic4: yc, xc
    yc = int(random.uniform(-border[0], 2 * s + border[0]))
    xc = int(random.uniform(-border[1], 2 * s + border[1]))

    # Process each quadrant
    all_raw_boxes = []
    all_mos_clip_boxes = []
    all_cls = []
    all_sref = []
    all_ynorm = []
    all_quad = []
    all_good_mos = []

    mos_size = s * 2  # 1280
    for q_i, img_idx in enumerate(quad_idxs):
        it = raw_items[img_idx]
        h0, w0 = it["h0"], it["w0"]
        h, w = _resized_hw(h0, w0, load_imgsz)

        if q_i == 0:  # top left
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif q_i == 1:  # top right
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif q_i == 2:  # bottom left
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:  # bottom right
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

        padw = x1a - x1b
        padh = y1a - y1b

        nb = len(it["cls"])
        if nb == 0:
            continue
        # Match Mosaic._update_labels: xywh -> xyxy -> denormalize(w, h) -> add_padding(padw, padh)
        b_xyxy = it["xyxy_norm"].copy()  # float32 (nb, 4)
        b_xyxy[:, [0, 2]] *= w
        b_xyxy[:, [1, 3]] *= h
        b_xyxy[:, [0, 2]] += padw
        b_xyxy[:, [1, 3]] += padh

        b_clip = b_xyxy.copy()
        b_clip[:, [0, 2]] = b_clip[:, [0, 2]].clip(0, mos_size)
        b_clip[:, [1, 3]] = b_clip[:, [1, 3]].clip(0, mos_size)
        mos_areas = (b_clip[:, 2] - b_clip[:, 0]) * (b_clip[:, 3] - b_clip[:, 1])
        good_mos = mos_areas > 0

        all_raw_boxes.append(b_xyxy)
        all_mos_clip_boxes.append(b_clip)
        all_cls.append(it["cls"])
        all_sref.append(it["s_ref"])
        all_ynorm.append(it["y_norm"])
        all_quad.append(np.full(nb, q_i, dtype=np.int8))
        all_good_mos.append(good_mos)

    # 5. CopyPaste (p=0.0): returns immediately, 0 RNG calls.

    # 6. RandomPerspective.affine_transform (exact RNG sequence from augment.py L1144-1173)
    size_w = mos_size + border[1] * 2  # 640
    size_h = mos_size + border[0] * 2  # 640
    C_mat = np.eye(3, dtype=np.float32)
    C_mat[0, 2] = -mos_size / 2
    C_mat[1, 2] = -mos_size / 2

    persp = float(hyp["perspective"])
    P_mat = np.eye(3, dtype=np.float32)
    P_mat[2, 0] = random.uniform(-persp, persp)
    P_mat[2, 1] = random.uniform(-persp, persp)

    R_mat = np.eye(3, dtype=np.float32)
    deg = float(hyp["degrees"])
    sc = float(hyp["scale"])
    a = random.uniform(-deg, deg)
    scale = random.uniform(1.0 - sc, 1.0 + sc)
    R_mat[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=scale)

    sh = float(hyp["shear"])
    S_mat = np.eye(3, dtype=np.float32)
    S_mat[0, 1] = math.tan(random.uniform(-sh, sh) * math.pi / 180)
    S_mat[1, 0] = math.tan(random.uniform(-sh, sh) * math.pi / 180)

    tr = float(hyp["translate"])
    T_mat = np.eye(3, dtype=np.float32)
    T_mat[0, 2] = random.uniform(0.5 - tr, 0.5 + tr) * size_w
    T_mat[1, 2] = random.uniform(0.5 - tr, 0.5 + tr) * size_h

    M = T_mat @ S_mat @ R_mat @ P_mat @ C_mat

    # 7. Remaining transforms RNG lockstep:
    # MixUp (p=0.0), CutMix (p=0.0), Albumentations (None -> 0), RandomHSV (np.random -> 0 python random),
    # RandomFlip(vertical, p=0.0), RandomFlip(horizontal, p=0.5), Format._format_img(bgr=0.0)
    _ = random.uniform(0, 1)  # MixUp
    _ = random.uniform(0, 1)  # CutMix
    do_flipud = random.random() < float(hyp["flipud"])
    do_fliplr = random.random() < float(hyp["fliplr"])
    _ = random.uniform(0, 1)  # Format._format_img bgr check

    if not all_raw_boxes:
        empty = np.zeros((0, 4), dtype=np.float32)
        return {
            "quad_idxs": quad_idxs,
            "xc": xc,
            "yc": yc,
            "scale": scale,
            "M": M,
            "do_fliplr": do_fliplr,
            "n_raw": 0,
            "final_boxes_xyxy": empty,
            "final_cls": np.zeros((0,), dtype=np.int64),
        }

    raw_boxes = np.concatenate(all_raw_boxes, axis=0)  # float32 (N, 4)
    mos_clip = np.concatenate(all_mos_clip_boxes, axis=0)  # float32 (N, 4)
    cls_arr = np.concatenate(all_cls, axis=0)  # int64 (N,)
    sref_arr = np.concatenate(all_sref, axis=0)  # float64 (N,)
    ynorm_arr = np.concatenate(all_ynorm, axis=0)  # float64 (N,)
    quad_arr = np.concatenate(all_quad, axis=0)  # int8 (N,)
    good_mos = np.concatenate(all_good_mos, axis=0)  # bool (N,)

    N = len(cls_arr)
    # States:
    # 0 = mosaic_clipped_out
    # 1 = rp_cropped_out
    # 2 = filtered_box_candidates
    # 3 = survived
    state = np.zeros(N, dtype=np.int8)
    fail_wh = np.zeros(N, dtype=bool)
    fail_area = np.zeros(N, dtype=bool)
    fail_ar = np.zeros(N, dtype=bool)
    s_in = np.full(N, np.nan, dtype=np.float32)
    vis_ratio_orig = np.full(N, np.nan, dtype=np.float32)
    vis_ratio_rp = np.full(N, np.nan, dtype=np.float32)

    mos_idx = np.flatnonzero(good_mos)
    final_boxes = np.zeros((0, 4), dtype=np.float32)
    final_cls = np.zeros((0,), dtype=np.int64)

    if len(mos_idx) > 0:
        b1_pre = mos_clip[mos_idx]  # (K, 4) float32
        K = len(mos_idx)
        # RandomPerspective.apply_bboxes (exact replica of augment.py L1208-1216)
        xy = np.ones((K * 4, 3), dtype=b1_pre.dtype)
        xy[:, :2] = b1_pre[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(K * 4, 2)
        xy = xy @ M.T
        xy = (xy[:, :2] / xy[:, 2:3] if persp else xy[:, :2]).reshape(K, 8)
        xs = xy[:, [0, 2, 4, 6]]
        ys = xy[:, [1, 3, 5, 7]]
        b2 = np.concatenate((xs.min(1), ys.min(1), xs.max(1), ys.max(1)), dtype=b1_pre.dtype).reshape(4, K).T
        b2[:, [0, 2]] = b2[:, [0, 2]].clip(0, size_w)
        b2[:, [1, 3]] = b2[:, [1, 3]].clip(0, size_h)

        # Scaled box1 used by RandomPerspective.box_candidates (augment.py L1355-1359)
        b1_scaled = b1_pre * np.float32(scale)
        w1 = b1_scaled[:, 2] - b1_scaled[:, 0]
        h1 = b1_scaled[:, 3] - b1_scaled[:, 1]
        w2 = b2[:, 2] - b2[:, 0]
        h2 = b2[:, 3] - b2[:, 1]
        eps = 1e-16

        in_window = (w2 > 0) & (h2 > 0)
        ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
        area_ratio_rp = (w2 * h2) / (w1 * h1 + eps)
        p_wh = (w2 > 2) & (h2 > 2)
        p_area = area_ratio_rp > 0.10
        p_ar = ar < 100
        keep = p_wh & p_area & p_ar

        # True visible area ratio vs original unclipped mosaic box * scale^2
        b_raw_m = raw_boxes[mos_idx]
        w_raw = (b_raw_m[:, 2] - b_raw_m[:, 0]) * np.float32(scale)
        h_raw = (b_raw_m[:, 3] - b_raw_m[:, 1]) * np.float32(scale)
        area_ratio_orig = (w2 * h2) / (w_raw * h_raw + eps)

        # Fill states for mos_idx
        state[mos_idx[~in_window]] = 1  # rp_cropped_out
        filt_sub = in_window & (~keep)
        state[mos_idx[filt_sub]] = 2  # filtered_box_candidates
        fail_wh[mos_idx[filt_sub]] = ~p_wh[filt_sub]
        fail_area[mos_idx[filt_sub]] = ~p_area[filt_sub]
        fail_ar[mos_idx[filt_sub]] = ~p_ar[filt_sub]

        surv_sub = keep  # Note: keep implies w2>2 & h2>2 -> implies in_window
        state[mos_idx[surv_sub]] = 3  # survived
        s_in[mos_idx[surv_sub]] = np.minimum(w2[surv_sub], h2[surv_sub])
        vis_ratio_orig[mos_idx[surv_sub]] = np.clip(area_ratio_orig[surv_sub], 0.0, 1.0)
        vis_ratio_rp[mos_idx[surv_sub]] = np.clip(area_ratio_rp[surv_sub], 0.0, 1.0)

        if return_final_boxes:
            fb = b2[surv_sub].copy()
            if do_flipud and len(fb):
                y1_o, y2_o = fb[:, 1].copy(), fb[:, 3].copy()
                fb[:, 1] = size_h - y2_o
                fb[:, 3] = size_h - y1_o
            if do_fliplr and len(fb):
                x1_o, x2_o = fb[:, 0].copy(), fb[:, 2].copy()
                fb[:, 0] = size_w - x2_o
                fb[:, 2] = size_w - x1_o
            final_boxes = fb
            final_cls = cls_arr[mos_idx[surv_sub]]

    return {
        "quad_idxs": quad_idxs,
        "xc": xc,
        "yc": yc,
        "scale": scale,
        "M": M,
        "do_fliplr": do_fliplr,
        "n_raw": N,
        "s_ref": sref_arr,
        "y_norm": ynorm_arr,
        "quad": quad_arr,
        "state": state,
        "fail_wh": fail_wh,
        "fail_area": fail_area,
        "fail_ar": fail_ar,
        "s_in": s_in,
        "vis_ratio_orig": vis_ratio_orig,
        "vis_ratio_rp": vis_ratio_rp,
        "final_boxes_xyxy": final_boxes,
        "final_cls": final_cls,
    }


def _extract_raw_items(ds: YOLODataset) -> list[dict]:
    """Pre-extract immutable raw geometry metadata for all 6,471 train images from YOLODataset.labels."""
    items = []
    for lb in ds.labels:
        h0, w0 = int(lb["shape"][0]), int(lb["shape"][1])
        bboxes = np.asarray(lb["bboxes"], dtype=np.float32).reshape(-1, 4)
        cls_a = np.asarray(lb["cls"], dtype=np.int64).reshape(-1)
        if len(bboxes):
            xyxy_n = xywh2xyxy(bboxes).astype(np.float32)
            w_orig = bboxes[:, 2].astype(np.float64) * w0
            h_orig = bboxes[:, 3].astype(np.float64) * h0
            s_ref = np.minimum(w_orig, h_orig) * (640.0 / float(max(w0, h0)))
            y_norm = bboxes[:, 1].astype(np.float64)
        else:
            xyxy_n = np.zeros((0, 4), dtype=np.float32)
            s_ref = np.zeros((0,), dtype=np.float64)
            y_norm = np.zeros((0,), dtype=np.float64)
        items.append(
            {
                "h0": h0,
                "w0": w0,
                "xyxy_norm": xyxy_n,
                "cls": cls_a,
                "s_ref": s_ref,
                "y_norm": y_norm,
            }
        )
    return items


def _run_50_sample_parity_selfcheck(cfg_dict: dict, aug_hyp: dict, data_dict: dict, sample_indices_50: list[int]):
    """Verify geometry tracker matches real YOLODataset (e01 unpatched & e16 patched) within <1e-2 px."""
    # 1. Unpatched real YOLODataset (e01, load_imgsz=640)
    ds_e01 = _make_real_dataset(cfg_dict, data_dict)
    assert len(ds_e01) == 6471, f"Expected 6471 train images, got {len(ds_e01)}"
    raw_items = _extract_raw_items(ds_e01)
    max_buf = int(ds_e01.max_buffer_length)
    assert max_buf == 64, f"Expected max_buffer_length=64 for batch=8, got {max_buf}"

    def _compare(ds_real: YOLODataset, load_imgsz: int, tag: str) -> dict:
        real_outs = []
        random.seed(SELFCHECK_RNG_SEED)
        np.random.seed(SELFCHECK_RNG_SEED)
        for idx in sample_indices_50:
            out = ds_real[idx]
            nb = len(out["cls"])
            if nb:
                # out["bboxes"] is normalized xywh tensor in 640x640
                b_xywh = out["bboxes"].numpy().astype(np.float32)
                b_xyxy = xywh2xyxy(b_xywh) * 640.0
                c = out["cls"].numpy().astype(np.int64).reshape(-1)
            else:
                b_xyxy = np.zeros((0, 4), dtype=np.float32)
                c = np.zeros((0,), dtype=np.int64)
            real_outs.append((b_xyxy, c))

        buf_list, buf_set = [], set()
        random.seed(SELFCHECK_RNG_SEED)
        np.random.seed(SELFCHECK_RNG_SEED)
        max_diff = 0.0
        count_mismatch = 0
        cls_mismatch = 0
        total_boxes = 0
        for s_i, idx in enumerate(sample_indices_50):
            sim = _sample_one_mosaic_geometry(
                idx, raw_items, buf_list, buf_set, max_buf, load_imgsz, aug_hyp, return_final_boxes=True
            )
            r_box, r_cls = real_outs[s_i]
            s_box, s_cls = sim["final_boxes_xyxy"], sim["final_cls"]
            if len(r_box) != len(s_box):
                count_mismatch += 1
                continue
            total_boxes += len(r_box)
            if len(r_cls) and not np.array_equal(r_cls, s_cls):
                cls_mismatch += int((r_cls != s_cls).sum())
            if len(r_box):
                d = float(np.max(np.abs(r_box.astype(np.float64) - s_box.astype(np.float64))))
                if d > max_diff:
                    max_diff = d
        assert count_mismatch == 0, f"{tag}: count_mismatch={count_mismatch}"
        assert cls_mismatch == 0, f"{tag}: cls_mismatch={cls_mismatch}"
        assert max_diff < 1e-2, f"{tag}: max_box_diff_px={max_diff} >= 1e-2"
        return {
            "n_samples": len(sample_indices_50),
            "total_boxes_compared": total_boxes,
            "count_mismatch": count_mismatch,
            "cls_mismatch": cls_mismatch,
            "max_box_diff_px": max_diff,
            "passed": True,
        }

    e01_check = _compare(ds_e01, 640, "e01_640")
    del ds_e01


    from training import loading
    loading.apply("C")
    ds_e16 = _make_real_dataset(cfg_dict, data_dict)
    assert getattr(ds_e16, "_mosaic_p", 0.0) == 1.0, "Zoom patch did not record _mosaic_p=1.0"
    e16_check = _compare(ds_e16, 960, "e16_960")
    del ds_e16

    return raw_items, max_buf, {"e01_640": e01_check, "e16_960": e16_check}


def _aggregate_replay(raw_items: list[dict], records: dict[str, np.ndarray]) -> dict:
    """Compute Tables B1, B2, B3 and raw dataset counts from concatenated instance arrays."""
    # Raw dataset GT counts per s_ref bin
    raw_sref_all = np.concatenate([it["s_ref"] for it in raw_items])
    raw_ynorm_all = np.concatenate([it["y_norm"] for it in raw_items])
    raw_counts = {}
    for bk, blabel, lo, hi in SREF_BINS:
        raw_counts[bk] = int(_bin_mask(raw_sref_all, lo, hi).sum())
    raw_ynorm_le4 = {}
    raw_le4_mask = raw_sref_all <= 4.0
    for yk, ylo, yhi in YNORM_BINS:
        raw_ynorm_le4[yk] = int((raw_le4_mask & (raw_ynorm_all >= ylo) & (raw_ynorm_all < yhi)).sum())

    s_ref = records["s_ref"]
    y_norm = records["y_norm"]
    quad = records["quad"]
    state = records["state"]
    fail_wh = records["fail_wh"]
    fail_area = records["fail_area"]
    fail_ar = records["fail_ar"]
    s_in = records["s_in"]
    vis_orig = records["vis_ratio_orig"]
    vis_rp = records["vis_ratio_rp"]

    # Table B1: by original s_ref bin
    table_b1 = {}
    mig_matrix = {}
    for bk, blabel, lo, hi in SREF_BINS:
        m = _bin_mask(s_ref, lo, hi)
        n_exp = int(m.sum())
        n_raw = raw_counts[bk]
        st = state[m]
        n_mos_out = int((st == 0).sum())
        n_rp_out = int((st == 1).sum())
        n_filt = int((st == 2).sum())
        n_surv = int((st == 3).sum())
        assert n_mos_out + n_rp_out + n_filt + n_surv == n_exp

        # Filter breakdown (both mutually exclusive & marginal triggers)
        fm = m & (state == 2)
        fw = fail_wh[fm]
        fa = fail_area[fm]
        fr = fail_ar[fm]
        n_f_wh_only = int((fw & (~fa) & (~fr)).sum())
        n_f_area_only = int(((~fw) & fa & (~fr)).sum())
        n_f_wh_and_area = int((fw & fa & (~fr)).sum())
        n_f_ar_any = int(fr.sum())
        assert n_f_wh_only + n_f_area_only + n_f_wh_and_area + n_f_ar_any == n_filt

        sm = m & (state == 3)
        sin_s = s_in[sm]
        vo_s = vis_orig[sm]
        vrp_s = vis_rp[sm]
        n_trunc = int((vo_s < 0.95).sum())
        n_intact = n_surv - n_trunc
        n_trunc_rp = int((vrp_s < 0.95).sum())

        pct = lambda x: (100.0 * x / n_exp) if n_exp > 0 else 0.0
        table_b1[bk] = {
            "label": blabel,
            "n_raw_gt": n_raw,
            "n_exposures": n_exp,
            "mean_raw_exposures_per_gt": n_exp / n_raw if n_raw > 0 else 0.0,
            "n_survived": n_surv,
            "mean_survived_exposures_per_gt": n_surv / n_raw if n_raw > 0 else 0.0,
            "survival_rate_pct": pct(n_surv),
            "survived_intact_pct": pct(n_intact),
            "survived_truncated_pct": pct(n_trunc),
            "mosaic_clipped_out_pct": pct(n_mos_out),
            "rp_cropped_out_pct": pct(n_rp_out),
            "filtered_total_pct": pct(n_filt),
            "filtered_breakdown_pct_of_exp": {
                "wh_only": pct(n_f_wh_only),
                "area_only": pct(n_f_area_only),
                "wh_and_area": pct(n_f_wh_and_area),
                "ar_any": pct(n_f_ar_any),
                "marginal_any_wh": pct(int(fw.sum())),
                "marginal_any_area": pct(int(fa.sum())),
                "marginal_any_ar": pct(int(fr.sum())),
            },
            "truncated_share_among_survived_pct": (100.0 * n_trunc / n_surv) if n_surv > 0 else 0.0,
            "truncated_rp_share_among_survived_pct": (100.0 * n_trunc_rp / n_surv) if n_surv > 0 else 0.0,
            "s_in_p10": float(np.percentile(sin_s, 10)) if n_surv > 0 else None,
            "s_in_median": float(np.median(sin_s)) if n_surv > 0 else None,
            "s_in_p90": float(np.percentile(sin_s, 90)) if n_surv > 0 else None,
            "counts": {
                "mosaic_clipped_out": n_mos_out,
                "rp_cropped_out": n_rp_out,
                "filtered_total": n_filt,
                "survived_intact": n_intact,
                "survived_truncated": n_trunc,
            },
        }

        # Size-bin migration among survived instances
        m_le4 = int((sin_s <= 4.0).sum())
        m_4_8 = int(((sin_s > 4.0) & (sin_s <= 8.0)).sum())
        m_8_16 = int(((sin_s > 8.0) & (sin_s <= 16.0)).sum())
        m_16_24 = int(((sin_s > 16.0) & (sin_s <= 24.0)).sum())
        m_gt24 = int((sin_s > 24.0).sum())
        assert m_le4 + m_4_8 + m_8_16 + m_16_24 + m_gt24 == n_surv
        mig_matrix[bk] = {
            "n_survived": n_surv,
            "to_le4": m_le4,
            "to_b4_8": m_4_8,
            "to_b8_16": m_8_16,
            "to_b16_24": m_16_24,
            "to_gt24": m_gt24,
            "to_gt8": m_8_16 + m_16_24 + m_gt24,
            "pct_of_survived": {
                "le4": 100.0 * m_le4 / n_surv if n_surv else 0.0,
                "b4_8": 100.0 * m_4_8 / n_surv if n_surv else 0.0,
                "b8_16": 100.0 * m_8_16 / n_surv if n_surv else 0.0,
                "b16_24": 100.0 * m_16_24 / n_surv if n_surv else 0.0,
                "gt24": 100.0 * m_gt24 / n_surv if n_surv else 0.0,
                "gt8": 100.0 * (m_8_16 + m_16_24 + m_gt24) / n_surv if n_surv else 0.0,
            },
        }

    # Table B2: by final network input short side s_in
    surv_mask = state == 3
    sin_all = s_in[surv_mask]
    sref_surv = s_ref[surv_mask]
    n_surv_total = int(surv_mask.sum())
    table_b2 = {"total_effective_boxes": n_surv_total, "bins": {}}
    check_sum = 0
    for sk, slabel, lo, hi in SIN_BINS:
        bm = _bin_mask(sin_all, lo, hi)
        cnt = int(bm.sum())
        check_sum += cnt
        # Composition by original s_ref
        sr = sref_surv[bm]
        table_b2["bins"][sk] = {
            "label": slabel,
            "count": cnt,
            "share_pct": 100.0 * cnt / n_surv_total if n_surv_total else 0.0,
            "from_raw_le4": int((sr <= 4.0).sum()),
            "from_raw_4_8": int(((sr > 4.0) & (sr <= 8.0)).sum()),
            "from_raw_gt8": int((sr > 8.0).sum()),
        }
    assert check_sum == n_surv_total

    # Table B3: Quadrant (upper i=0,1 vs lower i=2,3 + individual 0,1,2,3) x y_norm for raw <=4 px
    def _build_quad_ynorm(base_mask: np.ndarray) -> dict:
        out_q = {}
        quad_groups = {
            "upper_01": (quad == 0) | (quad == 1),
            "lower_23": (quad == 2) | (quad == 3),
            "all_quads": np.ones(len(quad), dtype=bool),
            "q0_tl": quad == 0,
            "q1_tr": quad == 1,
            "q2_bl": quad == 2,
            "q3_br": quad == 3,
        }
        for qk, qm in quad_groups.items():
            out_q[qk] = {}
            for yk, ylo, yhi in list(YNORM_BINS) + [("all_y", 0.0, 1.000001)]:
                ym = (y_norm >= ylo) & (y_norm < yhi)
                m = base_mask & qm & ym
                ne = int(m.sum())
                st = state[m]
                n_mo = int((st == 0).sum())
                n_rp = int((st == 1).sum())
                n_fl = int((st == 2).sum())
                n_sv = int((st == 3).sum())
                sm = m & (state == 3)
                vo_s = vis_orig[sm]
                sin_s = s_in[sm]
                p = lambda x: (100.0 * x / ne) if ne > 0 else 0.0
                out_q[qk][yk] = {
                    "n_exp": ne,
                    "n_survived": n_sv,
                    "survival_rate_pct": p(n_sv),
                    "mosaic_clip_out_pct": p(n_mo),
                    "rp_crop_out_pct": p(n_rp),
                    "total_crop_out_pct": p(n_mo + n_rp),
                    "filtered_pct": p(n_fl),
                    "truncated_among_survived_pct": (100.0 * int((vo_s < 0.95).sum()) / n_sv) if n_sv else 0.0,
                    "s_in_median": float(np.median(sin_s)) if n_sv else None,
                }
        return out_q

    table_b3_le4 = _build_quad_ynorm(s_ref <= 4.0)
    table_b3_all = _build_quad_ynorm(np.ones(len(s_ref), dtype=bool))

    return {
        "raw_train_gt_counts": raw_counts,
        "raw_train_le4_by_ynorm": raw_ynorm_le4,
        "table_b1": table_b1,
        "migration_matrix": mig_matrix,
        "table_b2": table_b2,
        "table_b3_le4": table_b3_le4,
        "table_b3_all": table_b3_all,
    }


def run_part1b(root) -> dict:
    t0 = time.perf_counter()
    cfg_dict, aug_hyp, data_dict = _load_hyp_and_data(root)

    # Generate 1-epoch shuffled index sequence identical to DataLoader generator
    g = torch.Generator()
    g.manual_seed(DATALOADER_GEN_SEED)
    epoch_indices = torch.randperm(6471, generator=g).tolist()
    assert len(epoch_indices) == 6471 and len(set(epoch_indices)) == 6471

    # Stage 1: 50-sample end-to-end geometric parity check against REAL YOLODataset
    print("[Part 1B] Running 50-sample end-to-end parity check vs real YOLODataset (e01 & e16)...", flush=True)
    raw_items, max_buf, parity_res = _run_50_sample_parity_selfcheck(
        cfg_dict, aug_hyp, data_dict, epoch_indices[:50]
    )
    print(
        f"[Part 1B] PARITY_OK e01 max_diff={parity_res['e01_640']['max_box_diff_px']:.2e}px "
        f"({parity_res['e01_640']['total_boxes_compared']} boxes), "
        f"e16 max_diff={parity_res['e16_960']['max_box_diff_px']:.2e}px "
        f"({parity_res['e16_960']['total_boxes_compared']} boxes)",
        flush=True,
    )

    # Stage 2: Full 1-epoch paired replay (6,471 Mosaic samples for e01=640 and e16=960)
    print("[Part 1B] Running full 1-epoch paired replay (6,471 Mosaic samples x 2 recipes)...", flush=True)

    def _run_epoch(load_imgsz: int):
        buf_list, buf_set = [], set()
        random.seed(REPLAY_RNG_SEED)
        np.random.seed(REPLAY_RNG_SEED)
        chunks = {
            k: []
            for k in ("s_ref", "y_norm", "quad", "state", "fail_wh", "fail_area", "fail_ar", "s_in", "vis_ratio_orig", "vis_ratio_rp")
        }
        pairing_sig = []
        for idx0 in epoch_indices:
            sim = _sample_one_mosaic_geometry(
                idx0, raw_items, buf_list, buf_set, max_buf, load_imgsz, aug_hyp, return_final_boxes=False
            )
            pairing_sig.append((tuple(sim["quad_idxs"]), sim["xc"], sim["yc"], sim["scale"], sim["do_fliplr"]))
            if sim["n_raw"] > 0:
                for k in chunks:
                    chunks[k].append(sim[k])
        concat = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
        return concat, pairing_sig

    rec_e01, sig_e01 = _run_epoch(640)
    rec_e16, sig_e16 = _run_epoch(960)

    # Assert 100% strict pairing across all 6,471 Mosaic samples
    assert sig_e01 == sig_e16, "Pairing divergence between e01 and e16!"
    assert len(rec_e01["s_ref"]) == len(rec_e16["s_ref"]), "Raw exposure count mismatch!"
    assert np.array_equal(rec_e01["s_ref"], rec_e16["s_ref"]), "Raw s_ref order mismatch!"

    agg_e01 = _aggregate_replay(raw_items, rec_e01)
    agg_e16 = _aggregate_replay(raw_items, rec_e16)

    # Compute paired survival ratios and B2 ratios for convenience
    b2_comparison = {}
    for sk, slabel, _, _ in SIN_BINS:
        c0 = agg_e01["table_b2"]["bins"][sk]["count"]
        c1 = agg_e16["table_b2"]["bins"][sk]["count"]
        b2_comparison[sk] = {
            "label": slabel,
            "e01_count": c0,
            "e01_share_pct": agg_e01["table_b2"]["bins"][sk]["share_pct"],
            "e16_count": c1,
            "e16_share_pct": agg_e16["table_b2"]["bins"][sk]["share_pct"],
            "delta_count": c1 - c0,
            "ratio_e16_over_e01": (c1 / c0) if c0 > 0 else None,
        }

    elapsed = time.perf_counter() - t0
    print(f"[Part 1B] Replay complete in {elapsed:.1f}s (total raw exposures={len(rec_e01['s_ref']):,})", flush=True)

    return {
        "aug_hyperparams_verified": aug_hyp,
        "parity_selfcheck_50": parity_res,
        "replay_protocol": {
            "n_train_images": 6471,
            "n_mosaic_samples": 6471,
            "dataloader_shuffle_seed": DATALOADER_GEN_SEED,
            "replay_rng_seed": REPLAY_RNG_SEED,
            "max_buffer_length": max_buf,
            "strict_e01_e16_pairing_verified": True,
            "total_raw_instance_exposures": int(len(rec_e01["s_ref"])),
            "elapsed_seconds": elapsed,
        },
        "raw_train_gt_counts": agg_e01["raw_train_gt_counts"],
        "raw_train_le4_by_ynorm": agg_e01["raw_train_le4_by_ynorm"],
        "e01": {
            "table_b1": agg_e01["table_b1"],
            "migration_matrix": agg_e01["migration_matrix"],
            "table_b2": agg_e01["table_b2"],
            "table_b3_le4": agg_e01["table_b3_le4"],
            "table_b3_all": agg_e01["table_b3_all"],
        },
        "e16": {
            "table_b1": agg_e16["table_b1"],
            "migration_matrix": agg_e16["migration_matrix"],
            "table_b2": agg_e16["table_b2"],
            "table_b3_le4": agg_e16["table_b3_le4"],
            "table_b3_all": agg_e16["table_b3_all"],
        },
        "table_b2_comparison": b2_comparison,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay paired Mosaic geometry")
    parser.add_argument("--visdrone-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = run_part1b(args.visdrone_root)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
