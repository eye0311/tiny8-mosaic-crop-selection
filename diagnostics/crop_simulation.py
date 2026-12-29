"""Replay crop policies on VisDrone train, including shared Tiny8 / All8 windows."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Single-thread CPU replay.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["YOLO_OFFLINE"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
import yaml

cv2.setNumThreads(1)
torch.set_num_threads(1)

from ultralytics.utils.ops import xywh2xyxy  # noqa: E402

from unittest.mock import patch
from diagnostics.geometry_replay import train_labels, class_names as get_names, config

DATALOADER_GEN_SEED = 6148914691236517205
BASE_RNG_SEED = 20261219
CROP_RNG_SEED = 2026121903

SREF_BINS = (
    ("le2", "≤2 px", 0.0, 2.0),
    ("b2_3", "(2,3] px", 2.0, 3.0),
    ("b3_4", "(3,4] px", 3.0, 4.0),
    ("le4", "≤4 px", 0.0, 4.0),
    ("b4_8", "(4,8] px", 4.0, 8.0),
    ("b8_16", "(8,16] px", 8.0, 16.0),
    ("gt16", ">16 px", 16.0, float("inf")),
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

STRATEGIES = [
    {"name": "e01_640", "load_imgsz": 640, "kind": "baseline", "mode": "default", "K_m1": 1, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "e16_default", "load_imgsz": 960, "kind": "baseline", "mode": "default", "K_m1": 1, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "M1-Rand4", "load_imgsz": 960, "kind": "M1", "mode": "rand", "K_m1": 4, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "M1-Tiny4", "load_imgsz": 960, "kind": "M1", "mode": "tiny", "K_m1": 4, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "M1-Rand8", "load_imgsz": 960, "kind": "M1", "mode": "rand", "K_m1": 8, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "M1-Tiny8", "load_imgsz": 960, "kind": "M1", "mode": "tiny", "K_m1": 8, "K_m2": 1, "tiny_thr": 4.0},
    {"name": "M2-Rand4", "load_imgsz": 960, "kind": "M2", "mode": "rand", "K_m1": 1, "K_m2": 4, "tiny_thr": 4.0},
    {"name": "M2-Tiny4", "load_imgsz": 960, "kind": "M2", "mode": "tiny", "K_m1": 1, "K_m2": 4, "tiny_thr": 4.0},
    {"name": "M2-Rand8", "load_imgsz": 960, "kind": "M2", "mode": "rand", "K_m1": 1, "K_m2": 8, "tiny_thr": 4.0},
    {"name": "M2-Tiny8", "load_imgsz": 960, "kind": "M2", "mode": "tiny", "K_m1": 1, "K_m2": 8, "tiny_thr": 4.0},
    {"name": "M3-Rand4", "load_imgsz": 960, "kind": "M3", "mode": "rand", "K_m1": 2, "K_m2": 2, "tiny_thr": 4.0},
    {"name": "M3-Tiny4", "load_imgsz": 960, "kind": "M3", "mode": "tiny", "K_m1": 2, "K_m2": 2, "tiny_thr": 4.0},
    {"name": "M3-Rand8", "load_imgsz": 960, "kind": "M3", "mode": "rand", "K_m1": 4, "K_m2": 4, "tiny_thr": 4.0},
    {"name": "M3-Tiny8", "load_imgsz": 960, "kind": "M3", "mode": "tiny", "K_m1": 4, "K_m2": 4, "tiny_thr": 4.0},
    {"name": "M1-Tiny6-K8", "load_imgsz": 960, "kind": "M1", "mode": "tiny", "K_m1": 8, "K_m2": 1, "tiny_thr": 6.0},
    {"name": "M2-Tiny6-K8", "load_imgsz": 960, "kind": "M2", "mode": "tiny", "K_m1": 1, "K_m2": 8, "tiny_thr": 6.0},
]


def _bin_mask(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if lo <= 0.0:
        return np.ones(len(arr), dtype=bool) if math.isinf(hi) else (arr <= hi)
    return (arr > lo) if math.isinf(hi) else ((arr > lo) & (arr <= hi))


def _resized_hw(h0: int, w0: int, long_side: int) -> tuple[int, int]:
    r = long_side / max(h0, w0)
    if r != 1:
        return min(math.ceil(h0 * r), long_side), min(math.ceil(w0 * r), long_side)
    return h0, w0



def load_train_items(root):
    labels = train_labels(root)
    class_names = get_names()
    hyp = config()
    assert hyp["imgsz"] == 640 and hyp["batch"] == 8 and hyp["mosaic"] == 1.0
    assert hyp["degrees"] == 0.0 and hyp["shear"] == 0.0 and hyp["perspective"] == 0.0
    assert hyp["scale"] == 0.5 and hyp["translate"] == 0.1

    items = []
    for lb in labels:
        h0, w0 = int(lb["shape"][0]), int(lb["shape"][1])
        bboxes = np.asarray(lb["bboxes"], dtype=np.float32).reshape(-1, 4)
        cls_a = np.asarray(lb["cls"], dtype=np.int64).reshape(-1)
        h640, w640 = _resized_hw(h0, w0, 640)
        h960, w960 = _resized_hw(h0, w0, 960)
        if len(bboxes):
            xyxy_n = xywh2xyxy(bboxes).astype(np.float32)
            w_orig = bboxes[:, 2].astype(np.float64) * w0
            h_orig = bboxes[:, 3].astype(np.float64) * h0
            s_ref = np.minimum(w_orig, h_orig) * (640.0 / float(max(w0, h0)))
            y_norm = bboxes[:, 1].astype(np.float64)
            b640 = xyxy_n.copy()
            b640[:, [0, 2]] *= w640
            b640[:, [1, 3]] *= h640
            b960 = xyxy_n.copy()
            b960[:, [0, 2]] *= w960
            b960[:, [1, 3]] *= h960
        else:
            s_ref = np.zeros((0,), dtype=np.float64)
            y_norm = np.zeros((0,), dtype=np.float64)
            b640 = np.zeros((0, 4), dtype=np.float32)
            b960 = np.zeros((0, 4), dtype=np.float32)
        items.append(
            {
                "h640": h640,
                "w640": w640,
                "h960": h960,
                "w960": w960,
                "b640": b640,
                "b960": b960,
                "cls": cls_a,
                "s_ref": s_ref,
                "y_norm": y_norm,
            }
        )
    return items, class_names, hyp


def pregenerate_paired_epoch_events(n_images: int = 6471, max_buf: int = 64) -> list[dict]:
    """Generate the exact 1-epoch paired Mosaic events identical to Part 1B (1.22e-04 px verified)."""
    g = torch.Generator()
    g.manual_seed(DATALOADER_GEN_SEED)
    epoch_indices = torch.randperm(n_images, generator=g).tolist()

    buf_list: list[int] = []
    buf_set: set[int] = set()

    def _touch(i: int):
        if i not in buf_set:
            buf_set.add(i)
            buf_list.append(i)
            if 1 < len(buf_list) >= max_buf:
                j = buf_list.pop(0)
                buf_set.remove(j)

    random.seed(BASE_RNG_SEED)
    events = []
    s = 640
    border = (-320, -320)
    for idx0 in epoch_indices:
        _touch(idx0)
        _ = random.uniform(0, 1)  # Mosaic p=1.0
        others = random.choices(list(buf_list), k=3)
        for oi in others:
            _touch(oi)
        yc = int(random.uniform(-border[0], 2 * s + border[0]))
        xc = int(random.uniform(-border[1], 2 * s + border[1]))
        # Exact RandomPerspective RNG sequence (degrees=shear=perspective=0, scale=0.5, translate=0.1)
        _ = random.uniform(0.0, 0.0)  # P[2,0]
        _ = random.uniform(0.0, 0.0)  # P[2,1]
        _ = random.uniform(0.0, 0.0)  # a
        scale = random.uniform(0.5, 1.5)
        _ = random.uniform(0.0, 0.0)  # S[0,1]
        _ = random.uniform(0.0, 0.0)  # S[1,0]
        tx_def = random.uniform(0.4, 0.6) * 640.0
        ty_def = random.uniform(0.4, 0.6) * 640.0
        # Remaining lockstep RNG calls (MixUp, CutMix, flipud, fliplr, Format bgr)
        _ = random.uniform(0, 1)
        _ = random.uniform(0, 1)
        _ = random.random()
        _ = random.random()
        _ = random.uniform(0, 1)

        events.append(
            {
                "quad_idxs": (idx0, others[0], others[1], others[2]),
                "xc": xc,
                "yc": yc,
                "scale": float(scale),
                "tx_def": float(tx_def),
                "ty_def": float(ty_def),
            }
        )
    return events


def _select_m1_offset(
    boxes_src: np.ndarray,
    s_ref: np.ndarray,
    w: int,
    h: int,
    win_w: int,
    win_h: int,
    x1b_def: int,
    y1b_def: int,
    K: int,
    mode: str,
    tiny_thr: float,
    rng: random.Random,
) -> tuple[int, int]:
    """Select M1 source crop offset (x1b, y1b) in [0, w-win_w] x [0, h-win_h]."""
    dx_max = w - win_w
    dy_max = h - win_h
    if K <= 1 or (dx_max <= 0 and dy_max <= 0):
        return x1b_def, y1b_def

    # Build K candidates: candidate 0 is ALWAYS default offset
    cands_x = [x1b_def]
    cands_y = [y1b_def]
    for _ in range(K - 1):
        cands_x.append(rng.randint(0, dx_max) if dx_max > 0 else 0)
        cands_y.append(rng.randint(0, dy_max) if dy_max > 0 else 0)

    if mode == "rand":
        pick = rng.randint(0, K - 1)
        return cands_x[pick], cands_y[pick]

    # mode == "tiny": count visible target boxes (s_ref <= tiny_thr) with visible area > 0.10 * orig_area
    if len(s_ref) == 0:
        return x1b_def, y1b_def
    tmask = s_ref <= tiny_thr
    if not np.any(tmask):
        return x1b_def, y1b_def

    tb = boxes_src[tmask]  # (M, 4)
    orig_area = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1])
    min_area = 0.10 * orig_area + 1e-12

    cx = np.asarray(cands_x, dtype=np.float32)[:, None]  # (K, 1)
    cy = np.asarray(cands_y, dtype=np.float32)[:, None]
    iw = np.maximum(0.0, np.minimum(tb[None, :, 2], cx + win_w) - np.maximum(tb[None, :, 0], cx))
    ih = np.maximum(0.0, np.minimum(tb[None, :, 3], cy + win_h) - np.maximum(tb[None, :, 1], cy))
    counts = np.sum((iw * ih) > min_area[None, :], axis=1)
    best = int(np.argmax(counts))  # np.argmax picks first max -> default candidate 0 wins ties
    return cands_x[best], cands_y[best]


def _select_m2_translation(
    b1_pre: np.ndarray,
    s_ref_m: np.ndarray,
    scale: float,
    tx_def: float,
    ty_def: float,
    K: int,
    mode: str,
    tiny_thr: float,
    rng: random.Random,
) -> tuple[float, float]:
    """Select M2 RandomPerspective 640x640 window translation (tx, ty) keeping scale fixed."""
    if K <= 1:
        return tx_def, ty_def

    # Legal translation range so 640x640 output stays inside scaled 1280*s x 1280*s mosaic canvas
    t_lo = 640.0 * (1.0 - scale)
    t_hi = 640.0 * scale

    cands_tx = [tx_def]
    cands_ty = [ty_def]
    for _ in range(K - 1):
        cands_tx.append(rng.uniform(t_lo, t_hi))
        cands_ty.append(rng.uniform(t_lo, t_hi))

    if mode == "rand":
        pick = rng.randint(0, K - 1)
        return cands_tx[pick], cands_ty[pick]

    # mode == "tiny": count boxes with s_ref <= tiny_thr surviving box_candidates(wh>2, area>0.10, ar<100)
    if len(s_ref_m) == 0:
        return tx_def, ty_def
    tmask = s_ref_m <= tiny_thr
    if not np.any(tmask):
        return tx_def, ty_def

    tb = b1_pre[tmask]  # (M, 4)
    sc32 = np.float32(scale)
    # Pre-shift around mosaic center (640, 640) and scale once:
    bx1 = (tb[:, 0] - np.float32(640.0)) * sc32  # (M,)
    by1 = (tb[:, 1] - np.float32(640.0)) * sc32
    bx2 = (tb[:, 2] - np.float32(640.0)) * sc32
    by2 = (tb[:, 3] - np.float32(640.0)) * sc32
    a1 = (bx2 - bx1) * (by2 - by1)  # (M,) == w1 * h1

    tx_arr = np.asarray(cands_tx, dtype=np.float32)[:, None]  # (K, 1)
    ty_arr = np.asarray(cands_ty, dtype=np.float32)[:, None]

    x1 = np.clip(bx1[None, :] + tx_arr, 0.0, 640.0)
    x2 = np.clip(bx2[None, :] + tx_arr, 0.0, 640.0)
    y1 = np.clip(by1[None, :] + ty_arr, 0.0, 640.0)
    y2 = np.clip(by2[None, :] + ty_arr, 0.0, 640.0)

    w2 = x2 - x1
    h2 = y2 - y1
    eps = np.float32(1e-16)
    ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    keep = (w2 > 2.0) & (h2 > 2.0) & ((w2 * h2) / (a1[None, :] + eps) > 0.10) & (ar < 100.0)
    counts = np.sum(keep, axis=1)
    best = int(np.argmax(counts))  # default candidate 0 wins ties
    return cands_tx[best], cands_ty[best]


def simulate_strategy(
    strat: dict,
    items: list[dict],
    events: list[dict],
    raw_counts: dict[str, int],
    class_names: dict[int, str],
) -> dict:
    """Run exact 1-epoch paired simulation for a single crop strategy."""
    t_start = time.perf_counter()
    load_imgsz = strat["load_imgsz"]
    kind = strat["kind"]
    mode = strat["mode"]
    K_m1 = strat["K_m1"]
    K_m2 = strat["K_m2"]
    tiny_thr = strat["tiny_thr"]

    rng = random.Random(CROP_RNG_SEED)
    use_960 = load_imgsz == 960
    s = 640
    mos_size = 1280

    # Pre-allocate accumulators per sample -> fast vectorized concatenation
    n_samples = len(events)
    boxes_per_img = np.zeros(n_samples, dtype=np.int32)
    sel_time_total = 0.0

    chunks_sref = []
    chunks_ynorm = []
    chunks_quad = []
    chunks_cls = []
    chunks_surv = []
    chunks_sin = []
    chunks_trunc = []

    for si, ev in enumerate(events):
        quad_idxs = ev["quad_idxs"]
        xc, yc = ev["xc"], ev["yc"]
        scale = ev["scale"]
        tx_def, ty_def = ev["tx_def"], ev["ty_def"]

        q_raw_boxes = []
        q_mos_clip = []
        q_cls = []
        q_sref = []
        q_ynorm = []
        q_quad = []
        q_good_mos = []

        for q_i, img_idx in enumerate(quad_idxs):
            it = items[img_idx]
            h = it["h960"] if use_960 else it["h640"]
            w = it["w960"] if use_960 else it["w640"]
            b_src = it["b960"] if use_960 else it["b640"]

            if q_i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                win_w, win_h = x2a - x1a, y2a - y1a
                x1b_def, y1b_def = w - win_w, h - win_h
            elif q_i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, mos_size), yc
                win_w, win_h = x2a - x1a, y2a - y1a
                x1b_def, y1b_def = 0, h - win_h
            elif q_i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(mos_size, yc + h)
                win_w, win_h = x2a - x1a, y2a - y1a
                x1b_def, y1b_def = w - win_w, 0
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, mos_size), min(mos_size, yc + h)
                win_w, win_h = x2a - x1a, y2a - y1a
                x1b_def, y1b_def = 0, 0

            if K_m1 > 1:
                ts0 = time.perf_counter()
                x1b, y1b = _select_m1_offset(
                    b_src, it["s_ref"], w, h, win_w, win_h, x1b_def, y1b_def, K_m1, mode, tiny_thr, rng
                )
                sel_time_total += time.perf_counter() - ts0
            else:
                x1b, y1b = x1b_def, y1b_def

            nb = len(it["cls"])
            if nb == 0:
                continue

            padw = x1a - x1b
            padh = y1a - y1b
            b_mos_raw = b_src.copy()
            b_mos_raw[:, [0, 2]] += padw
            b_mos_raw[:, [1, 3]] += padh

            # Clip strictly to this quadrant's exact slot [x1a, x2a] x [y1a, y2a]
            # (For default offset, mathematically identical to clip(0, 1280);
            #  for M1 shifted offset, prevents any box leaking into adjacent quadrants!)
            b_clip = b_mos_raw.copy()
            b_clip[:, [0, 2]] = b_clip[:, [0, 2]].clip(x1a, x2a)
            b_clip[:, [1, 3]] = b_clip[:, [1, 3]].clip(y1a, y2a)
            good_mos = ((b_clip[:, 2] - b_clip[:, 0]) * (b_clip[:, 3] - b_clip[:, 1])) > 0.0

            q_raw_boxes.append(b_mos_raw)
            q_mos_clip.append(b_clip)
            q_cls.append(it["cls"])
            q_sref.append(it["s_ref"])
            q_ynorm.append(it["y_norm"])
            q_quad.append(np.full(nb, q_i, dtype=np.int8))
            q_good_mos.append(good_mos)

        if not q_raw_boxes:
            continue

        raw_boxes = np.concatenate(q_raw_boxes, axis=0)
        mos_clip = np.concatenate(q_mos_clip, axis=0)
        cls_arr = np.concatenate(q_cls, axis=0)
        sref_arr = np.concatenate(q_sref, axis=0)
        ynorm_arr = np.concatenate(q_ynorm, axis=0)
        quad_arr = np.concatenate(q_quad, axis=0)
        good_mos = np.concatenate(q_good_mos, axis=0)

        N = len(cls_arr)
        surv = np.zeros(N, dtype=bool)
        sin_a = np.full(N, np.nan, dtype=np.float32)
        trunc_a = np.zeros(N, dtype=bool)

        mos_idx = np.flatnonzero(good_mos)
        if len(mos_idx) > 0:
            b1_pre = mos_clip[mos_idx]
            if K_m2 > 1:
                ts0 = time.perf_counter()
                tx, ty = _select_m2_translation(
                    b1_pre, sref_arr[mos_idx], scale, tx_def, ty_def, K_m2, mode, tiny_thr, rng
                )
                sel_time_total += time.perf_counter() - ts0
            else:
                tx, ty = tx_def, ty_def

            # Exact RandomPerspective float32 M = T @ R @ C parity (matches Part 1B down to 0 boxes)
            R_mat = cv2.getRotationMatrix2D(angle=0.0, center=(0, 0), scale=scale).astype(np.float32)
            m00 = R_mat[0, 0]
            m11 = R_mat[1, 1]
            m02 = np.float32(tx) + m00 * np.float32(-640.0)
            m12 = np.float32(ty) + m11 * np.float32(-640.0)
            sc32 = np.float32(scale)
            x1_aff = b1_pre[:, 0] * m00 + m02
            y1_aff = b1_pre[:, 1] * m11 + m12
            x2_aff = b1_pre[:, 2] * m00 + m02
            y2_aff = b1_pre[:, 3] * m11 + m12

            x1_c = np.clip(x1_aff, 0.0, 640.0)
            y1_c = np.clip(y1_aff, 0.0, 640.0)
            x2_c = np.clip(x2_aff, 0.0, 640.0)
            y2_c = np.clip(y2_aff, 0.0, 640.0)

            w1 = (b1_pre[:, 2] - b1_pre[:, 0]) * sc32
            h1 = (b1_pre[:, 3] - b1_pre[:, 1]) * sc32
            w2 = x2_c - x1_c
            h2 = y2_c - y1_c
            eps = np.float32(1e-16)
            ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
            keep = (w2 > 2.0) & (h2 > 2.0) & ((w2 * h2) / (w1 * h1 + eps) > 0.10) & (ar < 100.0)

            if np.any(keep):
                kept_global = mos_idx[keep]
                surv[kept_global] = True
                sin_a[kept_global] = np.minimum(w2[keep], h2[keep])
                # True visible area ratio vs original unclipped mosaic box * scale^2
                b_raw_k = raw_boxes[kept_global]
                a_orig = (b_raw_k[:, 2] - b_raw_k[:, 0]) * (b_raw_k[:, 3] - b_raw_k[:, 1]) * (sc32 * sc32)
                vis_ratio = (w2[keep] * h2[keep]) / (a_orig + eps)
                trunc_a[kept_global] = vis_ratio < 0.95
                boxes_per_img[si] = int(keep.sum())

        chunks_sref.append(sref_arr)
        chunks_ynorm.append(ynorm_arr)
        chunks_quad.append(quad_arr)
        chunks_cls.append(cls_arr)
        chunks_surv.append(surv)
        chunks_sin.append(sin_a)
        chunks_trunc.append(trunc_a)

    s_ref = np.concatenate(chunks_sref)
    y_norm = np.concatenate(chunks_ynorm)
    quad = np.concatenate(chunks_quad)
    cls_a = np.concatenate(chunks_cls)
    surv = np.concatenate(chunks_surv)
    s_in = np.concatenate(chunks_sin)
    trunc = np.concatenate(chunks_trunc)

    # Table S1: survival by original s_ref
    s1_bins = {}
    for bk, blbl, lo, hi in SREF_BINS:
        m = _bin_mask(s_ref, lo, hi)
        n_exp = int(m.sum())
        n_sv = int((m & surv).sum())
        n_raw = raw_counts[bk]
        s1_bins[bk] = {
            "label": blbl,
            "n_raw_gt": n_raw,
            "n_exp": n_exp,
            "n_surv": n_sv,
            "survival_rate_pct": 100.0 * n_sv / n_exp if n_exp else 0.0,
            "mean_surv_per_gt": n_sv / n_raw if n_raw else 0.0,
        }

    # Per-image effective box distribution (OOM safety)
    bpi_stats = {
        "mean": float(boxes_per_img.mean()),
        "p50": float(np.percentile(boxes_per_img, 50)),
        "p95": float(np.percentile(boxes_per_img, 95)),
        "p99": float(np.percentile(boxes_per_img, 99)),
        "max": int(boxes_per_img.max()),
        "total_surv_boxes": int(boxes_per_img.sum()),
    }

    # Table S2: final s_in distribution
    sin_s = s_in[surv]
    n_tot_sv = len(sin_s)
    s2_bins = {}
    for sk, slbl, lo, hi in SIN_BINS:
        cnt = int(_bin_mask(sin_s, lo, hi).sum())
        s2_bins[sk] = {
            "label": slbl,
            "count": cnt,
            "share_pct": 100.0 * cnt / n_tot_sv if n_tot_sv else 0.0,
        }

    # Table S3: spatial bias, class shares, truncation, CPU overhead
    le4_m = s_ref <= 4.0
    gt16_m = s_ref > 16.0
    y025_m = y_norm < 0.25
    up_m = (quad == 0) | (quad == 1)
    lo_m = (quad == 2) | (quad == 3)

    def _sr(mask):
        ne = int(mask.sum())
        ns = int((mask & surv).sum())
        return 100.0 * ns / ne if ne else 0.0

    # Per-class surviving box counts & shares
    cls_surv = cls_a[surv]
    cls_counts = np.bincount(cls_surv, minlength=len(class_names))
    cls_shares = cls_counts.astype(np.float64) / max(n_tot_sv, 1)

    le4_sv_m = le4_m & surv
    gt16_sv_m = gt16_m & surv
    trunc_le4_pct = 100.0 * float(trunc[le4_sv_m].mean()) if np.any(le4_sv_m) else 0.0
    trunc_gt16_pct = 100.0 * float(trunc[gt16_sv_m].mean()) if np.any(gt16_sv_m) else 0.0
    trunc_all_pct = 100.0 * float(trunc[surv].mean()) if n_tot_sv else 0.0

    elapsed = time.perf_counter() - t_start
    return {
        "name": strat["name"],
        "config": strat,
        "s1_bins": s1_bins,
        "boxes_per_img": bpi_stats,
        "s2_bins": s2_bins,
        "spatial": {
            "le4_y025_all_surv_pct": _sr(le4_m & y025_m),
            "le4_y025_upper01_surv_pct": _sr(le4_m & y025_m & up_m),
            "le4_y025_lower23_surv_pct": _sr(le4_m & y025_m & lo_m),
            "le4_upper01_all_y_surv_pct": _sr(le4_m & up_m),
            "le4_lower23_all_y_surv_pct": _sr(le4_m & lo_m),
        },
        "class_surv_counts": {class_names[c]: int(cls_counts[c]) for c in range(len(class_names))},
        "class_surv_shares_pct": {class_names[c]: 100.0 * float(cls_shares[c]) for c in range(len(class_names))},
        "truncation_among_survived_pct": {
            "le4": trunc_le4_pct,
            "gt16": trunc_gt16_pct,
            "all": trunc_all_pct,
        },
        "selection_overhead_ms_per_img": 1000.0 * sel_time_total / n_samples,
        "sim_elapsed_sec": elapsed,
    }


def add_relative_diagnostics(results: dict[str, dict], class_names: dict[int, str]):
    """Compute e01 ratios for Table S2, TVD & max class drift vs e16_default & e01_640, and S4 Tiny-Rand."""
    e01 = results["e01_640"]
    e16 = results["e16_default"]
    c_order = [class_names[c] for c in range(len(class_names))]
    p_e01 = np.array([e01["class_surv_shares_pct"][cn] for cn in c_order])
    p_e16 = np.array([e16["class_surv_shares_pct"][cn] for cn in c_order])

    for name, r in results.items():
        # S2 ratios vs e01_640
        for sk, _, _, _ in SIN_BINS:
            c0 = e01["s2_bins"][sk]["count"]
            c1 = r["s2_bins"][sk]["count"]
            r["s2_bins"][sk]["ratio_vs_e01"] = (c1 / c0) if c0 > 0 else None
        r["s2_total_ratio_vs_e01"] = r["boxes_per_img"]["total_surv_boxes"] / e01["boxes_per_img"]["total_surv_boxes"]

        # Class TVD & max single-class drift (in percentage points)
        p_cur = np.array([r["class_surv_shares_pct"][cn] for cn in c_order])
        diff_e16 = p_cur - p_e16
        diff_e01 = p_cur - p_e01
        i16 = int(np.argmax(np.abs(diff_e16)))
        i01 = int(np.argmax(np.abs(diff_e01)))
        r["class_drift"] = {
            "tvd_vs_e16_pp": float(0.5 * np.sum(np.abs(diff_e16))),
            "max_drift_vs_e16_pp": float(diff_e16[i16]),
            "max_drift_vs_e16_cls": c_order[i16],
            "tvd_vs_e01_pp": float(0.5 * np.sum(np.abs(diff_e01))),
            "max_drift_vs_e01_pp": float(diff_e01[i01]),
            "max_drift_vs_e01_cls": c_order[i01],
            "large_vehicle_count_ratio_vs_e16": {
                vc: r["class_surv_counts"][vc] / max(e16["class_surv_counts"][vc], 1)
                for vc in ("car", "van", "truck", "bus")
            },
        }

    # Table S4: TinyK - RandK paired net deltas
    pairs = [
        ("M1 (K=4)", "M1-Rand4", "M1-Tiny4"),
        ("M1 (K=8)", "M1-Rand8", "M1-Tiny8"),
        ("M2 (K=4)", "M2-Rand4", "M2-Tiny4"),
        ("M2 (K=8)", "M2-Rand8", "M2-Tiny8"),
        ("M3 (K=2+2)", "M3-Rand4", "M3-Tiny4"),
        ("M3 (K=4+4)", "M3-Rand8", "M3-Tiny8"),
    ]
    s4 = []
    for lbl, rk, tk in pairs:
        rr, rt = results[rk], results[tk]
        s4.append(
            {
                "pair": lbl,
                "rand_name": rk,
                "tiny_name": tk,
                "delta_le4_surv_pp": rt["s1_bins"]["le4"]["survival_rate_pct"] - rr["s1_bins"]["le4"]["survival_rate_pct"],
                "delta_le4_y025_up_pp": rt["spatial"]["le4_y025_upper01_surv_pct"] - rr["spatial"]["le4_y025_upper01_surv_pct"],
                "delta_gt16_surv_pp": rt["s1_bins"]["gt16"]["survival_rate_pct"] - rr["s1_bins"]["gt16"]["survival_rate_pct"],
                "delta_sin_le4_ratio_e01": rt["s2_bins"]["le4"]["ratio_vs_e01"] - rr["s2_bins"]["le4"]["ratio_vs_e01"],
                "delta_mean_boxes_per_img": rt["boxes_per_img"]["mean"] - rr["boxes_per_img"]["mean"],
                "delta_p99_boxes": rt["boxes_per_img"]["p99"] - rr["boxes_per_img"]["p99"],
                "delta_max_boxes": rt["boxes_per_img"]["max"] - rr["boxes_per_img"]["max"],
                "delta_tvd_vs_e16_pp": rt["class_drift"]["tvd_vs_e16_pp"] - rr["class_drift"]["tvd_vs_e16_pp"],
            }
        )
    return s4


def render_markdown(results: dict[str, dict], s4: list[dict], elapsed: float) -> str:
    order = [s["name"] for s in STRATEGIES]
    L = [
        "# 第三阶段前置纯 CPU 模拟报告：极小目标保留选窗策略对比（M1 / M2 / M3 × RandK / TinyK）",
        "",
        f"生成日期：2026 年 12 月 19 日 · 纯 CPU 单线程模拟（`CUDA_VISIBLE_DEVICES=-1`，总耗时 {elapsed:.1f}s）",
        "协议：VisDrone2019-DET 训练集完整 1 epoch（6,471 个配对 Mosaic 样本、1,369,966 次原始实例暴露），复用经 `1.22e-04 px` 验证的精确几何引擎；所有变体共享完全相同的 4 图索引、中心 `(xc, yc)` 与仿射缩放 `scale`。",
        "",
        "> **几何防泄漏修正注记**：M1 改变象限内源图切片偏移 `(x1b, y1b)` 后，已将每个象限的标签严格裁剪至该象限在 1280 画布上的独占矩形 `[x1a, x2a] × [y1a, y2a]`（默认偏移下与原版 `clip(1280,1280)` 数学等价，偏移时彻底杜绝越界标签渗入相邻象限）。M2 候选窗口平移限定在合法无灰边区间 `[640(1-s), 640s]²` 内。",
        "",
        "## 表 S1：按原始参考短边 $s_{\\text{ref}}$ 分档的存活率（%）与单图有效框数（显存安全体检）",
        "",
        "| 方案 | ≤2 | (2,3] | (3,4] | **≤4 (次/GT)** | (4,8] | (8,16] | **>16** | >24 | All | 单图框 Mean / P95 / P99 / Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in order:
        r = results[name]
        b = r["s1_bins"]
        bi = r["boxes_per_img"]
        L.append(
            f"| `{name}` | {b['le2']['survival_rate_pct']:.2f} | {b['b2_3']['survival_rate_pct']:.2f} | "
            f"{b['b3_4']['survival_rate_pct']:.2f} | **{b['le4']['survival_rate_pct']:.2f} ({b['le4']['mean_surv_per_gt']:.2f})** | "
            f"{b['b4_8']['survival_rate_pct']:.2f} | {b['b8_16']['survival_rate_pct']:.2f} | "
            f"**{b['gt16']['survival_rate_pct']:.2f}** | {b['gt24']['survival_rate_pct']:.2f} | "
            f"{b['all']['survival_rate_pct']:.2f} | "
            f"{bi['mean']:.1f} / {bi['p95']:.0f} / {bi['p99']:.0f} / {bi['max']} |"
        )

    L += [
        "",
        "## 表 S2：最终入网监督短边 $s_{\\text{in}}$ 有效框数、占比及相对 `e01(640)` 倍率",
        "",
        "| 方案 | **≤4 px 框数 (占比 / ×e01)** | (4,6] px (×e01) | (6,8] px (×e01) | (8,12] px (×e01) | (12,16] px (×e01) | **>16 px 框数 (占比 / ×e01)** | 总框数 (×e01) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        r = results[name]
        sb = r["s2_bins"]
        L.append(
            f"| `{name}` | **{sb['le4']['count']:,} ({sb['le4']['share_pct']:.1f}% / {sb['le4']['ratio_vs_e01']:.3f}×)** | "
            f"{sb['b4_6']['count']:,} ({sb['b4_6']['ratio_vs_e01']:.3f}×) | "
            f"{sb['b6_8']['count']:,} ({sb['b6_8']['ratio_vs_e01']:.3f}×) | "
            f"{sb['b8_12']['count']:,} ({sb['b8_12']['ratio_vs_e01']:.3f}×) | "
            f"{sb['b12_16']['count']:,} ({sb['b12_16']['ratio_vs_e01']:.3f}×) | "
            f"**{sb['gt16']['count']:,} ({sb['gt16']['share_pct']:.1f}% / {sb['gt16']['ratio_vs_e01']:.3f}×)** | "
            f"{r['boxes_per_img']['total_surv_boxes']:,} ({r['s2_total_ratio_vs_e01']:.3f}×) |"
        )

    L += [
        "",
        "## 表 S3：空间偏差、类别漂移、存活截断比与纯 CPU 额外耗时体检",
        "",
        "| 方案 | ≤4 `[0,0.25)` 存活% | 上象限 `[0,0.25)` 存活% | TVD vs e16 / e01 (pp) | 最大单类漂移 vs e16 | 大车倍率(car/van/trk/bus vs e16) | 截断% (≤4 / >16) | 选窗耗时(ms/图) |",
        "|---|---:|---:|---|---|---|---:|---:|",
    ]
    for name in order:
        r = results[name]
        sp = r["spatial"]
        cd = r["class_drift"]
        lv = cd["large_vehicle_count_ratio_vs_e16"]
        tr = r["truncation_among_survived_pct"]
        L.append(
            f"| `{name}` | {sp['le4_y025_all_surv_pct']:.2f} | **{sp['le4_y025_upper01_surv_pct']:.2f}** | "
            f"{cd['tvd_vs_e16_pp']:.2f} / {cd['tvd_vs_e01_pp']:.2f} | "
            f"{cd['max_drift_vs_e16_pp']:+.2f} ({cd['max_drift_vs_e16_cls']}) | "
            f"{lv['car']:.2f}/{lv['van']:.2f}/{lv['truck']:.2f}/{lv['bus']:.2f} | "
            f"{tr['le4']:.2f} / {tr['gt16']:.2f} | {r['selection_overhead_ms_per_img']:.3f} |"
        )

    L += [
        "",
        "## 表 S4：`TinyK − RandK` 净增量对照表（GT 选窗相对等候选数随机选窗的独立净效应）",
        "",
        "| 配对 | Δ 原始 ≤4 存活 (pp) | Δ 上象限 `[0,0.25)` 存活 (pp) | Δ 原始 >16 存活 (pp) | Δ 入网 ≤4 倍率 (×e01) | Δ 单图均值框 | Δ P99 / Max 框 | Δ TVD vs e16 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in s4:
        L.append(
            f"| {row['pair']} (`{row['tiny_name']} − {row['rand_name']}`) | "
            f"**{row['delta_le4_surv_pp']:+.2f}** | **{row['delta_le4_y025_up_pp']:+.2f}** | "
            f"{row['delta_gt16_surv_pp']:+.2f} | **{row['delta_sin_le4_ratio_e01']:+.3f}×** | "
            f"{row['delta_mean_boxes_per_img']:+.1f} | {row['delta_p99_boxes']:+.0f} / {row['delta_max_boxes']:+d} | "
            f"{row['delta_tvd_vs_e16_pp']:+.2f} |"
        )

    return "\n".join(L) + "\n"



def shared_pool(old, items, names, out):
    start = time.perf_counter()
    events = pregenerate_paired_epoch_events(len(items))
    assert len(events) == len(items) == 6471
    raw = np.concatenate([i["s_ref"] for i in items])
    counts = {k:int(_bin_mask(raw,l,h).sum()) for k,_,l,h in SREF_BINS}
    configs = {s["name"]:s for s in STRATEGIES}
    tiny, full = "M2-Tiny8", "M2-All8"
    configs[full] = dict(configs[tiny], name=full, tiny_thr=640.)
    assert raw.max() <= 640
    order = ["e01_640","e16_default","M2-Rand8",full,tiny]
    results = {k:simulate_strategy(configs[k],items,events,counts,names) for k in order}
    add_relative_diagnostics({**old,**results},names)
    for k in order:
        if k != full:
            for field,v in results[k].items():
                if field not in ("selection_overhead_ms_per_img","sim_elapsed_sec"):
                    assert v == old[k][field], (k,field)

    select = _select_m2_translation
    picks = np.zeros((2,len(events)),int)
    visible = np.zeros(len(events),bool)
    index = {id(e):i for i,e in enumerate(events)}
    class Replay(list):
        def __iter__(self):
            for e in super().__iter__():
                self.i = index[id(e)]
                yield e

    replay = Replay(events)
    def observe(boxes,ref,s,x,y,K,mode,thr,rng):
        clone = random.Random(0)
        clone.setstate(rng.getstate())
        def draw():
            return clone.uniform(640*(1-s),640*s)
        pool = [(x,y)] + [(draw(),draw()) for _ in range(K-1)]
        assert clone_all.getstate() == rng.getstate()
        rand_draws = [(rand_rng.uniform(640*(1-s),640*s),rand_rng.uniform(640*(1-s),640*s)) for _ in range(K-1)]
        shared[replay.i] = rand_draws == pool[1:]
        rand_rng.randint(0,K-1)
        chosen = select(boxes,ref,s,x,y,K,mode,thr,rng)
        picks[0,replay.i] = pool.index(chosen)
        picks[1,replay.i] = pool.index(select(boxes,ref,s,x,y,K,mode,640.,clone_all))
        visible[replay.i] = (ref<=4).any()
        return chosen

    clone_all = random.Random(CROP_RNG_SEED)
    rand_rng = random.Random(CROP_RNG_SEED)
    shared = np.zeros(len(events),bool)
    with patch.object(sys.modules[__name__],"_select_m2_translation",observe):
        check = simulate_strategy(configs[tiny],items,replay,counts,names)
    assert check["s1_bins"] == results[tiny]["s1_bins"]
    different = picks[0]!=picks[1]
    subsets = {"全部":np.ones(len(events),bool),"四图原始含≤4":np.array([any((items[i]["s_ref"]<=4).any() for i in e["quad_idxs"]) for e in events]),"Mosaic裁后含≤4":visible}
    stats = {}
    lines = ["# M2-All8 配对回放","", "e16_default 对应 C。All8 用 640 上限覆盖全部原始框，平票取首个最大值，空窗记 0。四个旧方案非计时字段逐项一致。","","|范围|样本|一致|一致%|分歧|分歧%|","|---|---:|---:|---:|---:|---:|"]
    for label,mask in subsets.items():
        n = int(mask.sum())
        d = int(different[mask].sum())
        stats[label] = dict(n=n,same=n-d,different=d,same_pct=100*(n-d)/n,different_pct=100*d/n)
        lines.append(f"|{label}|{n}|{n-d}|{100*(n-d)/n:.3f}|{d}|{100*d/n:.3f}|")
    # Identical decisions contribute exactly zero.
    delta = {k:results[tiny]["s1_bins"][k]["n_surv"]-results[full]["s1_bins"][k]["n_surv"] for k in ("le4","gt16")}
    outside = np.array([max(abs(e["tx_def"]-320),abs(e["ty_def"]-320)) > 640*e["scale"]-320 for e in events])
    audit = {"rand_same_active_pools":int(shared.sum()),"default_outside":int(outside.sum()), **{k:int((outside & (p==0)).sum()) for k,p in zip([tiny,full],picks)}}
    lines += ["",f"候选池审计：冻结默认候选 0 有 {audit['default_outside']} 次越出无灰边区间，Tiny8 / All8 分别选中 {audit[tiny]} / {audit[full]} 次。仅候选 1–7 保证合法。保留原池以复现冻结结果。", "", f"Tiny8 与 All8 共池。冻结 Rand8 每次选窗多消耗一次 randint，实际调用中仅 {shared.sum()} 次与 Tiny8 的七个随机候选全部一致。"]
    elapsed = time.perf_counter()-start
    lines += ["",f"分歧样本 Tiny8 − All8 净存活数为 ≤4 {delta['le4']:+d}，>16 {delta['gt16']:+d}。同窗贡献为零。CPU {elapsed:.2f} 秒。",""]
    with patch.object(sys.modules[__name__],"STRATEGIES",[configs[k] for k in order]):
        tables = render_markdown(results,[],elapsed)
    lines.append(tables[tables.index("## 表 S1"):tables.index("## 表 S4")])
    out.with_suffix(".md").write_text("\n".join(lines),"utf8")
    out.with_suffix(".json").write_text(json.dumps(dict(pool_audit=audit,seconds=elapsed,strategies=results,agreement=stats,delta=delta,chosen_idx=dict(zip([tiny,full],picks.tolist())),parity=True),ensure_ascii=False,indent=2),"utf8")
    print("PASS",elapsed,delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visdrone-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True)
    out_json = out_dir / "stage3_crop_sim_results.json"
    out_md = out_dir / "stage3_crop_sim_report.md"
    t0 = time.perf_counter()
    items, class_names, hyp = load_train_items(args.visdrone_root)
    raw_sref_all = np.concatenate([it["s_ref"] for it in items])
    raw_counts = {bk: int(_bin_mask(raw_sref_all, lo, hi).sum()) for bk, _, lo, hi in SREF_BINS}
    assert raw_counts["all"] == 343200 and raw_counts["le4"] == 54010

    events = pregenerate_paired_epoch_events(len(items), max_buf=64)
    print(f"[Sim] Loaded 6,471 train items & pregenerated 6,471 paired Mosaic events. Running {len(STRATEGIES)} strategies...", flush=True)

    results = {}
    for st in STRATEGIES:
        r = simulate_strategy(st, items, events, raw_counts, class_names)
        results[st["name"]] = r
        print(
            f"  {st['name']:12s} | le4_surv={r['s1_bins']['le4']['survival_rate_pct']:5.2f}% "
            f"| gt16_surv={r['s1_bins']['gt16']['survival_rate_pct']:5.2f}% "
            f"| sin_le4={r['s2_bins']['le4']['count']:6d} "
            f"| bpi_mean={r['boxes_per_img']['mean']:5.1f} p99={r['boxes_per_img']['p99']:5.0f} max={r['boxes_per_img']['max']:4d} "
            f"| {r['sim_elapsed_sec']:.2f}s",
            flush=True,
        )

    # Sanity check exact parity with Part 1B frozen numbers!
    assert results["e01_640"]["s2_bins"]["le4"]["count"] == 107173, results["e01_640"]["s2_bins"]["le4"]
    assert results["e16_default"]["s2_bins"]["le4"]["count"] == 34963, results["e16_default"]["s2_bins"]["le4"]
    assert abs(results["e01_640"]["s1_bins"]["le4"]["survival_rate_pct"] - 24.02733) < 1e-3
    assert abs(results["e16_default"]["s1_bins"]["le4"]["survival_rate_pct"] - 17.53492) < 1e-3
    print("[Sim] PARITY_CHECK_OK: e01_640 & e16_default match Part 1B exact counts (107,173 & 34,963)!", flush=True)

    s4 = add_relative_diagnostics(results, class_names)
    elapsed = time.perf_counter() - t0
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "pure_cpu_single_thread_simulation",
        "elapsed_seconds": elapsed,
        "protocol": {
            "n_train_images": 6471,
            "n_mosaic_samples": 6471,
            "raw_gt_total": 343200,
            "raw_gt_le4": 54010,
            "dataloader_gen_seed": DATALOADER_GEN_SEED,
            "base_rng_seed": BASE_RNG_SEED,
            "crop_rng_seed": CROP_RNG_SEED,
            "part1b_parity_verified": True,
        },
        "strategies": results,
        "table_s4_tiny_minus_rand": s4,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown(results, s4, elapsed), encoding="utf-8")
    print(f"STAGE3_SIM_DONE in {elapsed:.1f}s -> {out_md} & {out_json}", flush=True)

    shared_pool(results, items, class_names, out_dir / "m2_all8_sim_report")


if __name__ == "__main__":
    main()
