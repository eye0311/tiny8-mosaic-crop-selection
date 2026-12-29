"""Float32 native matcher, cached image-weighted AP and export reader."""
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


IOUV = np.linspace(0.5, 0.95, 10).astype(np.float32)
EPS = 1e-16
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def box_iou_f32(gt, pred, eps=1e-7):
    a1, a2 = gt[:, None, :2], gt[:, None, 2:]
    b1, b2 = pred[None, :, :2], pred[None, :, 2:]
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(2)
    return (inter / ((a2 - a1).prod(2) + (b2 - b1).prod(2) - inter + eps)).astype(np.float32)


def native_match(pred_cls, gt_cls, iou):
    D = len(pred_cls)
    correct = np.zeros((D, len(IOUV)), dtype=bool)
    if D == 0 or len(gt_cls) == 0:
        return correct
    iou = iou * (gt_cls[:, None] == pred_cls)
    for i, thr in enumerate(IOUV.tolist()):
        matches = np.array(np.nonzero(iou >= thr)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def load_jsonl(path: Path):
    """Load JSONL; reject blank-only gaps ok; reject duplicate image_id."""
    import json
    out = {}
    with path.open("r", encoding="utf-8", newline=None) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            iid = r["image_id"]
            if iid in out:
                raise SystemExit(f"duplicate image_id={iid!r} in {path} line {lineno}")
            out[iid] = r
    return out


def precompute_ap_cache(rec, G, cap=300):
    """Precompute per-class globally sorted detection arrays for fast exact weighted AP."""
    n_img = len(G.ids)
    n_cls = len(CLASS_NAMES)
    tcls_counts = np.zeros((n_img, n_cls), dtype=np.int64)
    per_cls_tp = [[] for _ in range(n_cls)]
    per_cls_conf = [[] for _ in range(n_cls)]
    per_cls_img = [[] for _ in range(n_cls)]

    for j, iid in enumerate(G.ids):
        g = G.gt[iid]
        tcls = np.asarray(g["classes"], dtype=np.int64)
        if len(tcls):
            bc = np.bincount(tcls, minlength=n_cls)
            tcls_counts[j] = bc
        preds = rec[iid]["predictions"][:cap]
        if not preds:
            continue
        pb = np.array([p["xyxy"] for p in preds], dtype=np.float32).reshape(-1, 4)
        pc = np.array([p["cls"] for p in preds], dtype=np.int64)
        ps = np.array([p["score"] for p in preds], dtype=np.float32)
        iou = box_iou_f32(g["boxes"].astype(np.float32), pb)
        tp = native_match(pc, g["classes"], iou)  # (D, 10) bool
        for c in range(n_cls):
            sel = pc == c
            if np.any(sel):
                per_cls_tp[c].append(tp[sel])
                per_cls_conf[c].append(ps[sel])
                per_cls_img[c].append(np.full(int(sel.sum()), j, dtype=np.int32))

    classes = []
    for c in range(n_cls):
        if per_cls_conf[c]:
            conf = np.concatenate(per_cls_conf[c])
            tp = np.concatenate(per_cls_tp[c]).astype(np.float64)
            img = np.concatenate(per_cls_img[c])
            order = np.argsort(-conf, kind="stable")
            classes.append(
                {
                    "tp": tp[order],
                    "fp": 1.0 - tp[order],
                    "img": img[order],
                    "conf": conf[order],
                }
            )
        else:
            classes.append(
                {
                    "tp": np.zeros((0, 10), dtype=np.float64),
                    "fp": np.zeros((0, 10), dtype=np.float64),
                    "img": np.zeros((0,), dtype=np.int32),
                    "conf": np.zeros((0,), dtype=np.float32),
                }
            )
    return {"tcls_counts": tcls_counts, "classes": classes}


def ap_from_cache(cache, w):
    """Exact 101-pt AP50 and AP50-95 (in %) for image weight vector w (shape [n_images])."""
    w_f = np.asarray(w, dtype=np.float64)
    nt = w_f @ cache["tcls_counts"]  # (10,)
    present = nt > 0
    ap_mat = np.zeros((len(CLASS_NAMES), 10), dtype=np.float64)
    x_grid = np.linspace(0.0, 1.0, 101)

    for c in range(len(CLASS_NAMES)):
        if not present[c]:
            continue
        cd = cache["classes"][c]
        if len(cd["img"]) == 0:
            continue
        ww = w_f[cd["img"]]
        nz = ww > 0
        if not np.any(nz):
            continue
        ww = ww[nz][:, None]
        tpc = np.cumsum(ww * cd["tp"][nz], axis=0)
        fpc = np.cumsum(ww * cd["fp"][nz], axis=0)
        rec = tpc / (nt[c] + EPS)
        pre = tpc / np.maximum(tpc + fpc, EPS)
        for j in range(10):
            mrec = np.concatenate(([0.0], rec[:, j], [1.0]))
            mpre = np.concatenate(([1.0], pre[:, j], [0.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            ap_mat[c, j] = TRAPZ(np.interp(x_grid, mrec, mpre), x_grid)

    valid = ap_mat[present]
    return {
        "map50": 100.0 * float(valid[:, 0].mean()),
        "map5095": 100.0 * float(valid.mean()),
        "per_class_map5095": {
            CLASS_NAMES[c]: 100.0 * float(ap_mat[c].mean()) for c in range(len(CLASS_NAMES))
        },
        "per_class_map50": {
            CLASS_NAMES[c]: 100.0 * float(ap_mat[c, 0]) for c in range(len(CLASS_NAMES))
        },
    }


def native(records, g):
    cache = precompute_ap_cache(records,g,300)
    return ap_from_cache(cache,np.ones(len(g.ids),int)), cache
