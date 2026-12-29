"""Greedy score-ordered matching and whole-score-group FP budgets."""
import numpy as np

from .calibration import reliability


BINS = ("≤4", "(4,8]", "≤8", ">24", "All")
FACTORS = (.5, .75, 1., 1.25, 1.5, 2.)
FPPI = (1, 2, 5, 10)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4) xyxy, b (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def greedy_thr(iou, pc, gc, thr):
    """一对一、按下标（=分数降序）贪心；同类、IoU>=thr。返回每个预测匹配的GT下标(-1=FP)。"""
    used = np.zeros(iou.shape[1], bool)
    out = np.full(iou.shape[0], -1, int)
    for pi in range(iou.shape[0]):
        ch = np.flatnonzero((gc == pc[pi]) & ~used & (iou[pi] >= thr))
        if len(ch):
            gi = ch[np.argmax(iou[pi, ch])]
            out[pi] = gi
            used[gi] = True
    return out


def outcomes(rec, G, thr=0.5, cap=300):
    """全部预测的 (score, 匹配的全局GT下标, 预测框短边(640参考), 图像下标, 类别, 图内名次)。"""
    S, M, P, I, C, R = [], [], [], [], [], []
    for j, iid in enumerate(G.ids):
        g = G.gt[iid]
        preds = rec[iid]["predictions"][:cap]
        if not preds:
            continue
        pb = np.array([p["xyxy"] for p in preds], float).reshape(-1, 4)
        pc = np.array([p["cls"] for p in preds], int)
        ps = np.array([p["score"] for p in preds], float)
        iou = box_iou_matrix(pb, g["boxes"]) if len(g["boxes"]) else np.zeros((len(pb), 0))
        m = greedy_thr(iou, pc, g["classes"], thr)
        S.append(ps); M.append(np.where(m >= 0, m + G.offs[j], -1)); P.append((pb[:, 2:] - pb[:, :2]).min(1) * G.scale[j])
        I.append(np.full(len(ps), j)); C.append(pc); R.append(np.arange(len(ps)))
    return dict(score=np.concatenate(S), match=np.concatenate(M), psize=np.concatenate(P),
                img=np.concatenate(I), cls=np.concatenate(C), rank=np.concatenate(R))


def precompute_eqfp_cache(O):
    """Pre-sort outcomes once by descending score for fast weighted equal-FP lookup."""
    s = O["score"]
    o = np.argsort(-s, kind="stable")
    ss = s[o]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    return {
        "score_sorted": ss,
        "match_sorted": O["match"][o],
        "img_sorted": O["img"][o],
        "ends": ends,
        "score_raw": O["score"],
        "match_raw": O["match"],
        "img_raw": O["img"],
    }


def eval_at_fp_budget_weighted(ec, G, masks, w, budget, fixed_conf=None):
    """Evaluate a cell under weighted FP budget (or fixed_conf for anchor cell)."""
    w_f = np.asarray(w, dtype=np.float64)
    if fixed_conf is not None:
        thr = float(fixed_conf)
        sel = ec["score_raw"] >= thr
        m = ec["match_raw"][sel]
        img = ec["img_raw"][sel]
        fp = float((w_f[img] * (m < 0)).sum())
    else:
        ww = w_f[ec["img_sorted"]]
        isfp = (ec["match_sorted"] < 0).astype(np.float64)
        cfp = np.cumsum(ww * isfp)
        ends = ec["ends"]
        ok = ends[cfp[ends] <= budget + 1e-9]
        if len(ok) == 0:
            thr = float(np.nextafter(ec["score_sorted"][0], np.inf))
            sel = np.zeros(len(ec["score_raw"]), dtype=bool)
            m = np.zeros(0, dtype=np.int64)
            fp = 0.0
        else:
            last_idx = int(ok[-1])
            thr = float(ec["score_sorted"][last_idx])
            fp = float(cfp[last_idx])
            m = ec["match_sorted"][: last_idx + 1]
    found = np.zeros(G.n, dtype=np.float64)
    pos = m >= 0
    found[m[pos]] = 1.0
    gt_w = w_f[G.img]
    recalls = {}
    tps = {}
    for k, mask in masks.items():
        denom = float(gt_w[mask].sum())
        tp_w = float((found[mask] * gt_w[mask]).sum())
        recalls[k] = 100.0 * tp_w / denom if denom > 0 else float("nan")
        tps[k] = tp_w
    return {"thr": thr, "fp": fp, "recalls": recalls, "tps": tps, "found_bool": found > 0.5}


def operating_points(rec,g,masks,anchor,baseline=False):
    o = outcomes(rec,g)
    ec = precompute_eqfp_cache(o)
    neg = (o["score"]>=.25)&(o["match"]<0)
    counts = np.bincount(o["img"][neg],minlength=len(g.ids))
    if baseline:
        anchor = int(counts.sum())
    def point(b,fixed=None):
        p = eval_at_fp_budget_weighted(ec,g,masks,np.ones(len(g.ids),int),b,fixed)
        p.pop("found_bool")
        assert p["fp"]<=b
        return p
    result = dict(froc={str(f):point(f*anchor,.25 if baseline and f==1 else None) for f in FACTORS},
                  fppi={str(x):point(x*len(g.ids)) for x in FPPI}, at025=point(int(counts.sum()),.25),
                  all_pred=reliability(o, True), tiny_pred=reliability(o,o["psize"]<=4))
    return result, ec, counts
