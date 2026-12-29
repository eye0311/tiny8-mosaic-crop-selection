"""VisDrone ignore-region filtering and evalClass-weighted AP."""
import numpy as np


IOUS = np.arange(50, 96, 5)/100


def region_tiles(ignored, w, h):
    """Disjoint cells of the MATLAB inclusive 1-based mask. Never allocate an image."""
    if not len(ignored):
        return []
    xywh = np.maximum(1, ignored.astype(int))
    start = xywh[:, :2] - 1
    stop = np.minimum(xywh[:, :2] + xywh[:, 2:], [w, h])
    xs, ys = (np.unique(np.r_[start[:, j], stop[:, j]]) for j in (0, 1))
    mask = np.zeros((len(xs)-1, len(ys)-1), bool)
    for (x, y), (a, b) in zip(start, stop):
        mask[np.searchsorted(xs, x):np.searchsorted(xs, a),
             np.searchsorted(ys, y):np.searchsorted(ys, b)] = True
    i, j = np.nonzero(mask)
    return np.column_stack((xs[i], ys[j], xs[i+1], ys[j+1]))


def outside(boxes, tiles):
    # Four corners in dropObjectsInIgr query (x,x+w] x (y,y+h] with full rounded wh denominator.
    if not len(tiles):
        return np.ones(len(boxes), bool)
    xywh = np.maximum(1, np.floor(boxes+.5)).astype(np.int64)
    a = xywh[:, :2]
    b = a + xywh[:, 2:]
    span = np.minimum(b[:, None], tiles[:, 2:]) - np.maximum(a[:, None], tiles[:, :2])
    overlap = np.maximum(span, 0).prod(axis=2).sum(axis=1)
    return 2*overlap < xywh[:, 2]*xywh[:, 3]


def match_official(dt, dc, gt, gc, ig):
    """evalRes, mul=0. One bit per IoU. Later index breaks equal-IoU ties for regular GT."""
    dp, gp = np.nonzero(dc[:, None] == gc)
    left, right = dt[dp], gt[gp]
    span = np.minimum(left[:, :2]+left[:, 2:], right[:, :2]+right[:, 2:]) - np.maximum(left[:, :2], right[:, :2])
    inter = np.maximum(span, 0).prod(axis=1)
    area = left[:, 2:].prod(axis=1)
    union = np.where(ig[gp], area, area + right[:, 2:].prod(axis=1)-inter)
    oa = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
    keep = oa >= .5
    dp, gp, oa = dp[keep], gp[keep], oa[keep]
    order = np.lexsort((-gp, -oa, ig[gp], dp))
    bits = (1 << np.searchsorted(IOUS, oa, side="right")) - 1
    used, tp, skip = [0]*len(gt), [0]*len(dt), [0]*len(dt)
    for d, j, b in zip(dp[order].tolist(), gp[order].tolist(), bits[order].tolist()):
        free = b & ~tp[d] & ~used[j]
        if ig[j]:
            skip[d] |= free
        else:
            tp[d] |= free
            used[j] |= free
    return np.array(tp, dtype=np.int16), np.array(skip, dtype=np.int16)


def official_ap(parts, inventory):
    score, cls, pos, skip = (np.concatenate(q) for q in zip(*parts))
    result = []
    flags = 1 << np.arange(10)
    for c, n in enumerate(inventory["gt_by_class"]):
        ids = np.flatnonzero(cls == c)
        ids = ids[np.argsort(-score[ids], kind="stable")]
        tp = (pos[ids, None] & flags) != 0
        cum_tp = tp.cumsum(axis=0)
        cum_det = ((skip[ids, None] & flags) == 0).cumsum(axis=0)
        prec = cum_tp/np.maximum(cum_det, 1)
        envelope = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
        result.append(100*(tp*envelope).sum(axis=0)/n)
    ap = np.asarray(result)
    avg = np.average(ap, axis=0, weights=inventory["evalClass_multiplicity"])
    return dict(AP=float(avg.mean()), AP50=float(avg[0]), AP75=float(avg[5]),
                macro10_AP=float(ap.mean()), AP_per_class=ap.mean(axis=1).tolist(), kept500=len(score))


def official(records, ann, inventory):
    parts = []
    removed = 0
    for iid in sorted(ann):
        tiles,gt,gc,ig = ann[iid]
        preds = records[iid]["predictions"]
        box = np.array([p["xyxy"] for p in preds],float).reshape(-1,4)
        box[:,2:] -= box[:,:2]
        cls = np.array([p["cls"] for p in preds],int)
        conf = np.array([p["score"] for p in preds],float)
        assert np.all(np.diff(conf)<=0)
        ok = outside(box,tiles)
        removed += int((~ok).sum())
        take = np.flatnonzero(ok)[:500]
        parts.append((conf[take], cls[take], *match_official(box[take],cls[take],gt,gc,ig)))
    return dict(**official_ap(parts,inventory), removed=removed)
