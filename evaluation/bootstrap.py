"""Paired image bootstrap, resampling anchors and thresholds jointly."""
import numpy as np

from .native_ap import ap_from_cache
from .fixed_fp import FACTORS, BINS


def draws(ec, weights, budgets, den, masks):
    ids, img, ends = ec["match_sorted"], ec["img_sorted"], ec["ends"]
    group = np.searchsorted(ends, np.arange(len(ids)))
    masks = [ids < 0] + [(ids >= 0) & v[ids] for v in masks]
    subsets = [(group[q], img[q]) for q in masks]
    vals = []
    for w, budget in zip(weights, budgets):
        def cumulative(pair):
            groups, images = pair
            return np.bincount(groups, weights=w[images], minlength=len(ends)).cumsum()
        cuts = np.searchsorted(cumulative(subsets[0]), budget, side="right")
        vals.append(np.stack([np.r_[0, cumulative(q)][cuts] for q in subsets[1:]], axis=1))
    return 100*np.asarray(vals)/den[:, None, :]


def vector(row):
    return np.array([row["960"]["native"]["map5095"], row["960"]["native"]["map50"],
                     row["640"]["native"]["map5095"]] +
                    [row["froc"][str(f)]["recalls"][k] for f in FACTORS for k in BINS])


def paired(ec, cache, g, masks, weights, counts, baseline):
    # Wave 2 paired draws, with AP50@640 collected in the same pass as AP640.
    budgets = (weights @ counts)[:, None] * FACTORS
    def histogram(indices):
        return np.bincount(indices, minlength=len(g.ids))
    den = weights @ np.stack([histogram(g.img[m]) for m in masks.values()], axis=1)
    if not (den > 0).all():
        raise ValueError("Undefined recall denominator in bootstrap")
    recalls = draws(ec, weights, budgets, den, list(masks.values()))
    if baseline:
        hits = ec["match_raw"][(ec["match_raw"] >= 0) & (ec["score_raw"] >= .25)]
        tp = np.stack([histogram(g.img[hits[m[hits]]]) for m in masks.values()], axis=1)
        recalls[:, FACTORS.index(1.), :] = 100*(weights @ tp)/den
    ap = []
    for w in weights:
        x, y = (ap_from_cache(cache[z], w) for z in (960, 640))
        ap.append([x["map5095"], x["map50"], y["map5095"], y["map50"]])
    return np.column_stack((ap, recalls.reshape(len(weights), -1)))


def contrast(a, b, x, y):
    labels = ["AP960", "AP50@960", "AP640", "AP50@640"] + [
        f"{f:.2f}x {k}" for f in FACTORS for k in BINS]
    def point(r):
        return np.insert(vector(r), 3, r["640"]["native"]["map50"])
    delta = point(a) - point(b)
    low, high = np.percentile(x - y, [2.5, 97.5], axis=0)
    if not np.isfinite([delta, low, high]).all():
        raise ValueError("Invalid contrast")
    return {k: dict(delta_pp=float(d), low=float(l), high=float(h))
            for k, d, l, h in zip(labels, delta, low, high, strict=True)}
