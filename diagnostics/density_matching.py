"""Match non-winning windows at fixed density tolerances."""
import argparse
from diagnostics.geometry_replay import train_labels
import json
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="True", PYTHONDONTWRITEBYTECODE="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                  OPENCV_FOR_THREADS_NUM="1")
import numpy as np

TAUS = (2, 3, 4, 6, 8)
REF4 = TAUS.index(4)
N = 6471
ROWS = np.arange(N)
CROP_SEED = 2026121903
MATCH_SEED = 20261221



def train_items(root):
    labels = train_labels(root)
    assert len(labels) == N
    items = []
    for label in labels:
        h, w = map(int, label["shape"])
        ratio = 960 / max(h, w)
        wh = np.minimum(960, np.ceil(np.array([w, h]) * ratio)).astype(np.float32)
        xywh = np.asarray(label["bboxes"], np.float32).reshape(-1, 4)
        ref = (xywh[:, 2:].astype(float) * [w, h]).min(axis=1) * (640 / max(h, w))
        half = xywh[:, 2:] / 2
        boxes = np.column_stack((xywh[:, :2] - half, xywh[:, :2] + half)) * np.tile(wh, 2)
        items.append((wh, boxes, ref, label["cls"].astype(int).ravel()))
    return items


def events():
    # Mirror pregenerate_paired_epoch_events without importing a detector or decoding images.
    import torch
    torch.set_num_threads(1)
    gen = torch.Generator(device="cpu").manual_seed(6148914691236517205)
    rng = random.Random(20261219)
    buf = []
    for idx in torch.randperm(N, generator=gen, device="cpu").tolist():
        if idx not in buf:
            buf.append(idx)
            if len(buf) >= 64:
                buf.pop(0)
        rng.random()
        quad = [idx] + rng.choices(buf, k=3)
        yc, xc = int(rng.uniform(320, 960)), int(rng.uniform(320, 960))
        for _ in range(3):
            rng.random()
        scale = rng.uniform(.5, 1.5)
        rng.random()
        rng.random()
        default = [rng.uniform(.4, .6) * 640 for _ in range(2)]
        for _ in range(5):
            rng.random()
        yield quad, xc, yc, scale, default


def mosaic(items, quad, xc, yc):
    blocks, refs, classes = [], [], []
    for q, idx in enumerate(quad):
        wh, box, ref, cls = items[idx]
        origin = np.array([xc, yc], np.float32) - wh * [q % 2 == 0, q < 2]
        lo, hi = np.maximum(origin, 0), np.minimum(origin + wh, 1280)
        blocks.append(np.clip(box + np.tile(origin, 2), np.tile(lo, 2), np.tile(hi, 2)))
        refs.append(ref)
        classes.append(cls)
    b = np.concatenate(blocks)
    ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return b[ok], np.concatenate(refs)[ok], np.concatenate(classes)[ok]


def survival(boxes, s, shifts, scoring):
    # The frozen selector recentres first. The applied affine rounds T @ R @ C first.
    if scoring:
        b = (boxes - np.float32(640)) * s
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    else:
        b = boxes * s
        shifts = shifts - np.float32(640) * s
        area = ((boxes[:, 2] - boxes[:, 0]) * s) * ((boxes[:, 3] - boxes[:, 1]) * s)
    x, y = shifts[:, 0:1], shifts[:, 1:2]
    w = np.clip(b[:, 2] + x, 0, 640) - np.clip(b[:, 0] + x, 0, 640)
    h = np.clip(b[:, 3] + y, 0, 640) - np.clip(b[:, 1] + y, 0, 640)
    eps = np.float32(1e-16)
    keep = (w > 2) & (h > 2) & ((w*h)/(area+eps) > .10) & (np.maximum(w/(h+eps), h/(w+eps)) < 100)
    return keep, np.minimum(w, h)


def replay(root, pool_path, sweep=False):
    frozen = json.loads(pool_path.read_text("utf8"))
    names = list(frozen["strategies"]["M2-Tiny8"]["class_surv_counts"])
    items = train_items(root)
    k = 32 if sweep else 8
    # Columns are total, surviving reference tiny, entering tiny, entering large, then class counts.
    stats = np.zeros((N, k, 4 + len(names)), np.int32)
    scores = np.zeros((N, k, len(TAUS)), np.int32)
    all_scores = np.zeros((N, 8), np.int32)
    base = random.Random(CROP_SEED)
    extra = np.random.default_rng(2026122101)
    pilot = np.random.default_rng(2026122102)
    pilot_scores = []
    scales = np.empty(N)
    for i, (quad, xc, yc, scale, default) in enumerate(events()):
        scales[i] = scale
        boxes, ref, cls = mosaic(items, quad, xc, yc)
        if not len(boxes):
            continue  # The frozen replay consumes no candidate RNG for an empty mosaic.
        lo, hi = 640*(1-scale), 640*scale
        shifts = np.empty((k, 2), np.float32)
        shifts[0] = default
        shifts[1:8] = np.array([base.uniform(lo, hi) for _ in range(14)]).reshape(7, 2)
        if sweep:
            shifts[8:] = extra.uniform(lo, hi, (k-8, 2))
        s = np.float32(scale)
        hits, _ = survival(boxes, s, shifts, True)
        all_scores[i] = hits[:8].sum(axis=1)
        scores[i] = hits.astype(np.int32) @ (ref[:, None] <= TAUS).astype(np.int32)
        valid, short = survival(boxes, s, shifts, False)
        stats[i, :, 0] = valid.sum(axis=1)
        stats[i, :, 1] = valid[:, ref <= 4].sum(axis=1)
        stats[i, :, 2] = (valid & (short <= 4)).sum(axis=1)
        stats[i, :, 3] = (valid & (short > 16)).sum(axis=1)
        win, obj = np.nonzero(valid)
        stats[i, :, 4:] = np.bincount(10*win + cls[obj], minlength=10*k).reshape(k, 10)
        if sweep and (ref <= 4).any():
            # Holdout draws for F_X only. Never used to choose a replay window.
            aux = pilot.uniform(lo, hi, (128, 2)).astype(np.float32)
            j = survival(boxes[ref <= 4], s, aux, True)[0].sum(axis=1)
            j0 = scores[i, 0, REF4]
            # For m=j0+1,...,N_tau, store the number of pilot scores < m.
            # Terms above the pilot maximum are exactly zero in both finite estimators.
            pilot_scores.append((i, np.bincount(j).cumsum()[j0:-1]))
    tiny = scores[:, :8, REF4].argmax(axis=1)
    assert np.array_equal(stats[:, :, 0], stats[:, :, 4:].sum(axis=2))
    for name, picks in (("M2-Tiny8", tiny), ("M2-All8", all_scores.argmax(axis=1)),
                        ("e16_default", np.zeros(N, int))):
        if name != "e16_default":
            np.testing.assert_array_equal(picks, frozen["chosen_idx"][name])
        old = frozen["strategies"][name]
        v = stats[ROWS, picks].sum(axis=0)
        assert v[1] == old["s1_bins"]["le4"]["n_surv"]
        assert v[2] == old["s2_bins"]["le4"]["count"] and v[3] == old["s2_bins"]["gt16"]["count"]
        assert v[4:].tolist() == [old["class_surv_counts"][n] for n in names]
    return dict(names=names, stats=stats, scores=scores, scales=scales, tiny=tiny, pilot=pilot_scores)


def totals(v):
    n, ref, small, big = map(int, v[:, :4].sum(axis=0))
    return dict(n_images=len(v), boxes=n, mean_boxes=n/len(v), ref4=ref, in4=small, gt16=big,
                in4_share_pct=100*small/n, empty_pct=100*float(np.mean(v[:, 0] == 0)))


def differences(alt, target, names):
    sums, base = alt.sum(axis=0), target.sum(axis=0)
    residual = alt[:, 0] - target[:, 0]
    drift = 100*(sums[4:]/sums[0] - base[4:]/base[0])
    return dict(**totals(alt), target=totals(target), mean_residual=float(residual.mean()),
                median_residual=float(np.median(residual)), mae=float(np.abs(residual).mean()),
                median_abs_residual=float(np.median(np.abs(residual))),
                net_boxes_pct=100*float(sums[0]/base[0]-1),
                ref4_drop_pct=100*float(1-sums[1]/base[1]), in4_drop_pct=100*float(1-sums[2]/base[2]),
                gt16_change_pct=100*float(sums[3]/base[3]-1), tvd_pp=float(np.abs(drift).sum()/2),
                class_delta_pp=dict(zip(names, drift.tolist())), class_counts=dict(zip(names, sums[4:].tolist())))


def gate(r):
    pool = r["stats"][:, :8]
    target = pool[ROWS, r["tiny"]]
    gap = np.abs(pool[:, :, 0] - target[:, 0, None])
    gap[ROWS, r["tiny"]] = np.iinfo(gap.dtype).max
    # Common uniform variates couple random choices across tolerances, not to crop generation.
    u = np.random.default_rng(MATCH_SEED).random(N)
    tests = []
    for tol in (0, 1, 2, 5, "10%"):
        limit = target[:, 0, None] // 10 if tol == "10%" else tol
        ok = gap <= limit
        num = ok.sum(axis=1)
        matched = num > 0
        fail = ~matched
        rank = (u*num).astype(int)
        rand = (ok.cumsum(axis=1) > rank[:, None]).argmax(axis=1)
        # Minimise surviving reference-tiny count, then absolute density error and index.
        ref = np.where(ok, pool[:, :, 1], np.iinfo(np.int32).max)
        fewer = np.where(ok & (ref == ref.min(axis=1, keepdims=True)), gap, np.inf).argmin(axis=1)
        pct = 100*float(matched.mean())
        for policy, pick in (("random", rand), ("min_ref4", fewer)):
            idx = np.where(matched, pick, r["tiny"])
            assert np.array_equal(matched, idx != r["tiny"]) and ok[ROWS[matched], idx[matched]].all()
            alt = pool[ROWS, idx]
            whole = differences(alt, target, r["names"])
            subset = differences(alt[matched], target[matched], r["names"])
            failures = dict(**totals(target[fail]), mean_scale=float(r["scales"][fail].mean()),
                            median_nearest_gap=float(np.median(gap[fail].min(axis=1))),
                            no_ref4_pct=100*float(np.mean(target[fail, 1] == 0)))
            tests.append(dict(tolerance=tol, policy=policy, match_pct=pct, n_match=int(matched.sum()),
                              mean_options=float(num[matched].mean()), failures=failures,
                              matched=subset, whole=whole, coverage_pass=pct >= 70,
                              pass_ref=pct >= 70 and whole["ref4_drop_pct"] >= 15,
                              pass_in=pct >= 70 and whole["in4_drop_pct"] >= 15,
                              passed=pct >= 70 and min(whole["ref4_drop_pct"], whole["in4_drop_pct"]) >= 15))
    passed = [t for t in tests if t["passed"]]
    return dict(verdict="GATE_PASS" if passed else "GATE_FAIL", match_seed=MATCH_SEED,
                criteria=dict(min_match_pct=70, min_drop_pct=15, drop_scope="whole; report both definitions separately"),
                baseline=totals(target), class_counts=dict(zip(r["names"], target[:, 4:].sum(axis=0).tolist())),
                tests=tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Density-matched counterfactuals")
    parser.add_argument("--visdrone-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path, help="m2_all8_sim_report.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = gate(replay(args.visdrone_root, args.pool))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
