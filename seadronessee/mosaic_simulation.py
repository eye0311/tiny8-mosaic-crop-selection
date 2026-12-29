"""One paired, metadata-only epoch. No image or VisDrone dataset reads."""
import json
import os
import random
import sys
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
import argparse
from pathlib import Path
from seadronessee.dataset import NAMES, audit, dimensions, load_split, yolo_rows
from diagnostics import crop_simulation as sim
import numpy as np

ORDER = ("A", "C", "M2-Rand8", "M2-All8", "M2-Tiny8")


def make_item(im, boxes):
    W, H = im["width"], im["height"]
    labels = np.array(list(yolo_rows(im, boxes)), dtype=np.float32).reshape(-1, 5)
    xywh = labels[:, 1:]
    xyxy = sim.xywh2xyxy(xywh)
    ref = np.minimum(xywh[:, 2].astype(float)*W, xywh[:, 3].astype(float)*H) * (640.0/max(W, H))
    item = dict(cls=labels[:, 0].astype(np.int64), y_norm=xywh[:, 1].astype(float), s_ref=ref)
    for side in (640, 960):
        w, h = dimensions(W, H, side)
        item[f"w{side}"], item[f"h{side}"] = w, h
        item[f"b{side}"] = xyxy * np.array([w, h, w, h], np.float32)
    return item


def mosaic(items, side, xc, yc):
    # TL, TR, BL, BR. Each slot is the source rectangle intersected with the 1280 canvas.
    parts = []
    for q, item in enumerate(items):
        w, h = item[f"w{side}"], item[f"h{side}"]
        x = xc - w if q % 2 == 0 else xc
        y = yc - h if q < 2 else yc
        offset = np.array([x, y, x, y], np.float32)
        parts.append(item[f"b{side}"] + offset)
    boxes = np.concatenate(parts).clip(0, 1280)
    ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[ok], ok


def project(boxes, scale, translations):
    # One float32 RandomPerspective (no shear/rotation) for each chosen translation.
    sc = np.float32(scale)
    offset = np.asarray(translations, np.float32) - sc*np.float32(640)
    out = (boxes[None, :, :] * sc + offset[:, None, [0, 1, 0, 1]]).clip(0, 640)
    w1, h1 = ((boxes[:, 2:] - boxes[:, :2]) * sc).T
    w, h = np.moveaxis(out[:, :, 2:] - out[:, :, :2], -1, 0)
    eps = np.float32(1e-16)
    keep = ((w > 2) & (h > 2) & (w*h/(w1*h1+eps) > 0.10)
            & (np.maximum(w/(h+eps), h/(w+eps)) < 100.0))
    return keep, np.minimum(w, h)


def disagreement(diff, raw, visible):
    result = {}
    for label, mask in (("全部", np.ones_like(diff)), ("四图原始含≤4", raw), ("Mosaic裁后含≤4", visible)):
        n, d = int(mask.sum()), int((mask & diff).sum())
        result[label] = dict(n=n, different=d, different_pct=100*d/n)
    return result


def tvd(a, b):
    return sum(abs(a[k] - b[k]) for k in a)/2


def simulate(images, rows, pool, *, training_ref=False):
    start = time.perf_counter()
    items = [make_item(im, rows[im["id"]]) for im in sorted(images.values(), key=lambda im: im["file_name"])]
    if training_ref:
        # Only the final cast differs in training.mosaic_selection._compute_orig_sref.
        for item in items:
            item["s_ref"] = item["s_ref"].astype(np.float32)
    raw = np.concatenate([it["s_ref"] for it in items])
    assert raw.max() <= 640
    n = len(items)
    events = sim.pregenerate_paired_epoch_events(n)
    configs = {s["name"]:s for s in sim.STRATEGIES}
    configs.update(A=configs["e01_640"], C=configs["e16_default"],
                   **{"M2-All8":dict(configs["M2-Tiny8"], name="M2-All8", tiny_thr=640.)})
    m2 = [configs[name] for name in ORDER[2:]]
    assert [(c["K_m2"], c["tiny_thr"]) for c in m2] == [(8, 4.), (8, 640.), (8, 4.)]
    rng = [random.Random(sim.CROP_RNG_SEED) for c in m2]
    sizes = np.zeros((5, n), dtype=int)
    different, raw_tiny, visible = np.zeros((3, n), dtype=bool)
    exposures, survived, lengths = [], [], []
    for j, event in enumerate(events):
        quad = [items[i] for i in event["quad_idxs"]]
        ref, cls, y = [np.concatenate([i[key] for i in quad]) for key in ("s_ref", "cls", "y_norm")]
        upper = np.arange(len(ref)) < len(quad[0]["cls"]) + len(quad[1]["cls"])
        raw_tiny[j] = (ref <= 4).any()
        keep = np.zeros((5, len(ref)), bool)
        sin = np.zeros((5, len(ref)), np.float32)
        default = event["tx_def"], event["ty_def"]
        scale = event["scale"]
        for side, idx in ((640, slice(0, 1)), (960, slice(1, 5))):
            boxes, good = mosaic(quad, side, event["xc"], event["yc"])
            translations = [default]
            if side == 640:
                good_a = good
            else:
                trimmed = ref[good]
                visible[j] = (trimmed <= 4).any()
                if not len(boxes):
                    continue
                for c, generator in zip(m2, rng):
                    translations.append(sim._select_m2_translation(
                        boxes, trimmed, scale, *default, c["K_m2"], c["mode"], c["tiny_thr"], generator))
                different[j] = translations[-2] != translations[-1]
            keep[idx, good], sin[idx, good] = project(boxes, scale, translations)
        exposures.append((ref, cls, y, upper, good_a, good))
        sizes[:, j] = keep.sum(axis=1)
        survived.append(keep)
        lengths.append(sin)
    assert rng[1].getstate() == rng[2].getstate()
    ref, cls, y, upper, pre_a, pre_c = map(np.concatenate, zip(*exposures))
    kept, sin = np.concatenate(survived, axis=1), np.concatenate(lengths, axis=1)
    # Independent replay against all five frozen strategies, including the RNG sequence.
    check_n = min(128, n)
    end = sum(x.shape[1] for x in survived[:check_n])
    counts = {k:int(sim._bin_mask(raw, l, h).sum()) for k, _, l, h in sim.SREF_BINS}
    results = {}
    for i, key in enumerate(ORDER):
        orig = sim.simulate_strategy(configs[key], items, events[:check_n], counts, dict(enumerate(NAMES)))
        mask = kept[i, :end]
        for k, _, l, h in sim.SREF_BINS:
            assert orig["s1_bins"][k]["n_surv"] == int((mask & sim._bin_mask(ref[:end], l, h)).sum())
        for k, _, l, h in sim.SIN_BINS:
            assert orig["s2_bins"][k]["count"] == int(sim._bin_mask(sin[i, :end][mask], l, h).sum())
        assert orig["class_surv_counts"] == dict(zip(NAMES, np.bincount(cls[:end][mask], minlength=len(NAMES))))
        keep = kept[i]
        s = sin[i, keep]
        b = sizes[i]
        assert len(s) == b.sum() and (s > 2).all()
        bins = {}
        for k, _, l, h in sim.SREF_BINS:
            m = sim._bin_mask(ref, l, h)
            total, live = int(m.sum()), int((m & keep).sum())
            bins[k] = dict(n_exp=total, n_surv=live, survival_rate_pct=100*live/total if total else None)
        incoming = {}
        for k, _, l, h in sim.SIN_BINS:
            num = int(sim._bin_mask(s, l, h).sum())
            incoming[k] = dict(count=num, share_pct=100*num/len(s))
        spatial = {}
        pre = pre_a if key == "A" else pre_c
        for label, location in (("upper", upper), ("lower", ~upper), ("all", np.ones_like(upper))):
            for q in range(4):
                zone = (ref <= 4) & location & (y >= q/4) & (y < (q+1)/4)
                total = int(zone.sum())
                spatial[f"{label}_q{q+1}"] = dict(exposed=total,
                    mosaic_cut_pct=100*float((~pre[zone]).mean()) if total else None,
                    final_survival_pct=100*float(keep[zone].mean()) if total else None)
        classes = dict(zip(NAMES, np.bincount(cls[keep], minlength=len(NAMES)).tolist()))
        results[key] = dict(s1_bins=bins, s2_bins=incoming, spatial_tiny=spatial,
            boxes_per_img=dict(mean=float(b.mean()), p95=float(np.percentile(b, 95)), max=int(b.max()),
                               total=len(s), empty=int((b == 0).sum()), empty_pct=100*float((b == 0).mean())),
            class_counts=classes, class_pct={k:100*v/len(s) for k, v in classes.items()})
    for r in results.values():
        for k in ("le4", "gt16"):
            col = r["s2_bins"][k]
            col["ratio_vs"] = {key:col["count"]/other["s2_bins"][k]["count"] for key, other in results.items()}
        r["tvd_pp"] = {k:tvd(r["class_pct"], v["class_pct"]) for k, v in results.items()}
    vis = json.loads(pool.read_text(encoding="utf8"))
    all8, tiny = [vis["strategies"][k] for k in ORDER[-2:]]
    return dict(images=n, unique_gt=len(raw), ref_le4=counts["le4"], exposures=len(ref),
        order="lexicographic YOLO file_name", seeds=[sim.DATALOADER_GEN_SEED, sim.BASE_RNG_SEED, sim.CROP_RNG_SEED],
        K=8, tiny_thr=4.0, scale=0.5, translate=0.1, parity_events_per_method=check_n,
        agreement=disagreement(different, raw_tiny, visible), strategies=results,
        visdrone=dict(source=pool.name, agreement=vis["agreement"],
            tvd_tiny_all_pp=tvd(tiny["class_surv_shares_pct"], all8["class_surv_shares_pct"]),
            tiny_to_all_le4=tiny["s2_bins"]["le4"]["count"]/all8["s2_bins"]["le4"]["count"]),
        elapsed_s=time.perf_counter()-start)


def boundary_check(images, rows, primary, pool):
    exact = [640*min(w, h)/max(images[i]["width"], images[i]["height"])
             for i, boxes in rows.items() for _, x, y, w, h in boxes]
    check = simulate(images, rows, pool, training_ref=True)
    for k in ORDER[:-1]:
        assert primary["strategies"][k]["s2_bins"]["le4"]["count"] == check["strategies"][k]["s2_bins"]["le4"]["count"]
    tiny = check["strategies"]["M2-Tiny8"]
    return dict(unique_coco_le4=sum(x <= 4 for x in exact), exactly_4=exact.count(4.0),
                simulator_le4=primary["ref_le4"], training_float32_le4=check["ref_le4"],
                all8_tiny8_different_pct=check["agreement"]["全部"]["different_pct"],
                tiny8_le4=tiny["s2_bins"]["le4"]["count"], tiny8_le4_share_pct=tiny["s2_bins"]["le4"]["share_pct"],
                tiny8_survival_pct=tiny["s1_bins"]["le4"]["survival_rate_pct"],
                tiny8_empty_pct=tiny["boxes_per_img"]["empty_pct"], tiny8_tvd_vs_c_pp=tiny["tvd_pp"]["C"])



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True, help="VisDrone m2_all8_sim_report.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(args.archive)
    with ZipFile(args.archive) as z:
        images, rows, _ = load_split(z, "train")
    report["simulation"] = simulate(images, rows, args.pool)
    report["boundary_check"] = boundary_check(images, rows, report["simulation"], args.pool)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
