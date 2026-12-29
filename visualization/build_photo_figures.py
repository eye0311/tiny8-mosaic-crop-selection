"""Replay the training example and redraw selected validation crops, optionally reranking validation windows."""
import hashlib
import io
import json
import random
import math
import re
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import build_figures as plots
    from .manifest import digest, parser, publish
else:
    import build_figures as plots
    from manifest import digest, parser, publish

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
E, FROC, T1, TINY = plots.E, plots.FROC, plots.T1, plots.TINY
TAU, K, SIZE, HP = plots.TAU, plots.K, plots.SIZE, plots.HP
TINY_GT, TINY_BIN = plots.TINY_GT, plots.TINY_BIN
check, signature = plots.check, plots.signature
EXAMPLES = Path(__file__).resolve().parents[1] / "evidence" / "qualitative_examples.json"
EXPORTS = {
    "C": ("stage2_abc_mechanism_20261219", "stage2_C_s0", "stage2_C_orig960_s0"),
    "Full960": ("stage4_full960_20261220", "stage4_full960_b4_s0", "stage4_full960_b4_s0"),
    "All8": ("stage3_m2_all8_20261220", "stage3_M2_All8_s0", "stage3_M2_All8_s0"),
    "Tiny8": ("stage3_m2_tinycrop_20261220", "stage3_M2_Tiny8_s0", "stage3_M2_Tiny8_s0"),
}
# Outcome-selected val examples from the read-only review. Coordinates are original pixels.
SCENES = (
    ("0000295_02900_d_0000034", (400, 0, 800, 400), (23, 7, 11, 5, 1),
     "7602ae661a63950f9d8593f9cb2eab08617671c2749c2caf8de8d40351354d6c"),
    ("0000001_05999_d_0000011", (900, 0, 1300, 400), (14, 10, 6, 0, 4),
     "26cad57325bfedce8cf0ab69fa05992e2089d60e34f768d524c9cd2f4948ffd2"),
)


def match(pred, gt, classes):
    boxes = np.array([p["xyxy"] for p in pred], float).reshape(-1, 4)
    inter = np.maximum(np.minimum(boxes[:, None, 2:], gt[:, 2:]) -
                       np.maximum(boxes[:, None, :2], gt[:, :2]), 0).prod(2)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(1)[:, None] + (gt[:, 2:] - gt[:, :2]).prod(1) - inter
    iou = inter / (union + 1e-9)
    unused = np.ones(len(gt), bool)
    hits, fps = {}, []
    for i, p in enumerate(pred):
        possible = np.flatnonzero(unused & (classes == p["cls"]) & (iou[i] >= FROC["iou"]))
        if len(possible):
            j = int(possible[iou[i, possible].argmax()])
            unused[j] = False
            hits[j] = dict(box=p["xyxy"], score=p["score"], iou=float(iou[i, j]), rank=i+1)
        else:
            fps.append(dict(box=p["xyxy"], score=p["score"], rank=i+1, cls=p["cls_name"]))
    return hits, fps


def validation(predictions_dir):
    records, audit = {}, {}
    for name, (folder, tag, model) in EXPORTS.items():
        reference = E["s4_val"]["froc"][model]["1.0"]
        threshold = reference["thr"]
        source = predictions_dir / (name + ".jsonl")
        digest = hashlib.sha256()
        counts = np.zeros(6, int)
        seen = set()
        with source.open("rb") as f:
            for line in f:
                digest.update(line)
                row = json.loads(line)
                key = row["image_id"]
                check(re.fullmatch(r"[0-9_]+d_[0-9]+", key) and row["file_name"] == key + ".jpg"
                      and key not in seen, "Image identity")
                seen.add(key)
                w, h = row["ori_width"], row["ori_height"]
                exported = np.array([item["xyxy"] for item in row["gt"]], float)
                # VisDrone annotations have integer edges. Remove only GT serialization jitter.
                gt = np.rint(exported)
                check(np.max(abs(gt - exported)) < .02, key + " GT edges")
                classes = np.array([item["cls"] for item in row["gt"]])
                sizes = (gt[:, 2:] - gt[:, :2]).min(axis=1) * SIZE / max(w, h)
                if name == "C":
                    records[key] = dict(gt=gt, classes=classes, sizes=sizes, w=w, h=h,
                                        labels=[item["cls_name"] for item in row["gt"]])
                data = records[key]
                check(np.array_equal(data["gt"], gt) and np.array_equal(data["classes"], classes)
                      and (w, h) == (data["w"], data["h"]), key + " GT mismatch")
                top = row["predictions"][:FROC["cap"]]
                check(all(x["score"] >= y["score"] for x, y in zip(top, top[1:])), key + " order")
                hits, fps = match([p for p in top if p["score"] >= threshold], gt, classes)
                data[name] = (hits, fps)
                counts += (1, len(gt), sum(sizes <= TAU), len(fps), len(hits), sum(sizes[list(hits)] <= TAU))
        expected = [T1["val"]["images"], T1["val"]["gt"], TINY_GT, reference["fp"],
                    reference["tps"]["All"], reference["tps"][TINY_BIN]]
        print(name, counts.tolist(), flush=True)
        check(counts[:3].tolist() == expected[:3], f"{name}: {counts} vs {expected}")
        audit[name] = dict(threshold=threshold, fp=int(counts[3]), tp=int(counts[4]),
                           tiny_tp=int(counts[5]), jsonl_sha256=digest.hexdigest())
    return records, audit


def geometry(dataset):
    """Standalone training replay with the frozen CPU permutation and one local worker seed."""
    import torch
    torch.set_num_threads(1)
    paths = sorted((dataset / "images/train").glob("*.jpg"))
    replay = E["s3_sim"]["protocol"]
    buffer_limit = E["s2_diag"]["part1b"]["replay_protocol"]["max_buffer_length"]
    load = TINY["load_imgsz"]
    canvas_size = 2 * SIZE
    scale_range, shift = HP["scale"], HP["translate"]
    check(len(paths) == replay["n_train_images"] == replay["n_mosaic_samples"], "Training image inventory")
    seed, worker = replay["base_rng_seed"], 0
    perm_seed = replay["dataloader_gen_seed"]
    order = torch.randperm(len(paths), generator=torch.Generator(device="cpu").manual_seed(perm_seed),
                           device="cpu").tolist()
    meta, buffer = {}, []
    global_rng = random.Random(seed)
    worker_rng = random.Random(worker ^ 0x5A3C9E17)
    best = None
    for sample, primary in enumerate(order):
        if primary not in buffer:
            buffer.append(primary)
            if len(buffer) >= buffer_limit:
                buffer.pop(0)
        u = global_rng.uniform
        u(0, 1)
        indices = [primary] + global_rng.choices(buffer, k=3)
        yc, xc = int(u(SIZE/2, 1.5*SIZE)), int(u(SIZE/2, 1.5*SIZE))
        for _ in range(3):
            u(0, 0)
        scale = u(1-scale_range, 1+scale_range)
        u(0, 0)
        u(0, 0)
        shifts = [(SIZE*u(.5-shift, .5+shift), SIZE*u(.5-shift, .5+shift))]
        lo, hi = SIZE*(1-scale), SIZE*scale
        if lo > hi:
            lo = hi = SIZE/2
        shifts.extend((worker_rng.uniform(lo, hi), worker_rng.uniform(lo, hi)) for _ in range(K-1))
        worker_rng.randint(0, K-1)
        for _ in range(5):
            global_rng.random()
        if len(set(indices)) != 4:
            continue
        boxes, sizes, slots = [], [], []
        for q, index in enumerate(indices):
            if index not in meta:
                with Image.open(paths[index]) as img:
                    w0, h0 = img.size
                ratio = load/max(w0, h0)
                w, h = [min(math.ceil(n*ratio), load) for n in (w0, h0)]
                raw = (dataset / "labels/train" / (paths[index].stem + ".txt")).read_bytes()
                labels = np.fromstring(raw.decode("ascii"), sep=" ", dtype=np.float32).reshape(-1, 5)
                center, wh = labels[:, 1:3], labels[:, 3:]
                xyxy = np.column_stack([center-wh/2, center+wh/2])
                xyxy *= [w, h, w, h]
                ref = (wh.astype(float)*[w0, h0]).min(1) * (SIZE/max(w0, h0))
                meta[index] = (w, h, xyxy, ref.astype(np.float32), digest(raw))
            w, h, xyxy, ref, _ = meta[index]
            dx, dy = xc - w*(q % 2 == 0), yc - h*(q < 2)
            slots.append((dx, dy, w, h))
            boxes.append(xyxy + np.array([dx, dy, dx, dy], np.float32))
            sizes.append(ref)
        stitched = np.concatenate(boxes).clip(0, canvas_size)
        valid = (stitched[:, 2:] > stitched[:, :2]).all(1)
        b = stitched[valid]
        tiny = np.concatenate(sizes)[valid] <= TAU
        a = np.float32(scale)
        xy = np.array(shifts, np.float32)
        base = b*a - np.float32(SIZE)*a
        candidates = (base[None] + np.tile(xy, 2)[:, None]).clip(0, SIZE)
        w2, h2 = (candidates[:, :, 2:] - candidates[:, :, :2]).transpose(2, 0, 1)
        eps = np.float32(1e-16)
        area = ((b[:, 2:] - b[:, :2])*a).prod(1)
        keep = ((w2 > 2) & (h2 > 2) & (w2*h2/(area+eps) > .10)
                & (np.maximum(w2/(h2+eps), h2/(w2+eps)) < 100))
        all_scores = keep.sum(1)
        tiny_scores = keep[:, tiny].sum(1)
        picks = [0, int(all_scores.argmax()), int(tiny_scores.argmax())]
        if len(set(picks)) < 3:
            continue
        # Require readable, spatially distinct windows with no outside padding.
        origins = SIZE - xy.astype(float)/a
        side = SIZE/float(a)
        corners = origins[picks]
        if (corners < 0).any() or (corners + side > canvas_size).any():
            continue
        overlap = max(float(np.maximum(0, side-abs(corners[i]-corners[j])).prod()/side**2)
                      for i, j in ((0, 1), (0, 2), (1, 2)))
        if overlap > .45:
            continue
        gain = int(tiny_scores[picks[2]] - max(tiny_scores[picks[0]], tiny_scores[picks[1]]))
        rank = (gain, int(all_scores[picks[1]] - all_scores[picks[2]]), -sample)
        if best is None or rank > best[0]:
            info = dict(sample_zero_based=sample, image_indices_zero_based=indices, center_xy=[xc, yc],
                        scale=scale, windows=picks, shifts=shifts, origins=corners.tolist(), side=side,
                        counts_all=all_scores.tolist(), counts_tiny=tiny_scores.tolist(), overlap_max=overlap,
                        slots=slots, seed=seed, worker_seed=worker, permutation_seed=perm_seed,
                        selected_gain=gain, stitched=len(b), stitched_tiny=int(tiny.sum()))
            best = rank, info, b, tiny, keep[picks]
    _, info, boxes, tiny, masks = best
    check(info["selected_gain"] > 0, "Insufficient crop contrast")
    info["sources"] = []
    canvas = np.full((canvas_size, canvas_size, 3), 114, np.uint8)
    for idx, (x, y, w, h) in zip(info["image_indices_zero_based"], info["slots"]):
        path = paths[idx]
        raw = path.read_bytes()
        info["sources"].append(dict(image=path.stem, image_sha256=digest(raw),
                                    label_sha256=meta[idx][4]))
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        tile = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(canvas_size, x+w), min(canvas_size, y+h)
        canvas[y0:y1, x0:x1] = tile[y0-y:y1-y, x0-x:x1-x]
    crops = []
    for k, mask in zip(info["windows"], masks):
        scale = info["scale"]
        a = np.float32(scale)
        tx, ty = np.array(info["shifts"][k], np.float32) - a*np.float32(SIZE)
        matrix = np.array([[a, 0, tx], [0, a, ty]], np.float32)
        crop = cv2.warpAffine(canvas, matrix, (SIZE, SIZE), borderValue=(114, 114, 114))
        # Verify scoring against the composite transform and final training filter.
        final = (boxes*a + np.tile([tx, ty], 2)).clip(0, SIZE)
        w, h = (final[:, 2:] - final[:, :2]).T
        old = boxes*a
        area = (old[:, 2:] - old[:, :2]).prod(1)
        valid = ((w > 2) & (h > 2) & (w*h/(area+1e-16) > .10)
                 & (np.maximum(w/(h+1e-16), h/(w+1e-16)) < 100))
        check(np.array_equal(valid, mask), "Shift scoring and final filter disagree")
        crops.append((crop[:, :, ::-1], final[valid & tiny]))
    info["search"] = (f"All {len(paths)} standalone training replay samples. Four distinct images and three distinct "
                      "windows inside the canvas, pairwise intersection at most 45% of a window. Maximize "
                      "Tiny8 tiny gain over the better control, then All8 total gain over Tiny8, then earliest sample.")
    return canvas[:, :, ::-1], crops, info


def rank_windows(records):
    """Reproduce the original 400 px grid and rank losses before visual selection."""
    def grid(n):
        return sorted(set(range(0, n-399, 100)) | {n-400})

    pool = 0
    ranked = []
    for key, r in records.items():
        ids = np.flatnonzero(r["sizes"] <= TAU)
        if len(ids) < 8:
            continue
        boxes = r["gt"][ids]
        diff = np.array([int(i in r["Tiny8"][0]) - int(i in r["C"][0]) for i in ids])
        for y in grid(r["h"]):
            for x in grid(r["w"]):
                b = boxes - [x, y, x, y]
                inside = (b >= 0).all(1) & (b <= 400).all(1)
                n = int(inside.sum())
                if not 8 <= n <= 24:
                    continue
                pool += 1
                delta = int(diff[inside].sum())
                changed = b[inside & (diff != 0)]
                if not delta or changed.min() < 16 or changed.max() > 384:
                    continue
                if any((np.minimum(i[2:], j[2:]) > np.maximum(i[:2], j[:2])).all()
                       for i, j in combinations(changed, 2)):
                    continue
                ranked.append((delta, -len(changed), -n, key, y, x))
    ranked.sort()
    top = [dict(rank=i+1, image=k, xyxy=[x,y,x+400,y+400], delta=d, changed=-c, n=-n)
           for i, (d,c,n,k,y,x) in enumerate(ranked) if d == ranked[0][0] and d < 0]
    return dict(pool=pool, eligible=len(ranked), loss_count=sum(t[0]<0 for t in ranked),
                filter="400 px, stride 100 plus final edge. 8-24 fully contained tiny GT. Nonzero delta. "
                       "Discordant GT at least 16 px inside, no mutual positive-area overlap.",
                order="Ascending Tiny8 minus C, then descending discordant and tiny counts, image ID, y, x.",
                ranked_windows=[dict(image=k, xyxy=[x,y,x+400,y+400], delta=d, changed=-c, n=-n)
                                for d,c,n,k,y,x in ranked], top_loss_windows=top, paper_selected_rank=8,
                paper_choice="Post hoc visual choice among tied -4 windows. Rank 1 was the excluded market. "
                       "Ranks 2-7 share one road image with a borderline exact 0.5 IoU before epsilon. "
                       "Rank 8 has distinct pedestrians in a paved plaza and no such tie.")


def val_scenes(records, dataset):
    scenes = []
    for key, rect, expected, checksum in SCENES:
        data = records[key]
        raw = (dataset / "images/val" / (key + ".jpg")).read_bytes()
        check(digest(raw) == checksum, key)
        image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        check(image.shape[:2] == (data["h"], data["w"]), "Validation image geometry")
        x, y, right, bottom = rect
        boxes = data["gt"] - [x, y, x, y]
        # Membership is decided after matching the full image, never on the crops.
        inside = (boxes >= 0).all(1) & (boxes <= [right-x, bottom-y]*2).all(1)
        ids = np.flatnonzero(inside & (data["sizes"] <= TAU)).tolist()
        c, t = [set(ids).intersection(data[m][0]) for m in ("C", "Tiny8")]
        counts = len(ids), len(c), len(t), len(t-c), len(c-t)
        check(counts == expected and right-x == bottom-y == 400, "ROI counts or dimensions")
        detail = dict(image=key, sha256=checksum, roi_xyxy=rect, n=len(ids), C=len(c), Tiny8=len(t),
                      delta=len(t)-len(c), gained=sorted(t-c), lost=sorted(c-t),
                      targets=[dict(id=i, cls=data["labels"][i], xyxy=boxes[i].astype(int).tolist(),
                                    C=i in c, Tiny8=i in t) for i in ids])
        h, w = image.shape[:2]
        side = min(h, w)
        left = min(max(0, (x+right-side)//2), w-side)
        top = min(max(0, (y+bottom-side)//2), h-side)
        detail["context_xyxy"] = [left, top, left+side, top+side]
        if key == SCENES[0][0]:
            check(all(data["labels"][i] == "car" for i in c ^ t), "Changed car labels")
        else:
            check(sorted(c-t) == [1, 3, 4, 105], "Plaza GT indices")
            # One actual unmatched prediction illustrates localization error, not all losses.
            gt = data["gt"][4]
            pred = next(f for f in data["Tiny8"][1] if f["rank"] == 88)
            box = np.asarray(pred["box"])
            inter = np.maximum(0, np.minimum(gt[2:], box[2:]) - np.maximum(gt[:2], box[:2])).prod()
            union = (gt[2:]-gt[:2]).prod() + (box[2:]-box[:2]).prod() - inter
            iou = float(inter / (union + 1e-9))
            hit = data["C"][0][4]
            check(pred["cls"] == data["labels"][4] and .45 < iou < .5 < hit["iou"], "Plaza GT 4")
            detail["example"] = dict(gt_index=4, C=hit, Tiny8=dict(pred, iou=iou))
        scenes.append((image, detail))
    return scenes



def selected_scenes(dataset, cases):
    scenes = []
    for detail, (key, rect, expected, checksum) in zip(cases, SCENES, strict=True):
        raw = (dataset / "images/val" / (key + ".jpg")).read_bytes()
        check(detail["image"] == key and digest(raw) == checksum == detail["sha256"], key)
        check(tuple(detail["roi_xyxy"]) == rect, "ROI")
        ids = {item["id"] for item in detail["targets"]}
        c, t = [{b["id"] for b in detail["targets"] if b[m]} for m in ("C", "Tiny8")]
        check((len(ids), len(c), len(t), len(t-c), len(c-t)) == expected, "Target outcomes")
        check((detail["n"], detail["C"], detail["Tiny8"]) == expected[:3], "ROI labels")
        scenes.append((np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")), detail))
    return scenes


def build(dataset, folder, predictions_dir):
    examples = json.loads(EXAMPLES.read_bytes())
    canvas, crops, info = geometry(dataset)
    check(signature(info) == "9523647f85f56cfddf22b6e0d6c9f0c07991c87972d8774d17b2fd8cb5f47a62",
          "Training example or input fingerprints changed")
    check(canvas.shape == (1280, 1280, 3) and info["windows"] == [0, 4, 2]
          and [info["counts_all"][k] for k in info["windows"]] == [5, 80, 38]
          and [info["counts_tiny"][k] for k in info["windows"]] == [0, 0, 27], "Mosaic windows")
    for k, (pixels, boxes) in zip(info["windows"], crops):
        check(pixels.shape == (640, 640, 3) and len(boxes) == info["counts_tiny"][k], "Crop GT")
    check(signature(info) == signature(examples["F2"]), "Training metadata")
    cases = examples["F7"]
    scenes = selected_scenes(dataset, cases["scenes"])
    if predictions_dir:
        records, audit = validation(predictions_dir)
        ranking = rank_windows(records)
        ranking["validation"] = audit
        ranking["matched_archived_exports"] = audit == cases["validation"]
        if ranking["matched_archived_exports"]:
            check(signature([d for _, d in val_scenes(records, dataset)]) == signature(cases["scenes"]),
                  "Recomputed reference outcomes")
            check(ranking["pool"] == 1740 and ranking["eligible"] == 815
                  and ranking["top_loss_windows"] == cases["selection"]["top_loss_windows"], "Ranking")
        publish(folder, {"validation_ranking.json": json.dumps(ranking, indent=2, allow_nan=False).encode()})

    def draw_mosaic():
        result = plots.method(canvas, crops, info)
        titles = [ax.texts[0].get_text() for ax in result[0].axes[-3:]]
        check(titles == ["C (W0)", "All8 (W4)", "Tiny8 (W2)"], "Crop titles")
        return result, {"training": info}

    def draw_scenes():
        result = plots.qualitative(scenes)
        titles = [ax.texts[0].get_text() for ax in result[0].axes[1:]]
        check(titles == ["Context", "C · 7/23", "Tiny8 · 11/23 (+4)",
                         "Context", "C · 10/14", "Tiny8 · 6/14 (−4)"], "Validation titles")
        return result, cases

    plots.export([(plots.F2, draw_mosaic, 4), (plots.F7, draw_scenes, 6)], folder, "photo_audit.json")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--visdrone-root", type=Path, required=True)
    cli.add_argument("--predictions-dir", type=Path, help="Four validation exports named C, Tiny8, All8 and Full960 with .jsonl extensions")
    args = cli.parse_args()
    build(args.visdrone_root, args.out, args.predictions_dir)
