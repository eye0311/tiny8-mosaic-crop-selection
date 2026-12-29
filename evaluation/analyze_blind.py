"""Analyze one complete set of 46 exports on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import yaml

from .bootstrap import paired, contrast
from .fixed_fp import BINS, operating_points
from .native_ap import load_jsonl, native, CLASS_NAMES
from .official_igr import official, outside, region_tiles
from .size_ap import setup, size_ap

PLAN = Path(__file__).with_name("protocol.json")
MISSING = "UNAVAILABLE_NO_RAW_IGR"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def preflight(plan, root, independent):
    # No dataset configuration, exports or dataset probes on this route.
    rows = plan["weights"]
    require(len(rows) == len({r["run"] for r in rows}) == 23, "Expected 23 distinct runs")
    for r in rows:
        run = r["run"]
        require(re.fullmatch(r"stage[234]_[A-Za-z0-9_]+_s[01]", run), "Invalid run ID")
        weight = f"runs/detect/{run}/weights/last.pt"
        require(r["weight"] == weight, f"Invalid path: {run}")
        actual = sha(root / weight)
        if independent:
            r["sha256"] = actual
        else:
            require(actual == r["sha256"], f"Weight mismatch: {run}")
    print("Verified 23 distinct runs", flush=True)


def records(folder, item, size, images, plan, root, data):
    tag = f"{item['run']}_last_{size}"
    base = folder / tag
    meta = read(base / f"{tag}_metrics.json")
    n = len(images)
    require(meta["tag"] == tag and Path(meta["data"]).resolve() == data.resolve() and
            Path(meta["weights"]).resolve() == (root / item["weight"]).resolve()
            and meta["weights_sha256"] == item["sha256"],
            f"Wrong export identity: {tag}")
    protocol = dict(plan["export"], imgsz=size)
    require(protocol.items() <= meta["protocol"].items() and meta["runtime"]["device"] == "cuda:0"
            and not meta["runtime"]["nms_time_limit_exceeded"], f"Protocol mismatch: {tag}")
    inv = read(base / f"{tag}_image_inventory.json")
    rec = load_jsonl(base / f"{tag}_per_image.jsonl")
    require(meta["n_images_seen"] == meta["n_image_records"] == len(inv) == n
            and set(images) == set(rec) == {v["image_id"] for v in inv}, f"Image set: {tag}")
    require(len({v["image_id"] for v in inv}) == n, f"Duplicate inventory IDs: {tag}")
    for v in inv:
        k = v["image_id"]
        r = rec[k]
        pred = r["predictions"]
        require(Path(r["im_file"]) == images[k] and len(pred) == r["n_pred"] == v["n_pred"] <= 1000
                and len(r["gt"]) == r["n_gt"] == v["n_gt"] and v["gt_cls"] == [a["cls"] for a in r["gt"]],
                f"Inventory mismatch: {tag}/{k}")
        scores = [p["score"] for p in pred]
        require(scores == sorted(scores, reverse=True) and
                all(p["cls"] in CLASS_NAMES and 0 <= p["score"] <= 1 and len(p["xyxy"]) == 4
                    and np.isfinite(p["xyxy"]).all() for p in pred), f"Invalid predictions: {tag}/{k}")
    for field in ("gt", "pred"):
        require(sum(r["n_" + field] for r in rec.values()) == meta[f"n_{field}_boxes_total"], tag)
    return rec


def exported_gt(r):
    boxes = np.array([v["xyxy"] for v in r["gt"]], float).reshape(-1, 4)
    classes = np.array([v["cls"] for v in r["gt"]], int)
    return boxes, classes


def raw_rows(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.strip().rstrip(", \t").split(",")
        require(len(fields) == 8, f"{path}:{i} expected eight columns")
        rows.append([float(v) for v in fields])
    data = np.asarray(rows, float).reshape(-1, 8)
    require(np.isfinite(data).all(), f"Non-finite annotation: {path}")
    return data


def clean_gt(boxes, classes, counts):
    # Clip before this step. Exact duplicate keys include the class. Keep first-occurrence order.
    require(np.isfinite(boxes).all() and np.isin(classes, np.arange(10)).all(), "Invalid GT")
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    counts["degenerate"] += int((~valid).sum())
    boxes, classes = boxes[valid], classes[valid]
    _, first = np.unique(np.column_stack((classes, boxes)), axis=0, return_index=True)
    counts["duplicates"] += len(boxes) - len(first)
    first.sort()
    return boxes[first], classes[first]


def ground_truth(rec, raw):
    # Stage 1 and Wave 2 use a flattened, image-sorted GT. Never call their val-only GT loader.
    ids = sorted(rec)
    gt, ann = {}, {}
    cleanup = dict(degenerate=0, duplicates=0)
    totals = np.zeros(10, int)
    multiplicity = np.zeros(10, int)
    has_raw = raw.is_dir()
    if has_raw:
        require({p.stem for p in raw.glob("*.txt")} == set(ids), "Incomplete raw annotation inventory")
    for k in ids:
        r = rec[k]
        w, h = r["ori_width"], r["ori_height"]
        if has_raw:
            path = raw / (k + ".txt")
            a = raw_rows(path)
            require(np.isin(a[:, 4], [0, 1]).all()
                    and np.isin(a[:, 5], np.arange(12)).all(), f"Invalid official annotations: {k}")
            tiles = region_tiles(a[a[:, 5] == 0, :4], w, h)
            objects = a[(a[:, 5] >= 1) & (a[:, 5] <= 10)]
            valid = objects[objects[:, 4] > 0]
            boxes = valid[:, :4].copy()
            boxes[:, 2:] += boxes[:, :2]
            boxes = np.clip(boxes, 0, [w, h, w, h])
            classes = valid[:, 5].astype(int) - 1
            keep = objects[outside(objects[:, :4], tiles)]
            cats = keep[:, 5].astype(int) - 1
            ignored = keep[:, 4] == 0
            ann[k] = (tiles, keep[:, :4], cats, ignored)
            totals += np.bincount(cats[~ignored], minlength=10)
            multiplicity[np.unique(cats)] += 1
        else:
            # Remove YOLO normalization round-off at integer-pixel size boundaries.
            boxes, classes = exported_gt(r)
            boxes = np.rint(boxes)
        boxes, classes = clean_gt(boxes, classes, cleanup)
        wh = boxes[:, 2:] - boxes[:, :2]
        gt[k] = dict(width=w, height=h, boxes=boxes, classes=classes, size=wh.min(1)*640/max(w, h))
    n = np.array([len(gt[k]["boxes"]) for k in ids])
    require(n.sum() > 0, "No ground truth. Do not publish empty metrics.")
    cleanup["empty_images"] = int((n == 0).sum())
    g = SimpleNamespace(gt=gt, ids=ids, n=int(n.sum()), cleanup=cleanup, offs=np.r_[0, n.cumsum()[:-1]],
                        size=np.concatenate([gt[k]["size"] for k in ids]), img=np.repeat(np.arange(len(ids)), n),
                        scale=np.array([640/max(gt[k]["width"], gt[k]["height"]) for k in ids]))
    inventory = dict(status="AVAILABLE" if has_raw else MISSING)
    if has_raw:
        require((totals > 0).all(), "Official macro10 requires all ten classes")
        inventory.update(gt_by_class=totals.tolist(), evalClass_multiplicity=multiplicity.tolist())
    return g, ann, inventory


def check_gt(rec, g):
    counts = dict(degenerate=0, duplicates=0)
    max_err = 0.0
    for k in g.ids:
        x, r = g.gt[k], rec[k]
        b, c = clean_gt(*exported_gt(r), counts)
        (rh, rw), (px, py) = r["ratio_pad"]
        require(np.isfinite([rh, rw, px, py]).all() and rh > 0 and rw > 0
                and px >= 0 and py >= 0 and abs(rw/rh - 1) <= .01, f"Invalid ratio_pad: {k}")
        # load_image scales by (rw,rh). scale_boxes removes padding and divides both axes by rh.
        scale = np.array([rw/rh, 1., rw/rh, 1.])
        projected = np.clip(x["boxes"] * scale, 0, [x["width"], x["height"]] * 2)
        # Sort on original integer keys only. Compare unrounded coordinates in export space.
        src = np.lexsort((*np.rint(x["boxes"]).T, x["classes"]))
        dst = np.lexsort((*np.rint(b / scale).T, c))
        require((x["width"], x["height"]) == (r["ori_width"], r["ori_height"])
                and np.array_equal(x["classes"][src], c[dst]), f"GT or geometry differs: {k}")
        err = float(np.abs(projected[src] - b[dst]).max(initial=0.))
        require(err <= .02, f"GT residual {err} px: {k}")
        max_err = max(max_err, err)
    return counts, max_err


def analyze(plan, images, raw, exports, root, data):
    require(len(images) > 0, "No input images")
    seed, draws = plan["bootstrap"]["seed"], plan["bootstrap"]["draws"]
    rng = np.random.default_rng(seed)
    n = len(images)
    weights = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)])
    models, anchors, ci = {}, {}, {}
    max_residual = 0.0
    g = None
    for group, comparisons in plan["contrasts"].items():
        rows, boot = {}, {}
        counts = None
        for item in plan["weights"]:
            if item["group"] != group:
                continue
            method = item["method"]
            print("CPU", group, method, flush=True)
            row, cache = {}, {}
            for size in (640, 960):
                rec = records(exports, item, size, images, plan, root, data)
                if g is None:
                    g, ann, inventory = ground_truth(rec, raw)
                    masks = setup(g)
                    require(tuple(masks) == BINS, "FROC column order")
                removed, residual = check_gt(rec, g)
                max_residual = max(max_residual, residual)
                ap_native, cache[size] = native(rec, g)
                ap_official = official(rec, ann, inventory) if ann else {"status": MISSING}
                row[str(size)] = dict(native=ap_native, official=ap_official, coco=size_ap(rec),
                                      export_cleanup=removed)
                if size == 640:
                    del rec
            baseline = method == "A"
            ops, ec, observed = operating_points(rec, g, masks, anchors.get(group), baseline)
            del rec
            if baseline:
                counts = observed
                anchors[group] = int(counts.sum())
            row.update(ops)
            boot[method] = paired(ec, cache, g, masks, weights, counts, baseline)
            rows[method] = row
            del cache, ec
        models[group] = rows
        ci[group] = {a+"-"+b: contrast(rows[a], rows[b], boot[a], boot[b]) for a, b in comparisons}
    addendum = dict(
        original_script="analyze_testdev_blind.py",
        original_sha256='5ecf28006e1ccbe7422fe98e765df43379e05c863dc3113543c1995fcd11e182',
        r1_sha256='02d3842723a426c0988c4faca5dc4fcff2899edf1c08c67b9c97519ed418bea4',
        failure="原版在 46 份导出完成后，check_gt 对 9999938_00000_d_0000001 直接比较原始坐标与导出坐标而中止。",
        correction="图像等比缩放后整数取整使 rw 与 rh 略异。scale_boxes 去掉 padding 后两轴均除以 rh。"
                   "仅校验时将原始框映射到 (clip(x·rw/rh,0,W), clip(y,0,H))，按类与坐标对齐。"
                   "评测仍用原始 GT 和未改动的导出预测。仅继续首次盲测的 CPU 分析，未重跑推理。",
        unchanged="0 权重、0 导出、0 阈值、0 指标变更。配对抽样种子、次数、比较和表格逻辑均保持冻结。",
        atol_px=.02, max_gt_residual_px=max_residual)
    return dict(technical_addendum=addendum, n_images=n, n_gt=g.n, native_gt_cleanup=g.cleanup, gt_source="raw" if ann else "exported_YOLO_GT",
                official_inventory=inventory, anchors=anchors, models=models, ci95=ci,
                bootstrap=plan["bootstrap"], protocol_sha256=sha(PLAN), disclosure=plan["disclosure"])


def table(lines, title, head, rows):
    lines.extend(["", "## "+title, "", "|"+"|".join(head)+"|", "|"+"---|"*len(head)])
    for row in rows:
        assert len(row) == len(head)
        lines.append("|"+"|".join(f"{v:.5f}" if isinstance(v,float) else str(v) for v in row)+"|")


def render(out):
    rows = [(group+"/"+method, r) for group, block in out["models"].items() for method, r in block.items()]
    clean = out["native_gt_cleanup"]
    note = out["technical_addendum"]
    lines = ["# VisDrone test-dev · 复现分析", "",
             "权重来源检查 " + out["weight_check"], "", "## technical_addendum · 首次盲测 CPU 技术更正", "",
             note["failure"], note["correction"], note["unchanged"],
             f"46 份导出 max_gt_residual_px = {note['max_gt_residual_px']}，原容差 {note['atol_px']} px。",
             f"原版 {note['original_script']} SHA-256 {note['original_sha256']}",
             f"analyze_testdev_blind_r1.py SHA-256 {note['r1_sha256']}", "",
             "## 冻结评测", "",
             f"共 {out['n_images']} 图，{out['n_gt']} 个 GT。来源 {out['gt_source']}。",
             f"原生 GT 先过滤退化框 {clean['degenerate']} 条，再去重 {clean['duplicates']} 条，"
             f"空 GT 图 {clean['empty_images']} 张。官方分支独立使用原始标注。",
             f"官方复算状态 {out['official_inventory']['status']}。原生 top300，官方复算去忽略区后 top500。",
             "AP、召回单位 %，差值 pp。分档采用 640 参考短边。ECE 包含误报，score ≥ 0.1。",
             "按图配对重采样，逐点百分位区间，未校正多重比较，不覆盖训练种子方差。",
             "协议 SHA-256 " + out["protocol_sha256"], "", *out["disclosure"]]
    changes = [[k,z,v["degenerate"],v["duplicates"]] for k,r in rows for z in ("960","640")
               for v in [r[z]["export_cleanup"]] if any(v.values())]
    if changes:
        table(lines, "导出 GT 对齐时过滤的条数（按文件单列，不与原生 GT 重复相加）",
              ["组别/方法","尺度","退化框","重复框"], changes)
    table(lines, "A@960@0.25", ["组别","FP 数"], list(out["anchors"].items()))
    table(lines, "原生 AP", ["组别/方法","AP960","AP50@960","AP640","AP50@640"],
          [[k,*[r[z]["native"][m] for z in ("960","640") for m in ("map5095","map50")]] for k,r in rows])
    if out["official_inventory"]["status"] == "AVAILABLE":
        table(lines, "官方 Python 复算", ["组别/方法","尺度","evalClass AP","AP50","AP75","十类等权 AP"],
              [[k,z,*[r[z]["official"][m] for m in ("AP","AP50","AP75","macro10_AP")]]
               for k,r in rows for z in ("960","640")])
    table(lines, "COCOeval", ["组别/方法","尺度","短边","AP50","AP"],
          [[k,z,b,*v] for k,r in rows for z in ("960","640") for b,v in r[z]["coco"].items()])
    table(lines, "960 固定误检召回", ["组别/方法","预算","FP","阈值",*BINS],
          [[k,f+suffix,int(p["fp"]),p["thr"],*[p["recalls"][b] for b in BINS]]
           for k,r in rows for name,suffix in (("froc","×"),("fppi"," FP/图")) for f,p in r[name].items()])
    table(lines, "960 ECE · 描述值", ["组别/方法","全部","tiny_pred ≤4"],
          [[k,r["all_pred"]["ece"],r["tiny_pred"]["ece"]] for k,r in rows])
    table(lines, "配对差值与 95% CI", ["组别","比较","指标","差","下界","上界"],
          [[group,pair,k,v["delta_pp"],v["low"],v["high"]] for group,c in out["ci95"].items()
           for pair,values in c.items() for k,v in values.items()])
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, required=True, help="Parent of runs/detect")
    parser.add_argument("--independent-weights", action="store_true",
                        help="Bind exports to your own checkpoints instead of the archived hashes")
    parser.add_argument("--preflight-weights", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = read(PLAN)
    preflight(plan, args.weights_root, args.independent_weights)
    if args.preflight_weights:
        return
    if not (args.data and args.predictions_dir and args.output_dir):
        parser.error("Analysis requires --data, --predictions-dir and --output-dir")
    tags = {f"{v['run']}_last_{size}" for v in plan["weights"] for size in (960, 640)}
    require({p.name for p in args.predictions_dir.iterdir()} == tags, "Expected exactly 46 export folders")
    cfg = yaml.safe_load(args.data.read_text("utf8"))
    names = cfg["names"]
    require((dict(enumerate(names)) if isinstance(names, list) else names) == CLASS_NAMES, "Class order mismatch")
    root = Path(cfg["path"])
    require(root.is_absolute(), "Set path to the absolute VisDrone dataset root in your local YAML")
    require(cfg['val'].rstrip('/') == 'images/test', 'Expected val: images/test')
    files = sorted((root / cfg["val"]).glob("*.jpg"))
    images = {f.stem: f for f in files}
    require(len(files) == len(images), "Non-unique image IDs")
    raw = root / plan["raw_annotations"]
    if not raw.is_dir():
        require(all((root/"labels/test"/(k+".txt")).is_file() for k in images),
                "No raw annotations and incomplete YOLO GT")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = analyze(plan, images, raw, args.predictions_dir, args.weights_root, args.data)
    out["weight_check"] = "independent" if args.independent_weights else "archived SHA-256"
    out["weight_sha256"] = {item["run"]: item["sha256"] for item in plan["weights"]}
    body = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    for suffix, text in (("json", body+"\n"), ("md", render(out))):
        with (args.output_dir / ("report."+suffix)).open("x", encoding="utf8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
