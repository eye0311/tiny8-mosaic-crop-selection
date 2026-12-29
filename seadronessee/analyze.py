"""CPU analysis of SeaDronesSee-OD v2 last.pt exports."""
import hashlib
import argparse
from unittest.mock import patch
import csv
import io
import json
import os
import sys
import tempfile
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from seadronessee.dataset import NAMES, load_split
from evaluation import native_ap, fixed_fp
from training.recipes import RUNS as RECIPES, options

RUNS = {k:f"stage4_sds_{k}_s0" for k in ("A","B","C","Tiny8")}
import numpy as np
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
FACTORS = (.5, 1., 1.5, 2.)
SEED = 20261219


def resample(n, count=1000):
    rng = np.random.default_rng(SEED)
    return np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(count)])


def anchor_counts(o, n):
    return np.bincount(o["img"][(o["score"] >= .25) & (o["match"] < 0)], minlength=n)


def recall_draws(ec, weights, budgets, den, masks, anchor=False):
    """Aggregate complete score ties, then refit thresholds on each draw."""
    ids, img, ends = ec["match_sorted"], ec["img_sorted"], ec["ends"]
    group = np.searchsorted(ends, np.arange(len(ids)))
    selectors = [ids < 0] + [(ids >= 0) & v[ids] for v in masks.values()]
    subsets = [(group[q], img[q]) for q in selectors]
    fixed = np.count_nonzero(ec["score_sorted"][ends] >= .25)
    draws = []
    for w, b in zip(weights, budgets):
        def cumulative(pair):
            g, i = pair
            return np.bincount(g, weights=w[i], minlength=len(ends)).cumsum()
        cuts = np.searchsorted(cumulative(subsets[0]), b, side="right")
        if anchor:
            cuts[1] = fixed
        draws.append(np.stack([np.r_[0, cumulative(q)][cuts] for q in subsets[1:]], axis=1))
    return 100*np.array(draws)/den[:, None, :]

SIZES = {"≤4":(0,4), "(4,8]":(4,8), "≤8":(0,8), "(8,24]":(8,24), ">24":(24,1e10), "All":(0,1e10)}
PAIRS = {"geom":("B","A"), "detail":("C","B"), "total":("C","A"),
         "Tiny8-C":("Tiny8","C"), "Tiny8-A":("Tiny8","A")}
PROTOCOL = dict(batch=1, half=True, rect=True, conf=.001, iou=.7, max_det=1000,
                device="0", workers=4, augment=False, agnostic_nms=False)



def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_args(key):
    resolved = options(RECIPES[RUNS[key]], DATA, "weights/yolo11s.pt")
    fields = ("epochs", "imgsz", "batch", "nbs", "optimizer", "lr0", "lrf", "momentum",
              "weight_decay", "seed", "deterministic", "patience", "close_mosaic", "workers",
              "cache", "device", "amp", "max_det", "name", "exist_ok")
    return dict(data=str(DATA), **{k:str(resolved[k]) for k in fields})


def configure(args):
    global DATA, EXPORTS, RUN_ROOT, AUDIT, REPORT, ARCHIVE
    DATA = args.data.resolve()
    EXPORTS, RUN_ROOT = args.exports.resolve(), args.runs.resolve()
    AUDIT, ARCHIVE = args.audit.resolve(), args.archive.resolve()
    REPORT = args.report.resolve()


def arguments(parser):
    for name in ("data", "exports", "runs", "audit", "report", "archive"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    configure(args)
    return args


def metadata():
    config = yaml.safe_load(DATA.read_text("utf8"))
    assert config == dict(path=DATA.parent.as_posix(), train="images/train", val="images/val",
                          test=None, nc=5, names=dict(enumerate(NAMES)))
    audit = json.loads(AUDIT.read_text("utf8"))
    manifest = json.loads((DATA.parent/"manifest.json").read_text("utf8"))
    assert Path(manifest["archive"]) == ARCHIVE and ARCHIVE.stat().st_size == audit["assets"]["bytes"]
    with ZipFile(ARCHIVE) as z:
        train, _, train_stats = load_split(z,"train")
        val, rows, val_stats = load_split(z,"val")
    for split, stats in (("train",train_stats),("val",val_stats)):
        recorded = manifest["splits"][split]["stats"]
        assert recorded["crc_pil_cv_exif_verified"] == stats["images"]
        for field in ("images","gt","unique_gt"):
            assert stats[field] == audit["integrity"][split][field] == recorded[field]
    # The frozen audit stores per-video minima, not the full list of per-frame gaps.
    # Reconstruct from its original COCO sources, including the date to disambiguate file names.
    def video_frames(images):
        for i, im in images.items():
            src = im["source"]
            if "video" in src:
                t = datetime.fromisoformat(im["date_time"])
                yield (src["drone"],src["folder_name"],src["video"],t.date().isoformat()), str(i), t

    times = defaultdict(list)
    for key, _, t in video_frames(train):
        times[key].append(t)
    gaps, video = {}, defaultdict(list)
    for key, i, t in video_frames(val):
        gaps[i] = min(abs((t-u).total_seconds()) for u in times[key])
        video[key].append(gaps[i])
    audit_video = audit["overlap"]
    assert len(gaps) == audit_video["paired_val_frames"]
    assert len(video) == audit_video["shared_videos"]
    for d in audit_video["per_video"]:
        v = video[tuple(d["key"])]
        assert len(v) == d["val"] and sum(t<=1 for t in v) == d["within_1s"]
    for sec in (1,2,5,10):
        assert sum(t<=sec for t in gaps.values()) == audit_video["nearest_seconds"][f"le_{sec}"]

    truth = {}
    for i, im in val.items():
        w, h = im["width"], im["height"]
        boxes = np.array([[x,y,x+b,y+c] for _,x,y,b,c in rows[i]], dtype=float).reshape(-1,4)
        short = np.min(boxes[:,2:]-boxes[:,:2], axis=1)*640/max(w,h)
        truth[str(i)] = dict(width=w, height=h, boxes=boxes, size=short,
                             classes=np.array([k[0] for k in rows[i]],int))
    return truth, gaps


def cohorts(truth, gaps):
    ids = sorted(truth, key=lambda i:i+".jpg")
    groups = {"val":ids}
    for sec in (5,15):
        groups[f"video_gt{sec}s"] = [i for i in ids if i in gaps and gaps[i] > sec]
    result = {}
    for name, keys in groups.items():
        gt = {i:truth[i] for i in keys}
        n = [len(g["boxes"]) for g in gt.values()]
        size = np.concatenate([g["size"] for g in gt.values()])
        masks = {k:(size > lo) & (size <= hi) for k,(lo,hi) in SIZES.items()
                 if name == "val" or k in ("≤4","All")}
        result[name] = SimpleNamespace(ids=keys, gt=gt, n=sum(n), size=size, masks=masks,
            offs=np.r_[0,np.cumsum(n)[:-1]], img=np.repeat(np.arange(len(keys)),n),
            scale=np.array([640/max(g["width"],g["height"]) for g in gt.values()]))
    return result


def completed(root):
    result = {}
    for k, name in RUNS.items():
        folder = root/name
        args = yaml.safe_load((folder/"args.yaml").read_text("utf8"))
        expected = expected_args(k)
        for field, v in expected.items():
            if field == "data":
                assert Path(args[field]).resolve() == DATA
            elif str(args[field]) != v:
                raise ValueError(f"{name}: {field} = {args[field]}, expected {v}")
        assert args["resume"] is False
        with (folder/"results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if [int(d["epoch"]) for d in rows] != list(range(1,101)):
            raise ValueError(f"{name}: incomplete training")
        elapsed = np.array([float(d["time"]) for d in rows])
        assert np.isfinite(elapsed).all() and (np.diff(elapsed)>0).all()
        pt = folder/"weights/last.pt"
        if not pt.stat().st_size:
            raise ValueError(f"Empty weights: {pt}")
        result[k] = dict(weights=str(pt), sha256=sha256_file(pt),
                         median_s=float(np.median(np.diff(elapsed))), total_h=float(elapsed[-1])/3600)
    return result


def records(folder, key, side, run, truth):
    tag = f"{RUNS[key]}_last_{side}"
    path = folder/tag
    meta = json.loads((path/f"{tag}_metrics.json").read_text("utf8"))
    assert meta["tag"] == tag and Path(meta["weights"]) == Path(run["weights"])
    assert meta["weights_sha256"] == run["sha256"] and Path(meta["data"]) == DATA
    assert meta["runtime"]["device"] == "cuda:0"
    assert meta["class_names_0based"] == {str(j):name for j,name in enumerate(NAMES)}
    assert meta["n_image_records"] == meta["n_images_seen"] == len(truth)
    assert all(meta["protocol"][k] == v for k,v in dict(PROTOCOL,imgsz=side).items())
    rec = {}
    with (path/f"{tag}_per_image.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            i = r["image_id"]
            if i in rec:
                raise ValueError(f"Duplicate image ID {i}")
            assert len(r["predictions"]) == r["n_pred"] <= 1000
            r["predictions"] = r["predictions"][:300]
            rec[i] = r
    assert rec.keys() == truth.keys()
    for i,r in rec.items():
        g = truth[i]
        assert (r["ori_width"],r["ori_height"]) == (g["width"],g["height"])
        assert r["file_name"] == i+".jpg" and [x["cls"] for x in r["gt"]] == g["classes"].tolist()
        # In the standard exporter scale_boxes divides both axes by the height gain.
        # Allow only the deterministic ceil-resize effect when checking its GT copy.
        sy,sx = r["ratio_pad"][0]
        expected = g["boxes"].copy()
        expected[:,[0,2]] = np.clip(expected[:,[0,2]]*sx/sy,0,g["width"])
        np.testing.assert_allclose([x["xyxy"] for x in r["gt"]],expected,atol=.02,rtol=0,err_msg=i)
        pr = r["predictions"]
        assert len(r["gt"]) == r["n_gt"]
        assert all(0 <= p["cls"] < len(NAMES) and 0 <= p["score"] <= 1 for p in pr)
        assert all(a["score"] >= b["score"] for a,b in zip(pr,pr[1:]))
    return rec


def original_xy(rec):
    # scale_boxes divided both axes by sy. Restore x for comparisons with raw COCO coordinates.
    # Values already clipped by the standard exporter cannot be reconstructed beyond the edge.
    for r in rec.values():
        sy,sx = r["ratio_pad"][0]
        if sy != sx:
            for p in r["predictions"]:
                box = p["xyxy"]
                for j in (0,2):
                    box[j] = min(r["ori_width"],box[j]*sy/sx)


def dataset(G, records=None):
    data = COCO()
    anns = []
    for j,i in enumerate(G.ids):
        if records is None:
            g = G.gt[i]
            rows = zip(g["boxes"],g["classes"],[1.]*len(g["boxes"]),G.size[G.offs[j]:])
        else:
            rows = ((p["xyxy"],p["cls"],p["score"],None) for p in records[i]["predictions"][:300])
        for (x,y,a,b),c,score,size in rows:
            w,h = float(a)-x,float(b)-y
            # COCOeval uses area only for range filtering in bbox mode.
            anns.append(dict(id=len(anns)+1,image_id=j,category_id=int(c),score=score,
                             bbox=[x,y,w,h],iscrowd=0,area=min(w,h)*G.scale[j] if size is None else size))
    data.dataset = dict(images=[dict(id=i) for i in range(len(G.ids))],categories=[dict(id=i) for i in range(len(NAMES))],annotations=anns)
    data.createIndex()
    return data

def size_ap(G, records):
    sizes = {k:SIZES[k] for k in G.masks}
    ev = COCOeval(dataset(G),dataset(G,records),"bbox")
    ev.params.maxDets = [300]
    ev.params.areaRngLbl = list(sizes)
    ev.params.areaRng = [[np.nextafter(float(l),np.inf) if l else 0,h] for l,h in sizes.values()]
    ev.evaluate()
    ev.accumulate()
    table = {}
    for i,k in enumerate(sizes):
        p = ev.eval["precision"][:,:,:,i,0]
        table[k] = [100*float(p[0][p[0]>=0].mean()),100*float(p[p>=0].mean())]
    return table

def reliability(o,mask):
    s = o["score"]
    bins = []
    error = 0.
    total = 0
    for j in range(1,10):
        keep = mask & (s>=j/10) & (s<(j+1)/10 if j<9 else s<=1)
        count = int(keep.sum())
        conf = prec = None
        if count:
            conf = float(s[keep].mean())
            prec = float((o["match"][keep]>=0).mean())
            error += count*abs(conf-prec)
            total += count
        bins.append([j/10,count,conf,prec])
    assert total == (mask & (s>=.1)).sum()
    return dict(n=total,bins=bins,ece=error/total if total else None)


def assess(group, truth, runs, exports, count):
    n = len(group.ids)
    weights = np.vstack([np.ones(n,int),resample(n,count)])
    den = weights @ np.stack([np.bincount(group.img[q],minlength=n) for q in group.masks.values()], axis=1)
    assert (den>0).all()
    labels = ["AP960","AP50_960","AP640"] + [f"{f:.2f}× {s}" for f in FACTORS for s in group.masks]
    models, draws = {}, {}
    for key,run in runs.items():
        row = models[key] = {}
        cols = []
        for z in (640,960):
            rec = records(exports,key,z,run,truth)
            # Match native AP in the same exported coordinate frame on both sides.
            native = SimpleNamespace(ids=group.ids, gt={
                i:dict(boxes=np.array([t["xyxy"] for t in rec[i]["gt"]]), classes=group.gt[i]["classes"])
                for i in group.ids})
            ac = native_ap.precompute_ap_cache(rec,native,300)
            ap = [native_ap.ap_from_cache(ac,w) for w in weights]
            row[str(z)] = ap[0]
            if z == 640:
                guard = [x["map5095"] for x in ap]
                del rec
            else:
                cols = [[x["map5095"] for x in ap],[x["map50"] for x in ap],guard]
            del ac
        original_xy(rec)
        o = fixed_fp.outcomes(rec,group)
        if key == "A":
            budgets = (weights @ anchor_counts(o,n))[:,None]*FACTORS
        ec = fixed_fp.precompute_eqfp_cache(o)
        fp = {}
        for f, budget in zip(FACTORS,budgets[0]):
            point = fixed_fp.eval_at_fp_budget_weighted(ec,group,group.masks,weights[0],budget,
                                                       .25 if key=="A" and f==1 else None)
            point.pop("found_bool")
            assert point["fp"] <= budget
            fp[str(f)] = point
        recall = recall_draws(ec,weights,budgets,den,group.masks,anchor=key=="A")
        np.testing.assert_allclose(recall[0], [list(p["recalls"].values()) for p in fp.values()],atol=1e-10)
        arr = draws[key] = np.column_stack([*cols,recall.reshape(count+1,-1)])
        assert np.isfinite(arr).all()
        with redirect_stdout(io.StringIO()):
            coco = size_ap(group,rec)
        row.update(froc=fp,coco=coco,all_pred=reliability(o,True),tiny_pred=reliability(o,o["psize"]<=4))
        del rec
    pairs = {}
    for name,(hi,lo) in PAIRS.items():
        diff = draws[hi]-draws[lo]
        ci = np.percentile(diff[1:],[2.5,97.5],axis=0).T
        pairs[name] = {k:dict(delta_pp=d,ci95_pp=p.tolist()) for k,d,p in zip(labels,diff[0],ci)}
    np.testing.assert_allclose(draws["C"]-draws["A"], (draws["B"]-draws["A"])+(draws["C"]-draws["B"]),atol=1e-10)
    return dict(images=n,gt=group.n,gt_le4=int(group.masks["≤4"].sum()),anchor_fp=int(budgets[0,1]),
                models=models,comparisons=pairs)


def evaluate(truth, gaps, runs, exports, count):
    result = dict(seed=0, bootstrap=count, bootstrap_seed=SEED, cap=300, protocol=PROTOCOL, runs=runs,
                  pairs=PAIRS, coco_order=["AP50","AP50-95"], audit=AUDIT.name, nearest_seconds=gaps, subsets={})
    for name,group in cohorts(truth,gaps).items():
        result["subsets"][name] = assess(group, truth, runs, exports, count)
    return result


def render(result):
    lines = ["# SeaDronesSee-OD v2 · s0 · last.pt", "",
        "两尺度均取每图前 300 个预测。AP 为原生 101 点 AP50–95，单位 %，使用同一导出坐标系内的预测和 GT。"
        "诊断指标使用原始 COCO GT，按实际高宽缩放比修正预测横坐标，导出时已裁去的边缘无法恢复。"
        "分尺寸 COCOeval 用原图框的 640 参考短边。"
        "各子集分别以 A@960、置信度 0.25 的误报数为锚，按同分组取不超预算的最大前缀。"
        "ECE 按同类 IoU≥0.5 一对一匹配，保留分数≥0.1 的全部 TP 和 FP，箱宽 0.1。"
        "tiny_pred 按预测自身短边≤4 筛选，避免只看命中框的选择偏差，仍有分箱误差。", "",
        "远距子集仅含视频帧。按审计中的设备、目录、视频和日期，从原始标注复算最近训练帧时间差，"
        "逐视频核验后严格筛选 >5 s 和 >15 s，排除静态照片。子集有交集，仍可能同场景。", "",
        f"差值单位 pp。每个子集做 {result['bootstrap']} 次图像级配对抽样，重算 FP 锚点和阈值，"
        "区间为 2.5% 和 97.5% 分位数。图像相关性可能使区间偏窄，不能代替按视频留出或多 seed 复验。"
        "geom 为 B−A，detail 为 C−B，total 为 C−A。"]
    for title,d in result["subsets"].items():
        lines.extend(["",f"## {title} · {d['images']} 图 · {d['gt']} GT · ≤4 共 {d['gt_le4']} · 锚点 {d['anchor_fp']} FP",
            "", "|方法|AP960|AP50@960|AP640|AP50@640|ECE %|tiny_pred ECE %|","|---|---:|---:|---:|---:|---:|---:|"])
        for name,r in d["models"].items():
            ece = ["—" if r[k]["ece"] is None else f"{100*r[k]['ece']:.3f}" for k in ("all_pred","tiny_pred")]
            lines.append(f"|{name}|{r['960']['map5095']:.3f}|{r['960']['map50']:.3f}|"
                         f"{r['640']['map5095']:.3f}|{r['640']['map50']:.3f}|{ece[0]}|{ece[1]}|")
        lines += ["", "|方法|类别|AP50@960|AP960|AP50@640|AP640|","|---|---|---:|---:|---:|---:|"]
        for name,r in d["models"].items():
            for cls in NAMES:
                cells = [r[z]["per_class_"+v][cls] for z in ("960","640") for v in ("map50","map5095")]
                lines.append(f"|{name}|{cls}|"+ "|".join(f"{v:.3f}" for v in cells)+"|")
        lines += ["", "|方法|尺寸|COCO AP50|COCO AP|R 0.5×|R 1×|R 1.5×|R 2×|","|---|---|---:|---:|---:|---:|---:|---:|"]
        for name,r in d["models"].items():
            for size,ap in r["coco"].items():
                cells = ap + [v["recalls"][size] for v in r["froc"].values()]
                lines.append(f"|{name}|{size}|"+ "|".join(f"{v:.3f}" for v in cells)+"|")
        lines += ["", "|配对|指标|差值|95% CI|","|---|---|---:|---:|"]
        for pair,vs in d["comparisons"].items():
            for metric,v in vs.items():
                lo,hi = v["ci95_pp"]
                lines.append(f"|{pair}|{metric}|{v['delta_pp']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
    return "\n".join(lines)


def dry_run(tmp):
    # All five classes, all short-side ranges, score ties and strict time boundaries.
    gaps = {str(j):t for j,t in enumerate((0.,5.,6.,15.,16.,25.,60.))}
    widths = [4,6,12,30,60]
    boxes = np.array([[x,20,x+w,120] for x,w in zip(range(30,530,100),widths)],float)
    truth = {str(j):dict(width=1280,height=720,boxes=boxes,classes=np.arange(5),
                         size=np.array(widths)/2) for j in range(8)}
    for k, name in RUNS.items():
        run = tmp/name
        (run/"weights").mkdir(parents=True)
        (run/"weights/last.pt").write_bytes(b"fixture only, never loaded")
        args = expected_args(k)
        (run/"args.yaml").write_text(yaml.safe_dump(dict(args,resume=False)),encoding="utf8")
        (run/"results.csv").write_text("epoch,time\n"+"".join(f"{j},{j*10}\n" for j in range(1,101)))
    runs = completed(tmp)
    gt = [dict(cls=c,xyxy=b.tolist()) for c,b in enumerate(boxes)]
    for j,key in enumerate(RUNS):
        for side in (640,960):
            tag = f"{RUNS[key]}_last_{side}"
            folder = tmp/tag
            folder.mkdir()
            meta = dict(tag=tag, weights=runs[key]["weights"], weights_sha256=runs[key]["sha256"],
                        data=str(DATA), protocol=dict(PROTOCOL,imgsz=side), runtime=dict(device="cuda:0"),
                        n_images_seen=len(truth), n_image_records=len(truth), class_names_0based=dict(enumerate(NAMES)))
            (folder/f"{tag}_metrics.json").write_text(json.dumps(meta),encoding="utf8")
            with (folder/f"{tag}_per_image.jsonl").open("x",encoding="utf8") as f:
                for i in truth:
                    preds = [dict(t,score=.9) for t in gt if t["cls"] or int(i)%4 <= j]
                    preds.append(dict(cls=0,xyxy=[600,20,604,120],score=.4))
                    sy = side/1280
                    sx = sy if int(i)%2 else sy*1.002
                    def projected(t):
                        x,y,x2,y2 = t["xyxy"]
                        return dict(t,xyxy=[x*sx/sy,y,x2*sx/sy,y2])
                    record = dict(image_id=i,file_name=i+".jpg",ori_width=1280,ori_height=720,
                                  ratio_pad=[[sy,sx],[0,0]],gt=list(map(projected,gt)),n_gt=len(gt),
                                  predictions=list(map(projected,preds)),n_pred=len(preds))
                    print(json.dumps(record),file=f)
    test = records(tmp,"Tiny8",960,runs["Tiny8"],truth)
    original_xy(test)
    np.testing.assert_allclose([p["xyxy"] for p in test["0"]["predictions"][:5]],boxes,rtol=0,atol=1e-10)
    result = evaluate(truth,gaps,runs,tmp,8)
    assert [d["images"] for d in result["subsets"].values()] == [8,5,3]
    val = result["subsets"]["val"]
    assert val["anchor_fp"] == 8 and val["comparisons"]["geom"]["AP960"]["delta_pp"] > 0
    tiny = val["models"]["Tiny8"]
    assert tiny["all_pred"]["n"] == 48 and tiny["tiny_pred"]["n"] == 24
    assert abs(tiny["coco"]["≤4"][1]-100) < 1e-8 and tiny["froc"]["1.0"]["recalls"]["All"] == 100
    assert "video_gt15s" in render(result)
    json.dumps(result,allow_nan=False)




@patch.object(native_ap, "CLASS_NAMES", NAMES)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:] == ["--selfcheck"]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            configure(SimpleNamespace(data=root/"SeaDronesSee.yaml", audit=root/"audit.json",
                                      runs=root, exports=root, archive=root/"input.zip", report=root/"results"))
            dry_run(root)
        print("Synthetic AP/FROC/COCO/ECE/CI checks passed")
        return
    parser.epilog = "Use --selfcheck alone to exercise synthetic exports."
    arguments(parser)
    for ext in (".json", ".md"):
        if REPORT.with_suffix(ext).exists():
            raise FileExistsError(REPORT.with_suffix(ext))
    truth, gaps = metadata()
    runs = completed(RUN_ROOT)
    result = evaluate(truth,gaps,runs,EXPORTS,1000)
    for ext, text in ((".json",json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)), (".md",render(result))):
        with REPORT.with_suffix(ext).open("x",encoding="utf8") as f:
            print(text,file=f)


if __name__ == "__main__":
    main()
