"""Read-only SDS inputs. Regenerate the two supplementary files only if absent."""
import csv
import io
import json
import os
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
import argparse
from unittest.mock import patch
from seadronessee import analyze as s
DRAW = 1000
NAMES = s.NAMES
KEEP = [c for c in NAMES if c != "life_saving_appliances"]
GROUPS = ["val", "video_val", "video_gt5s", "video_gt15s"]
PAIRS = {k: s.PAIRS[k] for k in ("Tiny8-C", "Tiny8-A", "geom", "detail")}
BINS = ["≤4", "(4,8]", "(8,24]", ">24"]
AP = ["AP960", "AP50_960", "AP640"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_training(frozen):
    root = s.RUN_ROOT
    runs = s.completed(root)
    assert runs == frozen["runs"]
    timing = {}
    for key, name in s.RUNS.items():
        folder = root / name
        path = folder / "results.csv"
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert np.isfinite([[float(x) for x in row.values()] for row in rows]).all()
        seconds = np.diff([0.] + [float(r["time"]) for r in rows])
        ap = [100*float(r["metrics/mAP50-95(B)"]) for r in rows]
        timing[key] = dict(**runs[key], epochs=len(rows), resume=False, seed=0,
            times_s=float(rows[-1]["time"]), open_mean_s=seconds[:90].mean(), close_mean_s=seconds[90:].mean(),
            min_step_s=seconds.min(), max_step_s=seconds.max(), csv_peak_epoch=int(np.argmax(ap))+1,
            csv_peak_AP640=max(ap), csv_last_AP640=ap[-1],
            csv_last_write=datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
            last_bytes=Path(runs[key]["weights"]).stat().st_size)
    return timing


def check_export(key, side, rec, run):
    tag = f"{s.RUNS[key]}_last_{side}"
    path = s.EXPORTS / tag
    meta = read(path / (tag+"_metrics.json"))
    inv = read(path / (tag+"_image_inventory.json"))
    assert len(inv) == len(rec) and {r["image_id"] for r in inv} == set(rec)
    for item in inv:
        row = rec[item["image_id"]]
        assert all(item[k] == row[k] for k in ("file_name","ori_width","ori_height","n_pred","n_gt"))
        assert item["gt_cls"] == [g["cls"] for g in row["gt"]]
    count = sum(r["n_pred"] for r in rec.values())
    assert count == meta["n_pred_boxes_total"]
    assert sum(r["n_gt"] for r in rec.values()) == meta["n_gt_boxes_total"]
    assert not meta["runtime"]["nms_time_limit_exceeded"]
    native = read(path / "ultralytics_val/predictions.json")
    assert len(native) == count
    offset = 0
    with (path / (tag+"_per_image.jsonl")).open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            iid = int(row["image_id"])
            for p in row["predictions"]:
                q = native[offset]
                assert iid==q["image_id"] and p["cls"]+1==q["category_id"] and round(p["score"],5)==q["score"]
                offset += 1
    assert offset == count
    return dict(tag=tag, images=len(rec), gt=meta["n_gt_boxes_total"], predictions=count,
                capped_images=sum(r["n_pred"]>300 for r in rec.values()),
                max_per_image=max(r["n_pred"] for r in rec.values()), sha256=run["sha256"],
                protocol=meta["protocol"], runtime_s=meta["runtime"]["validation_wall_seconds_including_setup"],
                nms_timeout=False)


def describe(g, video):
    gt = np.concatenate([v["classes"] for v in g.gt.values()])
    table = {}
    for c, name in enumerate(NAMES + ["All"]):
        keep = gt == c if c < len(NAMES) else np.ones(len(gt),bool)
        frames = {g.ids[j] for j in np.unique(g.img[keep])}
        counts = {}
        for label in BINS:
            low,high = s.SIZES[label]
            counts[label] = int(np.sum(keep & (g.size > low) & (g.size <= high)))
        assert sum(counts.values()) == int(keep.sum())
        table[name] = dict(gt=int(keep.sum()), images=len(frames),
                           videos=len({video[i] for i in frames if i in video}), bins=counts)
    return table


def scale_detail(g, rec):
    # Same COCO parameters as size_ap, retain per-class precision to explain class weighting.
    labels = list(g.masks)
    with redirect_stdout(io.StringIO()):
        ev = s.COCOeval(s.dataset(g),s.dataset(g,rec),"bbox")
        ev.params.maxDets = [300]
        ev.params.areaRngLbl = labels
        ev.params.areaRng = [[np.nextafter(float(l),np.inf) if l else 0,h]
                             for l,h in (s.SIZES[k] for k in labels)]
        ev.evaluate()
        ev.accumulate()
    def avg(p):
        ok = p[p>=0]
        return 100*float(ok.mean()) if ok.size else None
    result = {}
    for j,label in enumerate(labels):
        p = ev.eval["precision"][:,:,:,j,0]
        result[label] = dict(AP=avg(p),AP50=avg(p[0]),AP75=avg(p[5]),
            by_class={name:dict(AP=avg(p[:,:,c]),AP50=avg(p[0,:,c]),AP75=avg(p[5,:,c]))
                      for c,name in enumerate(NAMES)})
    return result


def ap_vector(ap):
    vals = [ap["map5095"],ap["map50"]]
    for field in ("per_class_map5095","per_class_map50"):
        vals.append(np.mean([ap[field][name] for name in KEEP]))
    vals.append(ap["per_class_map5095"]["swimmer"])
    return vals


def calibration(o, mask):
    result = s.reliability(o, mask)
    select = (o["score"]>=.1) & mask
    result.update(mean_score=float(o["score"][select].mean()), precision=float((o["match"][select]>=0).mean()),
                  fp=int(np.sum(o["match"][select]<0)))
    return result


def diagnose(g, rec, o, anchor, key):
    coco = scale_detail(g,rec)
    ec = s.fixed_fp.precompute_eqfp_cache(o)
    gt = np.concatenate([v["classes"] for v in g.gt.values()])
    fp = {}
    for f in s.FACTORS:
        p = s.fixed_fp.eval_at_fp_budget_weighted(ec,g,g.masks,np.ones(len(g.ids)),anchor*f,
                                               .25 if key=="A" and f==1 else None)
        found = p.pop("found_bool")
        if f==1:
            hits = {}
            for label, mask in g.masks.items():
                hits[label] = {name:[int((found & mask & (gt==c)).sum()),int((mask & (gt==c)).sum())]
                               for c,name in enumerate(NAMES)}
        fp[str(f)] = p
    return dict(coco=coco, froc=fp, hits1x=hits, all_pred=calibration(o,True),
                tiny_pred=calibration(o,o["psize"]<=4)),ec


def verify(row, original):
    for side in ("640","960"):
        assert row[side] == original[side]
    for k in ("froc","all_pred","tiny_pred"):
        for field,value in original[k].items():
            assert row[k][field] == value, (k,field)
    for label,ap in original["coco"].items():
        assert [row["coco"][label][k] for k in ("AP50","AP")]==ap


def assess(title, g, video, data, frozen):
    n = len(g.ids)
    out = dict(images=n, distribution=describe(g,video), models={}, comparisons={})
    ref = frozen["subsets"].get(title)
    weights = np.ones((1,n),dtype=int)
    if title == "val":
        weights = np.vstack([weights, s.resample(n,DRAW)])
    else:
        keys, idx = np.unique([video[i] for i in g.ids], return_inverse=True)
        cluster = s.resample(len(keys),DRAW)[:,idx]
        weights = np.vstack([weights, cluster])
        if title == "video_val":
            # Full val has still photographs. Build the IID comparator on these exact video frames.
            weights = np.vstack([weights,s.resample(n,DRAW)])
        out["cluster_frames"] = dict(zip(keys.tolist(),np.bincount(idx).tolist()))
    gt_by_image = np.stack([np.bincount(v["classes"],minlength=len(NAMES)) for v in g.gt.values()])
    present = weights @ gt_by_image > 0
    all5 = present.all(axis=1)
    all4 = present[:,[NAMES.index(k) for k in KEEP]].all(axis=1)
    out["missing_class_draws"] = dict(zip(NAMES,(~present[1:DRAW+1]).sum(axis=0).tolist()))
    den = weights @ np.stack([np.bincount(g.img[mask],minlength=n) for mask in g.masks.values()],axis=1)
    assert (den>0).all()
    labels = AP + ["AP960_4","AP50_960_4","AP640_4","swimmer_AP960"]
    labels += [f"{f:.2f}× {size}" for f in s.FACTORS for size in g.masks]
    draws = {}
    for key in s.RUNS:
        print(title,key,len(weights),flush=True)
        row = out["models"][key] = {}
        samples = {}
        for z in ("640","960"):
            rec = data[key][z]
            native = SimpleNamespace(ids=g.ids,gt={i:dict(boxes=np.array([t["xyxy"] for t in rec[i]["gt"]]),
                                     classes=g.gt[i]["classes"]) for i in g.ids})
            cache = s.native_ap.precompute_ap_cache(rec,native,300)
            assert np.array_equal(cache["tcls_counts"],gt_by_image)
            row[z] = s.native_ap.ap_from_cache(cache,weights[0])
            samples[z] = np.asarray([ap_vector(s.native_ap.ap_from_cache(cache,w)) for w in weights])
        x,y = samples["960"],samples["640"]
        native = np.column_stack((x[:,0],x[:,1],y[:,0],x[:,2],x[:,3],y[:,2],x[:,4]))
        row["macro4"] = dict(zip(AP,native[0,3:6]))
        # Match native AP above before correcting x. Keep all other subsets' coordinates untouched.
        rec = {i:deepcopy(rec[i]) for i in g.ids}
        s.original_xy(rec)
        o = s.fixed_fp.outcomes(rec,g)
        if key=="A":
            budgets = (weights @ s.anchor_counts(o,n))[:,None]*s.FACTORS
            out["anchor_fp"] = int(budgets[0,1])
        diagnostic,ec = diagnose(g,rec,o,out["anchor_fp"],key)
        row.update(diagnostic)
        if ref:
            assert (n,g.n,int(g.masks["≤4"].sum()),out["anchor_fp"]) == tuple(ref[k] for k in ("images","gt","gt_le4","anchor_fp"))
            verify(row,ref["models"][key])
        r = s.recall_draws(ec,weights,budgets,den,g.masks,anchor=key=="A")
        np.testing.assert_allclose(r[0],[list(p["recalls"].values()) for p in row["froc"].values()],rtol=0,atol=1e-10)
        draws[key] = np.column_stack((native,r.reshape(len(weights),-1)))
    for name,(hi,lo) in PAIRS.items():
        delta = draws[hi]-draws[lo]
        assert np.isfinite(delta).all()
        result = out["comparisons"][name] = {}
        rare = "life_saving_appliances"
        rare_part = (out["models"][hi]["960"]["per_class_map5095"][rare] -
                     out["models"][lo]["960"]["per_class_map5095"][rare])/len(NAMES)
        assert abs(delta[0,0] - rare_part - delta[0,3]*4/5) < 1e-10
        out.setdefault("life_saving_AP960_contribution_pp",{})[name] = rare_part
        for j,label in enumerate(labels):
            col = delta[:,j]
            v = result[label] = dict(delta_pp=col[0])
            if ref and label in ref["comparisons"][name]:
                old = ref["comparisons"][name][label]
                assert abs(old["delta_pp"]-col[0])<1e-10
                v["image95"] = old["ci95_pp"]
            if title=="val":
                assert all5.all()
                check = np.percentile(col[1:],[2.5,97.5]).tolist()
                if "image95" in v:
                    np.testing.assert_allclose(check,v["image95"],atol=1e-10,rtol=0)
                v["image95"] = check
                continue
            # Freeze the macro denominator. A GT-absent class has undefined AP in that draw.
            valid = all5 if j<3 else all4 if j<6 else present[:,0] if j==6 else np.ones(len(weights),bool)
            a = col[1:DRAW+1][valid[1:DRAW+1]]
            v.update(cluster95=np.percentile(a,[2.5,97.5]).tolist(),valid=len(a))
            if j<3:
                v["present_class95"] = np.percentile(col[1:DRAW+1],[2.5,97.5]).tolist()
            if title=="video_val":
                v["image95"] = np.percentile(col[DRAW+1:][valid[DRAW+1:]],[2.5,97.5]).tolist()
    return out


def compute():
    original = s.REPORT.with_suffix(".json")
    frozen = read(original)
    assert s.render(frozen)==s.REPORT.with_suffix(".md").read_text("utf8").rstrip()
    assert frozen["protocol"]==s.PROTOCOL and frozen["cap"]==300 and frozen["bootstrap_seed"]==s.SEED
    assert frozen["bootstrap"]==DRAW and frozen["seed"]==0 and frozen["coco_order"]==["AP50","AP50-95"]
    truth,gaps = s.metadata()
    assert gaps==frozen["nearest_seconds"]
    with ZipFile(s.ARCHIVE) as z:
        val = s.load_split(z,"val")[0]
    video = {}
    for i,im in val.items():
        src = im["source"]
        if "video" in src:
            video[str(i)] = json.dumps([src["drone"],src["folder_name"],src["video"],im["date_time"][:10]])
    assert video.keys()==gaps.keys()
    groups = s.cohorts(truth,gaps)
    groups["video_val"] = s.cohorts({i:truth[i] for i in video},gaps)["val"]
    sim = read(s.AUDIT)
    result = dict(source=original.name, source_sha256=s.sha256_file(original),
                  simulation_source=s.AUDIT.name, simulation={k:sim["simulation"]["strategies"][k]
                  for k in ("A","C","M2-Tiny8")}, boundary_check=sim["boundary_check"],
                  bootstrap=dict(seed=s.SEED,draws=DRAW,unit=["drone","folder_name","video","date"],
                  resampling="Equal probability per video with replacement, retain all frames, paired weights. Fixed-class AP percentiles conditional on support. present_class95 uses all draws and observed classes.",
                  pairs=PAIRS,cap=300,macro4=KEEP), runs=check_training(frozen),exports={},subsets={},
                  units="AP, recall in %, contrasts in pp, ECE/score/precision 0-1; hits1x = [TP, GT]",
                  checks="Frozen report rendered from JSON. All frozen subset point estimates and selected val image CIs checked against exports. Last checkpoint SHA256 recomputed. Video-only comparison excludes stills.")
    data = {}
    for key,run in frozen["runs"].items():
        data[key] = {}
        for z in ("640","960"):
            rec = s.records(s.EXPORTS,key,int(z),run,truth)
            result["exports"][key+"_"+z] = check_export(key,z,rec,run)
            data[key][z] = rec
    print("PASS runs, exports, markdown, gaps",flush=True)
    for title in GROUPS:
        result["subsets"][title] = assess(title,groups[title],video,data,frozen)
    return result


def save_json():
    for ext in (".json",".md"):
        if OUT.with_suffix(ext).exists():
            raise FileExistsError(OUT.with_suffix(ext))
    result = compute()
    body = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    with OUT.with_suffix(".json").open("x",encoding="utf8") as f:
        print(body,file=f)
    return result


def large_swimmers(result):
    """Inspect the swimmer precision-recall tradeoff under COCOeval's own ignore flags."""
    truth,gaps = s.metadata()
    g = s.cohorts(truth,gaps)["val"]
    rows = []
    for name in ("A","C","Tiny8"):
        rec = s.records(s.EXPORTS,name,960,result["runs"][name],truth)
        s.original_xy(rec)
        r = result["subsets"]["val"]["models"][name]
        with redirect_stdout(io.StringIO()):
            ev = s.COCOeval(s.dataset(g),s.dataset(g,rec),"bbox")
            ev.params.maxDets = [300]
            ev.params.catIds = [NAMES.index("swimmer")]
            ev.params.areaRng = [[np.nextafter(24.,np.inf),1e10]]
            ev.params.areaRngLbl = [">24"]
            ev.evaluate()
            ev.accumulate()
        expected = r["coco"][">24"]["by_class"]["swimmer"]["AP50"]
        assert abs(100*ev.eval["precision"][0].mean()-expected)<1e-10
        entries = [v for v in ev.evalImgs if v]
        scores = np.concatenate([q["dtScores"] for q in entries])
        keep = ~np.concatenate([q["dtIgnore"][0] for q in entries]).astype(bool)
        hit = np.concatenate([q["dtMatches"][0] for q in entries])>0
        for label,threshold in (("1×",r["froc"]["1.0"]["thr"]),("固定 0.5",.5)):
            use = keep & (scores>=threshold)
            rows.append([name,label,threshold,int((hit&use).sum()),int((~hit&use).sum()),100*hit[use].mean()])
    return rows


def render(result):
    sub = result["subsets"]
    lines = ["# SeaDronesSee-OD v2 · s0 验收与视频聚类复核", "",
        "结论针对官方 train/val、同一训练种子、last.pt 和每图 top300。AP 为 AP50–95，AP、召回和 ECE 表中均为百分数，差值为百分点。完整精度、逐视频帧数、各档命中数、逐箱校准数据和全部抽样区间见同名 JSON。", ""]

    def table(header, rows):
        lines.extend(["", "|"+header+"|","|"+"---|"*(header.count("|")+1)])
        for row in rows:
            assert len(row)==header.count("|")+1
            lines.append("|"+"|".join(f"{x:.5f}" if isinstance(x,float) else str(x) for x in row)+"|")
        lines.append("")

    def ci(v):
        return f"[{v[0]:+.5f}, {v[1]:+.5f}]" if v is not None else "—"

    lines.extend(["## 1. 工程复核", "",
        "四组均按冻结启动参数核对，epochs=100、resume=false、seed=0。CSV 为 1–100 连续轮、时间递增且各列有限。逐个重算 last.pt 的 SHA-256，核对训练记录、导出和主报告。时间取 CSV 累计值，轮中位数排除首轮。CSV 验证峰值只作训练过程描述。"])
    table("组|累计 s|累计 h|中位 s/轮|1–90 均值 s|91–100 均值 s|CSV 峰值轮|CSV 峰值 AP640|CSV 末轮 AP640",
          [[k,*[r[f] for f in ("times_s","total_h","median_s","open_mean_s","close_mean_s","csv_peak_epoch","csv_peak_AP640","csv_last_AP640")]]
           for k,r in result["runs"].items()])
    table("导出|图|GT|预测总数|单图最多|截断至 300 的图数|权重 SHA-256 前 12 位",
          [[k,r["images"],r["gt"],r["predictions"],r["max_per_image"],r["capped_images"],r["sha256"][:12]]
           for k,r in result["exports"].items()])
    lines.extend(["八份导出均为 batch 1、FP16、rect、conf 0.001、IoU 0.7、max_det 1000，无 NMS 超时标记。核对清单、JSONL、GT、模型与类别映射，附带 predictions.json 核对图号、类别、分数及总数。复算原生 AP、逐类 AP、COCO 分档 AP、FROC、ECE 并与原三套子集点估计逐项比对。原 JSON 重渲染与原 Markdown 内容一致。未重新推理。",
        "", "## 2. 子集支持度与类别构成", "",
        "val 包括静态照片。video_val 只保留有视频来源的帧。按无人机、目录、视频、日期组成视频键，逐帧重算与同源训练帧最近时间差，核对冻结结果，再严格筛选 >5 秒、>15 秒。三个视频集合嵌套。每个视频在训练集都有同源帧。",
        "", "分档依据 COCO 去重 GT 的参考短边 min(w,h) × 640 / max(W,H)。图数和视频数表示含相应 GT 的支持数，照片不计入视频数。"])
    table("子集|类别|图数|视频数|GT|"+"|".join(BINS),
          [[k,name,r["images"],r["videos"],r["gt"],*r["bins"].values()] for k,g in sub.items()
           for name,r in g["distribution"].items()])
    lines.extend(["## 3. 稀有类敏感性", "",
        "五类主结果不变。四类只在原逐类原生 AP 上移除 life_saving_appliances 后等权平均，保留同一批预测、图像及每图上限。四类 AP 与五类 AP 的数值水平不可直接相减来衡量增益。"])
    table("子集|组|五类 AP960|五类 AP50@960|五类 AP640|四类 AP960|四类 AP50@960|四类 AP640",
          [[k,name,r["960"]["map5095"],r["960"]["map50"],r["640"]["map5095"],*r["macro4"].values()]
           for k,g in sub.items() for name,r in g["models"].items()])
    table("子集|对比|五类 ΔAP960|救生器材贡献 pp|四类 ΔAP960|四类 ΔAP50@960|四类 ΔAP640",
          [[k,p,r["AP960"]["delta_pp"],g["life_saving_AP960_contribution_pp"][p],*[r[f+"_4"]["delta_pp"] for f in AP]]
           for k,g in sub.items() for p,r in g["comparisons"].items()])
    lines.extend(["救生器材贡献为其逐类差值除以 5。五类差值等于该贡献加上四类差值的 4/5。该类在完整验证集中有 330 个 GT，视频部分只来自 3 个视频。请同时看剩余四类中的类别差异。"])
    table("子集|对比|"+"|".join(NAMES),
          [[k,p,*[g["models"][h]["960"]["per_class_map5095"][c]-g["models"][l]["960"]["per_class_map5095"][c] for c in NAMES]]
           for k,g in sub.items() for p,(h,l) in PAIRS.items()])
    lines.extend(["## 4. 同一批帧下的图像与视频聚类区间", "",
        "各子集独立使用 NumPy default_rng(20261219)，在该子集的 V 个视频中等概率有放回抽 V 次，共 1,000 轮。被抽到的视频带入全部入选帧，按命中次数给帧加权。各方法共用抽样，逐次重算合并预测的 AP、A@960@0.25 的 FP 预算与整组同分阈值，取配对差的 2.5% 和 97.5% 分位数。长视频仍贡献更多帧。",
        "", "聚类抽样不引入静态照片。video_val 的图像区间在相同帧上重算，两个远距子集的图像区间取冻结主报告。val 保留全量图像抽样并复算。geom=B−A，detail=C−B。ΔR 采用各子集自己的 1× 误报锚点。", "",
        "固定五类 AP 以五类均有 GT 的抽次为条件，四类也要求相应四类有 GT。缺类不填零，不补抽。另列沿冻结实现按有 GT 类求均值的全 1,000 次结果。FROC 不需要逐类齐备。以下均为点对点区间，未作多重比较校正。"])
    table("子集|图|视频|1× 锚点 FP|缺救生器材|缺浮标|五类有效抽次|四类有效抽次",
          [[k,g["images"],len(g["cluster_frames"]),g["anchor_fp"],g["missing_class_draws"][NAMES[3]],
            g["missing_class_draws"]["buoy"],g["comparisons"]["geom"]["AP960"]["valid"],
            g["comparisons"]["geom"]["AP960_4"]["valid"]] for k,g in sub.items() if k!="val"])
    lines.extend(["**从图像抽样改为视频抽样后，哪些区间仍排除零？** 下表依次比较 AP960、AP50@960、AP640、1× 极小召回与 1× 总召回。五个指标按冻结定义比较。只统计同一图集内结果，不能把各档当作独立重复实验。"])
    primary = [*AP,"1.00× ≤4","1.00× All"]
    counts = []
    for k,g in sub.items():
        if k=="val":
            continue
        for p,r in g["comparisons"].items():
            def excludes(field):
                return [f for f in primary if r[f][field][0]*r[f][field][1]>0]
            before,after = excludes("image95"),excludes("cluster95")
            counts.append([k,p,len(before),len(after),"、".join(after) or "无"])
    table("子集|对比|图像排除零数|聚类排除零数|聚类排除零的指标",counts)
    for k,g in sub.items():
        lines.append("### "+k)
        metrics = [*AP,"AP960_4","swimmer_AP960","1.00× ≤4","1.00× All"]
        table("对比|指标|差值 pp|图像 95%|视频 95%（固定类别）|视频 95%（全部抽次按存在类）",
              [[p,f,r[f]["delta_pp"],ci(r[f].get("image95")),ci(r[f].get("cluster95")),ci(r[f].get("present_class95"))]
               for p,r in g["comparisons"].items() for f in metrics])
    lines.extend(["**极小召回的预算敏感性**。单元格为差值及按视频聚类的区间，val 行使用主报告图像区间。"])
    table("子集|对比|0.50×|1.00×|1.50×|2.00×",
          [[k,p,*[f'{v["delta_pp"]:+.4f} {ci(v["image95" if k=="val" else "cluster95"])}'
              for v in (r[f"{f:.2f}× ≤4"] for f in s.FACTORS)]] for k,g in sub.items() for p,r in g["comparisons"].items()])
    lines.extend(["横线表示未定义或未在原报告计算。AP960_4 表示四类。完整四档 FROC、四类 AP50@960 和 AP640 的聚类区间见 JSON。"])
    lines.extend(["", "## 5. 增强几何与原图细节", "",
        "下表来自冻结的 8,930 次训练主图几何回放。B 与 C 的 Mosaic 尺度相同，B 的像素来自低分插值。表中 C 只作两者共同几何过程的参照。原始极小指 s_ref≤4，入网极小按增强、裁切后的 s_in≤4 计，两者的分母和含义不同。"])
    table("策略|空窗数|空窗 %|框/图|原始极小存活 %|入网极小框|入网 >16|原图上 1/4 极小拼接裁出 %|swimmer 存活框",
          [[k,r["boxes_per_img"]["empty"],r["boxes_per_img"]["empty_pct"],r["boxes_per_img"]["mean"],
            r["s1_bins"]["le4"]["survival_rate_pct"],r["s2_bins"]["le4"]["count"],r["s2_bins"]["gt16"]["count"],
            r["spatial_tiny"]["all_q1"]["mosaic_cut_pct"],r["class_counts"]["swimmer"]] for k,r in result["simulation"].items()])
    lines.extend(["",
        "## 6. 拆解反例", "",
        "### 固定误报召回与 COCO AP", "",
        "FROC 在各组各自阈值下按同类 IoU≥0.5 匹配，预算约束全部类别及尺寸的 FP，分档以命中 GT 数除以该档 GT 数。COCO AP 使用 top300 导出的完整分数排序、尺寸忽略规则和 IoU 0.50–0.95，有 GT 的类别等权。一个工作点的命中数不决定整条精确率–召回率曲线。"])
    table("子集 / 尺寸|组|1× 阈值|实际 FP|命中/GT|召回 %|COCO AP50|COCO AP75|COCO AP",
          [[k+" "+size,name,r["froc"]["1.0"]["thr"],int(r["froc"]["1.0"]["fp"]),
            f'{int(r["froc"]["1.0"]["tps"][size])}/{g["distribution"]["All"]["bins"][size]}',
            r["froc"]["1.0"]["recalls"][size],*[r["coco"][size][f] for f in ("AP50","AP75","AP")]]
           for k,size in [("val",">24"),("video_gt15s","≤4")] for g in [sub[k]] for name,r in g["models"].items()])
    for k,size in [("val",">24"),("video_gt15s","≤4")]:
        g = sub[k]
        lines.append(f"**{k} {size} px 的逐类分解**")
        table("类别|GT|A 命中|C 命中|Tiny8 命中|A AP|C AP|Tiny8 AP|Tiny8−C AP",
              [[c,total,*[g["models"][m]["hits1x"][size][c][0] for m in ("A","C","Tiny8")],
                *values,values[2]-values[1]] for c in NAMES if (total:=g["distribution"][c]["bins"][size])
               for values in [[g["models"][m]["coco"][size]["by_class"][c]["AP"] for m in ("A","C","Tiny8")]]])
    lines.extend(["**大尺寸 swimmer 的误报复查**。另按 COCOeval 的 >24 px 忽略标志，在 IoU 0.50 下逐预测取非忽略项。使用各自 1× 阈值并另列同一 0.5 分数截面。局部 FP 口径与全局 FROC 不同，不能直接从全局预算相减。"])
    table("模型|工作点|分数阈值|TP|FP|精确率 %", large_swimmers(result))
    lines.extend(["",
        "### Swimmer 的分数排序与召回", "",
        "每个方法均按自身的 1× 阈值报告 swimmer。原生 AP 使用导出坐标，COCO、FROC 按冻结公式校正横坐标，两套 AP 不混用。"])
    table("子集|组|原生 AP50|原生 AP|COCO AP75|1× 全尺寸命中/GT|1× ≤4 命中/GT",
          [[k,m,r["960"]["per_class_map50"]["swimmer"],r["960"]["per_class_map5095"]["swimmer"],
            r["coco"]["All"]["by_class"]["swimmer"]["AP75"],
            *["/".join(map(str,r["hits1x"][size]["swimmer"])) for size in ("All","≤4")]]
           for k,g in sub.items() for m,r in g["models"].items() if m in ("C","Tiny8")])
    lines.extend(["## 7. 校准", "",
        "同类 IoU≥0.5、一对一匹配，保留分数 ≥0.1 的 TP 和 FP，分箱宽度 0.1。tiny_pred 按预测自身的参考短边分档。带符号差为平均分数减经验精确率，负值表示平均置信度偏低。ECE 对各箱取绝对差后加权，不能从带符号差直接还原。"])
    table("子集|组|全部 ECE %|全部带符号差 pp|极小预测数|极小 FP|极小 ECE %|极小带符号差 pp",
          [[k,m,100*a["ece"],100*(a["mean_score"]-a["precision"]),b["n"],b["fp"],100*b["ece"],
            100*(b["mean_score"]-b["precision"])] for k,g in sub.items() for m,r in g["models"].items()
           for a,b in [(r["all_pred"],r["tiny_pred"])]])
    return "\n".join(lines)


def save_md(result):
    text = render(result)
    with OUT.with_suffix(".md").open("x",encoding="utf8") as f:
        print(text,file=f)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    OUT = s.arguments(parser).output
    with patch.object(s.native_ap, "CLASS_NAMES", NAMES):
        save_md(save_json())
