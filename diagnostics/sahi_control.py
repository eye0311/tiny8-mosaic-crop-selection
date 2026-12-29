"""SAHI-style 640 slices plus whole image, class-aware NMS. No external SAHI dependency."""
import argparse
import gc
import os
import sys
from time import perf_counter

sys.dont_write_bytecode = True
from pathlib import Path
import json
STEM = "sahi_benchmark"


def starts(n):
    end = max(0,n-640)
    return [*range(0,end,512),end]


def slices(image):
    h,w0 = image.shape[:2]
    # Align the last tile to the edge, increasing overlap there. Include the complete image once.
    yield image,0,0
    if max(h,w0)>640:
        for y in starts(h):
            for x in starts(w0):
                yield image[y:y+640,x:x+640],x,y


def merge(parts, height, width):
    import torch
    from torchvision.ops import batched_nms
    det = torch.cat(parts).float()
    det[:,0:4:2].clamp_(0,width)
    det[:,1:4:2].clamp_(0,height)
    det = det[(det[:,2]>det[:,0]) & (det[:,3]>det[:,1])]
    ids = batched_nms(det[:,:4],det[:,4],det[:,5].long(),.7)
    return det[ids[:1000]]


def predict(model, image, device):
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    lb = LetterBox(new_shape=(640,640),auto=False,scaleup=True)
    parts = []
    for tile,x,y in slices(image):
        padded = lb(image=tile)
        tensor = torch.from_numpy(np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)))
        tensor = tensor[None].to(device)
        tensor = (tensor.half() if device.type=="cuda" else tensor.float())/255
        raw = model(tensor)
        det = ops.non_max_suppression(raw,conf_thres=.001,iou_thres=.7,nc=10,
                                      multi_label=True,max_det=1000)[0].float()
        ops.scale_boxes(padded.shape[:2],det[:,:4],tile.shape)
        det[:,0:4:2] += x
        det[:,1:4:2] += y
        parts.append(det)
    merged = merge(parts,*image.shape[:2]).cpu().tolist()
    return [dict(xyxy=d[:4],score=d[4],cls=int(d[5])) for d in merged], len(parts)


def benchmark(weights, files, device):
    import torch
    import numpy as np
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.patches import imread
    model,_ = attempt_load_one_weight(str(weights),device=device,fuse=True)
    del _
    model.eval().half()
    assert len(model.names)==10
    elapsed, pipeline, views, records = [], [], [], {}
    with torch.inference_mode():
        for _ in range(3):
            predict(model,imread(str(files[0])),device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for path in files:
            start = perf_counter()
            image = imread(str(path))
            loaded = perf_counter()
            pred,n = predict(model,image,device)
            torch.cuda.synchronize(device)
            stop = perf_counter()
            elapsed.append(1000*(stop-start))
            pipeline.append(1000*(stop-loaded))
            views.append(n)
            records[path.stem] = dict(predictions=pred, ori_width=image.shape[1], ori_height=image.shape[0])
    info = dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
                median_no_disk_ms=float(np.median(pipeline)),mean_views=float(np.mean(views)),
                peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20)
    return records,info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("visdrone-root", "annotations", "a", "tiny8", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    weights = {"A":args.a, "Tiny8":args.tiny8}
    if not all(p.is_file() for p in weights.values()):
        parser.error("Supply two local checkpoints")
    files = sorted((args.visdrone_root / "images/val").glob("*.jpg"))
    assert len(files) == 548
    import torch
    import yaml
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    records, cost = {}, {}
    for key in ("A","Tiny8"):
        gc.collect()
        torch.cuda.empty_cache()
        records[key],cost[key] = benchmark(weights[key],files,device)
    # CPU-only frozen analyzers explicitly hide CUDA. Import after both GPU benchmarks.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from evaluation import size_ap as sizes
    from evaluation.analyze_blind import ground_truth
    from evaluation.native_ap import native
    from evaluation.fixed_fp import operating_points
    from evaluation.official_igr import official
    g, ann, inventory = ground_truth(records["A"], args.annotations)
    masks = sizes.setup(g)
    assert set(g.ids)==set(records["A"])
    rows = {}
    for key,rec in records.items():
        ap,_ = native(rec,g)
        ops,_,_ = operating_points(rec,g,masks,13503)
        rows[key] = dict(sliced=dict(native=ap,official=official(rec,ann,inventory),coco=sizes.size_ap(rec)),**ops)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(dict(gpu=gpu,cost=cost,models=rows,inventory=inventory), out,
                  ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
