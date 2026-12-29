"""Two distinct GPU protocols, real training steps and no-update assignment accounting."""
import argparse
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import gc
import hashlib
import json
import os
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
from pathlib import Path
from training import initialization, recipes
DIGEST = ("79a8776259b61816934d70373f3172722cde45182c7ecb86a4087f8c823a7ee5",
          "1b7f2542019b1886543c6a6405c5f50802b4cddc0c02f87d3cce735d527cc139")
import numpy as np

STEM = "vram_and_assigner_probe"
METHODS = ("A","C","All8","Tiny8","Full960")
WARM, STEPS, BATCHES = 5,20,50


@contextmanager
def isolated():
    """The frozen installers bind methods on classes. Restore all objects between probe arms."""
    from training import loading as abc
    from training import mosaic_selection as tiny
    from training import mosaic_all8 as all8
    import ultralytics.data as data
    from ultralytics.data import build, augment as aug
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.base import BaseDataset
    from ultralytics.models.yolo.detect import train
    with ExitStack() as stack:
        for module in (abc,tiny,all8):
            stack.enter_context(patch.dict(module._STATE, clear=True))
        for obj,names in ((BaseDataset,["load_image"]), (YOLODataset,["build_transforms","close_mosaic"]),
                          (aug.Mosaic,["__call__","_mosaic4","_cat_labels"]),
                          (aug.RandomPerspective,["__call__"]),
                          (data,["build_dataloader"]),(train,["build_dataloader"]),(build,["build_dataloader"])):
            for name in names:
                stack.enter_context(patch.object(obj,name,getattr(obj,name)))
        yield


def install(method):
    if method in ("A","C"):
        from training import loading
        loading.apply(method)
    elif method=="All8":
        from training import mosaic_all8
        mosaic_all8.apply("M2_All8")
    elif method=="Tiny8":
        from training import mosaic_selection
        mosaic_selection.apply("M2_Tiny8")
    else:
        assert method=="Full960"


def digest(model):
    hashes = {k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
              for k,v in model.state_dict().items()}
    return len(hashes),hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def initial(opts):
    """Mirror the local CLI's two seeded constructions before any optimizer or training code."""
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import init_seeds
    src = initialization.build(opts).load(opts["pretrained"]).model
    init_seeds(opts["seed"],deterministic=True)
    model = DetectionModel(deepcopy(src.yaml),nc=10,ch=3,verbose=False)
    model.load(src,verbose=False)
    model.args = get_cfg(overrides=opts)
    assert model.model[-1].nc==10 and model.stride.tolist()==[4,8,16,32]
    assert digest(model)==(563,DIGEST[opts["seed"]])
    return model


def loader(opts):
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect.train import build_dataloader
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(0,deterministic=True)
    data = yaml.safe_load(Path(opts["data"]).read_text("utf8"))
    assert not data.get("test") and len(data["names"])==10
    opts = dict(opts,workers=0)
    from diagnostics.geometry_replay import ReplayDataset
    root = Path(data["path"])
    if not root.is_absolute():
        root = Path(opts["data"]).parent / root
    ds = ReplayDataset(img_path=str(root/"images/train"), imgsz=opts["imgsz"],
                       batch_size=opts["batch"], augment=True, hyp=get_cfg(overrides=opts),
                       cache=False, pad=0., data=dict(root=root, nc=10, channels=3, names=data["names"]))
    assert len(ds)==6471
    return iter(build_dataloader(ds,batch=opts["batch"],workers=0,shuffle=True,rank=-1))


def transfer(batch,device):
    for k in ("img","cls","bboxes","batch_idx"):
        batch[k] = batch[k].to(device)
    batch["img"] = batch["img"].float()/255
    return batch


def train_window(opts, device):
    import torch
    from ultralytics.engine.trainer import BaseTrainer
    model = initial(opts).to(device).train()
    optimizer = BaseTrainer.build_optimizer(None,model,name="SGD",lr=.01,momentum=.937,decay=.0005)
    scaler = torch.amp.GradScaler("cuda",init_scale=256.)
    stream = loader(opts)
    steps = []
    hook = optimizer.register_step_post_hook(lambda *_: steps.append(1))
    for i in range(WARM+STEPS):
        if i==WARM:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            steps.clear()
        batch = transfer(next(stream),device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            loss = model(batch)[0].sum()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        scaler.step(optimizer)
        scaler.update()
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError("non-finite loss in memory window")
        del loss,batch
    torch.cuda.synchronize(device)
    hook.remove()
    return dict(imgsz=opts["imgsz"],batch=opts["batch"],warmup=WARM,steps=STEPS,optimizer_updates=len(steps),
                peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20)


def trace_original():
    """Carry a per-Mosaic exposure ID through both native masks, remove it before Format."""
    from ultralytics.data.augment import Mosaic,RandomPerspective
    from training.mosaic_selection import _compute_orig_sref
    mosaic,affine = Mosaic._mosaic4,RandomPerspective.__call__
    traces = []
    def tagged(self,labels):
        patches = [labels,*labels["mix_labels"]]
        refs = np.concatenate([_compute_orig_sref(p) for p in patches])
        names = [Path(p["im_file"]).stem for p in patches]
        start = 0
        for p in patches:
            end = start+len(p["cls"])
            p["cls"] = np.column_stack((p["cls"],np.arange(start,end,dtype=np.float32)))
            start = end
        traces.append(dict(names=names,ref=refs))
        return mosaic(self,labels)

    def tracked(self,labels):
        out = affine(self,labels)
        assert out["cls"].shape[1] == 2
        ids = out["cls"][:,1].astype(int)
        out["cls"] = out["cls"][:,:1].copy()
        tr = traces[-1]
        tr.update(ids=ids,cls=out["cls"].ravel().copy())
        assert len(np.unique(ids))==len(ids) and (ids<len(tr["ref"])).all()
        return out
    Mosaic._mosaic4,RandomPerspective.__call__ = tagged,tracked
    return traces


def assignments(model, criterion, batch, traces):
    import torch
    captured = []
    def observe(_module,inputs,result):
        # target_gt_idx is local to each image, not a flattened batch index.
        fg,idx = result[3:5]
        bi, ai = torch.where(fg.bool())
        captured.append((bi.cpu().numpy(),ai.cpu().numpy(),idx[bi,ai].long().cpu().numpy(),fg.shape[1]))
    hook = criterion.assigner.register_forward_hook(observe)
    try:
        with torch.no_grad():
            preds = model(batch["img"])
            criterion(preds,batch)
    finally:
        hook.remove()
    assert len(captured)==1 and len(traces)==len(batch["img"])
    bi,ai,gi,n = captured[0]
    feats = preds[1] if isinstance(preds,tuple) else preds
    limits = np.cumsum([f.shape[-1]*f.shape[-2] for f in feats])
    assert len(limits)==4 and n==limits[-1] and model.stride.tolist()==[4,8,16,32]
    heads = np.searchsorted(limits,ai,side="right")
    labels = batch["cls"].flatten().cpu().numpy()
    indices = batch["batch_idx"].cpu().numpy()
    tiny_heads = np.zeros(4,int)
    counts = []
    for i,tr in enumerate(traces):
        np.testing.assert_array_equal(labels[indices==i],tr["cls"])
        use = bi==i
        orig = tr["ids"][gi[use]]
        tiny = tr["ref"]<=4
        tiny_heads += np.bincount(heads[use][tiny[orig]],minlength=4)
        counts.extend(np.bincount(orig,minlength=len(tiny))[tiny].tolist())
    assert sum(counts)==tiny_heads.sum()
    return counts,tiny_heads,np.bincount(heads,minlength=4)


def summary(counts,tiny_heads,all_heads,surv):
    hist = np.bincount(counts)
    hit = int(np.count_nonzero(counts))
    assert sum(counts)==sum(tiny_heads) and hit<=surv<=len(counts)
    return dict(original_tiny=len(counts),surviving_tiny=surv,hit=hit,
                mean_pos=float(np.mean(counts)),hit_pct=100*hit/len(counts),hit_surv_pct=100*hit/surv,
                pos_tiny=int(sum(counts)),pos_total=int(all_heads.sum()),
                tiny_share_pct=float(100*tiny_heads.sum()/all_heads.sum()),histogram=hist.tolist(),
                heads_tiny=tiny_heads.tolist(),heads_all=all_heads.tolist(),
                tiny_distribution_pct=(100*tiny_heads/max(tiny_heads.sum(),1)).tolist(),
                tiny_share_by_head_pct=(100*tiny_heads/np.maximum(all_heads,1)).tolist())


def diagnose(checkpoint,opts,device):
    import torch
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.loss import v8DetectionLoss
    init = initial(opts).to(device).eval()
    final = attempt_load_one_weight(str(checkpoint),device=device,fuse=False)[0].float().eval()
    final.args = init.args
    models = {"init":init,"last":final}
    losses = {key:v8DetectionLoss(model) for key,model in models.items()}
    traces = trace_original()
    stream = loader(opts)
    tiny = {k:np.zeros(4,int) for k in models}
    total = {k:np.zeros(4,int) for k in models}
    counts = {k:[] for k in models}
    source, exposed = hashlib.sha256(), hashlib.sha256()
    survivors = 0
    for _ in range(BATCHES):
        traces.clear()
        batch = transfer(next(stream),device)
        assert len(traces)==8
        for tr in traces:
            source.update(json.dumps(tr["names"]).encode())
            exposed.update(tr["ref"].tobytes())
            survivors += int((tr["ref"][tr["ids"]]<=4).sum())
        for k,model in models.items():
            values,th,ah = assignments(model,losses[k],batch,traces)
            counts[k].extend(values)
            tiny[k] += th
            total[k] += ah
    return dict(source_sha=source.hexdigest(),ref_sha=exposed.hexdigest(),
                **{k:summary(counts[k],tiny[k],total[k],survivors) for k in models})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu-probe", required=True, action="store_true",
                        help="Includes real SGD steps on disposable model copies")
    for name in ("data", "pretrained", "a", "c", "all8", "tiny8", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not all(path.is_file() for key, path in vars(args).items() if key not in ("output","run_gpu_probe")):
        parser.error("Supply local data YAML, pretrained weights and all four final checkpoints")
    import torch
    import cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda:0")
    profiles, diagnostics = {}, {}
    opts = recipes.options(recipes.RUNS["stage4_p0_Tiny4_s0"], args.data, args.pretrained)
    opts["workers"] = 0
    for protocol,methods in (("A",METHODS),("B",METHODS[:-1])):
        for method in methods:
            print(protocol,method,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            with isolated():
                install(method)
                if protocol=="A":
                    config = dict(opts,imgsz=960,batch=4) if method=="Full960" else opts
                    profiles[method] = train_window(config,device)
                else:
                    diagnostics[method] = diagnose(getattr(args, method.lower()),opts,device)
    for field in ("source_sha","ref_sha"):
        assert len({v[field] for v in diagnostics.values()})==1, "different Mosaic input sequence"
    with args.output.open("x", encoding="utf8") as out:
        result = dict(gpu=torch.cuda.get_device_name(device),protocol_A=profiles,protocol_B=diagnostics,
                      batches=BATCHES,batch=8,heads=["P2","P3","P4","P5"])
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)


if __name__=="__main__":
    main()
