"""Explicit --train for a single recipe or --dry-run for a CPU-only verification."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if not __package__ and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from training import recipes


def smoke(run, image):
    """Exercise the actual loader, four-way transform and buffer reset on a synthetic image."""
    from contextlib import ExitStack
    from unittest.mock import patch

    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.augment import Mosaic, RandomPerspective
    from ultralytics.data.base import BaseDataset
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils.torch_utils import init_seeds

    init_seeds(0, deterministic=True)
    with ExitStack() as stack:
        for cls, names in (
            (BaseDataset, ("load_image",)),
            (YOLODataset, ("build_transforms", "close_mosaic")),
            (Mosaic, ("__call__", "_mosaic4", "_cat_labels")),
            (RandomPerspective, ("__call__",)),
        ):
            for name in names:
                stack.enter_context(patch.object(cls, name, getattr(cls, name)))
        for mod in (recipes.loading, recipes.mosaic_selection, recipes.mosaic_all8):
            stack.enter_context(patch.dict(mod._STATE))
        augment = recipes.mosaic_all8 if run["method"] == "All8" else recipes.mosaic_selection
        trace = []
        stack.enter_context(patch.object(augment, "_DEBUG_TRACE", trace))
        recipes.activate(run)

        ds = YOLODataset.__new__(YOLODataset)
        boxes = np.array([[x, y, w, w] for x in (.2, .5, .8) for y in (.2, .5, .8)
                          for w in (.006, .02, .05)], dtype=np.float32)
        ds.labels = [dict(im_file="synthetic", shape=(721, 1280), normalized=True,
                          bbox_format="xywh", bboxes=boxes, cls=np.zeros((len(boxes), 1), np.float32))]
        ds.im_files, ds.npy_files = ["synthetic"], [image]
        ds.ims, ds.im_hw0, ds.im_hw = [None], [None], [None]
        ds.cache, ds.buffer, ds.max_buffer_length = False, [], 8
        ds.imgsz, ds.augment, ds.rect, ds.data = 640, True, False, {}
        ds.use_segments = ds.use_keypoints = ds.use_obb = False
        hyp = get_cfg(overrides=recipes.options(run, "synthetic", None, device="cpu"))
        ds.transforms = ds.build_transforms(hyp)
        assert ds.load_image(0)[2] == ((361, 640) if run["loading"] == "A" else (541, 960))
        batch = ds[0]
        assert batch["img"].shape == (3, 640, 640) and len(batch["bboxes"]) == len(batch["cls"]) > 0
        ds.close_mosaic(hyp)
        assert not ds.buffer and ds.load_image(0)[2] == (361, 640)
        if "K" in run:
            assert len(trace) == 1 and len(trace[0]["cands_tx"]) == run["K"]
            return trace[0]


def dry_run(pretrained):
    from copy import deepcopy
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch
    import ultralytics
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import init_seeds
    from training.initialization import build

    print(ultralytics.__file__, ultralytics.__version__)
    torch.set_num_threads(1)
    for run in recipes.RUNS.values():
        get_cfg(overrides=recipes.options(run, "synthetic", pretrained, device="cpu"))
    print("Validated recipes:", len(recipes.RUNS))
    for seed in (0, 1):
        opts = recipes.options(recipes.RUNS[f"stage3_M2_Tiny8_s{seed}"], "synthetic", pretrained, device="cpu")
        network = build(opts)
        if pretrained:
            network.load(str(pretrained))
        src = network.model
        init_seeds(seed, deterministic=True)
        target = DetectionModel(deepcopy(src.yaml), nc=10, ch=3, verbose=False)
        target.load(src, verbose=False)
        assert target.stride.tolist() == [4, 8, 16, 32]
        params = [sum(p.numel() for p in m.parameters()) for m in (src, target)]
        assert params == [9502256, 9453400]
        tensors = {k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in target.state_dict().items()}
        digest = hashlib.sha256(json.dumps(tensors, sort_keys=True).encode()).hexdigest()
        if pretrained:
            expected = ("79a8776259b61816934d70373f3172722cde45182c7ecb86a4087f8c823a7ee5",
                        "1b7f2542019b1886543c6a6405c5f50802b4cddc0c02f87d3cce735d527cc139")
            assert len(tensors) == 563 and digest == expected[seed]
        print(f"seed={seed} params(80,10)={params} tensors={len(tensors)} sha256={digest}")
    with TemporaryDirectory() as tmp:
        image = Path(tmp) / "synthetic.npy"
        np.save(image, np.random.default_rng(0).integers(256, size=(721, 1280, 3), dtype=np.uint8))
        for run in recipes.RUNS.values():
            if run["dataset"] == "visdrone" and run["p2"] and not run["seed"] and run["loading"] != "native":
                smoke(run, image)
                print(run["method"], "OK")
    assert not torch.cuda.is_initialized()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--run", choices=recipes.RUNS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    args = parser.parse_args()
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(YOLO_OFFLINE="true", NO_ALBUMENTATIONS_UPDATE="1")
    import ultralytics

    if ultralytics.__version__ != recipes.CONFIG["ultralytics"]:
        parser.error("Requires ultralytics==" + recipes.CONFIG["ultralytics"])
    if args.pretrained and hashlib.sha256(args.pretrained.read_bytes()).hexdigest() != recipes.CONFIG["pretrained_sha256"]:
        parser.error("Expected the specified YOLO11s checkpoint checksum")
    if args.dry_run:
        return dry_run(args.pretrained)
    if not args.run or not args.data or not args.data.is_file() or not args.pretrained:
        parser.error("--train requires --run, --data (local YAML), and --pretrained")
    if (args.project / args.run).exists():
        raise FileExistsError(args.project / args.run)

    from training.initialization import build

    run = recipes.RUNS[args.run]
    os.environ["TINY8_SPAWN_RECIPE"] = args.run
    recipes.activate(run)
    if run["loading"] == "native":
        from training import resources  # registers epoch resource callbacks
    opts = recipes.options(run, args.data, args.pretrained, args.device, args.project)
    build(opts).train(**opts)


if __name__ == "__main__":
    main()
elif __name__ == "__mp_main__" and "TINY8_SPAWN_RECIPE" in os.environ:
    recipes.activate(recipes.RUNS[os.environ["TINY8_SPAWN_RECIPE"]])
