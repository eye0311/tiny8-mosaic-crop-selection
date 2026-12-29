"""One frozen experiment per process. The loader hooks also run in spawn workers."""
import json
from pathlib import Path

from . import kim_scale_mosaic, loading, mosaic_all8, mosaic_selection, select_mosaic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf8"))
RUNS = {r["name"]: r for r in CONFIG["runs"]}


def options(run, data, pretrained, device="0", project="runs/detect"):
    model = ROOT / CONFIG["models"]["p2"] if run["p2"] else CONFIG["models"]["no_p2"]
    return {
        **CONFIG["common"],
        **{k: run[k] for k in ("seed", "imgsz", "batch", "multi_scale", "name")},
        "model": str(model), "data": str(data), "pretrained": str(pretrained),
        "device": device, "project": str(project),
    }


def activate(run):
    method, seed = run["method"], run["seed"]
    dl = dict(decouple_dl_seed=bool(seed), seed_override=seed or None)
    if run["loading"] == "native":
        if seed:
            from ultralytics.data.base import BaseDataset
            from ultralytics.data.dataset import YOLODataset

            state = loading.apply("A", **dl)
            # Full960 / MultiScale only change the loader generator for seed 1.
            BaseDataset.load_image = state["orig_load"]
            YOLODataset.build_transforms = state["orig_build"]
            YOLODataset.close_mosaic = state["orig_close"]
    elif method == "All8":
        mosaic_all8.apply("M2_All8", k_candidates=run["K"], **dl)
    elif method == "Rand8":
        mosaic_selection.apply("M2_Rand8", k_candidates=run["K"], **dl)
    elif method.startswith("Tiny"):
        mosaic_selection.apply("M2_Tiny8", k_candidates=run["K"], tiny_thr=run["tau"], **dl)
    else:
        loading.apply(run["loading"], **dl)
        if method == "Select":
            select_mosaic.apply()
        elif method == "Kim":
            kim_scale_mosaic.apply()
