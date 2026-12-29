"""Seed before model creation and transfer compatible Detect tensors across layer indices."""
from ultralytics import YOLO
from ultralytics.nn.tasks import BaseModel, Detect
from ultralytics.utils.torch_utils import init_seeds, intersect_dicts

_upstream_load = BaseModel.load


def _load(self, weights, verbose=True):
    _upstream_load(self, weights, verbose)
    source = weights["model"] if isinstance(weights, dict) else weights
    if isinstance(source, BaseModel):
        src, dst = source.model[-1], self.model[-1]
        if type(src) is type(dst) is Detect and src.i != dst.i:
            # P2 insertion moves Detect from layer 23 to layer 26.
            shared = intersect_dicts(src.state_dict(), dst.state_dict())
            dst.load_state_dict(shared, strict=False)


def build(opts):
    BaseModel.load = _load
    init_seeds(opts["seed"], deterministic=opts["deterministic"])
    return YOLO(opts["model"], task="detect")
