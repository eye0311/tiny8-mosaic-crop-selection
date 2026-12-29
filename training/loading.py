# Adapted from Ultralytics 8.3.185 on 2026-12-29. AGPL-3.0. See THIRD_PARTY_NOTICES.md.
"""Stage-2 A/B/C runtime patch (process-local; does NOT modify ultralytics/ source files).

Modes (active during Mosaic stage: augment=True, rect=False, _mosaic_p>0, imgsz=640):
  - mode="A": Standard 640 loading via BaseDataset.load_image (cv2.INTER_LINEAR).
  - mode="B": 640-bottleneck interpolated to exact C target (w_C, h_C):
      Step 1: if max(w0, h0) > 640, resize orig -> (w_640, h_640) via cv2.INTER_LINEAR; else keep orig.
      Step 2: if (w_s1, h_s1) != (w_C, h_C), resize -> (w_C, h_C) via cv2.INTER_LINEAR.
      Note: (w_C, h_C) is computed directly from original (w0, h0) using C's exact ceil formula,
      preventing the 1 px height drift that occurs on 1,837/6,471 VisDrone train images under naive
      two-step ceil rounding. Zero extra RNG consumed -> B and C boxes/labels match identically (==0.0).
  - mode="C": Direct 960 loading from original image via cv2.INTER_LINEAR.

After close_mosaic triggers (epoch 91+), all three modes clear image buffers and revert to
identical standard 640 loading.

Optional decouple_dl_seed=True wraps build_dataloader so generator seed becomes
6148914691236517205 + seed * 1000003 + RANK. Default False for s0.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Literal, Optional

ZOOM_LONG_SIDE = 960
BASE_LONG_SIDE = 640
DATALOADER_BASE_SEED = 6148914691236517205
DATALOADER_SEED_STRIDE = 1000003

_STATE: dict = {}


def compute_rect_wh(w0: int, h0: int, long_side: int) -> tuple[int, int]:
    """Exact replica of BaseDataset.load_image rect_mode=True target (w, h)."""
    r = long_side / max(h0, w0)
    if r != 1:
        return min(math.ceil(w0 * r), long_side), min(math.ceil(h0 * r), long_side)
    return w0, h0


def apply(
    mode: Literal["A", "B", "C"],
    decouple_dl_seed: bool = False,
    seed_override: Optional[int] = None,
) -> dict:
    """Install in-process Stage-2 A/B/C patch. Must be called at module top-level on Windows."""
    if mode not in ("A", "B", "C"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'A', 'B', or 'C'")

    import cv2
    import numpy as np
    import torch
    import ultralytics
    import ultralytics.data as DATA_PKG
    from ultralytics.data import build as B_MOD
    from ultralytics.data import dataset as D_MOD
    from ultralytics.data.base import BaseDataset
    from ultralytics.models.yolo.detect import train as DET_TRAIN
    from ultralytics.utils import LOGGER, RANK
    from ultralytics.utils.patches import imread

    assert ultralytics.__version__ == "8.3.185", f"ultralytics requires 8.3.185, found {ultralytics.__version__}"

    if _STATE.get("applied"):
        if (
            _STATE.get("mode") == mode
            and _STATE.get("decouple_dl_seed") == decouple_dl_seed
            and _STATE.get("seed_override") == seed_override
        ):
            return _STATE
        raise RuntimeError("Loading patch already installed for a different recipe")

    assert list(inspect.signature(BaseDataset.load_image).parameters) == ["self", "i", "rect_mode"], (
        "BaseDataset.load_image unexpected signature"
    )
    assert D_MOD.YOLODataset.load_image is BaseDataset.load_image, (
        "YOLODataset overrides load_image"
    )
    assert "close_mosaic" in D_MOD.YOLODataset.__dict__ and "build_transforms" in D_MOD.YOLODataset.__dict__, (
        "YOLODataset missing close_mosaic / build_transforms"
    )

    orig_load = BaseDataset.load_image
    orig_close = D_MOD.YOLODataset.close_mosaic
    orig_build = D_MOD.YOLODataset.build_transforms
    orig_build_dl = B_MOD.build_dataloader

    def build_transforms(self, hyp=None):
        tf = orig_build(self, hyp)
        self._mosaic_p = float(getattr(hyp, "mosaic", 0.0))
        self._stage2_mode = mode
        self._stage2_seed = int(getattr(hyp, "seed", 0)) if hyp is not None else 0
        return tf

    def _load_raw_bgr(self, i: int):
        f, fn = self.im_files[i], self.npy_files[i]
        if fn.exists():
            try:
                im = np.load(fn)
            except Exception as e:
                LOGGER.warning(f"{self.prefix}Removing corrupt *.npy image file {fn} due to: {e}")
                Path(fn).unlink(missing_ok=True)
                im = imread(f, flags=self.cv2_flag)
        else:
            im = imread(f, flags=self.cv2_flag)
        if im is None:
            raise FileNotFoundError(f"Image Not Found {f}")
        return im

    def _cache_into_buffer(self, i: int, im, hw0: tuple[int, int]):
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = im, hw0, im.shape[:2]
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

    def load_image(self, i: int, rect_mode: bool = True):
        if self.augment and (not self.rect) and self.imgsz == BASE_LONG_SIDE and "_mosaic_p" not in self.__dict__:
            raise RuntimeError(
                "Missing _mosaic_p. Check build_transforms patch."
            )

        active_mosaic = bool(
            self.augment
            and (not self.rect)
            and self.__dict__.get("_mosaic_p", 0.0) > 0.0
            and self.imgsz == BASE_LONG_SIDE
        )
        if not active_mosaic:
            return orig_load(self, i, rect_mode)

        if mode == "A":
            im, hw0, hw = orig_load(self, i, rect_mode)
            return im, hw0, hw

        if mode == "C":
            self.imgsz = ZOOM_LONG_SIDE
            try:
                im, hw0, hw = orig_load(self, i, rect_mode)
            finally:
                self.imgsz = BASE_LONG_SIDE
            if not self.__dict__.get("_stage2_checked") and max(hw0) >= ZOOM_LONG_SIDE:
                if rect_mode:
                    assert max(hw) == ZOOM_LONG_SIDE, f"mode=C loading mismatch {hw0} -> {hw}"
                self._stage2_checked = True
            return im, hw0, hw

        # mode == "B": 640-bottleneck -> exact (w_C, h_C) via cv2.INTER_LINEAR
        cached_im = self.ims[i]
        if cached_im is not None:
            return cached_im, self.im_hw0[i], self.im_hw[i]

        im = _load_raw_bgr(self, i)
        h0, w0 = im.shape[:2]
        if rect_mode:
            w_c, h_c = compute_rect_wh(w0, h0, ZOOM_LONG_SIDE)
            if max(w0, h0) > BASE_LONG_SIDE:
                w_s1, h_s1 = compute_rect_wh(w0, h0, BASE_LONG_SIDE)
                im = cv2.resize(im, (w_s1, h_s1), interpolation=cv2.INTER_LINEAR)
            else:
                w_s1, h_s1 = w0, h0
            if (w_s1, h_s1) != (w_c, h_c):
                im = cv2.resize(im, (w_c, h_c), interpolation=cv2.INTER_LINEAR)
            assert im.shape[:2] == (h_c, w_c), f"mode=B shape mismatch {im.shape[:2]} != {(h_c, w_c)}"
        else:
            w_s1, h_s1 = (BASE_LONG_SIDE, BASE_LONG_SIDE) if max(w0, h0) > BASE_LONG_SIDE else (w0, h0)
            if (w0, h0) != (w_s1, h_s1):
                im = cv2.resize(im, (w_s1, h_s1), interpolation=cv2.INTER_LINEAR)
            im = cv2.resize(im, (ZOOM_LONG_SIDE, ZOOM_LONG_SIDE), interpolation=cv2.INTER_LINEAR)

        if im.ndim == 2:
            im = im[..., None]

        _cache_into_buffer(self, i, im, (h0, w0))
        hw = im.shape[:2]
        if not self.__dict__.get("_stage2_checked") and max(h0, w0) >= ZOOM_LONG_SIDE:
            if rect_mode:
                assert max(hw) == ZOOM_LONG_SIDE, f"mode=B interpolation mismatch {(h0, w0)} -> {hw}"
            self._stage2_checked = True
        return im, (h0, w0), hw

    def close_mosaic(self, hyp):
        orig_close(self, hyp)
        assert self.__dict__.get("_mosaic_p") == 0.0, f"mode={mode}: close_mosaic failed to reset _mosaic_p"
        assert self.cache in (False, None), f"mode={mode}: cache={self.cache}, buffer reset requires cache=False"
        n = len(self.ims)
        self.ims, self.im_hw0, self.im_hw = [None] * n, [None] * n, [None] * n
        self.buffer = []

    D_MOD.YOLODataset.build_transforms = build_transforms
    BaseDataset.load_image = load_image
    D_MOD.YOLODataset.close_mosaic = close_mosaic

    wrapped_build_dl = None
    if decouple_dl_seed:
        def build_dataloader_decoupled(
            dataset, batch: int, workers: int, shuffle: bool = True, rank: int = -1, drop_last: bool = False
        ):
            if not shuffle:
                return orig_build_dl(dataset, batch, workers, shuffle=False, rank=rank, drop_last=drop_last)
            import os
            from torch.utils.data import distributed

            batch_clamped = min(batch, len(dataset))
            nd = torch.cuda.device_count()
            nw = min(os.cpu_count() // max(nd, 1), workers)
            sampler = None if rank == -1 else distributed.DistributedSampler(dataset, shuffle=shuffle)
            s_val = int(seed_override) if seed_override is not None else int(getattr(dataset, "_stage2_seed", 0))
            new_seed = DATALOADER_BASE_SEED + s_val * DATALOADER_SEED_STRIDE + RANK
            gen = torch.Generator()
            gen.manual_seed(new_seed)
            return B_MOD.InfiniteDataLoader(
                dataset=dataset,
                batch_size=batch_clamped,
                shuffle=shuffle and sampler is None,
                num_workers=nw,
                sampler=sampler,
                pin_memory=B_MOD.PIN_MEMORY,
                collate_fn=getattr(dataset, "collate_fn", None),
                worker_init_fn=B_MOD.seed_worker,
                generator=gen,
                drop_last=drop_last,
            )

        B_MOD.build_dataloader = build_dataloader_decoupled
        DATA_PKG.build_dataloader = build_dataloader_decoupled
        DET_TRAIN.build_dataloader = build_dataloader_decoupled
        wrapped_build_dl = build_dataloader_decoupled

    _STATE.update(
        applied=True,
        mode=mode,
        decouple_dl_seed=decouple_dl_seed,
        seed_override=seed_override,
        load=load_image,
        close=close_mosaic,
        build=build_transforms,
        build_dl=wrapped_build_dl,
        orig_load=orig_load,
        orig_close=orig_close,
        orig_build=orig_build,
        orig_build_dl=orig_build_dl,
    )
    return _STATE
