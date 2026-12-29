# Adapted from Ultralytics 8.3.185 on 2026-12-29. AGPL-3.0. See THIRD_PARTY_NOTICES.md.
"""Stage-3 M2 crop-selection runtime patch (process-local; does NOT modify ultralytics/ source).

Builds strictly on Stage-2 mode="C" (direct 960 loading during Mosaic stage, standard 640 after
close_mosaic) and adds single-point M2 window translation selection inside RandomPerspective:
  - mode="M2_Rand8": K=8 (tx, ty) candidates (candidate 0 = default);
                     picks uniformly at random without using GT (equal-K random control).
  - mode="M2_Tiny8": Same K=8 candidate pool (bit-identical RNG stream to M2_Rand8);
                     if Mosaic has raw s_ref <= 4.0 GT, picks candidate maximizing surviving
                     s_ref <= 4.0 GT after box_candidates(wh>2, area>0.10, ar<100) (ties -> first maximum);
                     otherwise falls back to candidate 0 (default).

Global Python/NumPy RNG consumption matches stage2_C_orig960_s0 identically.
M2 candidate sampling uses an isolated local random.Random(torch.initial_seed() ^ 0x5A3C9E17).
Once close_mosaic triggers (epoch 91+), all modes revert cleanly to standard 640 loading and
unmodified RandomPerspective (bit-identical to stage2_A/B/C).
"""
from __future__ import annotations

import inspect
import math
import random
from typing import Literal, Optional

M2_K = 8
M2_TINY_THR = 4.0
M2_RNG_XOR = 0x5A3C9E17

_STATE: dict = {}
_DEBUG_TRACE: Optional[list] = None  # Only populated when explicitly enabled by CPU selfcheck


def enable_debug_trace(enabled: bool = True) -> list:
    """Self-check helper: capture per-sample M2 candidate pools & geometry without affecting RNG."""
    global _DEBUG_TRACE
    _DEBUG_TRACE = [] if enabled else None
    return _DEBUG_TRACE


def get_debug_trace() -> Optional[list]:
    return _DEBUG_TRACE


def _compute_orig_sref(patch: dict) -> "np.ndarray":
    """Compute reference 640 short side s_ref = min(w_orig, h_orig) * 640 / max(w0, h0) as float32."""
    import numpy as np

    h0, w0 = patch["ori_shape"]
    inst = patch["instances"]
    nb = len(inst)
    if nb == 0:
        return np.zeros((0,), dtype=np.float32)

    bboxes = np.asarray(inst.bboxes, dtype=np.float64).reshape(-1, 4)
    fmt = inst._bboxes.format
    if fmt == "xywh":
        bw, bh = bboxes[:, 2], bboxes[:, 3]
    elif fmt == "xyxy":
        bw, bh = bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1]
    elif fmt == "ltwh":
        bw, bh = bboxes[:, 2], bboxes[:, 3]
    else:
        raise ValueError(f"Unexpected bbox format in Mosaic: {fmt}")

    if inst.normalized:
        w_orig = bw * float(w0)
        h_orig = bh * float(h0)
    else:
        rh, rw = patch["img"].shape[:2]
        w_orig = bw * (float(w0) / float(rw))
        h_orig = bh * (float(h0) / float(rh))

    s_ref = np.minimum(w_orig, h_orig) * (640.0 / float(max(w0, h0)))
    return s_ref.astype(np.float32)


def apply(
    mode: Literal["M2_Rand8", "M2_Tiny8"],
    decouple_dl_seed: bool = False,
    seed_override: Optional[int] = None,
    k_candidates: int = M2_K,
    tiny_thr: float = M2_TINY_THR,
) -> dict:
    """Install Stage-3 M2 runtime patch on top of Stage-2 mode='C'. Call at module top-level."""
    if mode not in ("M2_Rand8", "M2_Tiny8"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'M2_Rand8' or 'M2_Tiny8'")
    assert k_candidates >= 2, f"k_candidates must be >= 2, got {k_candidates}"

    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics.data import augment as AUG_MOD
    from ultralytics.utils.instance import Instances

    from . import loading

    assert ultralytics.__version__ == "8.3.185", f"Unexpected ultralytics version: {ultralytics.__version__}"

    if _STATE.get("applied"):
        if (
            _STATE.get("mode") == mode
            and _STATE.get("decouple_dl_seed") == decouple_dl_seed
            and _STATE.get("seed_override") == seed_override
            and _STATE.get("k_candidates") == k_candidates
            and _STATE.get("tiny_thr") == tiny_thr
        ):
            return _STATE
        raise RuntimeError(
            f"stage3_m2_patch already applied with mode={_STATE.get('mode')}, cannot switch to mode={mode}"
        )

    # 1. Reuse Stage-2 mode="C" (direct 960 loading during Mosaic + close_mosaic reset + optional DL seed)
    s2_state = loading.apply(
        mode="C",
        decouple_dl_seed=decouple_dl_seed,
        seed_override=seed_override,
    )

    MosaicCls = AUG_MOD.Mosaic
    RPCls = AUG_MOD.RandomPerspective
    assert "_mosaic4" in MosaicCls.__dict__ and "_cat_labels" in MosaicCls.__dict__
    assert "__call__" in RPCls.__dict__ and "affine_transform" in RPCls.__dict__
    assert list(inspect.signature(RPCls.__call__).parameters) == ["self", "labels"]

    orig_mosaic4 = MosaicCls._mosaic4
    orig_cat_labels = MosaicCls._cat_labels
    orig_rp_call = RPCls.__call__

    def patched_mosaic4(self, labels):
        # Attach original s_ref to each of the 4 source patches before _update_labels alters coords
        patches = [labels, *labels["mix_labels"][:3]]
        for p in patches:
            p["_orig_sref"] = _compute_orig_sref(p)

        if _DEBUG_TRACE is not None:
            # Peek exact quad image files & random state non-invasively (no RNG calls!)
            im_files = [str(p.get("im_file", "")) for p in patches]
            rng_before = random.getstate()
            yc_peek = int(random.uniform(-self.border[0], 2 * self.imgsz + self.border[0]))
            xc_peek = int(random.uniform(-self.border[1], 2 * self.imgsz + self.border[1]))
            random.setstate(rng_before)
            labels["_m2_dbg_mos"] = {"im_files": im_files, "xc": xc_peek, "yc": yc_peek}

        out = orig_mosaic4(self, labels)
        if _DEBUG_TRACE is not None and "_m2_dbg_mos" in labels:
            out["_m2_dbg_mos"] = labels.pop("_m2_dbg_mos")
        return out

    def patched_cat_labels(self, mosaic_labels):
        has_sref = len(mosaic_labels) > 0 and all("_orig_sref" in m for m in mosaic_labels)
        if has_sref:
            imgsz = self.imgsz * 2
            sref_list = [m.pop("_orig_sref") for m in mosaic_labels]
            sref_all = np.concatenate(sref_list, axis=0) if sref_list else np.zeros((0,), dtype=np.float32)
            # Replicate exact clip + remove_zero_area_boxes mask before calling orig_cat_labels
            box_list = [np.asarray(m["instances"].bboxes, dtype=np.float32).reshape(-1, 4) for m in mosaic_labels]
            all_boxes = np.concatenate(box_list, axis=0) if box_list else np.zeros((0, 4), dtype=np.float32)
            if len(all_boxes):
                clipped = all_boxes.copy()
                clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, imgsz)
                clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, imgsz)
                good = ((clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])) > 0
            else:
                good = np.zeros((0,), dtype=bool)
            out = orig_cat_labels(self, mosaic_labels)
            kept_sref = sref_all[good]
            assert len(kept_sref) == len(out["instances"]) == len(out["cls"]), (
                f"s_ref sync mismatch: {len(kept_sref)} vs {len(out['instances'])}"
            )
            out["_orig_sref"] = kept_sref
            return out

        for m in mosaic_labels:
            m.pop("_orig_sref", None)
        return orig_cat_labels(self, mosaic_labels)

    def patched_rp_call(self, labels):
        # Always pop helper keys cleanly so downstream transforms never see extra dict keys
        orig_sref = labels.pop("_orig_sref", None)
        dbg_mos = labels.pop("_m2_dbg_mos", None)

        if self.pre_transform and "mosaic_border" not in labels:
            return orig_rp_call(self, labels)

        img_in = labels["img"]
        border_peek = labels.get("mosaic_border", self.border)
        m2_active = (
            orig_sref is not None
            and border_peek == (-320, -320)
            and img_in.shape[0] == 1280
            and img_in.shape[1] == 1280
        )
        if not m2_active:
            return orig_rp_call(self, labels)

        # --- Active Mosaic M2 path: mirrors RandomPerspective.__call__ + affine_transform verbatim ---
        labels.pop("ratio_pad", None)
        img = labels["img"]
        cls = labels["cls"]
        instances = labels.pop("instances")
        instances.convert_bbox(format="xyxy")
        instances.denormalize(*img.shape[:2][::-1])

        border = labels.pop("mosaic_border", self.border)
        self.size = img.shape[1] + border[1] * 2, img.shape[0] + border[0] * 2  # (640, 640)
        size_w, size_h = self.size
        assert len(orig_sref) == len(instances.bboxes), (
            f"orig_sref length {len(orig_sref)} != instances {len(instances.bboxes)}"
        )

        # Step 1: Consume EXACT same 8 global random.uniform draws as Ultralytics affine_transform
        C_mat = np.eye(3, dtype=np.float32)
        C_mat[0, 2] = -img.shape[1] / 2
        C_mat[1, 2] = -img.shape[0] / 2

        P_mat = np.eye(3, dtype=np.float32)
        P_mat[2, 0] = random.uniform(-self.perspective, self.perspective)
        P_mat[2, 1] = random.uniform(-self.perspective, self.perspective)

        R_mat = np.eye(3, dtype=np.float32)
        a = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(1 - self.scale, 1 + self.scale)
        R_mat[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=scale)

        S_mat = np.eye(3, dtype=np.float32)
        S_mat[0, 1] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)
        S_mat[1, 0] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)

        T_mat = np.eye(3, dtype=np.float32)
        tx_def = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size_w
        ty_def = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size_h

        # Step 2: Isolated local RNG keyed by worker's torch.initial_seed() (zero global RNG side-effect)
        cur_seed = int(torch.initial_seed())
        if getattr(self, "_m2_rng_seed", None) != cur_seed:
            self._m2_rng_seed = cur_seed
            self._m2_rng = random.Random(cur_seed ^ M2_RNG_XOR)
        local_rng = self._m2_rng

        t_lo = size_w * (1.0 - scale)
        t_hi = size_w * scale
        if t_lo > t_hi:
            t_lo = t_hi = 0.5 * size_w

        cands_tx = [float(tx_def)]
        cands_ty = [float(ty_def)]
        for _ in range(k_candidates - 1):
            cands_tx.append(local_rng.uniform(t_lo, t_hi))
            cands_ty.append(local_rng.uniform(t_lo, t_hi))
        # ALWAYS draw rand_pick for BOTH modes so M2_Rand8 & M2_Tiny8 keep identical candidate pools
        rand_pick = local_rng.randint(0, k_candidates - 1)

        # Step 3: Pick winning (tx, ty)
        M_base = S_mat @ R_mat @ P_mat @ C_mat
        tmask = orig_sref <= tiny_thr
        has_tiny = bool(np.any(tmask))

        if mode == "M2_Rand8":
            chosen_idx = rand_pick
        else:
            # mode == "M2_Tiny8"
            if not has_tiny:
                chosen_idx = 0
            else:
                tb = instances.bboxes[tmask]  # (M, 4) float32
                tb_base = self.apply_bboxes(tb, M_base)  # untranslated (tx=0, ty=0)
                w1 = (tb[:, 2] - tb[:, 0]) * np.float32(scale)
                h1 = (tb[:, 3] - tb[:, 1]) * np.float32(scale)
                a1 = w1 * h1  # (M,)

                tx_arr = np.asarray(cands_tx, dtype=np.float32)[:, None]  # (K, 1)
                ty_arr = np.asarray(cands_ty, dtype=np.float32)[:, None]

                x1 = np.clip(tb_base[None, :, 0] + tx_arr, 0.0, float(size_w))
                y1 = np.clip(tb_base[None, :, 1] + ty_arr, 0.0, float(size_h))
                x2 = np.clip(tb_base[None, :, 2] + tx_arr, 0.0, float(size_w))
                y2 = np.clip(tb_base[None, :, 3] + ty_arr, 0.0, float(size_h))

                w2 = x2 - x1
                h2 = y2 - y1
                eps = np.float32(1e-16)
                ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
                keep_c = (w2 > 2.0) & (h2 > 2.0) & ((w2 * h2) / (a1[None, :] + eps) > 0.10) & (ar < 100.0)
                counts = np.sum(keep_c, axis=1)
                chosen_idx = int(np.argmax(counts))  # ties automatically prefer index 0 (default)

        T_mat[0, 2] = cands_tx[chosen_idx]
        T_mat[1, 2] = cands_ty[chosen_idx]
        M = T_mat @ M_base

        # Step 4: Exact Ultralytics warp, bbox transform, clip & box_candidates filter
        if (border[0] != 0) or (border[1] != 0) or (M != np.eye(3)).any():
            if self.perspective:
                img = cv2.warpPerspective(img, M, dsize=self.size, borderValue=(114, 114, 114))
            else:
                img = cv2.warpAffine(img, M[:2], dsize=self.size, borderValue=(114, 114, 114))
            if img.ndim == 2:
                img = img[..., None]

        bboxes = self.apply_bboxes(instances.bboxes, M)
        segments = instances.segments
        keypoints = instances.keypoints
        if len(segments):
            bboxes, segments = self.apply_segments(segments, M)
        if keypoints is not None:
            keypoints = self.apply_keypoints(keypoints, M)

        new_instances = Instances(bboxes, segments, keypoints, bbox_format="xyxy", normalized=False)
        new_instances.clip(*self.size)

        instances.scale(scale_w=scale, scale_h=scale, bbox_only=True)
        keep_mask = self.box_candidates(
            box1=instances.bboxes.T,
            box2=new_instances.bboxes.T,
            area_thr=0.01 if len(segments) else 0.10,
        )
        labels["instances"] = new_instances[keep_mask]
        labels["cls"] = cls[keep_mask]
        labels["img"] = img
        labels["resized_shape"] = img.shape[:2]

        if _DEBUG_TRACE is not None:
            _DEBUG_TRACE.append(
                {
                    "mos": dbg_mos,
                    "scale": float(scale),
                    "cands_tx": cands_tx,
                    "cands_ty": cands_ty,
                    "rand_pick": int(rand_pick),
                    "chosen_idx": int(chosen_idx),
                    "n_mos_total": int(len(orig_sref)),
                    "n_mos_le4": int(np.sum(orig_sref <= 4.0)),
                    "n_surv_total": int(np.sum(keep_mask)),
                    "n_surv_le4": int(np.sum(keep_mask & (orig_sref <= 4.0))),
                    "surv_sref": orig_sref[keep_mask].tolist(),
                }
            )
        return labels

    MosaicCls._mosaic4 = patched_mosaic4
    MosaicCls._cat_labels = patched_cat_labels
    RPCls.__call__ = patched_rp_call

    _STATE.update(
        applied=True,
        mode=mode,
        decouple_dl_seed=decouple_dl_seed,
        seed_override=seed_override,
        k_candidates=k_candidates,
        tiny_thr=tiny_thr,
        stage2_state=s2_state,
        mosaic4=patched_mosaic4,
        cat_labels=patched_cat_labels,
        rp_call=patched_rp_call,
    )
    return _STATE
