"""Kim et al., Electronics 2026, 15, 1075. Adapted augmentation-only implementation.

We replace dataset-wide area bins, offline patch targets and priority penalties by three
640-reference short-side groups and worker-local, online quotas on sampled anchor objects.
Co-occurring surviving objects are retained, not class/size-balanced. Four 320 crops at
960 load, jitter +/-64 px, native box_candidates filtering and no second affine crop.
No changes to the original YOLO loss, labels on disk, sampler length or inference.
"""
import random
import numpy as np

EDGE = 320
JITTER = 64


def pools(labels):
    # Compact array of (dataset index, object index) pairs per group, built lazily in each worker.
    lists = [[], [], []]
    for i, lab in enumerate(labels):
        h, w = lab["shape"]
        assert lab["normalized"] and lab["bbox_format"] == "xywh"
        wh = lab["bboxes"][:, 2:].astype(float)*[w,h]
        ref = (wh.min(axis=1)*(640/max(h,w))).astype(np.float32)
        groups = np.searchsorted([4.,16.], ref, side="left")
        # No crop can recover an object already too thin to pass wh_thr at the 960 load.
        resized = np.minimum(960, np.ceil(np.array([w,h])*(960/max(h,w))))
        possible = (lab["bboxes"][:,2:]*resized > 2).all(axis=1)
        for j, bucket in enumerate(lists):
            obj = np.flatnonzero((groups==j) & possible)
            if len(obj):
                bucket.append(np.column_stack((np.full(len(obj),i),obj)))
    if not all(lists):
        raise ValueError("Kim adaptation needs three non-empty anchor groups")
    return [np.concatenate(v).astype(np.int32) for v in lists]


def crop(label, anchor, rng):
    from ultralytics.data.augment import RandomPerspective
    im, inst = label["img"], label["instances"]
    h,w = im.shape[:2]
    inst.convert_bbox("xyxy")
    inst.denormalize(w,h)
    b = inst.bboxes
    centre = (b[anchor,:2]+b[anchor,2:])*.5
    start = np.rint(centre + [rng.uniform(-JITTER,JITTER) for _ in range(2)] - EDGE/2)
    x,y = np.clip(start,0,[max(w-EDGE,0),max(h-EDGE,0)]).astype(int)
    patch = im[y:y+EDGE,x:x+EDGE]
    clipped = np.clip(b-np.array([x,y,x,y],np.float32), 0, EDGE)
    good = RandomPerspective.box_candidates(b.T,clipped.T,wh_thr=2,area_thr=.10,ar_thr=100)
    return patch, clipped[good], label["cls"][good], bool(good[anchor])


def assemble(self, primary):
    from ultralytics.utils.instance import Instances
    if not hasattr(self,"kim_pool"):
        self.kim_pool = pools(self.dataset.labels)
        self.kim_counts = np.zeros(3,int)
        self.kim_kept = np.zeros(3,int)
    canvas = np.full((640,640,3),114,np.uint8)
    boxes, classes = [], []
    for q in range(4):
        group = random.choice(np.flatnonzero(self.kim_counts == self.kim_counts.min()).tolist())
        idx, anchor = random.choice(self.kim_pool[group])
        label = primary if primary["im_file"] == self.dataset.im_files[idx] and q == 0 else self.dataset.get_image_and_label(int(idx))
        tile, b, cls, survived = crop(label, int(anchor), random)
        x,y = (q%2)*EDGE, (q//2)*EDGE
        canvas[y:y+tile.shape[0],x:x+tile.shape[1]] = tile
        boxes.append(b+np.array([x,y,x,y],np.float32))
        classes.append(cls)
        self.kim_counts[group] += 1
        self.kim_kept[group] += survived
    inst = Instances(np.concatenate(boxes), np.zeros((0,1000,2),np.float32), bbox_format="xyxy", normalized=False)
    return dict(img=canvas, im_file=primary["im_file"], ori_shape=primary["ori_shape"],
                resized_shape=(640,640), instances=inst, cls=np.concatenate(classes), _kim_ready=True)


def apply():
    from ultralytics.data.augment import Mosaic, RandomPerspective
    native_mix, native_affine = Mosaic.__call__, RandomPerspective.__call__

    def mix(self, labels):
        if self.p == 0:
            return native_mix(self,labels)
        assert self.p == 1 and self.n == 4 and self.imgsz == 640
        return assemble(self,labels)

    def affine(self, labels):
        if labels.pop("_kim_ready",False):
            return labels
        return native_affine(self,labels)

    Mosaic.__call__ = mix
    RandomPerspective.__call__ = affine
