"""Reference-short-side COCOeval. Call setup(g) before evaluating records."""
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .fixed_fp import BINS


def setup(g):
    global G, n, gt, sizes
    G, n = g, len(g.ids)
    sizes = {"≤4":(0,4),"(4,8]":(4,8),"≤8":(0,8),"(8,24]":(8,24),">24":(24,1e10),"All":(0,1e10)}
    gt = dataset()
    masks = {k:(g.size>lo)&(g.size<=hi) for k,(lo,hi) in sizes.items() if k in BINS}
    return masks


def dataset(records=None):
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
    data.dataset = dict(images=[dict(id=i) for i in range(n)],categories=[dict(id=i) for i in range(10)],annotations=anns)
    data.createIndex()
    return data

def size_ap(records):
    ev = COCOeval(gt,dataset(records),"bbox")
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
