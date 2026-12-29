"""SeaDronesSee-OD v2 metadata shared by the CPU audit, replay and converter."""
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1")
PREFIX = "ObjectDetection_v2_Compressed"
NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
SPLITS = ("train","val")


def load_split(z, split):
    folder = f"{PREFIX}/images/{split}/"
    with z.open(f"{PREFIX}/annotations/instances_{split}.json") as stream:
        data = json.load(stream)
    categories = {c["id"]:c["name"] for c in data["categories"]}
    if categories != dict(enumerate(["ignored", *NAMES])) or len(data["categories"]) != len(categories):
        raise ValueError(f"{split}: unexpected categories {categories}")
    images = {im["id"]:im for im in data["images"]}
    names = {im["file_name"] for im in data["images"]}
    members = [p.filename[len(folder):] for p in z.infolist() if not p.is_dir() and p.filename.startswith(folder)]
    stats = dict(images=len(data["images"]), gt=len(data["annotations"]), categories=categories,
                 duplicate_image_ids=len(data["images"])-len(images),
                 duplicate_file_names=len(data["images"])-len(names),
                 duplicate_members=len(members)-len(set(members)), missing_files=len(names-set(members)),
                 extra_files=len(set(members)-names), duplicate_annotation_ids=0,
                 category_zero=0, dirty_categories=0, invalid_image_ids=0, out_of_bounds=0,
                 zero_area=0, negative_wh=0, area_mismatch=0, ignored=0)
    for ident,im in images.items():
        if not isinstance(ident,int) or im["file_name"] != f"{ident}.jpg" or min(im["width"],im["height"])<=0:
            raise ValueError(f"{split}: invalid image metadata {ident}")
    rows = {i:{} for i in images}
    seen = set()
    classes = Counter()
    duplicates = []
    for a in data["annotations"]:
        i, cls = a["image_id"], a["category_id"]
        stats["duplicate_annotation_ids"] += a["id"] in seen
        seen.add(a["id"])
        stats["category_zero"] += cls == 0
        stats["dirty_categories"] += cls not in categories
        stats["ignored"] += bool(a.get("ignore") or a.get("iscrowd"))
        classes[cls] += 1
        if i not in images:
            stats["invalid_image_ids"] += 1
            continue
        x,y,w,h = a["bbox"]
        W,H = images[i]["width"],images[i]["height"]
        stats["out_of_bounds"] += x<0 or y<0 or x+w>W or y+h>H
        stats["zero_area"] += w*h == 0 or a["area"] == 0
        stats["negative_wh"] += min(w,h)<0
        stats["area_mismatch"] += not math.isclose(w*h,a["area"])
        box = (cls-1,x,y,w,h)
        if box in rows[i]:
            duplicates.append(dict(image_id=i,keep=rows[i][box],duplicate=a["id"]))
        else:
            rows[i][box] = a["id"]
    failures = {k:v for k,v in stats.items() if k not in ("images","gt","categories") and v}
    if failures or not images:
        raise ValueError(f"{split}: {failures or 'empty split'}")
    stats.update(backgrounds=sum(not boxes for boxes in rows.values()), class_counts=dict(classes),
                 repeated_rows=duplicates, unique_gt=len(seen)-len(duplicates))
    return images, rows, stats


def yolo_rows(im, boxes):
    W,H = im["width"],im["height"]
    for cls,x,y,w,h in boxes:
        yield cls,(x+w/2)/W,(y+h/2)/H,w/W,h/H


def dimensions(w,h,side):
    r = side/max(w,h)
    return min(math.ceil(w*r),side), min(math.ceil(h*r),side)

from bisect import bisect_left
from collections import defaultdict
from datetime import datetime
from statistics import median
from zipfile import ZipFile
import argparse


def inventory(z, archive):
    folders = defaultdict(list)
    for p in z.infolist():
        if not p.is_dir():
            folders[p.filename.rsplit("/", 1)[0]].append(p)
    return dict(file=str(archive), bytes=archive.stat().st_size, entries=len(z.infolist()),
                folders={k:dict(files=len(v), compressed=sum(p.compress_size for p in v),
                                uncompressed=sum(p.file_size for p in v),
                                methods=dict(Counter(p.compress_type for p in v))) for k, v in sorted(folders.items())})


def overlap(z, images):
    fields, video, photos, timed_photos, fingerprints = {}, {}, {}, {}, {}
    for split, ims in images.items():
        fields[split] = {key:dict(Counter(k for im in ims.values() for k in (im if key == "images" else im[key] or {})))
                         for key in ("images", "source", "meta")}
        video[split] = defaultdict(list)
        photos[split] = defaultdict(list)
        timed_photos[split] = defaultdict(list)
        fingerprints[split] = set()
        for im in ims.values():
            p = z.getinfo(f"{PREFIX}/images/{split}/{im['file_name']}")
            fingerprints[split].add((p.CRC, p.file_size))
            s = im["source"]
            if "video" in s:
                t = datetime.fromisoformat(im["date_time"])
                key = s["drone"], s["folder_name"], s["video"], t.date().isoformat()
                video[split][key].append((s["frame_no"], t, im["id"]))
            else:
                key = s["drone"], s["folder_name"], s["image_name"].lower()
                photos[split][key].append(im["id"])
                if im["meta"]:
                    t = datetime.fromisoformat(im["meta"]["date_time"])
                    timed_photos[split][key[:2] + (t.date(),)].append(t)

    shared = video["train"].keys() & video["val"].keys()
    per_video, nearest = [], []
    for key in sorted(shared):
        train = sorted(video["train"][key])
        val = video["val"][key]
        frames = [e[0] for e in train]
        pairs = []
        for frame, t, image_id in val:
            idx = bisect_left(frames, frame)
            f, timestamp, ident = min(train[max(0, idx-1):idx+1], key=lambda e:abs(e[0]-frame))
            pairs.append(dict(train=ident, val=image_id, frames=abs(f-frame),
                              seconds=abs((timestamp-t).total_seconds())))
        nearest.extend(pairs)
        per_video.append(dict(key=key, train=len(train), val=len(val), nearest=min(pairs, key=lambda x:x["frames"]),
                              within_1s=sum(p["seconds"] <= 1 for p in pairs)))
    photo_distances = [min(abs((t-t0).total_seconds()) for t0 in timed_photos["train"][k])
                       for k, times in timed_photos["val"].items() if k in timed_photos["train"] for t in times]
    same_names = photos["train"].keys() & photos["val"].keys()
    return dict(fields=fields, image_id_overlap=len(images["train"].keys() & images["val"].keys()),
        file_name_overlap=len({im["file_name"] for im in images["train"].values()} &
                              {im["file_name"] for im in images["val"].values()}),
        crc_size_overlap=len(fingerprints["train"] & fingerprints["val"]),
        videos={k:len(v) for k, v in video.items()}, video_frames={k:sum(map(len, v.values())) for k,v in video.items()},
        shared_videos=len(shared), per_video=per_video, paired_val_frames=len(nearest),
        nearest_frames={f"le_{d}":sum(p["frames"] <= d for p in nearest) for d in (0, 15, 30, 60)},
        nearest_seconds={f"le_{d}":sum(p["seconds"] <= d for p in nearest) for d in (1, 2, 5, 10)},
        min_frames=min(p["frames"] for p in nearest), median_frames=median(p["frames"] for p in nearest),
        min_seconds=min(p["seconds"] for p in nearest), median_seconds=median(p["seconds"] for p in nearest),
        photos={k:sum(map(len, v.values())) for k,v in photos.items()}, shared_original_names=len(same_names),
        val_shared_name_photos=sum(len(photos["val"][k]) for k in same_names),
        photos_paired_by_day=len(photo_distances), photos_within_1s=sum(d <= 1 for d in photo_distances))



def audit(archive):
    with ZipFile(archive) as z:
        splits = {k: load_split(z, k) for k in SPLITS}
        images = {k: group[0] for k, group in splits.items()}
        return dict(assets=inventory(z, archive), integrity={k: group[2] for k, group in splits.items()},
                    overlap=overlap(z, images))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), ensure_ascii=False, allow_nan=False, indent=2))
