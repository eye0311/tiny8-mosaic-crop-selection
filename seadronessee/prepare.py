"""--selfcheck uses a temporary synthetic ZIP. --prepare explicitly materializes real train/val."""
import argparse
import io
import json
import shutil
import sys
import tempfile
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

sys.dont_write_bytecode = True
from seadronessee.dataset import NAMES, PREFIX, SPLITS, load_split, yolo_rows

import cv2
import numpy as np
import yaml
from PIL import Image

cv2.setNumThreads(1)


def convert(archive, target):
    if target.exists():
        raise FileExistsError(target)
    with ZipFile(archive) as z:
        data = {s:load_split(z, s) for s in SPLITS}
        if data["train"][0].keys() & data["val"][0].keys():
            raise ValueError("Shared image IDs across splits")
        required = sum(p.file_size for p in z.infolist() if p.filename.startswith(
            tuple(f"{PREFIX}/images/{s}/" for s in SPLITS)))
        if shutil.disk_usage(target.parent).free < required + 128*1024**2:
            raise OSError("Insufficient free space for train/val JPEGs, labels and manifest")
        target.mkdir()
        manifest = dict(archive=str(archive), categories=dict(enumerate(NAMES)),
                        mapping={i+1:i for i in range(len(NAMES))}, splits={})
        for split, (images, rows, stats) in data.items():
            imgdir, labdir = target/"images"/split, target/"labels"/split
            imgdir.mkdir(parents=True)
            labdir.mkdir(parents=True)
            def write_pair(ident):
                im = images[ident]
                filename = im["file_name"]
                member = z.getinfo(f"{PREFIX}/images/{split}/{filename}")
                raw = z.read(member)  # ZipFile checks the source CRC.
                with Image.open(io.BytesIO(raw)) as image:
                    orientation = image.getexif().get(274, 1)
                    if image.format != "JPEG" or image.size != (im["width"], im["height"]) or orientation != 1:
                        raise ValueError(f"{member.filename}: check COCO geometry and EXIF orientation {orientation}")
                    image.load()
                decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if decoded is None or decoded.shape[:2] != (im["height"], im["width"]):
                    raise ValueError(f"{member.filename}: OpenCV dimensions do not match COCO")
                eoi = raw.rfind(b"\xff\xd9")
                if eoi < 0:
                    raise ValueError(f"{member.filename}: missing JPEG end marker")
                image_path = imgdir/filename
                with image_path.open("xb") as f:
                    f.write(raw)
                if image_path.stat().st_size != member.file_size or zlib.crc32(image_path.read_bytes()) != member.CRC:
                    raise IOError(image_path)
                label_path = labdir/f"{ident}.txt"
                labels = list(yolo_rows(im, rows[ident]))
                with label_path.open("x", encoding="ascii", newline="\n") as f:
                    for cls, *coords in labels:
                        print(cls, *coords, file=f)
                lines = label_path.read_text(encoding="ascii").splitlines()
                if [tuple(map(float, line.split())) for line in lines] != labels:
                    raise ValueError(f"YOLO round-trip failed: {label_path}")
                return dict(id=ident, image=image_path.relative_to(target).as_posix(),
                            label=label_path.relative_to(target).as_posix(), boxes=len(lines),
                            width=im["width"], height=im["height"], bytes=len(raw),
                            orientation=orientation, trailing_bytes=len(raw)-eoi-2,
                            crc32=f"{member.CRC:08x}", annotation_ids=list(rows[ident].values()))

            files = [write_pair(i) for i in images]
            stats["jpeg_with_trailing_bytes"] = sum(f["trailing_bytes"] > 0 for f in files)
            stats["crc_pil_cv_exif_verified"] = len(files)
            if (sum(f["boxes"] for f in files) != stats["unique_gt"] or
                    len(list(imgdir.iterdir())) != len(images) or len(list(labdir.iterdir())) != len(images)):
                raise ValueError(f"{split}: incomplete output")
            manifest["splits"][split] = dict(stats=stats, files=files)
    manifest["jpeg_with_trailing_bytes"] = sum(
        d["stats"]["jpeg_with_trailing_bytes"] for d in manifest["splits"].values())
    with (target/"manifest.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    # Publish the training YAML only after every train/val asset has passed.
    names = dict(enumerate(NAMES))
    config = f"path: {target.as_posix()}\ntrain: images/train\nval: images/val\ntest:\n"
    config += yaml.safe_dump({"nc":len(names), "names":names}, sort_keys=False)
    if yaml.safe_load(config) != dict(path=target.as_posix(), train="images/train", val="images/val",
                                     test=None, nc=5, names=names):
        raise ValueError("Invalid dataset YAML")
    with (target/"SeaDronesSee.yaml").open("x", encoding="utf8") as f:
        f.write(config)


def selfcheck():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive, target = root/"sample.zip", root/"yolo"
        buf = io.BytesIO()
        Image.new("RGB", (100, 80), "green").save(buf, "JPEG")
        categories = [{"id":i, "name":n} for i, n in enumerate(["ignored", *NAMES])]
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for split, ids in (("train", [1, 2]), ("val", [3])):
                images = [dict(id=i, file_name=f"{i}.jpg", width=100, height=80) for i in ids]
                for im in images:
                    tail = b"XMP\x00" if im["id"] == 1 else b""
                    z.writestr(f"{PREFIX}/images/{split}/{im['file_name']}", buf.getvalue()+tail)
                classes = [1, 2, 3, 4, 5, 5] if split == "train" else [3]
                annotations = [dict(id=j, image_id=ids[0], category_id=c, bbox=[10, 8, 20, 24], area=480)
                               for j, c in enumerate(classes)]
                z.writestr(f"{PREFIX}/annotations/instances_{split}.json",
                           json.dumps(dict(images=images, annotations=annotations, categories=categories)))
            z.writestr(f"{PREFIX}/images/test/4.jpg", b"not a JPEG, must never be opened")
        convert(archive, target)
        doc = yaml.safe_load((target/"SeaDronesSee.yaml").read_text(encoding="utf8"))
        assert "test" in doc and doc["test"] is None and doc["names"] == dict(enumerate(NAMES))
        assert not (target/"images/test").exists() and not (target/"labels/test").exists()
        assert (target/"images/val/3.jpg").read_bytes() == buf.getvalue()
        assert (target/"labels/train/2.txt").read_bytes() == b""
        assert (target/"labels/train/1.txt").read_text().splitlines() == [f"{i} 0.2 0.25 0.2 0.3" for i in range(5)]
        assert (target/"labels/val/3.txt").read_text().strip() == "2 0.2 0.25 0.2 0.3"
        manifest = json.loads((target/"manifest.json").read_text(encoding="utf8"))
        stats = manifest["splits"]["train"]["stats"]
        assert manifest["jpeg_with_trailing_bytes"] == stats["jpeg_with_trailing_bytes"] == 1
        assert (target/"images/train/1.jpg").read_bytes() == buf.getvalue()+b"XMP\x00"
        assert (stats["gt"], stats["unique_gt"], stats["backgrounds"]) == (6, 5, 1)
        try:
            convert(archive, target)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing target was not protected")
    assert not root.exists()
    print("PASS: synthetic ZIP, train/val, JPEG CRC, classes, xywh, duplicates, background, blank test,"
          " manifest, overwrite protection and cleanup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selfcheck", action="store_true")
    mode.add_argument("--prepare", action="store_true", help="Write the real dataset once, after training is idle")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        if not args.archive or not args.target:
            parser.error("--prepare requires --archive and --target")
        convert(args.archive.resolve(), args.target.resolve())
        print(args.target/"SeaDronesSee.yaml")
