# Reproduction guide

Start in the repository root with Python 3.11. For offline use, prepare the packages in advance. The rendering scripts use no network services. They refuse to replace a different file of the same name, so use a new output directory when changing an environment. Use a trusted local font installation that includes regular and bold Arial.

## Evidence-only route

```sh
python -B visualization/reproduce.py --out outputs
```

The equivalent individual commands are

```sh
python -B visualization/build_tables.py --out outputs
python -B visualization/build_appendices.py --out outputs
python -B visualization/build_figures.py --out outputs
python -B visualization/build_graphical_abstract.py --out outputs
```

The tables are LaTeX fragments for inclusion in a document, with JSON field audits. T1–T4 check 712 displayed fields. A–H contain 7, 10, 10, 10, 14, 8, 3 and 12 tables, respectively. Source pointers cover 17,575 numeric fields. Empty entries in historical grids remain dashes. The test suite checks the 12 fragment hashes after applying final display names.

Figure generation uses the pinned public evidence, palettes and local MIT style code. The PDF audit checks physical size, embedded type and text placement. The five quantitative figures use 162 mm pages.

The separate graphical abstract reproduces the B4 design used for submission. `Graphical_Abstract.png` and `Graphical_Abstract.tif` are 2,656 × 1,062 RGB images at 300 dpi. PNG stores density in whole pixels per metre, so readers may report 299.9994 dpi. `Graphical_Abstract.pdf` is a vector page measuring 637.44 × 254.88 pt (224.875 × 89.916 mm). Its size comes from the PDF page box, independent of PNG rounding.

The separate `abstract_audit.json` records the output hashes, resolution and text box count. Its `pdf_audit` entry lists the page size, embedded Arial fonts and four type sizes (8.5, 9.5, 11.5 and 13.5 pt). Figure hashes can depend on font revisions and library versions.

## Local photographs

Install the training dependencies. Supply the 6,471 original train JPEGs in `images/train`, one normalized YOLO file per image in `labels/train`, and the selected JPEGs in `images/val`, relative to the dataset root. Preserve filenames, image encodings and label ordering.

```sh
python -B visualization/build_photo_figures.py --visdrone-root data/visdrone --out outputs/photos
```

F2 replays a standalone training permutation. At zero-based sample 5327 the surviving all/tiny counts are 5/0 for W0, 80/0 for W4 and 38/27 for W2. This replay identifies the illustration and does not reconstruct every worker in a training run.

F7 draws stored outcomes on the two checksummed validation images. The two crops show 7/23 to 11/23 and 10/14 to 6/14 matched tiny objects. Target coordinates are crop-relative and the example predictions use full-image coordinates.

For a new search, copy your own seed-0, 960-pixel validation per-image exports into a separate folder as `C.jsonl`, `Tiny8.jsonl`, `All8.jsonl` and `Full960.jsonl`. Use the schema produced by the [exporter](../evaluation/README.md), including the same image IDs, original dimensions, GT order and confidence-sorted predictions.

```sh
python -B visualization/build_photo_figures.py --visdrone-root data/visdrone --predictions-dir data/val_exports --out outputs/search
```

This command also writes `validation_ranking.json`. It applies the archived method-specific cutoffs and greedy same-class matching at IoU ≥ 0.5 to the top 300 on full images, then ranks eligible 400-pixel windows. Different predictions may yield different FP totals and ranks. The original selection involved visual judgment among tied losses. A new ranking never silently replaces the published illustrations.

## Model route

Place the original YOLO11s pretrained file under `weights/`. Its digest is pinned in [experiments.json](../configs/experiments.json). Running `python -B training/train.py --dry-run` omits the pretrained transfer check. Add `--pretrained weights/yolo11s.pt` to verify the two 563-tensor digests. The 80-class model has 9,502,256 parameters and the 10-class model has 9,453,400. A local training invocation is shown in the [README](../README.md). Set an absolute dataset root in a separate YAML, use a single device and start each recipe in a fresh process. The explicit training switch is required.

[Evaluation](../evaluation/README.md), [diagnostics](../diagnostics/README.md) and [maritime analysis](../seadronessee/README.md) describe independent input preparation. Only the synthetic checks and evidence route work without experiment data. A preflight check or synthetic test cannot establish a replicated training effect.
