# Tiny8 Mosaic crop selection

**Improving Tiny-Object Recall via Budgeted Mosaic Crop Selection in Aerial Detection**  
Zhekai Deng and Gaopeng Wang

## 1. Research question

Can a detector trained on 640-pixel inputs recover supervision for very small objects when Mosaic loads larger source images? Tiny8 scores eight candidate translations with ground-truth boxes and warps the selected crop once. It introduces no inference branch.

## 2. What is included

The [redacted frozen manifest](evidence/REDACTION.md) preserves 80,861 numeric and Boolean values from 34 source records for offline checks of aggregate results, uncertainty estimates, tables and quantitative figures. The repository includes training patches, evaluation code, replay diagnostics, and scripts for the figures and tables. We omit the 23 VisDrone checkpoints and 46 per-image prediction exports because of their size and distribution constraints.

To retrain models and recompute metrics end to end, use the included training and evaluation scripts with the specified pretrained weights and local data from [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset) or [SeaDronesSee-OD v2](https://seadronessee.cs.uni-tuebingen.de/). Datasets, model weights and paper sources are not included.

## 3. Environment

Use Python 3.11 and run the commands below from the repository root. Install Arial locally for the published layouts. Use a fresh environment so that a local checkout of Ultralytics cannot shadow the pinned distribution.

```sh
python -m pip install -r requirements.txt
```

For model construction, photo replay, all tests or training, also install the matching PyTorch build for your device and `python -m pip install -r requirements-training.txt`. The training implementation targets **ultralytics==8.3.185**.

## 4. Offline reproduction

```sh
python -B visualization/reproduce.py --out outputs
```

This reads the public manifest, checks its digest, and generates T1–T4, 74 tables across appendices A–H, F1 and F3–F6, and the graphical abstract. It does not launch a model. The [reproduction guide](docs/reproduction.md) lists the individual commands.

## 5. Photographic examples

```sh
python -B visualization/build_photo_figures.py --visdrone-root data/visdrone --out outputs/photos
python -B visualization/build_photo_figures.py --visdrone-root data/visdrone --predictions-dir data/val_exports --out outputs/ranked
```

Both commands replay F2 and redraw the two selected F7 cases from training and validation images. The second also runs the full validation window search on four supplied prediction files. Its independent ranking is saved separately. The illustrations are outcome-selected examples.

## 6. Training recipes

```sh
python -B training/train.py --dry-run
python -B training/train.py --dry-run --pretrained weights/yolo11s.pt
```

The first command uses CPU tensors and synthetic samples. The second checks both initialization hashes against the original pretrained checkpoint. The launcher calls `init_seeds()` **before** building the first model and transfers compatible Detect tensors across layer indices. [Experiments](configs/experiments.json) records all 30 runs. No-P2 B was never run.

For a new training run, supply a local YAML based on [the example](configs/visdrone.example.yaml) and the specified pretrained weights. The command below starts a 100-epoch job and requires a suitable device.

```sh
python -m training.train --train --run stage3_M2_Tiny8_s0 --data data/visdrone.yaml --pretrained weights/yolo11s.pt --device 0
```

## 7. Comparisons

A loads at 640. B enlarges the 640 load to 960 by bilinear interpolation. C loads directly at 960. All three train on 640 inputs. Rand8 samples a candidate, All8 maximizes total box survival, and Tiny8 maximizes survival of boxes with reference short side at most 4 pixels. The earliest tied candidate wins. Full960 trains at 960. Select and Kim are adapted controls.

## 8. Test-dev results

| Endpoint | Result |
| --- | --- |
| Tiny8 − C at 1× R≤4, seed 0 | +0.919 pp [0.403, 1.369] |
| Tiny8 − C at 1× R≤4, seed 1 | +0.857 pp [0.295, 1.587] |
| Tiny8 mean AP640 | 19.717% |
| Tiny8 mean 1× R≤4 | 20.193% |
| Tiny8 mean AP960 | 24.216% |
| Rand8 mean AP960 | 24.342%, highest among the compared P2 methods |
| Tiny8 training time as a fraction of Full960 | 41.60% |
| Full960 advantage over Tiny8 in >24 px COCO AP | 2.240 pp |

AP640 and AP960 denote native AP at the two evaluation sizes. The brackets give paired image-bootstrap 95% intervals within each seed. The size bins use a common 640-pixel reference. The evidence supports a recall gain over C at the specified operating point.

## 9. Evaluation and diagnostics

The original one-time test-dev evaluation is closed. The [evaluation guide](evaluation/README.md) describes independent exports, checksum preflight and analysis. The [diagnostics guide](diagnostics/README.md) covers geometry, candidate simulations, density matching, assignment, inference cost and slicing. The commands below display options only.

```sh
python -m evaluation.export_predictions --help
python -m evaluation.analyze_blind --help
python -m diagnostics.crop_simulation --help
python -m diagnostics.assignment_probe --help
```

## 10. Limits and counterexamples

* The 1× global budget corresponds to about 16 false positives per image. Gains do not consistently carry over to 1 FP/image. Tiny8 − All8 intervals include zero at the primary point. Tiny-object count and total box density are correlated.
* Rand8 led AP960. The experiment establishes no AP960 non-inferiority to Full960. The measured time ratio includes batch 8 for Tiny8 and 4 for Full960. Hardware and possible assigner CPU fallback costs were not isolated.
* The main comparisons cover two seeds in one model family. The frozen `ops.scale_boxes` mapping introduced a horizontal discrepancy in 0/548 validation and 1084/1610 test-dev images. See the [protocol addendum](docs/protocol_addendum.md).
* On [SeaDronesSee-OD v2](seadronessee/README.md), Tiny8 − C AP960 was +2.462 pp for seed 0. All 32/32 validation video sources overlap training, and the video-cluster interval includes zero. See [limitations](docs/limitations.md).

## 11. Checks and provenance

```sh
python -B -m unittest discover -s tests -v
```

Tests cover the evidence inventory, synthetic metric and crop examples, project hygiene, and byte-level hashes for the final tables and appendices. [Source mapping](docs/source_mapping.md) links the implementation to the research scripts. The [provenance record](evidence/PROVENANCE.json) distinguishes archive and public digests.

## 12. Citation and license

See [CITATION.cff](CITATION.cff) for the study and software authors. The project is released under [GNU AGPL version 3](LICENSE). The open-source style module retains its MIT notice. [Third-party notices](THIRD_PARTY_NOTICES.md) describe upstream adaptations and dataset terms.
