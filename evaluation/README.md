# VisDrone evaluation

The paper's one-time test-dev evaluation is closed. Size and distribution constraints prevent us from bundling the 23 VisDrone checkpoints and 46 per-image prediction exports (two scales per checkpoint). The [redacted frozen manifest](../evidence/REDACTION.md) contains 80,861 numeric and Boolean values for checking aggregate results, tables and quantitative figures offline.

To retrain and recompute metrics end to end on [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset), supply the images, annotations and pretrained weights, then follow the [training guide](../docs/reproduction.md) and the evaluation steps below. For [SeaDronesSee-OD v2](https://seadronessee.cs.uni-tuebingen.de/), follow the separate [maritime workflow](../seadronessee/README.md).

## Inputs and commands

Use Python 3.11+ from the repository root. The exporter uses the training dependencies. The CPU analysis uses NumPy, PyYAML and pycocotools. Run the small synthetic suite with `python -m unittest discover -s tests -p test_metrics.py`.

1. Arrange all 23 checkpoints under `experiment/` following the relative paths in [protocol.json](protocol.json). Preflight checks their SHA-256 digests against the historical values by default. For independently trained checkpoints, include `--independent-weights` in both analysis commands below. This mode requires a match between each local checkpoint and both exports and identifies the independent digests in the report.
2. Copy `configs/visdrone.example.yaml` locally as `experiment/data.yaml`. Set `path` to your absolute dataset root and `val` to `images/test`. Use matching YOLO labels in `labels/test` and original eight-column annotations in `VisDrone2019-DET-test-dev/annotations`. Keep the ten classes in order.
3. The exporter runs inference once per invocation. For each protocol run, export at 960 then 640. Use the tag `<run>_last_<size>` as both the output directory name and the tag argument. The example shows one export. Leave all other parameters at their defaults. Each destination must be new. Preserve failures and avoid retries or threshold tuning.
4. Keep YAML, image and model paths unchanged between export and analysis. The analysis requires all 46 folders and no extra entries. It checks metadata, inventory and per-image records, then creates `report.json` and `report.md` in a new directory. The exporter records local paths. Keep generated files private.

```sh
python -m evaluation.analyze_blind --weights-root experiment --independent-weights --preflight-weights
python -m evaluation.export_predictions --weights experiment/runs/detect/stage2_A_640_s0/weights/last.pt --data experiment/data.yaml --imgsz 960 --tag stage2_A_640_s0_last_960 --out-dir experiment/exports/stage2_A_640_s0_last_960
# After all 46 exports
python -m evaluation.analyze_blind --weights-root experiment --independent-weights --data experiment/data.yaml --predictions-dir experiment/exports --output-dir experiment/report
```

## Mapping to the archived implementation

| Public module | Original implementation and behavior |
|---|---|
| export_predictions | export_val_predictions.py with YAML class names. Rectangular FP16, batch 1, confidence 0.001, NMS IoU 0.7, max_det 1000 on CUDA device 0. |
| analyze_blind | analyze_testdev_blind_r1.py, including geometry checks, annotation cleanup, per-seed comparisons and report. wave2.py supplied the table renderer. |
| native_ap | Q3_maxdet.py and analyze_stage1_2x2.py. Float32 matching and weighted 101-point trapezoidal AP on the top 300. analyze_s1_diagnosis.py supplied JSONL reading and IoU. |
| fixed_fp | common.py, analyze_stage1_2x2.py and wave2_metrics.py. Score-ordered matching, indivisible score ties and group-specific A anchors at 0.25. |
| size_ap, calibration | analyze_stage4_nop2_s0.py and wave2_metrics.py. Short side at 640 in the COCOeval area field. Call setup(g) for each new dataset. ECE includes FP at scores ≥ 0.1. |
| official_igr | eval_p0_stat_closure.py and wave2_metrics.py. Ignore-region filtering before top 500. Both evalClass-weighted and macro averages are reported. |
| bootstrap | eval_p0_stat_closure.py, wave2_metrics.py and r1. 1,000 shared image resamples with recomputed anchors and thresholds, 29 × 34 pointwise intervals. No training-variance coverage or multiplicity correction. |

The [historical protocol](protocol.md) records the original scientific design. Its paths and hashes are provenance identifiers. The two reference metric sources use a normalized directory name. The public JSON records completion and omits local execution controls.

The r1 alignment test projects raw x coordinates by rw/rh and clips to the image. The tolerance is 0.02 px. Scoring keeps the original GT and unchanged predictions. If raw annotations are absent, the historical fallback rounds first-export GT and omits official metrics. Anisotropic images may fail alignment under that fallback. Supply raw annotations for the complete analysis.
