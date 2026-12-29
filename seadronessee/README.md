# SeaDronesSee-OD v2

Run modules from the repository root with the training dependencies and assertions enabled. Two synthetic checks require no images or weights.

```sh
python -m seadronessee.prepare --selfcheck
python -m seadronessee.analyze --selfcheck
```

For the dataset workflow supply the original compressed archive, create the parent directories and choose fresh output names. The paired simulator uses the VisDrone reference pool from [crop simulation](../diagnostics/README.md) for cross-dataset comparisons.

```sh
python -m seadronessee.dataset --archive data/ObjectDetection_v2_Compressed.zip
python -m seadronessee.prepare --prepare --archive data/ObjectDetection_v2_Compressed.zip --target data/sds
python -m seadronessee.mosaic_simulation --archive data/ObjectDetection_v2_Compressed.zip --pool out/crops/m2_all8_sim_report.json --output out/sds_audit.json
```

Use the generated `SeaDronesSee.yaml` for the four seed-zero runs. For each of A, B, C and Tiny8, provide both 640 and 960 validation exports. An example for one checkpoint follows. This optional export requires a GPU.

```sh
python -m evaluation.export_predictions --data data/sds/SeaDronesSee.yaml --weights runs/detect/stage4_sds_A_s0/weights/last.pt --tag stage4_sds_A_s0_last_960 --imgsz 960 --out-dir exports/stage4_sds_A_s0_last_960
```

Run the image bootstrap first. The cluster bootstrap verifies the image-level report, then samples whole videos using the drone, folder, video and recording date as the cluster key. Both commands write JSON and Markdown with the supplied stems.

```sh
python -m seadronessee.analyze --archive data/ObjectDetection_v2_Compressed.zip --data data/sds/SeaDronesSee.yaml --runs runs/detect --exports exports --audit out/sds_audit.json --report out/sds
python -m seadronessee.cluster_bootstrap --archive data/ObjectDetection_v2_Compressed.zip --data data/sds/SeaDronesSee.yaml --runs runs/detect --exports exports --audit out/sds_audit.json --report out/sds --output out/clusters
```

All 32 validation videos overlap training. Restricting frames by temporal distance leaves shared scenes. The five-class primary estimates, the four-class sensitivity check excluding life-saving appliances, and large-swimmer false positives should be read together. Fixed-class intervals condition on class support.

## Source mapping

The original folder is `analysis/stage4_seadronessee_20261221/`.

| Module | Research scripts |
|---|---|
| dataset | seadronessee.py and the archive inventory and overlap functions from audit_seadronessee_zip.py |
| prepare | prepare_seadronessee_yolo.py |
| mosaic_simulation | sim_seadronessee_mosaic.py |
| analyze | analyze_sds_s0.py and the resampling helpers from ../stage4_full960_20261220/eval_full960_ci_ext.py |
| cluster_bootstrap | audit_sds_s0.py |
