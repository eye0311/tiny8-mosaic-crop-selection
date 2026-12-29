# VisDrone diagnostics

Use the training dependencies and run from the repository root with Python assertions enabled. Paths below are examples. The CPU replays require 6,471 JPEGs under `images/train` and normalized text labels under `labels/train`, ordered by filename. The reader reproduces duplicate removal without loading a pickle. Create the parent output directory first and choose fresh names.

```sh
python -m diagnostics.geometry_replay --visdrone-root data/visdrone --output out/geometry.json
python -m diagnostics.crop_simulation --visdrone-root data/visdrone --output-dir out/crops
python -m diagnostics.density_matching --visdrone-root data/visdrone --pool out/crops/m2_all8_sim_report.json --output out/density.json
python -m diagnostics.order_statistics --visdrone-root data/visdrone --pool out/crops/m2_all8_sim_report.json --output out/order.json
```

The first command compares 50 actual augmented samples per scale before replaying a paired epoch. The second generates the candidate indices needed by both counterfactual checks. Candidate zero retains its original translation, including occasional padding. Tiny8 and All8 share the same windows. Rand8 consumes an additional random draw. The order-statistics sweep uses separate extension and pilot seeds.

## Optional model probes

Inspect each interface with `python -m diagnostics.MODULE --help`. Only run these probes with your own local checkpoints in a separate experiment.

* `assignment_probe` requires the explicit `--run-gpu-probe` flag. Its first protocol performs SGD on disposable model copies, with five warm-up and twenty measurement steps. Its second protocol compares initialization and seed-zero final checkpoints on 50 batches without updates. Use a VisDrone YAML with the training root and no test split.
* `inference_cost` runs one validation benchmark per call. For the preliminary 960/640 loading comparison in Table A.7, use the seed-zero checkpoints. Run all four modes for 960 loading and only `full_960` and `tile_2x480` for 640 loading. Measure each at the default evaluation point and again at `--conf 0.25 --max-det 300`. Compare fused FP16 timings only on matching hardware.
* `sahi_control` requires A and Tiny8 seed-zero last checkpoints, 548 validation images and the official validation text annotation directory. It merges full and sliced views with class-aware NMS. The frozen validation anchor is 13,503 false positives.

## Source mapping

| Module | Research scripts under `analysis/` |
|---|---|
| geometry_replay | stage2_cpu_diagnosis_20261219/part1b_train_aug_replay.py |
| crop_simulation | stage3_crop_sim_20261219/simulate_stage3_crops.py and stage3_diagnostic_ext_20261220/sim_m2_all8.py |
| density_matching | stage4_p0_cpu_prep_20261221/sim_density_matched_gate.py |
| order_statistics | stage4_p0_cpu_prep_20261221/sim_k_tau_sweep.py |
| assignment_probe | stage4_p0_wave2_20261221/probe_vram_and_assigner.py |
| inference_cost | stage1_tile_2x2_20261218/benchmark_inference_cost.py and P2_next_step_20261106/export_tile_equal_budget.py |
| sahi_control | stage4_p0_wave2_20261221/run_sahi_benchmark.py |
