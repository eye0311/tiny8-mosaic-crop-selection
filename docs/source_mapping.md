# Research sources and public modules

Paths in the first column are relative to the research archive and identify origins. The software never imports from those directories. The [provenance inventory](../evidence/PROVENANCE.json) gives relative names, byte counts and SHA-256 digests for all 34 frozen evidence sources.

## Training

| Source | Public implementation |
| --- | --- |
| `ultralytics/cfg/models/11/Experiment_yaml/yolo11s-P2.yaml` | `configs/yolo11s-P2.yaml` |
| `ultralytics/cfg/__init__.py` and `ultralytics/nn/tasks.py` | `training/initialization.py` calls init_seeds before the first model, then preserves transfer of compatible Detect tensors across indices 23 and 26 |
| `analysis/stage2_abc_mechanism_20261219/stage2_abc_patch.py` | `training/loading.py` |
| `analysis/stage3_m2_tinycrop_20261220/stage3_m2_patch.py` | `training/mosaic_selection.py` |
| `analysis/stage3_m2_all8_20261220/stage3_m2_all8_patch.py` | `training/mosaic_all8.py` |
| `analysis/stage4_p0_wave2_20261221/{select_mosaic_patch,kim_scale_mosaic_patch}.py` | `training/select_mosaic.py` and `training/kim_scale_mosaic.py` |
| `analysis/stage4_p0_wave2_20261221/wave2.py`, `analysis/stage4_full960_20261220/train_stage4_full960_s0.py` | `training/resources.py`, `training/recipes.py` and `training/train.py` |
| `analysis/stage4_nop2_yolo11s_20261220/nop2.py`, `analysis/stage4_seadronessee_20261221/sds.py` | Single-seed recipes in `configs/experiments.json` and `training/recipes.py` |
| `runs/detect/<run>/args.yaml` and the corresponding training launchers | Resolved settings for 30 experiments. The 23 blind entries carry the blind flag. Data and device arguments are provided at execution. |

The initialization check compares the entire ten-class state dictionary. At the first load, 55 compatible Detect tensors supplement the ordinary layer-name matches. The upstream transfer message reports only ordinary matches. Worker processes reinstall the selected augmentation hooks when spawning.

## Metrics

| Research location under `analysis/` | Public location under `evaluation/` |
| --- | --- |
| `stage5_testdev_blind_20261224/FREEZE_PROTOCOL_TESTDEV.json` and its accompanying protocol | `protocol.json`, `protocol.md` |
| `stage5_testdev_blind_20261224/analyze_testdev_blind_r1.py` | `analyze_blind.py` and `bootstrap.py` |
| `P2_SimAM_s1_diagnosis/export_val_predictions.py`, `P2_SimAM_s1_diagnosis/analyze_s1_diagnosis.py` | `export_predictions.py`, record and IoU helpers |
| `瓶颈研究价值审查_20261112/Q3_maxdet.py`, `瓶颈研究价值审查_20261112/common.py`, `stage1_tile_2x2_20261218/analyze_stage1_2x2.py` | `native_ap.py`, `fixed_fp.py` |
| `stage4_nop2_yolo11s_20261220/analyze_stage4_nop2_s0.py` | `size_ap.py` |
| `stage4_p0_cpu_prep_20261221/eval_p0_stat_closure.py`, `stage4_p0_wave2_20261221/wave2_metrics.py` | `bootstrap.py`, `calibration.py`, `fixed_fp.py`, `official_igr.py`, `size_ap.py` |

The historical metric dependency chain has been flattened. The [evaluation guide](../evaluation/README.md) describes input contracts and score conventions.

## Diagnostics and maritime experiments

### diagnostics

| Module | Research scripts under `analysis/` |
|---|---|
| geometry_replay | stage2_cpu_diagnosis_20261219/part1b_train_aug_replay.py |
| crop_simulation | stage3_crop_sim_20261219/simulate_stage3_crops.py and stage3_diagnostic_ext_20261220/sim_m2_all8.py |
| density_matching | stage4_p0_cpu_prep_20261221/sim_density_matched_gate.py |
| order_statistics | stage4_p0_cpu_prep_20261221/sim_k_tau_sweep.py |
| assignment_probe | stage4_p0_wave2_20261221/probe_vram_and_assigner.py |
| inference_cost | stage1_tile_2x2_20261218/benchmark_inference_cost.py and P2_next_step_20261106/export_tile_equal_budget.py |
| sahi_control | stage4_p0_wave2_20261221/run_sahi_benchmark.py |

### seadronessee

The original folder is `analysis/stage4_seadronessee_20261221/`.

| Module | Research scripts |
|---|---|
| dataset | seadronessee.py and the archive inventory and overlap functions from audit_seadronessee_zip.py |
| prepare | prepare_seadronessee_yolo.py |
| mosaic_simulation | sim_seadronessee_mosaic.py |
| analyze | analyze_sds_s0.py and the resampling helpers from ../stage4_full960_20261220/eval_full960_ci_ext.py |
| cluster_bootstrap | audit_sds_s0.py |

## Evidence and visualizations

| Research source | Public component |
| --- | --- |
| `paper/FROZEN_EVIDENCE_MANIFEST.json` | Public copy in `evidence/` with its own digest, read by `visualization/manifest.py` |
| `paper/scripts/build_main_tables_v2.py`, `paper/scripts/build_appendices_v2.py` | `visualization/_main.py` and `visualization/_supplement.py` |
| `paper/scripts/build_tables_appendices_v3.py` | `visualization/build_tables.py` and `visualization/build_appendices.py` |
| `paper/scripts/build_manuscript_elsarticle_v2.py`, lines 79–94 | Display-name normalization at the end of `build_appendices.py` |
| `paper/scripts/build_figures_v4.py`, `paper/figures_v4/figures_v4_audit.json` | `visualization/build_figures.py`, `visualization/build_photo_figures.py` and `evidence/qualitative_examples.json` |
| `paper/scripts/palette_v4.py`, `paper/scripts/palette_v3.py` | `visualization/palette.py` |
| `build_graphical_abstract_v4_b4.py` (B4 submission artwork) | `visualization/build_graphical_abstract.py` reproduces the 2,656 × 1,062 PNG and TIFF at 300 dpi and the 224.875 × 89.916 mm vector PDF. See `pdf_audit` in `abstract_audit.json` for the page size, embedded fonts and four type sizes. |
| Original MIT style code | Unmodified `visualization/nature_style.py`, credited in [third-party notices](../THIRD_PARTY_NOTICES.md) |

The public table test compares the final byte digests directly. This removes the runtime need for private preliminary tables, report folders and the submission archive.
