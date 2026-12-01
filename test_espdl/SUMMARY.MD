# `test_espdl` Summary

Evaluation of the INT8 `yolo11n_p3p4_head_320_rebal_e80` model with the ESP32-S3 board logic, simulated with ESP-PPQ. The tests rebuild the model from `best_rawhead.onnx` with the settings saved in `thresholds.json`; they do not execute `best.espdl`.

## Results (held-out `test` half: 539 SCUT-HEAD images + 68 empty rooms)

Thresholds were chosen on `tune`. MAE, bias, precision, recall and F1 use only the SCUT images, and all rows below use the normal board zoom (up to 4 tiles).

| Model | conf | MAE | Bias | Precision | Recall | F1 | Passes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.36 | 2.01 | +0.36 | 0.906 | 0.918 | 0.912 | 4.5 |
| Old INT8 (KL) | 0.26 | 3.11 | +1.08 | 0.871 | 0.906 | 0.888 | 4.4 |
| **Fixed INT8 (`best.espdl`)** | **0.34** | **2.10** | **+0.30** | **0.900** | **0.911** | **0.905** | **4.5** |

- **The main problem was INT8 calibration.** Fixed vs. old: 1.01 lower MAE (95% paired-bootstrap CI 0.78 to 1.24). Fixed vs. FP32: 0.10 higher MAE, not clear (the CI includes zero).
- **No zoom or filter change beat the fixed model's normal pipeline on `count_score`**, on `tune` or `test`. `grid_3x3` had the same MAE (2.09) but used 10 passes and found 0.074 false heads per empty room. More zoom still finds more heads in the hardest crowded images.
- The `test` half was also viewed during the first investigation, so it is not a completely untouched test set. The full 4,405-image results include training and `tune` images.

## Files

- `run_all.sh`: Resumable runner for every step (`--status`, `--redo`, `WORKERS=`, `BATCH=`). It never deletes files.
- `search_int8_settings.py`: Chooses INT8 settings, confidence, zoom trigger and NMS IoU on `tune` only. `--apply` backs up the old model once, exports `best.espdl` and updates `thresholds.json`.
- `heldout_eval.py`: Batched, cached comparison of FP32, old INT8 and fixed INT8 with every zoom mode and filter (`run_scenes`, `score`, `tune_conf`). It also scores the test half without images confirmed by eye to be missing many labels.
- `run_scut_espdl.py`: Runs the simulated board pipeline on all 4,405 SCUT-HEAD images and saves per-image results and the worst cases. Label matching always uses IoU 0.45, whatever the NMS IoU.
- `render_changes.py`: Draws labels, the old INT8 model and the improved model side by side for the 20 images that improved most and the 20 that got worse most. Runs both models only on those images and stops if their counts don't match the saved ones.
- `render_worst_cases.py`: Optional; draws labelled vs. predicted boxes for the current worst overcounts and undercounts (not part of `run_all.sh`).
- `test_zoom_hypothesis.py`: Compares zoom modes on the 40 worst images (`plan_zoom_windows`). These images were chosen because the model failed on them, so use `heldout_eval.py` to judge changes.
- `test_enhancement.py`: Compares image filters on the 40 worst images, with the same limitation.
- `speed_tests/`: Board speed tests (the faster setup was deployed 2026-11-30; the thresholds were not changed). Splitting big convolutions (bit-identical INT8) plus a 64 KB data cache made inference 4.5× faster (2537 → 561 ms/tile); separate overview/zoom thresholds raise F1 but not proven counting accuracy. See its `SUMMARY.MD`.
- `label_review/`: Reviews SCUT labels with pretrained YOLO11n and YOLO26 models and records the visual audits. See its `SUMMARY.MD`.
- `under_detection_tests/`: Six-panel comparisons for the 20 worst undercounts.
- `results/int8_search.json`, `results/heldout_comparison.json`: Settings search and held-out results.
- `results/scut_results.csv`, `results/worst_cases_summary.json`: Full-dataset results for the fixed model.
- `results/zoom_hypothesis.json`, `results/enhancement_ablation.json`: Zoom and filter tests on the fixed model's own worst 40 images.
- `results/changes.csv`: Old and new counts and errors for every image, biggest improvement first.
- `results/visuals/best/`, `results/visuals/worst/`: Before/after images from `render_changes.py` (ignored by git). The original pre-fix results are in git commit `8e81964`.
- `results/eval_cache/`, `results/logs/`, `results/run_state/`: Saved detections, logs and progress (ignored by git).
