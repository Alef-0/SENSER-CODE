# `train` Summary

Dataset preparation, training, full-resolution SAHI evaluation, and ESP-PPQ INT8 quantization scripts.

## Files

- `common.py`: Shared constants, deterministic scene grouping/splitting (`stable_bucket`, `clip_id`, `scene_domain`, `scene_group`, `eval_subset`, `list_val_scenes`), label/IoU helpers (`yolo_lines_to_xyxy`, `pairwise_iou`, `greedy_match`), `dataset_imgsz`, and per-model `weights/thresholds.json` helpers (`recommend_trigger_conf`, `save_weights_thresholds`, `load_weights_thresholds`).
- `prepare_datasets.py`: Clean from-scratch dataset builder (`BuildConfig`, `Scene`, `load_scut_head`, `load_bus_heads`, `load_crowdhuman`, `load_empty_scenes`, `_write_scene`) supporting per-group repeats/exclusion (`GROUP=0`, e.g., `bus=0 neg_coco=0` for `data/yolo_320_rebal`), `--max-ch`, and `--max-mit-neg`, outputting guided-ROI tiles and full-res eval symlinks under `--out-root`.
- `train_models.py`: Trains head detectors (`SeatedHeadTrainer`) with OV2640 JPEG→RGB565 + blur `OV2640SensorAugment` (`p_jpeg=0.25`, `p_rgb565=0.35`, `p_blur=0.25`, `p_gray=0.0`), counting-based `best.pt` selection, `StrideMatchedDistillationModel`, auto-resume, safe ONNX export, and `benchmark_summary.csv`/`.md`.
- `evaluate_models.py`: Full-resolution SAHI evaluation library and CLI (`_apply_pixel_format`, `cache_scenes`, `evaluate_grid`, `summarize_counts`, `pick_best`, `trigger_table`, `per_scene_rows`, `save_sweep_plot`, `save_eval_artifacts`, `tile_map`, `esp32_profile`), including grayscale frame conversion and `eval_<subset>_gray` output separation when `--pixel-format GRAY`.
- `espdl_quant.py`: Shared ESP-PPQ settings and exporter (`QuantConfig`, `LEGACY_KL`, `load_calib_batches`, `quantize_rawhead`, `output_exponents`). Defaults to percentile (`0.9999`) calibration on `1,024` tiles with a finer class-output scale (`cls_exponent=-4`), rejects invalid ESP-DL shifts, and quantizes a temporary ONNX copy because ESP-PPQ overwrites its input file.
- `quant_eval.py`: Exports raw undecoded YOLO heads (`RawHead`, `export_raw_head`), quantizes to INT8/mixed-INT16 `.espdl` through `espdl_quant.py` (`--export-only` and `--iou`, default `0.55`), and compares FP32 vs INT8 counting accuracy (`RawHeadDetector`). Only `--subset tune` can change the saved confidence.
- `yolo11n_p3p4.yaml`: 2-scale P3/P4 YOLO11n architecture (`width=0.25`, ~0.72M params) — final deployment architecture.
- `yolo11n_p3p4_w20.yaml`: Balanced 2-scale P3/P4 YOLO11n architecture (`width=0.20`, ~0.54M params).
- `yolo11n_p3p4_slim.yaml`: Slim 2-scale P3/P4 YOLO11n architecture (`width=0.16`, ~0.43M params).
