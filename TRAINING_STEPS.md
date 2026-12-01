# Step-by-Step Training & Deployment Guide

End-to-end command reference for building the rebalanced indoor/classroom head-counting dataset (`data/yolo_320_rebal`, bus scenes excluded), training the final 80-epoch `yolo11n_p3p4` (`320×320`) detector from `weights/11n-head.pt`, evaluating on held-out test scenes, exporting pure INT8 `.espdl`, flashing the ESP32-S3-CAM, and viewing live detections over USB.

## 1. Profile Architecture Before Training

Verify PSRAM, DMA bandwidth, and timing on `ESP32-S3-CAM N16R8 + OV2640` (`1280×1024` SXGA JPEG @ 20 MHz):

```bash
python3 -m esp32s3_sim --model train/yolo11n_p3p4.yaml --imgsz 320 --res sxga --format JPEG --xclk 20 --profile-only
```

## 2. Build the Rebalanced Dataset (`data/yolo_320_rebal`, No Bus Scenes)

Rebuilds the `320×320` guided-ROI dataset focused on classrooms, indoor scenes, CrowdHuman (capped to 6,000 train scenes), and MIT Indoor 67 empty rooms (`bus=0` and `neg_coco=0` exclude bus and COCO negative splits from both train and val):

```bash
python3 train/prepare_datasets.py \
  --imgsz 320 \
  --out-root data/yolo_320_rebal \
  --overwrite \
  --max-ch 6000 \
  --max-mit-neg 0 \
  --repeat PartA=3 PartB=2 ch=1 neg_mit=3 bus=0 neg_coco=0
```

## 3. Final Training (`80` Epochs, `close_mosaic=20`, From `weights/11n-head.pt`)

Trains `yolo11n_p3p4` (`320×320`, 2-scale P3/P4) from `weights/11n-head.pt` scratch using `OV2640SensorAugment` aligned to SXGA JPEG→RGB565 (`p_jpeg=0.25`, `p_rgb565=0.35`, `p_blur=0.25`, `p_gray=0.0`). On the RTX 2050 (4 GB VRAM), expect ~4.3–4.8 hours; interrupted runs resume automatically if you re-run the same command:

```bash
python3 train/train_models.py \
  --models yolo11n_p3p4 \
  --yolo-root data/yolo_320_rebal \
  --run-suffix _rebal_e80 \
  --hyp epochs=80 close_mosaic=20 batch=16
```

Check `runs/detect/benchmark_summary.md` (and `.csv`) after training for `count_score`, `PartA_mae`, `PartB_mae`, `neg_fp_per_img`, and `f1`. Pass `--redo` only if you want to discard a finished run and train from scratch again.

## 4. Evaluate on Unseen `test` Scenes

Run full-resolution guided-ROI SAHI evaluation on the held-out `test` split of `data/yolo_320_rebal` (never touched during training or confidence tuning):

```bash
python3 train/evaluate_models.py \
  --weights runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt \
  --yolo-root data/yolo_320_rebal \
  --subset test \
  --pixel-format RGB565 --xclk 10
```

## 5. Pure INT8 Quantization & `.espdl` Export

Export the raw undecoded YOLO head (`best_rawhead.onnx`), quantize to pure INT8 `.espdl` with ESP-PPQ using the tuned defaults (`--calib-algorithm percentile`, `--percentile 0.9999`, `--cls-exponent -4`, `--calib-tiles 1024`, `--iou 0.55`), and tune the INT8 confidence threshold on `tune` (saving both thresholds and `quant` settings into `weights/thresholds.json`):

```bash
.venv/bin/python train/quant_eval.py \
  --weights runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt \
  --yolo-root data/yolo_320_rebal \
  --subset tune
```

Verify the exported INT8 model against FP32 on the held-out `test` split (never modifies saved thresholds):

```bash
.venv/bin/python train/quant_eval.py \
  --weights runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt \
  --yolo-root data/yolo_320_rebal \
  --subset test
```

- All shared INT8 settings live in `train/espdl_quant.py` and are recorded under `quant` in `weights/thresholds.json`, so evaluation scripts rebuild the exact quantized graph that was exported.
- Pass `--export-only` to regenerate `best_rawhead.onnx` and `best.espdl` without running dataset evaluation (keeps existing `conf` in `thresholds.json`).
- Only `--subset tune` updates the saved `conf` and `iou`; never choose thresholds on `test`.
- To re-run the full quantization hyperparameter search or full-dataset board-simulation suite, use `.venv/bin/python test_espdl/search_int8_settings.py --apply` or `bash test_espdl/run_all.sh`.
- ESP-PPQ's `Skip ... because it's not exportable`, `skip not QuantableOperation`, and `/layers.8/Resize ... "None" at its input 1` messages are harmless.

## 6. Flash ESP32-S3-CAM & Run Live USB Viewer

The board runs `best_split40.espdl`, a faster version of `best.espdl` with bit-identical INT8 outputs. After every new `best.espdl` export, re-create it first:

```bash
.venv/bin/python test_espdl/speed_tests/export_split_model.py \
  --max-kb 40 \
  --out runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best_split40.espdl
```

`weights/thresholds.json` holds the `conf`, `trigger_conf`, and `iou` for `best.espdl` and `best_split40.espdl`. Training and the INT8 search set them; once INT8 settings are saved, `evaluate_models.py` only adds its results to the history. Pass `--flash-firmware --flash-model` to `firmware/usb_viewer.py` to bake those thresholds into the firmware (`-DDEFAULT_DET_CONF` / `-DDEFAULT_TRIGGER_CONF`), flash the `.espdl` model to `0x310000`, and open the live SXGA USB viewer in one command:

```bash
.venv/bin/python firmware/usb_viewer.py \
  --port /dev/ttyACM0 \
  --flash-firmware \
  --flash-model runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best_split40.espdl \
  --max-tiles 4 \
  --jpeg-quality 12
```

(Add `--continuous-camera` to keep the camera capturing all the time, which `[O]` overlapped capture needs. Add `--flash-only` to flash without launching the GUI, or omit `--flash-firmware --flash-model` to reconnect using the thresholds already baked into the board.)

Viewer hotkeys: `[Q]` quit, `[S]` save annotated PNG + raw JPEG + JSON, `[T]` toggle guided-ROI tile boxes, `[O]` toggle overlapped capture, `[+]`/`[-]` adjust confidence threshold, `[Space]` pause/resume.

## 7. Optional: Test in the Simulator HUD

```bash
python3 -m esp32s3_sim \
  --model runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt \
  --imgsz 320 --res sxga --format JPEG --xclk 20 --tiles guided --max-tiles 4 \
  --source 0
```

## Metrics Quick Reference

- **`count_score`** (lower is better): Primary selection metric combining relative count error across classrooms (`PartA`) and indoor scenes (`PartB`) plus empty-room false-positive penalty (`neg_mit`).
- **`MAE` / `Bias` / `Acc ±1`**: Average head-count error per scene, systematic over/under-counting sign, and percentage of scenes within ±1 person.
- **`neg_fp_per_img`**: False heads per empty indoor scene (target `<= 0.05`).
- **`F1` / `balanced_f1`**: Per-box IoU (`>= 0.45`) check ensuring accurate counts are not lucky cancellations of false positives and missed heads.
- **`esp_frame_s` / `esp_psram_mb`**: Simulated ESP32-S3 check time and PSRAM usage (target `<= 7.5 MiB` on N16R8).
