# New Model: Head Counter + 5 Face Points (`yolo11n_p3p4_pose`)

This folder holds a new candidate model trained in `ESP32-S3 New` on 2026-12-02/03. It is the deployed `yolo11n_p3p4` head counter with an extra output: 5 face points per head. It has not replaced the deployed model in `runs/detect/yolo11n_p3p4_head_320_rebal_e80/`.

## Intent

The deployed model only counts heads. The goal was to also find faces, using the same model and the same speed on the ESP32-S3. The counted object stays the **head**, so people facing away are still counted. Each head also gets 5 face points: `eye_left`, `eye_right`, `nose`, `mouth_left` and `mouth_right`. A head with no visible face gets no points.

The alternative was a separate face detector (SCRFD). It was tested as well; see [Results](#results).

## What Was Downloaded

| Download | Source | Used for |
| --- | --- | --- |
| SCRFD-10G-KPS (`det_10g.onnx`) | InsightFace `buffalo_l.zip` v0.7 | Large face detector that made the face point labels; also compared |
| SCRFD-500M-KPS (`det_500m.onnx`) | InsightFace `buffalo_s.zip` v0.7 | Small face detector, compared against the new model |
| COCO-WholeBody v1.0 annotations (train + val JSON) | COCO-WholeBody project | Hand-labelled face boxes and face points |
| COCO `train2017` images | COCO 2017 | Images for the COCO-WholeBody faces; only 30,343 of 118,287 with usable faces were kept |
| WIDER FACE + RetinaFace 5-point labels | WIDER FACE | Downloaded but **not used** in the final dataset |

Both SCRFD models are licensed for non-commercial research only, so they must not be committed.

## What Changed in the Code

All changes are in `ESP32-S3 New`; none of them are in this project yet.

- **`train/label_faces.py` (new):** runs SCRFD-10G on SCUT-HEAD, CrowdHuman and the bus images and matches each face to a head box. It saves one face (box + 5 points) or "no face" per head in `data/datasets/face_landmarks/`.
- **`train/filter_coco_wholebody.py` (new):** keeps only the COCO images whose people have a usable face with all 5 points visible. Train: 30,343 of 118,287 images (53,842 faces); val: 1,166 of 5,000.
- **`train/prepare_kps_dataset.py` (new):** builds `data/yolo_320_kps`. It uses the same scenes, splits, tiling and repeats as the deployed model's `yolo_320_rebal`, and adds:
  - the 5 face points to each head label (`0 0 0` when there is no face or a point falls outside the tile);
  - 4,809 COCO face scenes, train only. COCO has face boxes, not head boxes, so each face box is enlarged to a head box using a size ratio measured on 148k heads where SCRFD found a face.
- **`train/yolo11n_p3p4_pose.yaml` (new):** the deployed P3/P4 architecture with a `Pose` head (box + class + 5 points) in place of the `Detect` head.
- **`train/train_models.py` (changed):**
  - adds a pose trainer for `*_pose` models, still picking `best.pt` by counting score on `tune`;
  - adds `--init-weights`, so a run can start from the deployed `best.pt`.
- **`train/compare_face_models.py` (new):** scores the head models and the SCRFD face detectors on the same scenes. It also exports SCRFD to INT8 `.espdl` for board timing. It now checks that every model file exists before it starts.
- **Docs:** `TRAINING_STEPS.md` has a new step 8 with these commands. The `SUMMARY.MD` files and `ENVIROMENT.MD` list the new files and datasets.

## How It Was Trained

1. Label the faces with SCRFD-10G (`label_faces.py`) and filter COCO-WholeBody (`filter_coco_wholebody.py`).
2. Build the dataset (about 1 minute):

   ```bash
   python3 train/prepare_kps_dataset.py --out-root data/yolo_320_kps --overwrite
   ```

   Result: 58,568 train entries (11.1% empty tiles) and the same 1,141 val scenes as the deployed model.

3. Fine-tune from the deployed model:

   ```bash
   .venv/bin/python train/train_models.py \
     --models yolo11n_p3p4_pose \
     --yolo-root data/yolo_320_kps \
     --init-weights runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt \
     --run-suffix _kps_ft40 \
     --hyp epochs=40 close_mosaic=10 batch=16
   ```

   273 of 301 weight tensors (backbone, neck, box/class head) were copied from the deployed model. Only the face point branch started new, which is why 40 epochs were enough (the deployed model trained for 80). The other settings match the deployed run: 320 input, cosine LR, mosaic 0.75, seed 42, and the OV2640 JPEG/RGB565/blur augmentation. Training finished on 2026-12-03 07:02 UTC.

## Files in `weights/`

- `best.pt`: chosen by counting score on the `tune` scenes. **This is the model to use.**
- `last.pt`: the model after the last epoch.
- `best.onnx`: `best.pt` exported to ONNX.
- `best_head_rawhead.onnx`, `best_head.espdl`, `best_head_split40.espdl`: INT8 head-only exports (without `cv4` face keypoints), calibrated with ESP-PPQ (`percentile=0.9999`, `cls_exponent=-4`, 380 tiles from `scut_head_samples/`); `split40` splits Convs > 40 KB bit-identically.
- `best_pose_rawhead.onnx`, `best_pose.espdl`, `best_pose_split40.espdl`: INT8 full pose exports (head + 5 face keypoints `cv4`, bit-identical `split40`). **Deployed default on the ESP32-S3 (`0x310000`).**
- `thresholds.json`: the confidence picked on `tune` (`conf` 0.375, `trigger_conf` 0.1, `iou` 0.45) plus INT8 export settings.

## Other Files

- Training plots and samples copied from the run folder `runs/detect/yolo11n_p3p4_pose_head_320_kps_ft40/` in `ESP32-S3 New`: `results.png`/`results.csv`, box and pose P/R/F1/PR curves (`Box*_curve.png`, `Pose*_curve.png`), confusion matrices, `labels.jpg`, `train_batch*.jpg`, `val_batch*_labels.jpg`/`val_batch*_pred.jpg`, `args.yaml` and `training_done.json`.
- `eval_test/`: `evaluate_models.py` on the 607 `test` scenes (2026-12-03), the same evaluation as the deployed model's `runs/detect/yolo11n_p3p4_head_320_rebal_e80/eval_test/`: `report.md`/`report.json`, `conf_sweep.csv`, `per_scene.csv`, `sweep_curves.png` and confusion matrices.

Measured on the ESP32-S3-CAM N16R8 (`esp32-s3-publisher`, 64 KB data cache, multi-core):
- `best_head_split40.espdl` (`820.0 KiB`): `556 ms/tile`, model PSRAM `1,796,256 B`, model SRAM `61,808 B`, free SRAM `104,916 B`, free PSRAM `3,422,004 B`.
- `best_pose_split40.espdl` (`861.1 KiB`, deployed): `574 ms/tile`, model PSRAM `1,832,960 B`, model SRAM `66,392 B`, free SRAM `100,132 B`, free PSRAM `3,385,160 B`. Firmware decodes the 5 face points and publishes `face_count` and `faces` in `/Camera` JSON.

## Results

### Counting on `tune` (FP32, from `benchmark_summary.md`)

| Model | Count score (lower is better) | Conf | Head F1 | PartA MAE | PartB MAE | False heads per empty room | Params (M) | Simulated PSRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deployed `yolo11n_p3p4` | **0.064** | 0.350 | **0.921** | **1.814** | **1.444** | **0.000** | 0.722 | 5.335 |
| New `yolo11n_p3p4_pose` | 0.071 | 0.375 | 0.918 | 1.860 | 1.538 | 0.014 | 0.755 | 5.366 |

### Counting and faces on `test` (`compare_face_models.py`)

| Model | Count MAE | Bias | Face recall | Point error | Board ms per tile |
| --- | --- | --- | --- | --- | --- |
| Deployed `yolo11n_p3p4` | **1.761** | +0.450 | – | – | 547 |
| New `yolo11n_p3p4_pose` | 1.835 | +0.379 | **0.799** | 6.73% | not measured |
| SCRFD-500M INT8 | 9.725 | −8.476 | 0.549 | 6.93% | 492 |
| SCRFD-10G | 7.832 | −7.305 | 0.655 | 3.36% | 7447 |

- **Face recall** is the share of heads with a labelled face whose face the model found.
- **Point error** is the median distance between predicted and labelled face points, as a percentage of head size.
- The SCRFD-10G point error is low because it made the labels it is scored against.
- The full `test` run of the new model (including its false-face rate) was interrupted, so the new model's `test` numbers above come from the printed output before the stop.

### Full `test` evaluation (`eval_test/`, FP32 `best.pt`, guided ROI)

Run on 2026-12-03 with `evaluate_models.py --subset test --pixel-format RGB565 --xclk 10` (conf picked on `tune`). It confirms the counting numbers above; it does not score face points.

| Model | Conf | Tile mAP50 | F1 | P | R | MAE | Bias | ±1 accuracy | PartA MAE | PartB MAE | False heads per empty room | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deployed `yolo11n_p3p4` | 0.350 | 0.828 | **0.914** | 0.905 | 0.922 | **1.761** | +0.45 | **70.7%** | 1.77 | **2.19** | 0.000 | 4.12 |
| New `yolo11n_p3p4_pose` | 0.375 | **0.829** | 0.912 | 0.904 | 0.919 | 1.835 | **+0.38** | 70.3% | 1.86 | 2.27 | 0.000 | 4.09 |

At `conf` 0.400 the new model reaches MAE 1.766 and bias −0.06 on `test`, but the deployed threshold was picked on `tune` and was not changed. The worst scene is the same for both models (`PartB_00169.jpg`, +97 deployed, +114 new).

## Conclusion

- **Counting only:** keep the deployed model. It is slightly better (MAE 1.76 vs 1.84), with no false heads in empty rooms against 0.014 per room.
- **Counting and faces:** use the new model. One model does both jobs, with 0.03M more parameters. SCRFD only finds visible faces, so it under-counts heads by 7–14 per scene.

## Deployed Status (2026-12-03)

Deployed as the default model on both `firmware/webcam_viewer.py` (`new_model/weights/best.pt`) and the ESP32-S3-CAM (`new_model/weights/best_pose_split40.espdl`, `DEFAULT_DET_CONF=0.375f`, `DEFAULT_NMS_IOU=0.45f`), with firmware decoding the 5 face keypoints and publishing `face_count` + `faces` in `/Camera` JSON.
