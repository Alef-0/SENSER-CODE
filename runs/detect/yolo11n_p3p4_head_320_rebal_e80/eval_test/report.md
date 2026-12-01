# Evaluation Report — `best.pt` (`test`)

- **Weights:** `runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.pt`
- **Dataset / Subset:** `data/yolo_320_rebal` / `test` (607 scenes)
- **Input / Strategy:** `imgsz=320`, `guided_roi`, `trigger_conf=0.10`, `4.12` passes/frame
- **Tile mAP:** `mAP50=0.8279`, `mAP50-95=0.3938`
- **Selected (`conf=0.350`):** `F1=0.9137` (`P=0.905`, `R=0.922`), `balF1=0.9093`, `MAE=1.761`, `bias=+0.45`, `acc±1=70.7%`, `neg_fp/img=0.000` (0 empty scenes), `count_score=0.0843`
- **Confusion (`conf=0.350`):** `TP=13168`, `FP=1380`, `FN=1107`, `TN=4250` (head recall `0.922`, bg reject `0.755`)
- **ESP32-S3 INT8 (RGB565 @10MHz):** `4.66 s/tile` x `4.12` -> **`19.62 s/check`** (`<=10s`: `False`), PSRAM `5.33 MiB`, `0.72M` params, `582.4M` MACs/tile

## Confidence Sweep

| conf | F1 | P | R | balF1 | MAE | bias | PartA | PartB | bus | neg_fp/img | count_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|0.100 | 0.8160 | 0.711 | 0.958 | 0.8168 | 8.275 | +8.17 | 12.58 | 6.18 | nan | 0.044 | 0.3583 |
|0.150 | 0.8524 | 0.771 | 0.953 | 0.8522 | 5.735 | +5.55 | 8.61 | 4.39 | nan | 0.015 | 0.2457 |
|0.200 | 0.8777 | 0.818 | 0.947 | 0.8762 | 4.058 | +3.74 | 5.77 | 3.42 | nan | 0.015 | 0.1786 |
|0.250 | 0.8944 | 0.853 | 0.940 | 0.8916 | 2.911 | +2.42 | 3.78 | 2.80 | nan | 0.015 | 0.1332 |
|0.300 | 0.9058 | 0.881 | 0.932 | 0.9022 | 2.166 | +1.38 | 2.46 | 2.42 | nan | 0.015 | 0.1041 |
| **0.350** | 0.9137 | 0.905 | 0.922 | 0.9093 | 1.761 | +0.45 | 1.77 | 2.19 | nan | 0.000 | 0.0843 |
|0.400 | 0.9161 | 0.925 | 0.908 | 0.9113 | 1.773 | -0.43 | 1.78 | 2.20 | nan | 0.000 | 0.0849 |
|0.425 | 0.9158 | 0.933 | 0.899 | 0.9109 | 1.914 | -0.85 | 2.03 | 2.28 | nan | 0.000 | 0.0904 |
|0.450 | 0.9151 | 0.941 | 0.891 | 0.9102 | 2.115 | -1.25 | 2.38 | 2.39 | nan | 0.000 | 0.0984 |
|0.475 | 0.9128 | 0.948 | 0.880 | 0.9079 | 2.361 | -1.70 | 2.78 | 2.54 | nan | 0.000 | 0.1084 |
|0.500 | 0.9089 | 0.955 | 0.867 | 0.9045 | 2.669 | -2.18 | 3.36 | 2.66 | nan | 0.000 | 0.1200 |
|0.525 | 0.9025 | 0.963 | 0.849 | 0.8984 | 3.130 | -2.78 | 4.17 | 2.91 | nan | 0.000 | 0.1382 |
|0.550 | 0.8932 | 0.970 | 0.828 | 0.8902 | 3.708 | -3.46 | 5.15 | 3.24 | nan | 0.000 | 0.1613 |
|0.575 | 0.8755 | 0.975 | 0.794 | 0.8737 | 4.534 | -4.37 | 6.51 | 3.76 | nan | 0.000 | 0.1948 |
|0.600 | 0.8521 | 0.981 | 0.753 | 0.8525 | 5.573 | -5.46 | 8.34 | 4.29 | nan | 0.000 | 0.2356 |
|0.650 | 0.7546 | 0.989 | 0.610 | 0.7644 | 9.025 | -9.00 | 14.67 | 5.83 | nan | 0.000 | 0.3682 |
|0.700 | 0.4582 | 0.993 | 0.298 | 0.4890 | 16.473 | -16.47 | 28.72 | 8.79 | nan | 0.000 | 0.6501 |

## Pass-1 Trigger Table

| trigger | occupied no-zoom | heads missed | empty zoomed |
| --- | --- | --- | --- |
| 0.03 | 2/508 | 2 | 4/29 |
| 0.05 | 2/508 | 2 | 1/29 |
| 0.08 | 4/508 | 5 | 0/29 |
| 0.10 | 5/508 | 6 | 0/29 |
| 0.15 | 6/508 | 8 | 0/29 |
| 0.20 | 7/508 | 9 | 0/29 |
| 0.25 | 7/508 | 9 | 0/29 |
| 0.30 | 9/508 | 16 | 0/29 |

## Top Count-Error Scenes

| scene | domain | gt | pred | err | tp | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `PartB_00169.jpg` | PartB | 54 | 151 | +97 | 53 | 98 | 1 |
| `PartB_02190.jpg` | PartB | 93 | 161 | +68 | 85 | 76 | 8 |
| `PartB_00989.jpg` | PartB | 76 | 51 | -25 | 49 | 2 | 27 |
| `PartA_01041.jpg` | PartA | 60 | 83 | +23 | 59 | 24 | 1 |
| `PartB_02137.jpg` | PartB | 62 | 83 | +21 | 45 | 38 | 17 |
| `PartB_01913.jpg` | PartB | 58 | 39 | -19 | 31 | 8 | 27 |
| `PartB_00916.jpg` | PartB | 46 | 64 | +18 | 39 | 25 | 7 |
| `PartB_01073.jpg` | PartB | 55 | 37 | -18 | 29 | 8 | 26 |
| `PartB_00743.jpg` | PartB | 57 | 41 | -16 | 35 | 6 | 22 |
| `PartB_01886.jpg` | PartB | 74 | 58 | -16 | 56 | 2 | 18 |
| `PartA_01036.jpg` | PartA | 75 | 87 | +12 | 72 | 15 | 3 |
| `PartA_00353.jpg` | PartA | 85 | 74 | -11 | 73 | 1 | 12 |

## Empty Scenes With False Positives (0 total)

| scene | false heads | max_conf |
| --- | --- | --- |

## Generated Files

- `report.md` / `report.json`: Full evaluation summary and machine-readable data.
- `conf_sweep.csv` / `per_scene.csv`: Sweep table and per-scene error breakdown.
- `sweep_curves.png`: F1/MAE/neg_fp vs. conf and Pass-1 trigger trade-off plots.
- `confusion_matrix.png` / `confusion_matrix_normalized.png`: Head vs. background confusion matrices.
