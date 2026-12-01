# ESP32-S3-CAM Hardware Benchmarks & Deployment Architecture Discussion

Summary of real on-board **ESP32-S3-CAM (N16R8)** benchmarks, RAM/SRAM analysis, OV2640 capture and JPEG pipelines, concurrent capture trade-offs, and `1280×720` / `1280×1024` vs. `1600×1200` simulations for the offline head-counting detector.

> **Update (2026-11-30):** the timings below are from before the data-cache fix. The deployed setup (64 KB cache + `best_split40.espdl`) takes about 0.56 s per `320×320` tile and 3.4 s per 5-pass frame. See `test_espdl/speed_tests/SUMMARY.MD`.

---

## 1. Real ESP32-S3-CAM Board Benchmarks (SCUT-HEAD PartA)

Tested on the connected **ESP32-S3-CAM N16R8** (dual-core Xtensa LX7 @ 240 MHz, 512 KB SRAM, 8 MiB OPI PSRAM, 16 MiB Flash) via `firmware/bench_board.py` and `firmware/src/main.cpp` using **ESP-DL 3.3.11 (`RUNTIME_MODE_MULTI_CORE`)**.

- **Dataset slice:** 10 evenly spaced `SCUT-HEAD PartA` test classroom scenes (`827×472` to `1270×723`, 2–75 heads/scene, **363 total ground-truth heads**).
- **Raw results file:** `runs/detect/esp32_parta_bench.json`.

| Model | `.espdl` Flash | Detected / 363 GT | TP / FP / FN | Prec / Rec / F1 | MAE (Bias) | Avg Passes | Tile Inf (s) | Tile Pre / Dec (ms) | Scene Inf (s) | Model / Free PSRAM (MiB) | Model / Free SRAM (KB) |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`p3p4_256_int8`** | 813 KB | 311 / 363 | 300 / 11 / 63 | 96.5% / 82.6% / **0.8902** | 5.2 (-5.2) | 4.4 | **1.578** | 10.3 / 8.5 | **6.94** | 1.33 / **6.48** | 55.7 / **226.8** |
| `p3p4_256_int16h` | 1046 KB | 314 / 363 | 303 / 11 / 60 | 96.5% / 83.5% / 0.8951 | 4.9 (-4.9) | 4.4 | 3.044 | 10.3 / 8.7 | 13.40 | 1.55 / 6.26 | 66.4 / 216.1 |
| `head_256_int8` | 2734 KB | 309 / 363 | 291 / 18 / 72 | 94.2% / 80.2% / 0.8661 | 5.4 (-5.4) | 4.8 | 2.588 | 10.3 / 8.1 | 12.42 | 3.21 / 4.59 | 105.4 / 177.1 |
| `head_256_int16h` | 3187 KB | 350 / 363 | 327 / 23 / 36 | 93.4% / 90.1% / 0.9173 | 2.7 (-1.3) | 4.7 | 4.267 | 10.3 / 8.8 | 20.06 | 3.64 / 4.17 | 124.2 / 158.3 |
| **`p3p4_320_int8`** | 817 KB | 352 / 363 | 332 / 20 / 31 | 94.3% / 91.5% / **0.9287** | 2.5 (-1.1) | 5.0 | 2.480 | 16.2 / 10.3 | 12.40 | 1.76 / **5.94** | 58.4 / **224.2** |
| `p3p4_320_int16h` | 1050 KB | 357 / 363 | 333 / 24 / 30 | 93.3% / 91.7% / 0.9250 | **2.0 (-0.6)** | 5.0 | 4.516 | 16.2 / 10.6 | 22.58 | 1.98 / 5.72 | 68.4 / 214.1 |
| `head_320_int8` | 2735 KB | 164 / 363 | 160 / 4 / 203 | 97.6% / 44.1% / 0.6072 | 19.9 (-19.9) | 4.5 | 4.067 | 16.2 / 9.8 | 18.30 | 3.58 / 4.12 | 105.5 / 177.0 |
| `head_320_int16h` | 3187 KB | 289 / 363 | 280 / 9 / 83 | 96.9% / 77.1% / 0.8589 | 7.4 (-7.4) | 4.3 | 6.482 | 16.2 / 11.6 | 27.87 | 4.01 / 3.69 | 124.4 / 158.1 |

### Key Board Findings

- **Pure INT8 P3/P4 is the clear winner:** `p3p4_320_int8` achieved the highest F1 (`0.9287`) with virtually zero INT8 quantization drop (outperforming `p3p4_320_int16h` on F1 while running 1.82× faster). By contrast, full-head `head_320_int8` collapsed to `44.1%` recall under INT8.
- **INT16 heads (`_int16h`) nearly double per-tile latency** (`1.58 s` to `3.04 s` at `256`; `2.48 s` to `4.52 s` at `320`) for negligible gain on P3/P4 models.
- **Memory reporting note:** In `firmware/src/main.cpp`, summing every entry in `g_model->get_memory_info()` includes ESP-DL's `"total"` key alongside per-category keys, double-counting `model_psram` and `model_sram` in the raw JSON. The table above reports true model usage (`raw / 2`) alongside the exact `heap_caps_get_free_size()` readings (`free_psram` / `free_sram`).
- **USB receive buffer note:** During USB benchmarking, `g_rgb_buf` occupies an extra `0.19 MiB` (`256×256×3`) or `0.29 MiB` (`320×320×3`) of PSRAM that is freed in standalone camera firmware.
- **Static profiler calibration gap:** The roofline estimator in `esp32s3_sim/profiler.py` estimated `4.66 s/tile` for `p3p4_320_int8`, whereas real dual-core ESP-DL 3.3.11 hardware measured **`2.480 s/tile`** (**1.88× faster**).

---

## 2. End-to-End Latency (`1600×1200` UXGA Capture to Decoded Counts)

Neural network inference time depends only on `imgsz` (`256` or `320`) and the number of guided-ROI passes (`1` pass for empty/close-up scenes, `~3` passes for typical scenes, up to `5` passes = 1 overview + 4 zoom tiles for dense classrooms). Inference accounts for **~94–96%** of end-to-end latency.

- **OV2640 `1600×1200` capture:** `330 ms` for raw `RGB565 @ 10 MHz` (18 MB/s DMA-safe) or `165 ms` for `GRAY @ 20 MHz` (18 MB/s DMA-safe).
- **PSRAM crop / unpack / letterbox (`1600×1200` to tile, RGB565):** `65–99 ms` for `256×256` (1–5 passes); `65–118 ms` for `320×320` (1–5 passes).
- **On-board input LUT + DFL/sigmoid/NMS decode (measured):** `~19 ms/tile` (`256`), `~27 ms/tile` (`320`), plus `< 5 ms` cross-tile NMS merge.

| Model | RGB565 @ 10 MHz 1 pass | RGB565 @ 10 MHz 3 passes | RGB565 @ 10 MHz 5 passes | GRAY @ 20 MHz 5 passes | Meets 10 s Worst-Case Budget |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`p3p4_256_int8`** | **1.99 s** | **5.20 s** | **8.41 s** | **8.21 s** | **Yes** |
| **`p3p4_320_int8`** | **2.90 s** | **7.94 s** | **12.98 s** | **12.77 s** | 1–3 passes only (4p = 10.5 s) |
| `head_256_int8` | 3.00 s | 8.23 s | 13.46 s | 13.26 s | 1–3 passes only |
| `p3p4_256_int16h` | 3.46 s | 9.60 s | 15.74 s | 15.54 s | 1–3 passes only |
| `head_320_int8` | 4.49 s | 12.70 s | 20.91 s | 20.71 s | No (poor INT8 recall) |
| `head_256_int16h` | 4.68 s | 13.27 s | 21.86 s | 21.66 s | No |
| `p3p4_320_int16h` | 4.94 s | 14.05 s | 23.16 s | 22.96 s | No |
| `head_320_int16h` | 6.90 s | 19.95 s | 33.00 s | 32.79 s | No |

### UXGA Frame Buffer PSRAM Headroom

- A single `1600×1200` raw **RGB565** frame buffer uses **3.66 MiB** PSRAM (`GRAY` uses **1.83 MiB**; `JPEG` uses **~0.37 MiB**).
- Without the USB benchmark receive buffer, `p3p4_256_int8` leaves **~3.01 MiB** free PSRAM after a `1600×1200` RGB565 frame buffer, and `p3p4_320_int8` leaves **~2.57 MiB** free. By contrast, `head_320_int16h` only leaves **~0.32 MiB** (too tight for UXGA RGB565).

---

## 3. Image Capture Pipeline, JPEG Conversion & Internal SRAM Map

### How OV2640 Capture and JPEG Work

1. **Clock & rolling-shutter exposure (OV2640):** ESP32-S3 drives `XCLK` (`20 MHz` for JPEG/GRAY, `10 MHz` for raw RGB565). The OV2640 exposes rows line-by-line and runs its on-chip ISP (AE, AWB, Bayer demosaicing to YUV).
2. **On-chip hardware JPEG encoding (OV2640 DSP):** JPEG compression happens **inside the OV2640**, not on the ESP32-S3. In `PIXFORMAT_JPEG`, the sensor runs 8×8 DCT, quantization (`jpeg_quality`), and Huffman encoding on the fly, cutting wire/DMA rate from `~18 MB/s` (raw RGB565) down to **`~1–4 MB/s`** (`~150–350 KB` per UXGA frame).
3. **`LCD_CAM` + GDMA (ESP32-S3):** `LCD_CAM` latches DVP bytes on `PCLK` into a hardware FIFO; GDMA transfers chunks into small internal SRAM bounce buffers without CPU polling.
4. **`cam_task` to PSRAM:** FreeRTOS `cam_task` copies completed DMA bounce chunks into the PSRAM frame buffer until `VSYNC` signals end-of-frame.
5. **Software JPEG decode (ESP32-S3 CPU):** The ESP32-S3 has **no hardware JPEG decoder**. SIMD-accelerated `esp_new_jpeg` / `esp_jpeg` decodes `1600×1200` JPEG to an `RGB565` buffer in PSRAM in **~95–150 ms** (`~49–75 ms` at `1280×720`); scalar `tjpgd` is slower (`~250–450 ms`), though `tjpgd` supports built-in 1/4-scale IDCT downscaling (`400×300`, `~25 ms`) for fast Pass-1 overviews on empty scenes.

### What Lives Inside the 512 KB Internal SRAM

Zero-wait-state internal SRAM is required for caches, DMA bounce buffers, stacks, and ESP-DL PIE SIMD scratchpads. Measured usable heap on the N16R8 before loading a model is **~282.5 KB** (`true_model_sram + free_sram ≈ 282.5 KB`).

| Region / Consumer | Approx. Size | Contents |
| :--- | ---: | :--- |
| **L1 I-Cache + D-Cache** | ~64–96 KB | Hardware cache backing Flash and OPI PSRAM |
| **ESP-IDF / FreeRTOS / Arduino** | ~135–165 KB | Kernel, task stacks, USB-CDC/UART drivers, heap metadata |
| **ESP-DL Model SRAM** (`p3p4_256/320_int8`) | **56–58 KB** | Operator objects, quant scales, hot PIE SIMD / im2col tiles |
| **`esp32-camera` DMA + Task** | **~24–48 KB** | `MALLOC_CAP_DMA` bounce ring buffer, descriptors, `cam_task` stack |
| **JPEG Decoder State** | **~10–25 KB** | Huffman/IDCT tables and 16×16 MCU scratch buffer |
| **YOLO Head Decode / NMS** | **~5–15 KB** | Candidate `BoxDet` vector and NMS kept list |
| **Remaining Free SRAM** | **~140–175 KB** | Safe margin (note: Wi-Fi requires ~60–100 KB if enabled later) |

---

## 4. Concurrent Capture + Inference Analysis

Capturing frame $N+1$ while running inference on frame $N$ is technically supported by the ESP32-S3 GDMA engine, with important trade-offs:

- **Raw `1600×1200` RGB565 double-buffering (`fb_count = 2`):** Requires `7.32 MiB` PSRAM alone — **does not fit** in 8 MiB PSRAM alongside any model (`1.33+ MiB`). Even reusing `fb_count = 1` during the final tile's `model->run()`, streaming `18 MB/s` raw pixels over the same OPI PSRAM bus that dual-core ESP-DL saturates creates high **`FB-OVF` (camera DMA FIFO overflow)** risk.
- **JPEG overlapped capture (practical option):** Two compressed UXGA JPEG buffers take only `~0.74 MiB` total (plus one `3.66 MiB` decoded RGB565 work buffer, fitting comfortably with `p3p4_256_int8` or `p3p4_320_int8`), and DMA traffic is only `~3.2 MB/s`.
  - **What overlaps:** GDMA grabbing JPEG #2 (`165 ms` UXGA / `105 ms` HD) during the final pass's `g_model->run()`.
  - **What cannot overlap:** Software JPEG decoding — `RUNTIME_MODE_MULTI_CORE` uses both CPU cores, so decoding concurrently steals a core and slows inference more than the `49–95 ms` decode takes.
- **Net timing payoff is small (`~1–2%`):**
  - `p3p4_256_int8` UXGA JPEG (5 passes): `~8.34 s` sequential vs. `~8.18 s` overlapped (saves `0.165 s`).
  - `p3p4_320_int8` UXGA JPEG (5 passes): `~12.91 s` sequential vs. `~12.75 s` overlapped (saves `0.165 s`).
- **Hidden advantage of JPEG @ 20 MHz over RGB565 @ 10 MHz:** Even sequentially, JPEG @ 20 MHz halves rolling-shutter readout time (`165 ms` vs. `330 ms` at UXGA; `105 ms` vs. `210 ms` at 720p), cutting motion blur in half with 6× lower DMA load.

---

## 5. `p3p4_320_int8` Simulations: `1280×720` (HD) & `1280×1024` (SXGA) vs. `1600×1200` (UXGA)

Full evaluation on all **871 test scenes** (`data/yolo_320/test`, `conf=0.400`), scaling scenes to fit each sensor preset with RGB565 or JPEG quantization.

### Detection Accuracy Simulation (871 Test Scenes)

| Simulated Sensor Mode | Avg Passes | F1 (P / R) | Balanced F1 | MAE (Bias) | PartA MAE | PartB MAE | Bus MAE | Empty FP/img |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `1600×1200` RGB565 (UXGA) | 3.39 | **0.9054** (0.905 / 0.906) | 0.9133 | 1.261 (+0.02) | 1.84 | 2.04 | 0.13 | 0.180 |
| `1600×1200` JPEG Q85 (UXGA) | 3.39 | **0.9055** (0.907 / 0.904) | 0.9106 | 1.259 (-0.04) | 1.86 | 2.01 | 0.15 | 0.164 |
| `1280×1024` RGB565 (SXGA) | 3.39 | **0.9042** (0.904 / 0.905) | 0.9126 | **1.239** (+0.02) | 1.84 | **1.97** | **0.12** | 0.186 |
| **`1280×720` RGB565 (HD)** | 3.39 | **0.9047** (0.904 / 0.906) | 0.9122 | 1.293 (+0.04) | 1.95 | 2.03 | 0.13 | 0.191 |
| **`1280×720` JPEG Q85 (HD)** | 3.41 | **0.9048** (0.906 / 0.904) | 0.9095 | 1.294 (-0.03) | 1.93 | 2.04 | 0.16 | 0.186 |
| `1280×720` JPEG Q75 (HD) | 3.39 | 0.9017 (0.904 / 0.900) | 0.9091 | 1.326 (-0.08) | 2.01 | 2.06 | 0.15 | 0.197 |
| **`1280×720` RGB565 (`max_tiles=3`)** | **2.87** | **0.9025** (0.905 / 0.900) | 0.9088 | **1.289** (-0.09) | 1.89 | 2.09 | 0.14 | **0.148** |

### Real-Board `p3p4_320_int8` Timing & PSRAM (`2.506 s/tile` Measured)

| Configuration | 1 Pass (Empty / Close-up) | Avg Scene (871-Scene Avg) | Worst-Case (Max Zoom) | Total PSRAM Used (Free / 8 MiB) |
| :--- | ---: | ---: | ---: | :---: |
| **`1280×720` RGB565 @ 10 MHz** (max 4 zoom) | 2.75 s | **8.77 s** (3.39p) | 12.83 s (5p) | 3.52 MiB (**4.48 MiB free**) |
| **`1280×720` JPEG Q85 @ 20 MHz** (seq) | 2.69 s | **8.76 s** (3.41p) | 12.77 s (5p) | 3.69 MiB (**4.31 MiB free**) |
| **`1280×720` JPEG Q85 @ 20 MHz** (overlapped) | 2.59 s | **8.66 s** (3.41p) | 12.66 s (5p) | 3.87 MiB (**4.13 MiB free**) |
| **`1280×720` RGB565 (`max_tiles=3`)** | 2.75 s | **7.46 s** (2.87p) | **10.31 s** (4p) | 3.52 MiB (**4.48 MiB free**) |
| **`1280×720` JPEG Q85 (`max_tiles=3`, overlapped)** | **2.59 s** | **7.30 s** (2.87p) | **10.15 s** (4p) | 3.87 MiB (**4.13 MiB free**) |
| `1280×1024` RGB565 @ 10 MHz (SXGA) | 2.82 s | **8.84 s** (3.39p) | 12.90 s (5p) | 4.26 MiB (**3.74 MiB free**) |
| `1600×1200` RGB565 @ 10 MHz (UXGA) | 2.90 s | **8.92 s** (3.39p) | 12.98 s (5p) | 5.42 MiB (**2.58 MiB free**) |
| `1600×1200` JPEG Q85 @ 20 MHz (overlapped) | 2.67 s | **8.69 s** (3.39p) | 12.74 s (5p) | 6.15 MiB (**1.85 MiB free**) |

---

## 6. Final Locked Deployment Architecture

1. **Final detector:** **`yolo11n_p3p4` @ `320×320` pure INT8** (`runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best.espdl`, trained 80 epochs with `close_mosaic=20` from `weights/11n-head.pt` scratch on `data/yolo_320_rebal` — bus and COCO negative splits excluded to focus on classrooms/indoor rooms and MIT Indoor 67 empty scenes).
2. **Sensor & capture pipeline (`firmware/src/camera/camera.h`, `firmware/src/pipeline/pipeline.h`):**
   - **Resolution & format:** OV2640 **SXGA (`1280×1024`) `PIXFORMAT_JPEG` @ `20 MHz` XCLK** (`jpeg_quality=12`, `fb_count=2`, `CAMERA_GRAB_LATEST`) on the Freenove ESP32-S3-WROOM CAM / standard N16R8 pinout (`XCLK=15`, `SIOD=4`, `SIOC=5`, `Y9..Y2=16,17,18,12,10,8,9,11`, `VSYNC=6`, `HREF=7`, `PCLK=13`).
   - **Overlapped capture:** A dedicated FreeRTOS capture task on Core 0 triggers the next SXGA JPEG GDMA grab (`~135 ms`, `~3.2 MB/s`) concurrently with the final tile's `g_model->run()` (or with USB transmission on single-pass scenes).
   - **Decode & tiling:** After acquiring the JPEG frame and copying it for USB streaming, SIMD `esp_new_jpeg` decodes it into a persistent 16-byte-aligned **`RGB565`** buffer in PSRAM (`2.50 MiB`), and on-device guided-ROI SAHI tiling (`max_tiles=4`, up to 5 passes) crops/letterboxes directly from `RGB565` into the `320×320` INT8 input tensor.
3. **USB visualization (`firmware/usb_viewer.py`):** Streams each SXGA JPEG frame along with on-device head bounding boxes, guided-ROI tile windows, and latency/memory telemetry over native USB-OTG (`/dev/ttyACM0`) for live inspection on the host computer (while preserving the legacy `I`/`R` benchmark commands for `firmware/bench_board.py` and fixing the `model_psram`/`model_sram` double-count in `main.cpp`).
