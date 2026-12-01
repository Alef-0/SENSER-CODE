# Offline Head Counting on an ESP32-S3-CAM — Presentation Notes

Background material for presenting the project: what the board is, which detector we chose and why, how we trained it, how it gets onto the board, how a frame is captured and analyzed, and the memory and time limits that shaped every decision.

---

## 1. The Goal in One Paragraph

We want to count how many people are in a classroom or indoor room **entirely on a small microcontroller board**, with no cloud, no Wi-Fi, and no host computer doing the work. The board takes a photo with its built-in camera, runs a tiny neural network that finds human **heads**, and reports the count about **once every 10 seconds**. We count heads instead of whole bodies because seated people in a classroom are mostly hidden behind desks and other people, while their heads are almost always visible.

```mermaid
flowchart LR
    A["OV2640 camera, 1280×1024 JPEG"] --> B["JPEG decode to RGB565"]
    B --> C["Pass 1: overview, whole frame to 320×320"]
    C --> D{"Any likely heads?"}
    D -- "No / few large heads" --> F["Merge boxes and count"]
    D -- "Yes" --> E["Passes 2-5: zoom tiles over the crowded area"]
    E --> F
    F --> G["Head count and boxes over USB"]
```

---

## 2. The Hardware: ESP32-S3-CAM (N16R8) + OV2640

### 2.1 The Microcontroller

| Feature | Value | Why it matters |
| :--- | :--- | :--- |
| CPU | Dual-core Xtensa LX7 @ 240 MHz | Both cores run the neural network together (`RUNTIME_MODE_MULTI_CORE`) |
| Vector unit (PIE) | 128-bit SIMD instructions | ESP-DL uses them for fast INT8 convolutions — this is why INT8 is so much faster than INT16/float |
| Internal SRAM | 512 KB (only **~282 KB** usable heap after the OS boots) | Fast memory for caches, stacks, DMA and the "hot" parts of the network |
| PSRAM (external RAM) | 8 MiB Octal-SPI | Holds the network's weights and activations and the image buffers |
| Flash | 16 MiB Quad-SPI | Stores the firmware and the model file |
| Camera interface | `LCD_CAM` peripheral + GDMA | Receives the camera's pixel stream in hardware, without the CPU |
| USB | Native USB-OTG (shows up as `/dev/ttyACM0`) | Used to stream results and images to a laptop for viewing |
| JPEG hardware | **None** for decoding | JPEG decoding has to be done in software on the CPU |

"N16R8" means **16 MiB Flash + 8 MiB PSRAM**. The board is a Freenove ESP32-S3-WROOM CAM (standard N16R8 camera pinout: `XCLK=15`, `SIOD=4`, `SIOC=5`, `Y9..Y2=16,17,18,12,10,8,9,11`, `VSYNC=6`, `HREF=7`, `PCLK=13`).

### 2.2 The Camera (OV2640)

- 2-megapixel sensor (maximum `1600×1200`), with a small on-chip image processor (auto-exposure, white balance, color conversion).
- It has a **hardware JPEG encoder inside the sensor**. The image is compressed *before* it leaves the camera, so only ~150–350 KB per frame travels over the wires instead of several megabytes.
- It uses a **rolling shutter** (rows are read one after another), so the faster the frame is read out, the less motion blur moving people produce.

### 2.3 What the Two Kinds of RAM Are Used For

The ESP32-S3 has two very different memories, and juggling them is the main engineering challenge:

- **Internal SRAM (fast, tiny):** zero-wait-state memory needed by the CPU caches, the operating system (FreeRTOS), task stacks, camera DMA buffers, and ESP-DL's SIMD scratch space. Only ~282 KB are free for us.
- **PSRAM (large, slower):** 8 MiB on an external bus. Everything big lives here — the model weights, intermediate feature maps, and full-resolution images. Both CPU cores running the network and the camera DMA all share this one bus, so bandwidth is limited.

Detailed numbers are in [Section 9](#9-memory-and-time-the-real-limits).

---

## 3. Choosing the Model

### 3.1 Requirements

The detector had to:

1. Find **small heads** (often only 7–30 pixels tall in a wide classroom shot).
2. Fit in a few MiB of PSRAM next to the camera image buffers.
3. Run in roughly **2–3 seconds per image tile** on a 240 MHz microcontroller.
4. Survive **8-bit integer (INT8) quantization** with little accuracy loss, because INT8 is the only precision that runs fast on the ESP32-S3.

### 3.2 Starting Point: YOLO11n

We started from **YOLO11n** ("nano"), the smallest model of Ultralytics' YOLO11 family. It is a single-stage detector: one forward pass outputs boxes and confidence scores directly. Instead of starting from generic COCO weights, we warm-started from a **community YOLO11n checkpoint already trained to detect heads** (`weights/11n-head.pt`, from `wesjos/YOLO-head-detection`). Layers whose shapes match are copied from it; the rest are trained from fresh initialization.

### 3.3 The Key Change: Removing the "Large Object" Branch (P3/P4 Only)

A standard YOLO looks at the image at three scales:

| Level | Stride | Grid at 320×320 | Good for |
| :--- | ---: | :---: | :--- |
| P3 | 8 px | 40×40 | Small objects |
| P4 | 16 px | 20×20 | Medium objects |
| P5 | 32 px | 10×10 | Large objects |

Heads in our scenes are small to medium, so the expensive P5 branch is almost useless — and it holds most of the weights. We wrote a custom architecture, [yolo11n_p3p4.yaml](train/yolo11n_p3p4.yaml), that **drops the P5 stage, its attention block (`C2PSA`), and the P5 detection head**:

| | Full `yolo11n_head` | Our `yolo11n_p3p4` |
| :--- | ---: | ---: |
| Parameters | 2.58 M | **0.72 M** (3.6× fewer) |
| INT8 `.espdl` file | 2,735 KB | **817 KB** |
| Real board time per `320×320` tile (INT8) | 4.07 s | **2.48 s** |
| Real board F1 on 10 classroom scenes (INT8) | 0.607 (recall collapsed to 44%) | **0.929** |
| Model PSRAM | 3.58 MiB | **1.76 MiB** |

The surprising part is the last-but-one row: the bigger model **did not survive INT8 quantization** (it missed more than half the heads), while the smaller P3/P4 model lost almost nothing. Fewer, simpler layers are easier to quantize.

### 3.4 Input Size: 256 vs. 320

We trained and benchmarked both `256×256` and `320×320` inputs on the real board:

| INT8 model | Time per tile | F1 (10 real classroom scenes) | Count error (MAE) |
| :--- | ---: | ---: | ---: |
| `p3p4_256_int8` | **1.58 s** | 0.890 | 5.2 heads |
| `p3p4_320_int8` | 2.48 s | **0.929** | **2.5 heads** |

`320` costs ~57% more time per tile but halves the counting error, so we chose **`yolo11n_p3p4` @ `320×320`, pure INT8** as the final detector.

---

## 4. Training the Model

### 4.1 Datasets

| Source | What it contains | Role |
| :--- | :--- | :--- |
| **SCUT-HEAD Part A** | Real classroom photos with every head annotated | Main target domain |
| **SCUT-HEAD Part B** | Lecture halls, meetings, indoor crowds | Second target domain |
| **CrowdHuman** | Very dense street/indoor crowds with head boxes | Extra variety (capped at 6,000 scenes so it does not dominate) |
| **MIT Indoor 67** (empty rooms) | Classrooms, auditoriums, libraries, meeting rooms, corridors… **with nobody in them** | "Negatives": teach the model that chairs, backpacks and posters are not heads |

The empty MIT rooms were automatically screened with a large `yolo26x` person detector so images with people in them were removed. Bus datasets and COCO negatives were tried earlier but excluded from the final dataset to focus on classrooms and rooms.

### 4.2 Turning Photos into Training Tiles

The network only ever sees `320×320` images, but the photos are large. [prepare_datasets.py](train/prepare_datasets.py) cuts every photo into tiles **using the exact same overview + zoom logic the board uses at runtime** (Section 7). That way the model trains on images that look like what it will receive on the device.

- Small or cut-off heads (smaller than 3 px after resizing, or less than 45% visible in the tile) are **painted gray** on training tiles, so the model is never punished for missing a head that is physically impossible to see.
- Each domain is **repeated** to balance the mix: Part A ×3, Part B ×2, CrowdHuman ×1, empty rooms ×3.

Final training set (`data/yolo_320_rebal`):

| Domain | Train scenes | Unique tiles | × repeat | Tile entries |
| :--- | ---: | ---: | ---: | ---: |
| SCUT-HEAD Part A | 1,500 | 6,641 | 3 | 19,923 |
| SCUT-HEAD Part B | 1,905 | 7,762 | 2 | 15,524 |
| CrowdHuman | 5,899 | 9,502 | 1 | 9,502 |
| MIT Indoor 67 (empty) | 1,199 | 2,175 | 3 | 6,525 |
| **Total** | | | | **51,474** (12.7% empty) |

### 4.3 Making the Training Images Look Like the Camera

The OV2640 produces noticeably worse images than a phone. A custom augmentation (`OV2640SensorAugment` in [train_models.py](train/train_models.py)) randomly degrades training tiles the same way the camera does:

- **JPEG compression** (25% of tiles, quality 65–90) — the camera sends JPEG.
- **RGB565 color truncation** (35%) — the board stores pixels with only 5/6/5 bits per channel.
- **Slight blur / motion blur** (25%) — cheap lens and rolling shutter.

On top of that, standard YOLO augmentation was used (mosaic 0.75, scale ±45%, rotation ±5°), with mosaic switched off for the last 20 epochs (`close_mosaic=20`) so the model finishes on realistic, un-stitched images.

### 4.4 Honest Validation: Tune vs. Test

The official SCUT-HEAD test images were split into two halves:

- **`tune`**: used during training to pick the best checkpoint and confidence threshold.
- **`test`**: never looked at until the very end; all final numbers come from here.

Neighboring SCUT frames (blocks of 25) are often near-duplicates, so the split is done **per block**, not per image, to avoid leaking almost-identical photos between the halves.

### 4.5 Choosing the Best Checkpoint by Counting Accuracy

Standard YOLO training keeps the checkpoint with the best **mAP** (box-overlap accuracy on tiles). In an earlier run, tile mAP kept improving while the actual **head-count error doubled**. So our trainer evaluates the **full pipeline** (overview + zoom on whole photos) after every epoch and keeps the checkpoint with the lowest `count_score`:

$$
\text{count\_score} = \text{mean}_{d \in \{A, B\}}\left(\frac{\sum |\text{pred} - \text{gt}|}{\sum \text{gt}}\right)_d + 0.25 \cdot \text{FP}_{\text{empty}} + \max(0, \text{FP}_{\text{empty}} - 0.05)
$$

That is, the average relative counting error on Part A and Part B, plus a penalty for "ghost heads" found in empty rooms (heavily penalized above 0.05 false heads per empty image).

### 4.6 Final Training Run

| Setting | Value |
| :--- | :--- |
| Run | `runs/detect/yolo11n_p3p4_head_320_rebal_e80` |
| Epochs / batch | 80 / 16, cosine learning-rate schedule |
| Hardware / duration | NVIDIA RTX 2050 (4 GB), **~4.6 hours** |
| Best checkpoint | Epoch 59 (`count_score = 0.064`, F1 0.921 on `tune`) |
| Tile mAP50 at epoch 80 | 0.837 (still rising, but counting accuracy had plateaued) |

---

## 5. Results

### 5.1 Held-Out Test Set (607 Scenes)

The test set has **264 classroom scenes (9,156 heads)**, **275 indoor scenes (5,119 heads)**, and **68 empty rooms**.

All three versions below run through the same simulated board pipeline ([heldout_eval.py](test_espdl/heldout_eval.py)). Thresholds were chosen on `tune`. F1, precision, recall and MAE cover the 539 scenes with people; the last column covers the 68 empty rooms.

| Version | Confidence threshold | F1 | Precision / Recall | Mean count error (MAE) | Ghost heads per empty room |
| :--- | :---: | ---: | :---: | ---: | ---: |
| Float32 (`best.pt`, on PC) | 0.36 | **0.912** | 0.906 / 0.918 | **2.01** | **0.000** |
| Old INT8 (KL calibration) | 0.26 | 0.888 | 0.871 / 0.906 | 3.11 | **0.000** |
| **Final INT8** (`best.espdl`, percentile calibration) | **0.34** | **0.905** | 0.900 / 0.911 | **2.10** | **0.000** |

The final INT8 model makes about **one fewer counting error per scene** than the old one (95% CI 0.78–1.24). Its 0.10 gap to float32 is not statistically clear.

- In the earlier float32 evaluation, **the median count error was 1 head per scene** and 70.7% of scenes were within ±1 head.
- **Zero false heads in all 68 empty rooms**, for all versions — the system will not report people in an empty room.
- The previous 30-epoch model produced 0.164 false heads per empty image on its own test set; the new model produces none.

### 5.2 Why the Worst Errors Are Not Really Errors

The two worst scenes, `PartB_00169.jpg` (+97) and `PartB_02190.jpg` (+68), are packed auditoriums where the **human annotators only labeled the first few rows**. The model found 53/54 and 85/93 of the labeled heads plus about a hundred real but unlabeled heads in the back rows. In that earlier float32 evaluation of all 607 scenes, these two alone caused 15.4% of all counting error; without them, MAE dropped from 1.76 to **1.49**. In the simulated board pipeline, leaving them out lowers the final INT8 model's MAE from 2.10 to **1.83**.

---

## 6. Getting the Model onto the Board

### 6.1 Why ESP-DL and INT8

We use **ESP-DL**, Espressif's official deep-learning library for its chips, because it is written specifically for the ESP32-S3's SIMD instructions. It runs models stored in its own `.espdl` format. The models must be **quantized**: each weight and activation is stored as an 8-bit integer plus a scale factor, instead of a 32-bit float.

- INT8 is **4× smaller** than float32 and is what the SIMD unit accelerates.
- We also tested INT16 for the detection head: it **nearly doubled** the time per tile (2.48 s → 4.52 s) for no meaningful accuracy gain, so the final model is **pure INT8**.

### 6.2 The Conversion Pipeline

```mermaid
flowchart LR
    A["best.pt (PyTorch, float32)"] --> B["best_rawhead.onnx (no box decoding)"]
    B --> C["ESP-PPQ quantizer (1,024 calibration tiles)"]
    C --> D["best.espdl (INT8, 809 KiB)"]
    D --> E["Flash model partition at 0x310000"]
```

1. **Export without the box decoder.** [quant_eval.py](train/quant_eval.py) exports only the convolutional part of the network ("raw head"). The final step that turns network outputs into boxes (softmax over 16 distance bins, sigmoid, and NMS) is done **in float in the firmware**. Quantizing decoded box coordinates to 8 bits would cost about 2 px of box precision — a lot for a 10-px head.
2. **Calibrate.** ESP-PPQ runs 1,024 real training tiles through the network to measure each layer's values. **Percentile (99.99%) calibration** ignores rare extreme values, which gives the useful range finer steps than the default KL method. The class outputs also use a fixed 0.0625-logit step: the old model's small-head scores moved in 0.5 steps, so they jumped between values such as 0.27, 0.38 and 0.50.
3. **Verify on the PC.** [search_int8_settings.py](test_espdl/search_int8_settings.py) compares INT8 settings on `tune` with a simulation of the board pipeline, and [heldout_eval.py](test_espdl/heldout_eval.py) then compares the winner with float32 on `test`. The exported model still needs a final check on the real board.
4. **Pick the INT8 threshold.** On `tune`, the best INT8 confidence is **0.34** with an NMS IoU of **0.55**; float32 works best at 0.36. Each model must be flashed with its own thresholds. They are stored in `weights/thresholds.json`.

### 6.3 Model and Firmware Are Flashed Separately

The 16 MiB Flash is partitioned like this ([partitions_16mb.csv](firmware/partitions_16mb.csv)):

| Partition | Offset | Size | Contents |
| :--- | :--- | ---: | :--- |
| `nvs`, `otadata` | `0x9000` | 28 KB | Settings |
| `app0` | `0x10000` | 3 MiB | The firmware program |
| **`model`** | **`0x310000`** | **12.875 MiB** | The `.espdl` file (ours uses only 809 KiB) |
| `coredump` | `0xFF0000` | 64 KB | Crash logs |

Because the model lives in its own partition, a newly trained model can be flashed **without recompiling the firmware**. At boot, ESP-DL reads the model from that partition and copies its parameters into PSRAM. A single command in [usb_viewer.py](firmware/usb_viewer.py) bakes the thresholds from `thresholds.json` into the firmware, flashes both parts, and opens the live viewer.

---

## 7. How a Frame Is Captured ([camera.h](firmware/src/camera/camera.h), [pipeline.h](firmware/src/pipeline/pipeline.h))

### 7.1 Camera Settings and Why

| Setting | Value | Reason |
| :--- | :--- | :--- |
| Resolution | **SXGA `1280×1024`** | In simulation it was as accurate as the full `1600×1200` (F1 0.904 vs. 0.905) while using ~1.2 MiB less PSRAM |
| Format | **JPEG**, quality 12 | Compressed inside the camera: ~3 MB/s over the bus instead of ~18 MB/s raw, and two frames fit easily in memory |
| Clock (`XCLK`) | **20 MHz** | Raw RGB565 at full resolution only works at 10 MHz; JPEG allows 20 MHz, which reads the frame out in **~135 ms** and halves rolling-shutter motion blur |
| Frame buffers | 2, in PSRAM, `CAMERA_GRAB_LATEST` | Always analyze the newest frame, never a stale one |

### 7.2 Step by Step

1. **Start-up (`init_camera`).** Configures the pins and the settings above, allocates a `1280×1024` RGB565 buffer (2.5 MiB, 16-byte aligned for SIMD) and a JPEG copy buffer in PSRAM, and **throws away the first two frames** so auto-exposure and white balance can settle.
2. **Hardware capture.** The OV2640 compresses each frame to JPEG; the `LCD_CAM` peripheral latches the bytes and **GDMA** (the DMA engine) moves them into memory without the CPU's involvement.
3. **Overlapped capture (`capture_task_fn`).** A small background task on core 0 grabs the **next** frame while the network is still running the **last tile of the current one**. The next photo is ready the moment the current analysis finishes, so the ~135 ms capture is hidden.
4. **Take the frame (`acquire_jpeg_frame`).** The JPEG is copied into our own buffer and the camera's buffer is immediately returned to the driver so it can keep capturing.
5. **Decode (`decode_jpeg_to_rgb565`).** Espressif's SIMD-accelerated `esp_new_jpeg` decoder converts the JPEG into RGB565 pixels (16 bits per pixel). Decoding cannot run in parallel with the network: the network already uses both CPU cores.
6. **Send to the laptop.** After the analysis, the board sends a JSON line with the boxes, the tiles it used, timings and free memory, followed by the original JPEG (with a CRC checksum) so [usb_viewer.py](firmware/usb_viewer.py) can draw the results live.

---

## 8. How the Detection Works: Overview, Zoom and Confidence

### 8.1 The Problem

Squeezing a `1280×1024` photo into a `320×320` network input shrinks it 4×. A 40-px head in the back row becomes a 10-px blob — often too small to detect reliably. Running the network on many small tiles everywhere would fix that but cost too much time (each tile is ~2.5 s). The solution is to **look once at the whole picture, then zoom only where people are** — a guided form of **SAHI** (Slicing Aided Hyper Inference).

### 8.2 Pass 1 — The Overview

1. The whole frame is **letterboxed** into `320×320`: shrunk while keeping its proportions and padded with gray (value 114, the same as in training).
   - When shrinking, each output pixel is the **average of a 2×2 group** of source samples, so tiny distant heads are not lost to aliasing; when the scale is close to 1:1, bilinear interpolation is used.
   - Pixels are converted directly to INT8 through a 256-entry lookup table (no floating-point math per pixel).
2. The network runs once. Its outputs are decoded with a **low "trigger" confidence of 0.10**, to catch even faint signs of a person.

### 8.3 Deciding Whether to Zoom

Using the overview detections (`compute_guided_roi_windows`):

- **No detections above 0.10** → the room is empty → **stop after 1 pass** (~2.7 s).
- **Three or fewer heads, all large and confident (score ≥ 0.45)** → a close-up scene that needs no zoom → stop after 1 pass.
- Otherwise, the board collects the boxes that are **small** (under 10% of the frame) or **uncertain** (score under 0.45) — exactly the ones that benefit from a closer look — and draws a **region of interest (ROI)** around them, with a little padding.

### 8.4 Pass 2 to 5 — The Zoom Tiles

The ROI is split into **at most 4 tiles** with **20% overlap** (so a head on a border is fully inside at least one tile):

- Wide ROI (aspect ratio ≥ 2.2) → 4 tiles side by side.
- Moderately wide with few heads → 3 tiles side by side.
- Otherwise → a 2×2 grid.
- If there is a **wide empty aisle** (gap ≥ 22% of the image width) between two groups of people, the ROI is split into two and the tile budget is shared in proportion to how many people are on each side, so no time is spent analyzing the empty aisle.

Each tile is letterboxed to `320×320` and run through the network, now with the **normal confidence threshold** (0.34 for the INT8 model). Because the tile covers a smaller area, people appear roughly 2× larger (or more) than in the overview.

### 8.5 Merging the Results

1. Every zoom box is mapped back to full-frame coordinates.
2. **Seam filter:** large boxes touching an inner tile border are discarded — they are usually half-heads cut by the tile edge and are seen whole in a neighboring tile.
3. All boxes (confident overview boxes + zoom boxes) are merged with a two-rule **NMS**: a box is removed if it overlaps a better-scoring box with IoU ≥ 0.55 **or** if 65% of the smaller box lies inside the other (catches a small duplicate inside a bigger one).
4. The number of remaining boxes is **the head count**.

### 8.6 Two Thresholds, Two Jobs

| Threshold | Value | Job | Effect if too low / too high |
| :--- | :---: | :--- | :--- |
| `trigger_conf` | **0.10** | Decides **where to zoom** (Pass 1 only) | Too high: misses faint back rows; too low: zooms into empty rooms and wastes time |
| `conf` | **0.34** (INT8) | Decides **what counts as a head** | Too low: ghost heads (over-counting); too high: missed heads (under-counting) |

Both were tuned automatically on the `tune` split. In the earlier float32 evaluation at `trigger_conf = 0.10`, **none** of the empty test rooms triggered a zoom, and only 5 of 508 occupied scenes skipped the zoom (missing 6 heads in total).

---

## 9. Memory and Time: The Real Limits

### 9.1 Internal SRAM (~282 KB Usable)

| Consumer | Approx. size |
| :--- | ---: |
| ESP-IDF / FreeRTOS / Arduino / USB drivers | ~135–165 KB |
| ESP-DL model (operators, scales, SIMD scratch) | ~56–58 KB |
| Camera DMA bounce buffers + capture task | ~24–48 KB |
| JPEG decoder tables and scratch | ~10–25 KB |
| Box decoding / NMS lists | ~5–15 KB |
| **Free margin** | **~224 KB** measured with the model only (benchmark firmware); **~140–175 KB** estimated with the camera and JPEG decoder active |

The margin matters: enabling **Wi-Fi later would take ~60–100 KB** of it.

### 9.2 PSRAM (8 MiB)

| Buffer | Size |
| :--- | ---: |
| ESP-DL model (INT8 weights + feature maps), measured | **1.76 MiB** |
| Decoded SXGA RGB565 frame (`1280×1024×2`) | **2.50 MiB** |
| Two camera JPEG frame buffers | ~0.5 MiB (estimate) |
| JPEG copy for USB streaming | 0.25 MiB |
| `320×320×3` tile receive buffer (benchmark mode) | 0.29 MiB |
| **Total in use / headroom** | **≈ 5.3 MiB used / ≈ 2.5 MiB free (estimate)** |

Why other options do not fit:

- **Raw (uncompressed) capture with double buffering** at `1600×1200` would need 7.3 MiB just for the two frames — impossible next to the model.
- The **full 3-scale model with INT16 head** would leave only ~0.3 MiB free at `1600×1200`.
- PSRAM is also a **bandwidth** limit: both cores running the network saturate the PSRAM bus, so streaming raw pixels at 18 MB/s at the same time risks camera buffer overflows. JPEG's ~3 MB/s avoids that.

### 9.3 Flash (16 MiB)

Plenty of room: firmware in a 3 MiB slot, model in a 12.875 MiB slot (815 KiB used), so even much larger models would fit in Flash — **PSRAM and time are the real constraints, not Flash**.

### 9.4 Time per Count

Measured on the real board with the same architecture (time depends on the architecture and input size, not on the trained weights):

| Stage | Time |
| :--- | ---: |
| Frame capture (overlapped with the previous analysis) | ~0 ms visible (~135 ms in the background) |
| JPEG decode to RGB565 | ~0.1 s |
| Letterbox + INT8 conversion per tile | ~16 ms |
| **Network inference per tile** | **~2.48 s** |
| Box decoding + NMS per tile | ~10–27 ms |

The network is **~95% of the total time**, so the total is essentially "number of passes × 2.5 s":

| Scene type | Passes | Time per count |
| :--- | ---: | ---: |
| Empty room or close-up | 1 | **~2.8 s** |
| Typical scene (average of the previous test set) | 3.4 | **~8.8 s** |
| Average of the current test set (more crowded) | 4.1 | **~10.7 s** (estimate) |
| Dense classroom (overview + 4 zooms) | 5 | **~12.9 s** |

So the system meets the **~10 s target on average**, and a fully crowded room takes about 13 s. Note: the evaluation report prints `19.6 s/check` because it uses a conservative static estimate (4.66 s/tile); the real board is **1.88× faster** than that estimate.

### 9.5 Levers if Faster Counts Are Needed

| Option | Effect |
| :--- | :--- |
| `max_tiles = 3` instead of 4 | Worst case drops to ~10.3 s with a small accuracy cost (F1 0.905 → 0.903 in a `1280×720` simulation) |
| `256×256` model | 1.58 s per tile (~8.4 s worst case), but count error roughly doubles |
| INT16 or the full 3-scale model | Not viable: ~2× slower and/or more PSRAM |

---

## 10. Limitations and Next Steps

- **The INT8 model has not yet been benchmarked on the board with the live camera.** The numbers above come from the PC simulation (ESP-PPQ) and from earlier board runs of the same architecture; the next step is to run [usb_viewer.py](firmware/usb_viewer.py) in a real classroom and record live counts, free memory and timing.
- **Very dense or very distant crowds** (auditoriums with 100+ people) remain hard: heads of only a few pixels are below what a `320×320` tile can resolve even with zoom.
- **Low-light and grayscale scenes** are under-represented in training and are a known weak spot (e.g. `PartB_00989.jpg`, under-counted by 25).
- **Timing is a trade-off with crowd size:** a full room takes ~13 s, above the 10 s target; `max_tiles = 3` is the simplest fix if strict 10 s is required.
