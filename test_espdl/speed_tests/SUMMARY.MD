# `speed_tests` Summary

Speed and accuracy tests of `best.espdl` on the connected ESP32-S3 (2026-11-30). **The recommended setup was deployed on 2026-11-30:** the patch is applied in `firmware/src/`, and the board runs `best_split40.espdl` (a copy of `models/split40.espdl` beside `best.espdl`). `best.espdl` and the thresholds are unchanged.

To go back, reverse the patch with `git apply -R`, then flash the firmware and `best.espdl` with `usb_viewer.py`.

**Update (2026-11-30):** the firmware now gets the 64 KB / 64-byte cache from rebuilt Arduino libraries (`firmware/arduino_libs/`), with the same boxes and speed. `cache_config.h` was removed, so `large_data_cache.patch` and `measurement_firmware.patch` no longer match the firmware source and are kept only as records. The notes below about the patch and how to undo it describe the earlier setup.

## Main finding: the weights do not fit in the data cache

Arduino's prebuilt ESP-IDF libraries fix the data cache at **32 KB with 32-byte lines**. ESP-DL re-reads every weight of a convolution for each output position. Five convolutions have more than 32 KB of weights and took 78% of the inference time, because their weights kept being re-read from PSRAM.

Two fixes, which can be combined:

1. **64 KB data cache with 64-byte lines** (`large_data_cache.patch`). The extra 32 KB bank is reserved with `SOC_RESERVE_MEMORY_REGION` and the ROM switches the cache in `setup()` before the camera starts. Cost: 32 KB of internal SRAM (free SRAM 188 KB → 152 KB).
2. **Split models** (`export_split_model.py`). Convolutions with too many weights become several convolutions with fewer output channels plus a `Concat`. Each piece reuses the original INT8 scales, so the outputs are **bit-identical** to `best.espdl` in ESP-PPQ and gave identical boxes on the board.

## Board results (multi-core, ms per 320×320 tile)

| Model | 32 KB / 32 B (stock) | 32 KB / 64 B | 64 KB / 64 B |
| :--- | ---: | ---: | ---: |
| `best.espdl` | 2537 | 1869 | 973 |
| `models/split20.espdl` | **828** | 664 | 571 |
| **`models/split40.espdl`** | 2276 | 1725 | **561** |

- **Recommended: `split40.espdl` + `large_data_cache.patch`: 4.5× faster.** On 12 tune tiles: 558 ms/tile, the same 323 boxes as `best.espdl`. On the same 12 tiles, the restored original firmware takes 2534 ms/tile.
- **No firmware change: `split20.espdl` alone is 3.1× faster** (828 ms/tile), with the same boxes.
- **Live camera, recommended setup:** 24 one-pass frames took 782 ms each (was about 2.77 s). 20 forced five-pass frames took 3.39 s each (was about 13.07 s). No failed frames, JPEG CRC always correct, free SRAM/PSRAM steady. After deployment, 5 normal frames (0.78 s each) and 60 more forced five-pass frames (3.40 s each) also had no failures, and the 12-tile boxes matched again. Multi-hour stability is not tested.
- The original time varied between 2461 and 2537 ms/tile from one boot to the next. Gains under about 3% are within that noise.

## Rejected or not worth it

| Idea | Result |
| :--- | :--- |
| SRAM budget for ESP-DL (`max_internal_size`) | At most 3–5%. Any request above the largest free block (about 79 KB) makes the model **fail to load**. |
| 256×320 input for 5:4 frames | About 20% faster (447 ms/tile), but F1 on the original test images was lower (95% CI −0.008 to −0.002). |
| Full-area averaging instead of 4 samples per output pixel | F1 +0.001 to +0.004, MAE unchanged within noise. Not worth the extra stage. |
| Averaging the image and its mirror | Doubles time; no consistent gain on the tune half. |

## Accuracy: separate overview and zoom thresholds

Chosen on all 534 `tune` images, then run once on all 607 `test` images (simulated INT8 board pipeline, paired bootstrap against the current 0.34 / 0.34). It takes no extra time. `crop54` centre-crops each image to the camera's 5:4 shape.

| Images | Thresholds (overview / zoom) | MAE | F1 | MAE change, 95% CI | F1 change, 95% CI |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Original | 0.34 / 0.34 (current) | 2.10 | 0.9054 | | |
| Original | 0.42 / 0.28 | 1.98 | 0.9159 | −0.25 to +0.03 | **+0.008 to +0.013** |
| `crop54` | 0.34 / 0.34 (current) | 1.70 | 0.9138 | | |
| `crop54` | 0.42 / 0.28 | 1.76 | 0.9180 | −0.06 to +0.20 | **+0.001 to +0.007** |

The new thresholds clearly raise F1 (better boxes), but **they have not been shown to improve the count**: the MAE intervals include zero and the 5:4 MAE moved the wrong way. They are not part of the patch.

## Speed limits (2026-11-30, deployed `split40` setup)

Measured on the board with `measurement_firmware.patch` (a temporary build; the deployed firmware was restored and verified). The model needs **582 million MACs per tile**.

| Measured limit | 1 core | 2 cores |
| :--- | ---: | ---: |
| INT8 MACs, data in separate SRAM banks (datasheet peak: 3.84 / 7.68) | 3.71 GMAC/s | 7.32 GMAC/s |
| INT8 MACs, data streamed from PSRAM | 0.09 GMAC/s | 0.09 GMAC/s |
| PSRAM read / write (64 KB cache, 64-byte lines) | 88 / 48 MB/s | 88 / 48 MB/s |
| Full tile | 610 ms | 558 ms |

- **PSRAM is the main limit, not the cores.** The second core adds no PSRAM bandwidth, so it only speeds up a tile by 1.09×. Operators other than convolutions take 204 ms; `bytes read / 88 MB/s + bytes written / 48 MB/s` predicts 198 ms.
- **Compute floor: 76 ms** (80 ms at the measured peak). This is the lowest possible time for this model with ordinary convolutions, and needs all feature maps in SRAM, which do not fit.
- **PSRAM estimate when every operator reads and writes PSRAM: 342 ms.** Added to the compute floor, that is about 420 ms. It is a guide for running one operator at a time, not a strict floor, because small tensors can stay in the cache.
- **Where the time goes:** layers 0–2 take 191 ms (35%) for 14% of the MACs. `Swish` takes 106 ms, `Concat` 51 ms and `Slice` 28 ms. `layers.2/m.0/cv1` (8 output channels) reaches only 0.20 GMAC/s and `layers.0` (3 input channels) 0.33, against 1.5–2.7 for most large convolutions. Channel counts that are not multiples of 16 are the suspected cause, not yet tested.

| Same model on the PC (forward pass only) | ms per tile | Faster than the board |
| :--- | ---: | ---: |
| RTX 2050, FP16, batch 1 | 1.52 | 367× |
| RTX 2050, FP16, batch 128 | 0.67 | 835× |
| RTX 2050, FP32, batch 1 / 128 | 1.70 / 1.37 | 328× / 407× |
| i5-12450H, FP32, 1 / 6 threads | 12.64 / 4.66 | 44× / 120× |

At the 76 ms compute floor, the board would still be 50× slower than the GPU at batch 1. It now reaches 13.6% of its INT8 MAC peak; the GPU in FP32 reaches about 8–12% of its shader peak (3,578–4,301 GMAC/s, depending on the clock). The precisions differ, so compare these loosely.

## Padding and prefetch (tested 2026-11-30, not deployed)

| Setup (64 KB cache) | Tile | Forced 5-pass live frame | Bad frames |
| :--- | ---: | ---: | ---: |
| Deployed `split40.espdl` | 558 ms | 3.40 s | 0 of 60 |
| `pad_split40.espdl` | **528 ms** | 3.25 s | 0 of 30 |
| `pad_split40.espdl` + prefetch (after hits, size 1) | 492–503 ms | 3.07 s | 0 of 90 |

- **Padding: 5% faster, and no extra unsupported calls.** The hidden 8 channels of `layers.2/m.0` become 16, with zero weights. Outputs are bit-identical to `best.espdl` on 256 tiles in ESP-PPQ, and the board found the same 323 boxes on 12 tiles. The slow convolution went from 35.9 to 8.1 ms, so its narrow width was the problem. `layers.0` (3 input channels) cannot use the same trick: a 16-channel input would add about 1.6 MB of PSRAM traffic.
- **Prefetch: about 5% more, but not recommended yet.** It also cuts JPEG decoding from 171 to 140 ms. Boxes matched in every completed run. In one run of "hit, size 0" the board stopped replying; it then worked 3 times out of 3 and **the cause is unknown**. The first version of the test also got stuck until the board restarted. That has not happened since the test was changed to wait for prefetch to finish before clearing its address range.
- **Vendor warning, including for the deployed cache patch:** Espressif's `rom/cache.h` says "Please do not call this function in your SDK application" for `Cache_WriteBack_All`, `Cache_Set_DCache_Mode`, `Cache_Invalidate_DCache_All` and the prefetch functions. The deployed patch calls the first and third, and `rom_config_data_cache_mode`, which is not declared in that header. 64 KB with 64-byte lines is a normal ESP-IDF setting, but changing it while the app runs is not. The supported way is to rebuild the Arduino libraries with `CONFIG_ESP32S3_DATA_CACHE_64KB=y` and `CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y`. `split20.espdl` needs no cache change (828 ms per tile).

Ideas not yet tested (estimated savings overlap):

| Idea | Possible saving per tile | Retraining |
| :--- | :--- | :--- |
| Run layers 0–2 in strips that fit in SRAM | ~80–100 ms, less after padding | No |
| ReLU instead of SiLU (`Swish`) | up to ~106 ms | Yes |

## Files

- `export_split_model.py`: Splits convolutions over `--max-kb` (`split_wide_convs`), copies the original INT8 scales (`copy_scales`), and exports only if the INT8 outputs match exactly on 64 tiles. `--pad` also pads narrow hidden layers to 16 channels (`pad_hidden_channels`); it recreates `pad_split40.espdl`. Never writes `best.espdl`. ESP-PPQ names some `Slice` constants arbitrarily, so a re-export is equivalent but not byte-identical.
- `models/split40.espdl`, `models/split20.espdl`: The exact files tested on the board (`--max-kb 40` for a 64 KB cache, `--max-kb 20` for the stock cache).
- `models/pad_split40.espdl`: `split40` plus padding, as tested on the board. Not deployed.
- `large_data_cache.patch`: Adds `firmware/src/core/cache_config.h` (`enable_large_data_cache`) and calls it first in `setup()` in `main.cpp`. Already applied.
- `measurement_firmware.patch`: Temporary build only, **never deploy it**. Adds the `M` (bandwidth and MAC peaks) and `Y` (per-operator time on one and two cores) USB commands in `experiments/measure.h`, and `F` (prefetch on/off, off at boot) in `experiments/prefetch.h`. Both patches were updated for the `firmware/src/` folders on 2026-11-30. The updated measurement build compiles but has not been run on the board.
- `results/padding_prefetch.json`: Padding and prefetch timings, and the prefetch failures.
- `results/speed_limits.json`: Hardware limits, every operator's time, and the PC timings.
- `results/board_speed.json`: Every board timing above, including the SRAM-budget sweep.
- `results/accuracy_test.json`: Final `test` scores and confidence intervals for each setting.
