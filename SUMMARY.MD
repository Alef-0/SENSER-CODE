# Project Root Summary

Offline ESP32-S3-CAM head-counting prototype for classrooms, indoor spaces, and empty rooms (bus scenes excluded from the final rebalanced dataset and deployment scope).

## Files & Folders

- `.gitignore`: Excludes `.venv/`, `.pio/`, caches, datasets (`data/datasets/`, `data/yolo*/`), the project archive, secrets (`.env`), editor files, and everything in `runs/` (including captures, which can show people) except `runs/detect/benchmark_summary.*` and the deployed model's folder. `weights/` and `scut_head_samples/` are also excluded. So are the Arduino libraries in `firmware/arduino-libs-64k/` (see `firmware/instructions.txt`). Code and docs are included.
- `.env.example`: Committed template of local WiFi, publisher authentication, and ngrok/URL environment variables copied to the gitignored `.env` (read by `firmware/load_env.py` and `server/api_server.py`).
- `ENVIROMENT.MD`: Hardware targets (ESP32-S3-CAM N16R8, OV2640 SXGA JPEG @ 20 MHz → RGB565), pinout, host Python/GPU environment, and developer conventions.
- `ESP_DISCUSSION.MD`: Real ESP32-S3-CAM board benchmarks, SRAM/PSRAM breakdown, OV2640 capture & JPEG pipeline analysis, overlapped capture design, and `1280×720` / `1280×1024` vs. `1600×1200` `p3p4_320_int8` simulation results.
- `presentation_information.md`: Presentation notes explaining the ESP32-S3-CAM hardware, the `yolo11n_p3p4` model choice, dataset building and counting-based training, test results, INT8 `.espdl` conversion and flashing, SXGA JPEG capture code, guided-ROI overview/zoom detection with trigger/detection confidences, and SRAM/PSRAM/Flash and timing limits.
- `presentation/`: Current 40-slide decks in Portuguese and English, speaker notes with times, comparison of the old and new models, and the deck from an earlier stage. See its `SUMMARY.MD`.
- `TRAINING_STEPS.md`: Step-by-step CLI guide for profiling, dataset prep (`data/yolo_320_rebal`), final 80-epoch `yolo11n_p3p4` training, evaluation, INT8 `.espdl` export, flashing, and live USB viewing.
- `esp32s3_sim/`: ESP32-S3-CAM hardware limits, OV2640 camera/DMA emulator, guided-ROI SAHI tiling, ESP-DL profiler, inference backends, HUD, and CLI (`python3 -m esp32s3_sim`).
- `firmware/`: PlatformIO Arduino/ESP-DL 3.3.11 firmware (`platformio.ini`, `partitions_16mb.csv`, `src/main.cpp` WiFi/BME280 publisher, `src/camera_main.cpp` USB-OTG server, plus one `.h` file per module grouped into folders) with on-demand SXGA JPEG capture (continuous and overlapped capture are optional), BME280 telemetry, WiFi/ngrok publishing, an RGB status LED, RGB565 decode, on-device guided-ROI SAHI tiling, USB benchmark client (`bench_board.py`), long-run stress test with crash logging (`stress_board.py`), and live OpenCV USB viewer (`usb_viewer.py`).
- `server/`: Lightweight Python HTTP API server (`api_server.py`) intended to be exposed via `ngrok`, serving public `GET /Image` (JPEG), `GET /Camera` (camera/detection JSON), `GET /Sensor` (BME280 JSON), and merged `GET /JSON` while requiring `X-Publisher-Id` and `X-Publisher-Key` for publishing.
- `train/`: Dataset builder (`prepare_datasets.py`), detector trainer (`train_models.py`), SAHI evaluator (`evaluate_models.py`), shared ESP-PPQ INT8 settings/exporter (`espdl_quant.py`), INT8 evaluation (`quant_eval.py`), and P3/P4 architecture YAMLs.
- `weights/`: Pretrained base checkpoints (`11n-head.pt`, `yolo11n.pt`, `yolo26n.pt`, `yolo26x.pt`, `yolov8n.pt`).
- `runs/`: Saved training runs, checkpoints, and benchmark summaries.
- `test_espdl/`: Full-dataset (`4,405`-image SCUT-HEAD) INT8 ESP-DL evaluation harness (`run_scut_espdl.py`), INT8 settings search and export (`search_int8_settings.py`), held-out comparison (`heldout_eval.py`), resumable runner (`run_all.sh`), zoom/filter ablations, `label_review/` audit, `results/` reports, `under_detection_tests/` 6-panel visual diagnostics, and `speed_tests/` (4.5× faster bit-identical split model + 64 KB data cache, deployed 2026-11-30).
- `data/`: Raw datasets under `data/datasets/` and generated YOLO tiled builds (`data/yolo_320_rebal/`, plus earlier `yolo_256*`/`yolo_320/` builds), excluded from git.
- `FinalFiles.zip`: Clean copy of the final code, firmware, model, docs and 20 SCUT-HEAD sample images for moving to a new folder (ignored by git). Its `FINAL_FILES.md` lists what it contains.
