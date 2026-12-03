# Project Environment & Conventions

## Project Purpose

Offline people-counting prototype running entirely on an **ESP32-S3-CAM** (with **OV2640** camera) to count human heads inside classrooms, indoor spaces, and empty rooms (bus datasets excluded from the final rebalanced training and deployment scope).

## Hardware & Runtime Targets

- **MCU:** ESP32-S3 (default profile `esp32-s3-n16r8`: dual-core Xtensa LX7 @ 240 MHz, 512 KB SRAM / 320 KB usable, 8 MiB OPI PSRAM / 7.5 MiB usable, 16 MiB Flash / 12 MiB usable).
- **Board Pinout (Freenove ESP32-S3-WROOM CAM / standard N16R8 CAM):** `PWDN=-1`, `RESET=-1`, `XCLK=15`, `SIOD=4`, `SIOC=5`, `Y9..Y2=16,17,18,12,10,8,9,11`, `VSYNC=6`, `HREF=7`, `PCLK=13`.
- **Camera Pipeline:** OV2640 at **SXGA (`1280×1024`) `JPEG` @ `20 MHz` XCLK** that takes one picture per request by default (`fb_count=1`, `CAMERA_GRAB_WHEN_EMPTY`). Building with `-DCAMERA_CONTINUOUS=1` turns on continuous capture (`fb_count=2`, `CAMERA_GRAB_LATEST`) with overlapped next-frame GDMA capture during the final tile's inference. Either way, capture is followed by SIMD `esp_new_jpeg` decode to **`RGB565`** in PSRAM and on-device guided-ROI SAHI tiling (`max_tiles=4`, up to 5 passes).
- **Verification Cadence:** Target ~1 full verification every **5–10 seconds** (measured live on board: ~0.88–0.93 s local pipeline for 1 pass, ~3.4 s for 5 passes; with live HTTPS upload via WiFi + `ngrok`, ~3.2–3.4 s total for 1-pass scenes and ~5.8–6.2 s for 5-pass scenes).
- **Environmental Sensor:** BME280 on `Wire` (I2C0: `GPIO 41` SDA, `GPIO 42` SCL, `0x76`), forced mode x1 oversampling with pre-read re-apply workaround for chip resets.
- **Live Publishing API:** `server/api_server.py` (Python stdlib `ThreadingHTTPServer`, port `8000`) exposed via `ngrok` (`ngrok 3.39.13` at `/usr/local/bin/ngrok`); public `GET /Image`, `GET /Image/raw`, `GET /Camera`, `GET /Sensor`, and merged `GET /JSON`, protected `POST /Image`, `POST /Camera`, and `POST /Sensor` using `X-Publisher-Id` and `X-Publisher-Key`. Firmware publishes `/Sensor` every `5 s` (`SENSOR_INTERVAL_MS`) and `/Image` + `/Camera` every `30 s` (`CAMERA_INTERVAL_MS`).
- **Secrets & Network Config (`.env`):** WiFi credentials (`WIFI_SSID`, `WIFI_PASS`), publisher auth (`PUBLISHER_ID`, `PUBLISHER_KEY`), intervals (`SENSOR_INTERVAL_MS`, `CAMERA_INTERVAL_MS`), and optional URLs/domains (`PUBLISH_BASE_URL`, `WIFI_TEST_URL`, `NGROK_DOMAIN`) live in the gitignored root `.env` (template in `.env.example`), loaded automatically by `firmware/load_env.py` during PlatformIO builds and by `server/api_server.py` at startup.
- **Final Detector Architecture & Input Size:** `yolo11n_p3p4_pose` (`new_model/weights/best.pt` and INT8 `best_pose_split40.espdl`, 2-scale P3/P4 head counter + 5 face keypoints, `imgsz=320`, fine-tuned 40 epochs from `yolo11n_p3p4_head_320_rebal_e80` to suppress hand false positives; `best_head_split40.espdl` also exported without the keypoint branch).
- **Deployment Framework:** Espressif **ESP-DL** (pure **INT8** quantization via **ESP-PPQ**; `.espdl` export with float DFL/sigmoid/NMS box decoding in firmware).

## Host Development Environment

- **OS:** Linux
- **Python:** `python3` (`/usr/bin/python3`, Python 3.12.3)
- **GPU:** NVIDIA GeForce RTX 2050 (CUDA available via PyTorch `2.14.0+cu130`)
- **Installed Core Packages:** `torch 2.14.0+cu130`, `torchvision 0.29.0+cu130`, `ultralytics 8.4.138`, `opencv-python 5.0.0`, `numpy 2.5.2`, `PyYAML 6.0.3`, `Pillow 10.2.0`, `pytest`
- **Project `.venv` (`uv venv --system-site-packages`):** Adds `onnx 1.19.1`, `onnxruntime 1.32.0`, `esp-ppq 1.3.15`, `pyserial 3.5` (used for `.espdl` quantization/export, ESP32-S3 USB-OTG benchmarking, and `firmware/usb_viewer.py`).
- **Embedded Toolchain:** PlatformIO (`/home/alef/.local/bin/pio`), `espressif32` (`arduino` framework `3.3.12` with bundled `ESP-DL 3.3.11`, `esp32-camera`, and SIMD `esp_new_jpeg`), standalone `esptool v5.4.0` (`/home/alef/.platformio/packages/tool-esptool/esptool`), connected ESP32-S3-CAM N16R8 on native USB-OTG `/dev/ttyACM0`.

## Project Structure & Developer Philosophy

- `esp32s3_sim/`: Hardware specs, OV2640 camera emulation, guided-ROI SAHI tiling, ESP-DL roofline profiler, inference runners, OpenCV telemetry HUD, and CLI (`python3 -m esp32s3_sim`).
- `train/`: Dataset preparation, YOLO training with JPEG→RGB565 sensor augmentation and counting-based fitness, full-scene SAHI evaluation, and ESP-PPQ INT8 quantization evaluation.
- `firmware/`: PlatformIO ESP32-S3-CAM firmware (SXGA JPEG overlapped capture, RGB565 decode, guided-ROI SAHI inference, and USB streaming), dataset benchmark client (`bench_board.py`), and live OpenCV USB viewer (`usb_viewer.py`).
- `weights/`: Base checkpoints (`11n-head.pt` head-pretrained + stock COCO `yolo11n.pt`, `yolo26n.pt`, `yolo26x.pt`, `yolov8n.pt`).
- `data/datasets/`: Raw source datasets (SCUT-HEAD, CrowdHuman, MIT Indoor 67 negatives; legacy Roboflow bus datasets and COCO val2017 negatives remain on disk but are excluded from `data/yolo_320_rebal`).
- Arduino's prebuilt ESP-IDF libraries fix the data cache at 32 KB with 32-byte lines. Both projects use libraries rebuilt with 64 KB and 64-byte lines instead, through `platform_packages` in `platformio.ini` (a relative path to the copy in `firmware/arduino-libs-64k/esp32s3-libs`). ESP-IDF sets the cache size before the app starts, so the old `cache_config.h` is gone. See `firmware/arduino_libs/SUMMARY.MD`. The board runs the split model `best_split40.espdl`, so convolution weights fit in the cache. Flash `best_split40.espdl`, not `best.espdl`; see `test_espdl/speed_tests/SUMMARY.MD`.
- Firmware modules are one file each: put the code in a single `.h` in the matching `firmware/src/` folder (`core/`, `camera/`, `model/`, `pipeline/`, `sensor/`, `net/`, `usb/`), never a `.h`/`.cpp` pair. Each PlatformIO env builds one entry `.cpp` (`main.cpp` for `esp32-s3-publisher`, `camera_main.cpp` for `esp32-s3-usb`, plus standalone diagnostics). Write includes from `src/` (`#include "model/model.h"`).
- The board is used mainly for inference on images sent by the PC, so the camera must not capture unless it is asked to or `CAMERA_CONTINUOUS=1` is set.
- The BME280 must be read more often than the camera (`SENSOR_INTERVAL_MS < CAMERA_INTERVAL_MS`; the build and the serial commands enforce it). The published image must be a picture taken at the start of that camera cycle, never one kept from an earlier cycle.
- Status LED: red = receiving, yellow = inference, green = sending, off when the request ends. Keep it dim (`LED_BRIGHTNESS = 16`); 127 was too bright for the developer.
- The native USB port ignores baud rate, so changing `SERIAL_BAUD` or `monitor_speed` does not change its speed.
- Treat the board as a stateless API: each request must include everything it needs, so it is safe to restart the board and send the request again. Restarts are acceptable if the PC recovers from them. Call `feed_watchdog()` in any new work that can take more than a few seconds.
- The project is a local git repository (branch `main`). To keep a new training run in git, add an exception for its folder in `.gitignore`. The 64 KB cache libraries (307 MB) are not in git; step 0 of `firmware/instructions.txt` explains how to get them. The build fails if the cache is not 64 KB with 64-byte lines. `espressif32` is pinned to 8.0.0 to match the libraries.
- Keep the pipeline lean and avoid unnecessary glued-on stages unless proven necessary by counting metrics on real scenes.
- The project is meant for buses, but the final model was trained mostly on classrooms and indoor scenes because those datasets were larger and better than the bus ones. It detects heads, not faces, and has not been tested on buses.
- Presentations are for a hardware course in computer engineering. The finished decks have matching Portuguese and English versions, but the new deck is built in English only, one section at a time, in `presentation/Steps/`; the Portuguese version comes at the end (`presentation/Steps/PORTUGUESE_TODO.md`). Keep the MovSEENSER logo and crimson. Show short code on a white background, with a simple explanation, and put the details in separate Markdown speaker notes with a time for each slide.
- Slide tooling: `python-pptx` is not in the project `.venv`, so the step generators run from a separate `uv venv --system-site-packages` with `python-pptx`. LibreOffice is at `/opt/libreoffice26.2/program/soffice`; for renders, use `--headless` with a separate `-env:UserInstallation` profile, because the developer often has a deck open. Every step build also exports a PDF for layout checks, and refuses to overwrite a deck that has a `.~lock` file.
