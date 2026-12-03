# `firmware` Summary

PlatformIO Arduino/ESP-DL 3.3.11 firmware, offline dataset benchmark client, and live SXGA USB-OTG viewer for the ESP32-S3-CAM (N16R8) over native USB CDC (`/dev/ttyACM0`).

## Files

- `platformio.ini`: PlatformIO config (`esp32-s3-publisher` default env for WiFi/ngrok + BME280 publisher `main.cpp` using `Adafruit BME280 Library` and `pre:load_env.py` + `esp32-s3-usb` env for the USB-OTG command server `camera_main.cpp` + `bme280-test` standalone BME280 test env + `bme280-calib` BME280 calibration dump env + `camera-format-test` JPEG vs raw RGB565 capture env (both for the slides) + `i2c-diag` I2C wiring diagnostic env + `continuity` GPIO continuity tester env + `wifi-test` WiFi/SRAM diagnostic env using `pre:load_env.py`; `espressif32`, `arduino`, 16 MB QIO Flash, 8 MB OPI PSRAM, USB CDC enabled).
- `load_env.py`: PlatformIO pre-script (`_parse_dotenv`, `_defined_macro_names`) that loads `WIFI_SSID`, `WIFI_PASS`, `PUBLISHER_ID`, `PUBLISHER_KEY`, `PUBLISH_BASE_URL`, `WIFI_TEST_URL`, `SENSOR_INTERVAL_MS`, and `CAMERA_INTERVAL_MS` from the repository root `.env` (or shell environment) into `-D` build macros without overriding explicit `PLATFORMIO_BUILD_FLAGS`.
- `partitions_16mb.csv`: Custom 16 MB partition layout (`3 MiB` `app0` + `12.875 MiB` `model` data partition at `0x310000`).
- `instructions.txt`: PlatformIO commands to build and flash the firmware, and the `esptool` command to flash the model.
- `arduino-libs-64k/esp32s3-libs/`: Prebuilt Arduino libraries with the 64 KB data cache, used by `platformio.ini`. Not in git, so a fresh clone does not have them: see step 0 of `instructions.txt`. These are generated files, so do not edit them.
- `src/`: ESP-DL 3.3.11 + OV2640 SXGA firmware. Each PlatformIO env builds one entry `.cpp` (`main.cpp` for WiFi/BME280 publishing, `camera_main.cpp` for USB-OTG commands, plus diagnostic entry points); every module is a single `.h`, grouped into `core/`, `camera/`, `model/`, `pipeline/`, `sensor/`, `net/`, and `usb/` (each folder has its own `SUMMARY.MD`).
- `arduino_libs/`: Scripts to rebuild the Arduino libraries with a 64 KB / 64-byte data cache. The firmware has used the rebuilt libraries since 2026-11-30.
- `usb_viewer.py`: Interactive OpenCV USB-OTG client and one-command flasher (`BoardCameraClient`, `StreamConfig`, `flash_firmware_with_thresholds`, `flash_model_partition`, `render_overlay`, `save_snapshot`) that reads `weights/thresholds.json`, bakes `DEFAULT_DET_CONF`/`DEFAULT_TRIGGER_CONF`/`DEFAULT_NMS_IOU` into firmware on upload, flashes `.espdl` weights (`--continuous-camera` with `--flash-firmware` turns on continuous capture), and streams SXGA JPEG frames with bounding boxes and telemetry.
- `webcam_viewer.py`: Side-by-side PyQt6 GUI with a light theme (`light_palette`): live 720p webcam on the left, ESP32-S3 or simulated detections on the right. Press `L` to toggle live continuous inference, `S` for a single webcam frame, drop or open any image, and press `W` to save the result.
  - **Board detection & simulation fallback:** `try_connect_board` probes the serial port briefly on startup; if no ESP32-S3 board is detected (or `--simulate` is passed), `SimulatedTileClient` falls back to local `new_model/weights/best.pt` inference via `esp32s3_sim.backends.UltralyticsRunner` on CUDA (`--device auto`, CPU fallback) using sibling `thresholds.json` defaults (`--model` overrides the weights path). Guided-ROI zoom tiles run as a single batched pass (`run_tiles_bgr`) at full host speed.
  - **Real-time live mode:** Auto-starts in simulation mode (`Live (L)` checkbox / shortcut, overridable via `--live` / `--no-live`), continuously inferring each fresh webcam frame on the worker thread while keeping the real board on-demand by default. Dropping or opening an image automatically pauses live mode (queuing the image if a live frame is in flight) and resumes whenever `Live (L)` is toggled back on.
  - **Sending (real board):** `infer_frame_jpeg` sends the image once with `F`. `shrink_to_fit` first shrinks an image with more pixels than the board can hold (`max_frame_pixels` in the `I` reply, 1280×1024) to the size the board would choose. `encode_jpeg` lowers the JPEG quality if the file is still too large. Boxes and tiles are converted back to the original image's pixels, and `meta["width"]` and `meta["height"]` are the original size, so drawing and saved files use the original image. `infer_frame_guided_roi` is the slower raw-tile method (`R`), where the PC cuts each tile from the original image and resizes it. It is used with `--raw-tiles`, on firmware without `F` or without `proportional_zoom` in its `I` reply, or if the board's camera did not start. Use `--raw-tiles` for full detail from large images, especially with unlimited zooms: with `F`, tiles are cut from the shrunk image. USB receives about 500 KB/s, so it adds about 0.65 s per raw tile.
  - **Recovery:** After a connection failure (`BoardConnectionError`: a restart, timeout or damaged data), `_send_and_wait` reconnects and sends the whole request again, up to twice (`max_retries`). `_reconnect` clears unsent data, and resets the board over USB if it has not restarted by itself. Other board errors, such as `jpeg_decode_failed`, are not retried. The result details show the number of retries, and the terminal shows the crash record. `usb_viewer.py` does not retry.
  - **Webcam detection & hot-plug auto-switching:** `list_webcams` enumerates capture-capable Linux V4L2 webcams (deduplicating secondary IR/metadata nodes per USB bus and flagging removable/external cameras via sysfs). With `--camera auto` (default), `pick_preferred_camera` prefers external USB webcams (e.g. Logitech BRIO) over built-in cameras, opening with `cv2.CAP_V4L2` at 720p MJPG. While running, `_scan_webcams` polls every 1.5 s to automatically switch to newly plugged-in webcams, fall back to another camera on disconnect, and keep the bottom-bar `Camera` dropdown synchronized for manual switching.
  - **Display:** `WebcamReader` reads the webcam on its own thread, and images load on the worker thread, so the window stays responsive. `ImageCanvas` and `draw_detections` draw boxes and scores at a fixed size. Result details (`info_lines`) are shown above the image (with ms + FPS in simulation mode), and `render_snapshot` draws saved images the same way.
- `stress_board.py`: Sends many requests of one kind (`make_request`: `upload`, `tile` or `jpeg`). After each failure, `LoggingClient` saves the board's output, `decode_addresses` looks up the crash addresses, and the run continues. Logs and a copy of the ELF go to `runs/stress/`. The ELF must match the firmware on the board, so do not rebuild without flashing before a run. Close `webcam_viewer.py` first, because only one program can use the port.
- `bench_board.py`: Host USB-CDC client and partition flasher (`BoardDetector`, `flash_model_partition`, `pick_parta_scenes`, `bench_one_model`) running guided-ROI SAHI tiling on `SCUT-HEAD PartA` test images through the connected ESP32-S3.

## USB upload speed (measured 2026-12-01)

Effect of `DirectRx` alone, using `F` directly with `PartB_01886.jpg` (3264×2448, sent as a 1.03 MB JPEG without shrinking) and five passes. The boxes are identical before and after. At the time, `webcam_viewer.py` was sending raw tiles instead; see the next section.

| Stage | Before | Now |
| :--- | ---: | ---: |
| JPEG encoding on the PC | 40 ms | 40 ms |
| Upload | 4,320 ms (237 KB/s) | 2,060 ms (497 KB/s) |
| JPEG decoding on the board | 1,218 ms | 1,205 ms |
| Inference | 2,779 ms | 2,731 ms |
| Total | 8,590 ms | 6,270 ms |

- **Baud rate:** 115,200, 921,600 and 4,000,000 all gave 237–240 KB/s.
- **Remaining limit:** the board spends only 8.5% of the upload reading data and waits for packets the rest of the time. Sending several chunks before waiting for a reply gave no reliable gain (500–600 KB/s).
- **Inference:** the cause of the 48 ms gain is unknown. It is not the camera mode: continuous capture gives 2,734 ms.
- **Tests:** 100 random uploads (3.9 MB), 20 `R` tiles, and recovery from a bad CRC, a zero length and a stalled upload all passed. The restart described below still happens.

## One shrunk JPEG or raw tiles (measured 2026-12-01)

Until this date, `webcam_viewer.py` always sent raw tiles, because the firmware did not report `proportional_zoom`. It now sends one JPEG, shrunk if needed. Both methods were measured with `DirectRx`, on the 20 images in `scut_head_samples` (921 labeled heads) at confidence 0.34:

| Result | Raw tiles | One JPEG |
| :--- | ---: | ---: |
| F1 (IoU 0.5) | 0.8417 | 0.8384 |
| Matched heads / boxes | 731 / 816 | 734 / 830 |
| Mean count error | 9.25 | 9.55 |
| Average time | 5.65 s | 3.20 s |

- **Sample:** these images were picked as best and worst cases, and only one is large enough to be shrunk. They compare the two methods but do not measure the model's overall accuracy.
- **Large image:** `PartB_01886.jpg` takes 3.6 s with one JPEG (shrunk to 1320×984, 265 KB).
- **Coordinates:** converted coordinates were within 0.05 px and drawn lines within 0.5 px, in the window and in saved images, at seven image sizes (simulated board). On the real board, the boxes also matched the labels on the original large image, an upright portrait crop, and a copy with an EXIF rotation tag.

## Known issue: occasional USB failures and restarts (2026-11-30, cause unknown)

Measured before `DirectRx`, on the firmware with `F` and the rebuilt 64 KB cache libraries:

- **`R`:** 3 failures in about 240 tiles. Twice the board stopped receiving data partway through a tile and replied `payload_timeout` after 15 s. Once it restarted with `TG1WDT_SYS_RST`. No other program was using the port, and the saved address was in `_xt_context_save` (interrupt entry). The crash dump partition was empty.
- **`F`:** 1 failure in 134 valid uploads: no valid reply arrived. A restart would explain it, but the raw output was not recorded.
- **Older firmware:** no failures in 32 `R` tiles, which is too few to tell whether the `F` code, the rebuilt libraries or an older bug is responsible.

- **With `DirectRx` (2026-12-01):** it still restarts. One `TG1WDT_SYS_RST` happened during an `R` tile. The next run had no failures in 61 `F` requests and 21 full raw-tile requests, which is too few to compare with the rates above. The cause is still unknown.

Investigation on 2026-12-01:

- **What the reset means:** `TG1WDT_SYS_RST` is the last stage of the interrupt watchdog. Timer ticks stopped on at least one core, and the crash handler did not finish. That fits the empty crash dump.
- **Task stacks are unlikely:** ESP-DL runs the model on two worker tasks with only 2,048 bytes of stack each, and interrupts save registers there. Both always had at least 680 bytes free, unchanged over 41 tiles and a five-pass `F` request. `loopTask` had 5,692 bytes free. The separate interrupt stack (2,096 bytes) was not measured.
- **Reproducing it:** 243 tiles in 4.5 minutes gave no failures, so a longer run is needed. Compare the three modes of `stress_board.py`. If `upload` fails, the model is not needed to trigger it. If only `tile` or `jpeg` fails over enough requests, the model run is probably involved.
- **Crash addresses:** a forced reset during inference was logged and correctly traced to ESP-DL's convolution code. The saved address alone may not show the cause, especially if the other core is the one that stopped.

## Recovery from restarts (2026-12-01)

The cause of the restarts is still unknown, but `webcam_viewer.py` now recovers from them, because each request includes everything the board needs. A timer interrupt could not detect this failure: `TG1WDT_SYS_RST` happens because timer interrupts stopped.

The board was frozen on purpose with a temporary build. Every request below succeeded on its first retry, with the same boxes as a normal run. Times include the retry:

| Forced failure | Recovered by | Total time |
| :--- | :--- | ---: |
| Both cores frozen, interrupts off (`TG1WDT_SYS_RST`) | Interrupt watchdog | 6.4 s |
| One core frozen during an upload (5 runs) | Interrupt watchdog | 6.9 s |
| `abort()` during inference | Crash handler | 5.6 s |
| Main task stuck, interrupts working | Task watchdog (20 s) | 25.6 s |
| Task stuck but still feeding the watchdog (3 runs) | USB reset from the PC after its timeout | 30 s |

The last row used a 25 s PC timeout. With the app's default of 45 s, expect about 50 s. An unlimited-zoom request (21 passes, 13.1 s) does not trigger the watchdog. Recovery does not detect wrong results from a request that finishes normally. If `crashes` keeps rising, look for the cause with `stress_board.py`, which does not retry.

`webcam_viewer.py` detects a restart as soon as it sees the startup message while waiting for a result.
