# `esp32s3_sim` Summary

ESP32-S3-CAM hardware, OV2640 sensor, guided-ROI SAHI tiling, ESP-DL profiling, and live HUD simulator package.

## Files

- `__init__.py`: Public package exports for hardware profiles, camera emulator, runners, profiler, and tiling utilities.
- `__main__.py`: CLI entry point (`python3 -m esp32s3_sim`); `parse_args`, `_build_runner`, and `main` supporting `--profile-only`, `--save-snapshot`, and interactive live HUD simulation.
- `hardware.py`: ESP32-S3 board specs (`BOARD_PROFILES`), OV2640 presets (`OV2640_PRESETS`), `frame_buffer_bytes`, `camera_dma_check` (XCLK vs DMA bandwidth and rolling-shutter readout), and `estimate_preprocess_ms`.
- `camera.py`: `OV2640Config`, `CameraFrame`, and `OV2640Emulator` supporting webcam, video, image/folder, and synthetic test sources with RGB565/GRAY/JPEG degradation, read noise, and DMA checks.
- `tiling.py`: Shared letterboxing and SAHI tiling primitives (`validate_imgsz`, `letterbox_bgr`, `unletterbox_xyxy`, `compute_tile_windows`, `compute_guided_roi_windows`, `filter_internal_seam_fragments`, `merge_boxes_nms_ios`, `predict_tiled_yolo`).
- `backends.py`: Inference runners (`PassthroughRunner`, `UltralyticsRunner`, `OnnxRunner`, `TiledRunner`).
- `profiler.py`: Calibrated ESP-DL static profiler (`profile_onnx_model`, `profile_torch_module`, `profile_model` supporting `.onnx`, `.pt`, and `.yaml`), end-to-end verification breakdown (`estimate_pipeline_ms`), and `format_profile_report`.
- `hud.py`: OpenCV live telemetry renderer (`LoopStats`, `render_hud`) showing head counts, tile windows, DMA/budget status, and SRAM/PSRAM/Flash usage bars.
