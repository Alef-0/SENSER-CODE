# `core` Summary

Shared code that does not depend on the other folders.

## Files

- `app_config.h`: Default thresholds, matching the deployed model's `thresholds.json` (`0.375f` conf, `0.10f` trigger, `0.45f` NMS IoU; overridden by `usb_viewer.py` build flags), face keypoint visibility cutoffs (`FACE_KPT_VIS_THR`, `FACE_KPT_MIN_VISIBLE`), tiling constants, the zoom tile limits (`MAX_ZOOM_TILES` for `C`; `MIN_PROPORTIONAL_TILES`, `MAX_PROPORTIONAL_TILES` and `UNLIMITED_TILES` for `F`), the detection limit, the camera mode (`CAMERA_CONTINUOUS`, off by default), and the LED brightness and hold time (`LED_BRIGHTNESS`, `LED_HOLD_MS`).
- `types.h`: `FACE_KPTS`, `Keypoint`, `BoxDet` (box + optional 5 face keypoints), `TileWindow` and `LetterboxMeta`.
- `boxes.h`: `box_area`, `box_long_side`, `box_intersection`, and `greedy_nms`, which is used for both per-tile NMS and the final merge. Also compiles on a PC.
- `recovery.h`: Restarts and crash records. `configure_watchdog` makes the task watchdog restart the board if the main task stops making progress for 20 s (`WATCHDOG_TIMEOUT_MS`); `watch_this_task` starts watching it, and `feed_watchdog` must be called during long work. The interrupt watchdog handles freezes that stop interrupts. `record_stage` saves each stage in RTC memory as it starts, because no code can be relied on to run after a freeze. After a crash, `init_crash_record` saves the stage, reset reason and crash count. The record survives resets and flashing, but not a power loss.
- `status_led.h`: `set_status` records the stage, feeds the watchdog and shows the stage on the RGB LED (GPIO 48): red while receiving an image (from the PC or the camera), yellow during JPEG decoding and inference, green while sending the result. `end_request` and `update_status_led` turn it off 300 ms after each request, including failed ones.
- `timing.h`: `lap_ms` times consecutive stages.
