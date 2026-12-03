# `camera` Summary

OV2640 capture (`1280×1024` JPEG @ 20 MHz) and JPEG decoding.

## Files

- `camera_pins.h`: GPIO pinout.
- `camera.h`: By default, the camera takes one picture per `C` request (about 85–140 ms) and captures nothing in between. The driver has a single buffer, which `release_frame` holds until `grab_frame` needs a new picture. The sensor itself stays on. With `-DCAMERA_CONTINUOUS=1`, it captures all the time into two buffers, and overlapped capture works; by default, overlap requests are ignored.
- Functions in `camera.h`: `init_camera` (if a buffer, semaphore or task cannot be created, `abort_camera_init` frees everything and stores the error), background capture, continuous mode only (`capture_task_fn`, `trigger_async_capture`, `wait_inflight_capture`), and `acquire_jpeg_frame`, which takes one frame and reports a `CaptureTiming`. `keep_jpeg` makes the frame available through `jpeg_data` and `jpeg_size` until the next capture. On demand, it uses the driver's held buffer without a copy. In continuous mode, the driver reuses its buffers, so the frame is copied into a separate 256 KB PSRAM buffer, allocated only in that mode.
- `jpeg_decoder.h`: `init_jpeg_decoder` and `free_jpeg_decoder` manage the RGB565 buffer in PSRAM, and `decode_jpeg_to_rgb565` fills it using the SIMD `esp_new_jpeg` decoder (`rgb565_frame` returns it). A JPEG with more pixels than the buffer holds (1280×1024) is shrunk while it is decoded, to the size chosen by `fit_to_buffer`. Camera frames always fit. `JpegReader` opens a JPEG and closes it automatically.
