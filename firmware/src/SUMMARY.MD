# `src` Summary

ESP-DL 3.3.11 + OV2640 SXGA firmware. Each module is a single `.h` file containing its code (namespace `headcount`), with no matching `.cpp`. `main.cpp` must stay the only `.cpp`: including these headers from a second one would define their functions twice.

Includes are written from `src/`, for example `#include "model/model.h"`. Each folder only uses the ones listed before it in the table, except that `camera/` and `model/` do not use each other.

| Folder | Purpose |
| :--- | :--- |
| `core/` | Settings, shared types, box math, timing, the status LED and crash recovery |
| `camera/` | Camera pins, frame capture and JPEG decoding |
| `model/` | Model loading, input preparation and output decoding |
| `pipeline/` | Zoom planning, box merging and the full-frame pipeline |
| `usb/` | Serial helpers and the `I`/`R`/`C`/`F` commands |

All modules share one anonymous namespace because `main.cpp` is the only `.cpp`. Use another module's functions, never its `g_*` variables. Duplicate definitions cause a compile error.

Functions that can fail in several ways (`init_input`, `match_heads`, `model_error`, `run_frame`, `run_jpeg`) return the error text, or `nullptr` when all is well.

## Files

- `main.cpp`: `setup()` and `loop()`. The build stops if the Arduino libraries do not use a 64 KB data cache with 64-byte lines. Starts the camera, then the model; keep this order because it affects SRAM/PSRAM allocation. After a crash, `setup()` discards waiting input before any command is read. `loop()` also turns the status LED off after each request.
