# `src` Summary

ESP-DL 3.3.11 + OV2640 SXGA firmware. Each module is a single `.h` file containing its code (namespace `headcount`), with no matching `.cpp`. `main.cpp` must stay the only `.cpp`: including these headers from a second one would define their functions twice.

Includes are written from `src/`, for example `#include "model/model.h"`. Each folder only uses the ones listed before it in the table, except that `camera/` and `model/` do not use each other.

| Folder | Purpose |
| :--- | :--- |
| `core/` | Settings, shared types, box math, timing, the status LED and crash recovery |
| `camera/` | Camera pins, frame capture and JPEG decoding |
| `model/` | Model loading, input preparation and output decoding |
| `pipeline/` | Zoom planning, box merging and the full-frame pipeline |
| `sensor/` | BME280 environmental sensor reader on Wire (I2C0) |
| `net/` | WiFi connection, NVS config and HTTP/HTTPS `/Image` + `/JSON` publishing |
| `usb/` | Serial helpers and the `I`/`R`/`C`/`F` commands (used by `camera_main.cpp`) |

All modules share one anonymous namespace because each PlatformIO env compiles only one `.cpp`. Use another module's functions, never its `g_*` variables. Duplicate definitions cause a compile error.

Functions that can fail in several ways (`init_input`, `match_heads`, `model_error`, `run_frame`, `run_jpeg`) return the error text, or `nullptr` when all is well.

## Files

- `main.cpp`: Default publisher firmware (`esp32-s3-publisher` env). Starts camera (SXGA JPEG), ESP-DL model, BME280 sensor, and WiFi (configured via `.env`), then runs two independent schedules: `run_sensor_cycle` publishes BME280 JSON to `/Sensor` every `SENSOR_INTERVAL_MS` (default `5000` ms), and `run_camera_cycle` captures SXGA frames, runs guided-ROI head detection, and publishes `/Image` + `/Camera` JSON every `CAMERA_INTERVAL_MS` (default `30000` ms). Accepts runtime `URL`/`KEY`/`ID`/`SENSOR_INTERVAL`/`CAMERA_INTERVAL`/`STATUS` commands over USB Serial.
- `camera_main.cpp`: Original USB-OTG command server (`esp32-s3-usb` env; formerly `main.cpp`). The build stops if the Arduino libraries do not use a 64 KB data cache with 64-byte lines. Starts the camera, then the model; keep this order because it affects SRAM/PSRAM allocation. After a crash, `setup()` discards waiting input before any command is read. `loop()` also turns the status LED off after each request.
- `wifi_test.cpp`: Standalone WiFi and SRAM diagnostic (`wifi-test` env). Initializes camera + ESP-DL model, connects to the WiFi configured in `.env`, resolves `ngrok.com`, probes HTTP/HTTPS internet reachability (`generate_204`), and prints SRAM/PSRAM headroom.
- `bme280_test.cpp`: Alternative standalone test entry point (built via PlatformIO env `bme280-test`, excluded from `esp32-s3-usb`). Runs `headcount::init_camera()` once to check for I2C/pin conflicts (`esp32-camera` uses I2C1), then initializes `Adafruit_BME280` on `Wire` (I2C0: `GPIO 41` SDA, `GPIO 42` SCL by default, overridable with `-DBME_SDA=`/`-DBME_SCL=`, e.g. `PLATFORMIO_BUILD_FLAGS="-DBME_SDA=42 -DBME_SCL=41"`; probes the address until it ACKs (the first transfer after the bus starts gets a NACK, which made `begin()` fail), tries `0x76`/`0x77`; uses forced mode with x1 oversampling and re-applies the settings before every read, counting reads where `ctrl_meas` came back `0x00` (chip reset); `-DBME_TEST_CAMERA=0` skips the camera; on failure prints the chip ID the library read, `print_chip_id` (register `0xD0`: 0x60 BME280, 0x58 BMP280) and an I2C scan) and prints readings every 2 s.
- `i2c_diag.cpp`: Standalone I2C wiring diagnostic (PlatformIO env `i2c-diag`, excluded from `esp32-s3-usb`). Every 3 s: `vcc_check` pulls both lines down at once to see whether the module's pull-ups have real power, `check_pin` reads GPIO 41/42 with the internal pull-down and pull-up (external pull-up vs floating vs grounded), `check_short` tests 41/42 for a short, and `scan` runs an I2C scan as wired and swapped. `reliability_test` then reads the BME280 chip ID and calibration 50 times, `raw_measure` takes one forced-mode measurement without any library (raw bytes plus the datasheet temperature formula, and a check that the chip keeps its settings while measuring), and `normal_mode_test` repeats the Adafruit default setup (normal mode, x16) for 2 s and counts failed reads and resets (`ctrl_meas` back to 0x00 = the chip lost power).
- `continuity.cpp`: Standalone continuity tester (PlatformIO env `continuity`, excluded from `esp32-s3-usb`), a multimeter beep mode. `scan` checks the free pins `0 1 2 14 21 38 39 40 41 42 43 44 47` about 50 times per second: pins touching GND (LOW with pull-up), pins pulled HIGH (with pull-down), and pin-to-pin links (drives one pin LOW at the weakest drive strength for 50 us and sees which others follow). Changes are debounced and printed over USB, and the RGB LED turns green while any contact exists. On this board 0 (BOOT), 38/39/40 and 43/44 read HIGH even with nothing attached.
