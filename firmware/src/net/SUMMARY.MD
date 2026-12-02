# `net` Summary

WiFi connectivity, runtime NVS configuration, JSON serialization, and HTTP/HTTPS publishing for the ESP32-S3-CAM firmware.

## Files

- `publisher.h`: `PublishResult`, `ensure_wifi_connected`, `init_publisher`, `poll_serial_config`, `publish_interval_ms`, `has_publish_url`, and `publish_frame_and_json`.
  - Connects and reconnects to `WIFI_SSID`/`WIFI_PASS` injected from the repository root `.env` by `firmware/load_env.py` (or passed via build flags).
  - Posts the SXGA JPEG to `<base>/Image` and the boxes + BME280 sensor + timing/memory JSON to `<base>/JSON`, reusing one HTTP/HTTPS client per cycle and sending `X-Publisher-Id`, `X-Publisher-Key`, and `ngrok-skip-browser-warning: true`.
  - Supports `.env` / build-time flags (`PUBLISH_BASE_URL`, `PUBLISHER_ID`, `PUBLISHER_KEY`, `PUBLISH_INTERVAL_MS`) and non-blocking USB Serial commands (`URL`, `KEY`, `ID`, `INTERVAL`, `STATUS`) persisted in NVS (`Preferences`).
