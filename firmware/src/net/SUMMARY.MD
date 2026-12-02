# `net` Summary

WiFi connectivity, runtime NVS configuration, JSON serialization, and HTTP/HTTPS publishing for the ESP32-S3-CAM firmware.

## Files

- `publisher.h`: `SensorPublishResult`, `CameraPublishResult`, `ensure_wifi_connected`, `init_publisher`, `poll_serial_config`, `sensor_interval_ms`, `camera_interval_ms`, `has_publish_url`, `publish_sensor_json`, and `publish_camera_and_json`.
  - Connects and reconnects to `WIFI_SSID`/`WIFI_PASS` injected from the repository root `.env` by `firmware/load_env.py` (or passed via build flags).
  - Separates sensor and camera payloads: `publish_sensor_json` posts BME280 telemetry JSON to `<base>/Sensor`, while `publish_camera_and_json` posts the SXGA JPEG to `<base>/Image` and head-detection/timing JSON to `<base>/Camera` (reusing one HTTP/HTTPS client per camera cycle), sending `X-Publisher-Id`, `X-Publisher-Key`, and `ngrok-skip-browser-warning: true`.
  - Supports `.env` / build-time flags (`PUBLISH_BASE_URL`, `PUBLISHER_ID`, `PUBLISHER_KEY`, `SENSOR_INTERVAL_MS`, `CAMERA_INTERVAL_MS`) and non-blocking USB Serial commands (`URL`, `KEY`, `ID`, `SENSOR_INTERVAL`, `CAMERA_INTERVAL`, `STATUS`) persisted in NVS (`Preferences`).
