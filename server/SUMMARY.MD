# `server` Summary

Lightweight Python HTTP API server designed to sit behind `ngrok` and expose the latest ESP32-S3-CAM SXGA JPEG frame and detection/sensor JSON.

## Files

- `api_server.py`: Thread-safe `ThreadingHTTPServer` (`load_dotenv`, `render_boxes_on_jpeg`, `SharedState`, `make_handler`, `parse_args`, `main`).
  - Loads `PUBLISHER_ID`, `PUBLISHER_KEY`, and optional `NGROK_DOMAIN` from the repository root `.env` (or `--env-file`) without overriding shell environment variables or CLI flags, and exits with an error if publisher credentials are missing.
  - Public `GET /Image` (latest JPEG with head bounding boxes and confidence scores drawn via OpenCV), `GET /Image/raw` (untouched raw JPEG), `GET /Camera` (latest camera/detection JSON), `GET /Sensor` (latest BME280 sensor JSON), `GET /JSON` (backwards-compatible merged camera + sensor JSON), `GET /health` (image/camera/sensor status summary), and `GET /` (live preview page with separate Sensor and Camera JSON panels).
  - Protected `POST`/`PUT /Image`, `/Camera`, `/Sensor`, and legacy `/JSON`: requires matching publisher identity and secret (`X-Publisher-Id` and `X-Publisher-Key` headers, or query/JSON fields `publisher_id`/`publisher_key`), validated in constant time with `hmac.compare_digest`. Strips `publisher_key` before storing/serving JSON. Returns `401` on unauthorized publishes and `400` on invalid JPEG/JSON payloads.
  - CLI flags: `--env-file`, `--host`, `--port` (default `8000`), `--publisher-id`, `--publisher-key`, `--ngrok` (runs `ngrok http --log=stdout --log-level=warn` with `--url` when a domain is provided), and `--ngrok-domain`.
- `start_ngrok.sh`: Executable launcher that starts `api_server.py --ngrok` on `https://kilt-cucumber-superhero.ngrok-free.dev` (overridable via `NGROK_DOMAIN` or extra CLI flags passed through to `api_server.py`).
