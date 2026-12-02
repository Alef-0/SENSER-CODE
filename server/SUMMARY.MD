# `server` Summary

Lightweight Python HTTP API server designed to sit behind `ngrok` and expose the latest ESP32-S3-CAM SXGA JPEG frame and detection/sensor JSON.

## Files

- `api_server.py`: Thread-safe `ThreadingHTTPServer` (`load_dotenv`, `render_boxes_on_jpeg`, `SharedState`, `make_handler`, `parse_args`, `main`).
  - Loads `PUBLISHER_ID`, `PUBLISHER_KEY`, and optional `NGROK_DOMAIN` from the repository root `.env` (or `--env-file`) without overriding shell environment variables or CLI flags, and exits with an error if publisher credentials are missing.
  - Public `GET /Image` (latest JPEG with head bounding boxes and confidence scores drawn via OpenCV), `GET /Image/raw` (untouched raw JPEG), `GET /JSON` (latest sanitized JSON with `server_seq` and `server_received_at`), `GET /health` (status summary), and `GET /` (simple live preview page).
  - Protected `POST`/`PUT /Image` and `/JSON`: requires matching publisher identity and secret (`X-Publisher-Id` and `X-Publisher-Key` headers, or query/JSON fields `publisher_id`/`publisher_key`), validated in constant time with `hmac.compare_digest`. Strips `publisher_key` before storing/serving `/JSON`. Returns `401` on unauthorized publishes and `400` on invalid JPEG/JSON payloads.
  - CLI flags: `--env-file`, `--host`, `--port` (default `8000`), `--publisher-id`, `--publisher-key`, `--ngrok`, and `--ngrok-domain`.
