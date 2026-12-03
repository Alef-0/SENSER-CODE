#!/usr/bin/env python3
"""Simple HTTP API server to expose latest ESP32-S3 JPEG and JSON via ngrok."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_JSON_BYTES = 256 * 1024
BOX_COLOR_BGR = (80, 230, 0)
TEXT_COLOR_BGR = (0, 0, 0)
ANNOTATED_JPEG_QUALITY = 90


def load_dotenv(path: Path = DEFAULT_ENV_FILE) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overriding existing vars."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def render_boxes_on_jpeg(jpeg_bytes: bytes, boxes: list[Any]) -> bytes:
    """Draw [x1, y1, x2, y2, score] boxes and confidence labels onto a JPEG."""
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg_bytes
    h, w = img.shape[:2]
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(0, min(w - 1, int(round(float(box[2])))))
        y2 = max(0, min(h - 1, int(round(float(box[3])))))
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR_BGR, 2, cv2.LINE_AA)
        if len(box) >= 5:
            label = f"{float(box[4]):.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ly = y1 - 4 if y1 >= th + 8 else min(h - 4, y1 + th + 6)
            cv2.rectangle(img, (x1, ly - th - 4), (min(w - 1, x1 + tw + 6), ly + baseline), BOX_COLOR_BGR, -1)
            cv2.putText(img, label, (x1 + 3, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR_BGR, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), ANNOTATED_JPEG_QUALITY])
    return encoded.tobytes() if ok else jpeg_bytes


class SharedState:
    """Thread-safe in-memory store for the latest published JPEG, camera JSON, and sensor JSON."""

    def __init__(self, publisher_id: str, publisher_key: str) -> None:
        self.publisher_id = publisher_id
        self.publisher_key = publisher_key
        self._lock = threading.Lock()
        self.raw_image_bytes: bytes | None = None
        self.annotated_image_bytes: bytes | None = None
        self.image_seq = 0
        self.image_updated_at: float | None = None
        self.camera_payload: dict[str, Any] | None = None
        self.camera_bytes: bytes | None = None
        self.camera_seq = 0
        self.camera_updated_at: float | None = None
        self.sensor_payload: dict[str, Any] | None = None
        self.sensor_bytes: bytes | None = None
        self.sensor_seq = 0
        self.sensor_updated_at: float | None = None
        self.merged_json_bytes: bytes | None = None
        self.merged_json_seq = 0
        self.merged_json_updated_at: float | None = None

    def verify_publisher(self, pub_id: str | None, pub_key: str | None) -> bool:
        """Validate publisher identity and secret key in constant time."""
        if not pub_id or not pub_key:
            return False
        id_ok = hmac.compare_digest(pub_id, self.publisher_id)
        key_ok = hmac.compare_digest(pub_key, self.publisher_key)
        return id_ok and key_ok

    def _rebuild_merged_locked(self, now: float) -> None:
        """Build a backwards-compatible merged /JSON payload from latest camera and sensor data."""
        merged: dict[str, Any] = {}
        if self.camera_payload is not None:
            merged.update(self.camera_payload)
        if self.sensor_payload is not None:
            if "sensor" in self.sensor_payload:
                merged["sensor"] = self.sensor_payload["sensor"]
            else:
                merged["sensor"] = dict(self.sensor_payload)
            if self.camera_payload is None:
                for key in ("ok", "publisher_id", "uptime_ms", "wifi_rssi_dbm", "ip", "memory"):
                    if key in self.sensor_payload:
                        merged[key] = self.sensor_payload[key]
            merged["sensor_seq"] = self.sensor_payload.get("sensor_seq", self.sensor_seq)
            merged["sensor_received_at"] = self.sensor_payload.get("server_received_at")
        if self.camera_payload is not None:
            merged["camera_received_at"] = self.camera_payload.get("server_received_at")
        self.merged_json_seq += 1
        merged["server_seq"] = self.merged_json_seq
        merged["server_received_at"] = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
        self.merged_json_bytes = json.dumps(merged, separators=(",", ":")).encode("utf-8")
        self.merged_json_updated_at = now

    def set_image(self, data: bytes) -> int:
        """Store the latest raw JPEG frame and return its sequence number."""
        with self._lock:
            self.raw_image_bytes = data
            if self.annotated_image_bytes is None:
                self.annotated_image_bytes = data
            self.image_seq += 1
            self.image_updated_at = time.time()
            return self.image_seq

    def set_camera(self, payload: dict[str, Any]) -> int:
        """Store sanitized camera JSON and render its boxes onto the latest raw JPEG."""
        with self._lock:
            raw_img = self.raw_image_bytes  # Snapshot raw JPEG to render outside the lock.
            img_seq = self.image_seq
        boxes = payload.get("boxes", [])
        rendered = render_boxes_on_jpeg(raw_img, boxes) if raw_img is not None and isinstance(boxes, list) else None
        now = time.time()
        with self._lock:
            self.camera_seq += 1
            if rendered is not None and self.image_seq == img_seq:
                self.annotated_image_bytes = rendered
                self.image_updated_at = now
            enriched = dict(payload)
            enriched["server_seq"] = self.camera_seq
            enriched["server_received_at"] = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
            self.camera_payload = enriched
            self.camera_bytes = json.dumps(enriched, separators=(",", ":")).encode("utf-8")
            self.camera_updated_at = now
            self._rebuild_merged_locked(now)
            return self.camera_seq

    def set_sensor(self, payload: dict[str, Any]) -> int:
        """Store sanitized sensor JSON and refresh the merged /JSON cache."""
        now = time.time()
        with self._lock:
            self.sensor_seq += 1
            enriched = dict(payload)
            enriched["server_seq"] = self.sensor_seq
            enriched["server_received_at"] = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
            self.sensor_payload = enriched
            self.sensor_bytes = json.dumps(enriched, separators=(",", ":")).encode("utf-8")
            self.sensor_updated_at = now
            self._rebuild_merged_locked(now)
            return self.sensor_seq

    def set_legacy_json(self, payload: dict[str, Any]) -> int:
        """Accept legacy combined POST /JSON payloads and update camera and/or sensor stores."""
        seq = 0
        if "sensor" in payload:
            sensor_part = {
                k: v for k, v in payload.items() if k in ("ok", "publisher_id", "uptime_ms", "wifi_rssi_dbm", "ip", "sensor", "memory")
            }
            seq = self.set_sensor(sensor_part)
        if any(k in payload for k in ("boxes", "image", "head_count", "frame_seq")) or "sensor" not in payload:
            cam_part = {k: v for k, v in payload.items() if k != "sensor"}
            seq = self.set_camera(cam_part)
        return seq

    def get_image(self, raw: bool = False) -> tuple[bytes | None, int, float | None]:
        """Return (jpeg_bytes, seq, updated_at) for boxed (default) or raw image."""
        with self._lock:
            img = self.raw_image_bytes if raw else self.annotated_image_bytes
            return img, self.image_seq, self.image_updated_at

    def get_camera(self) -> tuple[bytes | None, int, float | None]:
        """Return (camera_json_bytes, seq, updated_at)."""
        with self._lock:
            return self.camera_bytes, self.camera_seq, self.camera_updated_at

    def get_sensor(self) -> tuple[bytes | None, int, float | None]:
        """Return (sensor_json_bytes, seq, updated_at)."""
        with self._lock:
            return self.sensor_bytes, self.sensor_seq, self.sensor_updated_at

    def get_json(self) -> tuple[bytes | None, int, float | None]:
        """Return backwards-compatible merged (json_bytes, seq, updated_at)."""
        with self._lock:
            return self.merged_json_bytes, self.merged_json_seq, self.merged_json_updated_at


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ESP32-S3 Live Feed</title>
<style>
body { font-family: system-ui, sans-serif; margin: 1.5rem; background: #111; color: #eee; }
.wrap { display: flex; flex-wrap: wrap; gap: 1.5rem; align-items: flex-start; }
.col { display: flex; flex-direction: column; gap: 1rem; max-width: 520px; width: 100%; }
img { max-width: 720px; width: 100%; border: 1px solid #333; background: #000; }
h3 { margin: 0 0 0.4rem 0; font-size: 1rem; color: #9cf; }
pre { background: #1c1c1c; padding: 1rem; border-radius: 6px; margin: 0; overflow: auto; font-size: 13px; }
a { color: #6cf; }
</style>
</head>
<body>
<h2>ESP32-S3 SXGA + Sensor Feed</h2>
<p>Public endpoints:
  <a href="/Image">/Image</a> (JPEG with boxes) |
  <a href="/Image/raw">/Image/raw</a> (raw JPEG) |
  <a href="/Camera">/Camera</a> (camera JSON) |
  <a href="/Sensor">/Sensor</a> (sensor JSON) |
  <a href="/JSON">/JSON</a> (merged JSON) |
  <a href="/health">/health</a>
</p>
<div class="wrap">
  <img id="cam" src="/Image" alt="Waiting for first frame...">
  <div class="col">
    <div>
      <h3>Sensor JSON (/Sensor)</h3>
      <pre id="sensor">Waiting for first sensor reading...</pre>
    </div>
    <div>
      <h3>Camera JSON (/Camera)</h3>
      <pre id="camera">Waiting for first camera frame...</pre>
    </div>
  </div>
</div>
<script>
let lastCamSeq = null;
async function refreshSensor() {
  try {
    const r = await fetch('/Sensor?t=' + Date.now());
    document.getElementById('sensor').textContent = r.ok ? JSON.stringify(await r.json(), null, 2) : ('HTTP ' + r.status);
  } catch (e) {
    document.getElementById('sensor').textContent = String(e);
  }
}
async function refreshCamera() {
  try {
    const r = await fetch('/Camera?t=' + Date.now());
    if (r.ok) {
      const seq = r.headers.get('X-Frame-Seq');
      document.getElementById('camera').textContent = JSON.stringify(await r.json(), null, 2);
      if (seq !== lastCamSeq) {
        lastCamSeq = seq;
        document.getElementById('cam').src = '/Image?t=' + Date.now();
      }
    } else {
      document.getElementById('camera').textContent = 'HTTP ' + r.status;
    }
  } catch (e) {
    document.getElementById('camera').textContent = String(e);
  }
}
refreshSensor();
refreshCamera();
setInterval(refreshSensor, 5000);
setInterval(refreshCamera, 5000);
</script>
</body>
</html>
"""


def make_handler(state: SharedState) -> type[BaseHTTPRequestHandler]:
    """Bind SharedState to a request handler class."""

    class ApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            if status >= 400:
                self.close_connection = True
                self.send_header("Connection", "close")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(body)

        def _send_json_obj(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_body(self, limit: int) -> bytes | None:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_json_obj(HTTPStatus.LENGTH_REQUIRED, {"ok": False, "error": "missing_content_length"})
                return None
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json_obj(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_content_length"})
                return None
            if length <= 0 or length > limit:
                self._send_json_obj(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "invalid_body_size"})
                return None
            return self.rfile.read(length)

        def _extract_auth(self, query: dict[str, list[str]], body_json: dict[str, Any] | None = None) -> tuple[str | None, str | None]:
            pub_id = self.headers.get("X-Publisher-Id")  # Primary publisher identity header.
            pub_key = self.headers.get("X-Publisher-Key")  # Primary publisher secret header.
            if not pub_id and "publisher_id" in query:
                pub_id = query["publisher_id"][0]
            if not pub_key and "publisher_key" in query:
                pub_key = query["publisher_key"][0]
            if body_json is not None:
                if not pub_id and isinstance(body_json.get("publisher_id"), str):
                    pub_id = body_json["publisher_id"]
                if not pub_key and isinstance(body_json.get("publisher_key"), str):
                    pub_key = body_json["publisher_key"]
            return pub_id, pub_key

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Publisher-Id, X-Publisher-Key")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/Image", "/image", "/Image/raw", "/image/raw"):
                is_raw = path.endswith("/raw")
                img, seq, updated = state.get_image(raw=is_raw)
                if img is None:
                    self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "no_image_yet"})
                    return
                headers = {"X-Frame-Seq": str(seq)}
                if updated is not None:
                    headers["X-Updated-At"] = datetime.fromtimestamp(updated, tz=timezone.utc).isoformat()
                self._send_bytes(HTTPStatus.OK, "image/jpeg", img, headers)
                return

            if path in ("/Sensor", "/sensor"):
                raw, seq, updated = state.get_sensor()
                if raw is None:
                    self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "no_sensor_yet"})
                    return
                headers = {"X-Sensor-Seq": str(seq)}
                if updated is not None:
                    headers["X-Updated-At"] = datetime.fromtimestamp(updated, tz=timezone.utc).isoformat()
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", raw, headers)
                return

            if path in ("/Camera", "/camera"):
                raw, seq, updated = state.get_camera()
                if raw is None:
                    self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "no_camera_yet"})
                    return
                headers = {"X-Frame-Seq": str(seq)}
                if updated is not None:
                    headers["X-Updated-At"] = datetime.fromtimestamp(updated, tz=timezone.utc).isoformat()
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", raw, headers)
                return

            if path in ("/JSON", "/json"):
                raw, seq, updated = state.get_json()
                if raw is None:
                    self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "no_json_yet"})
                    return
                headers = {"X-Frame-Seq": str(seq)}
                if updated is not None:
                    headers["X-Updated-At"] = datetime.fromtimestamp(updated, tz=timezone.utc).isoformat()
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", raw, headers)
                return

            if path == "/health":
                img, img_seq, img_ts = state.get_image()
                cam_raw, cam_seq, cam_ts = state.get_camera()
                sen_raw, sen_seq, sen_ts = state.get_sensor()
                now = time.time()
                self._send_json_obj(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "has_image": img is not None,
                        "image_bytes": len(img) if img else 0,
                        "image_seq": img_seq,
                        "image_age_s": round(now - img_ts, 2) if img_ts else None,
                        "has_camera": cam_raw is not None,
                        "camera_seq": cam_seq,
                        "camera_age_s": round(now - cam_ts, 2) if cam_ts else None,
                        "has_sensor": sen_raw is not None,
                        "sensor_seq": sen_seq,
                        "sensor_age_s": round(now - sen_ts, 2) if sen_ts else None,
                    },
                )
                return

            if path == "/":
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
                return

            self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def _handle_publish(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path in ("/Image", "/image"):
                pub_id, pub_key = self._extract_auth(query)
                if not state.verify_publisher(pub_id, pub_key):
                    self._send_json_obj(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"})
                    return
                body = self._read_body(MAX_IMAGE_BYTES)
                if body is None:
                    return
                if len(body) < 4 or body[:2] != b"\xff\xd8":
                    self._send_json_obj(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_jpeg"})
                    return
                seq = state.set_image(body)
                print(f"[PUBLISH /Image] seq={seq} bytes={len(body)} publisher={pub_id}", flush=True)
                self._send_json_obj(HTTPStatus.OK, {"ok": True, "seq": seq, "bytes": len(body)})
                return

            if path in ("/Sensor", "/sensor", "/Camera", "/camera", "/JSON", "/json"):
                body = self._read_body(MAX_JSON_BYTES)
                if body is None:
                    return
                try:
                    payload = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json_obj(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(payload, dict):
                    self._send_json_obj(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "json_must_be_object"})
                    return
                pub_id, pub_key = self._extract_auth(query, payload)
                if not state.verify_publisher(pub_id, pub_key):
                    self._send_json_obj(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"})
                    return
                payload.pop("publisher_key", None)  # Never expose the publish secret via GET endpoints.
                payload["publisher_id"] = pub_id
                low = path.lower()
                if low == "/sensor":
                    seq = state.set_sensor(payload)
                    sensor = payload.get("sensor", payload)
                    temp = sensor.get("temperature_c") if isinstance(sensor, dict) else None
                    hum = sensor.get("humidity_pct") if isinstance(sensor, dict) else None
                    print(
                        f"[PUBLISH /Sensor] seq={seq} bytes={len(body)} temp_c={temp} hum={hum} publisher={pub_id}",
                        flush=True,
                    )
                elif low == "/camera":
                    seq = state.set_camera(payload)
                    heads = payload.get("head_count", len(payload.get("boxes", [])))
                    print(
                        f"[PUBLISH /Camera] seq={seq} bytes={len(body)} heads={heads} publisher={pub_id}",
                        flush=True,
                    )
                else:
                    seq = state.set_legacy_json(payload)
                    heads = payload.get("head_count", len(payload.get("boxes", [])))
                    sensor = payload.get("sensor", {})
                    temp = sensor.get("temperature_c") if isinstance(sensor, dict) else None
                    print(
                        f"[PUBLISH /JSON]   seq={seq} bytes={len(body)} heads={heads} temp_c={temp} publisher={pub_id}",
                        flush=True,
                    )
                self._send_json_obj(HTTPStatus.OK, {"ok": True, "seq": seq})
                return

            self._send_json_obj(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            self._handle_publish()

        def do_PUT(self) -> None:
            self._handle_publish()

        def log_message(self, format: str, *args: Any) -> None:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} - {format % args}", flush=True)

    return ApiHandler


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the API server."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    known, _ = pre.parse_known_args()
    load_dotenv(known.env_file)

    parser = argparse.ArgumentParser(description="Serve latest ESP32-S3 JPEG (/Image) and JSON (/JSON) for ngrok.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to .env file (default: project root .env)")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind address (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Listen port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--publisher-id",
        default=os.environ.get("PUBLISHER_ID", ""),
        help="Required X-Publisher-Id value for publishing (defaults to PUBLISHER_ID from .env)",
    )
    parser.add_argument(
        "--publisher-key",
        default=os.environ.get("PUBLISHER_KEY", ""),
        help="Required X-Publisher-Key secret for publishing (defaults to PUBLISHER_KEY from .env)",
    )
    parser.add_argument("--ngrok", action="store_true", help="Also launch 'ngrok http' as a child process")
    parser.add_argument(
        "--ngrok-domain",
        default=os.environ.get("NGROK_DOMAIN", ""),
        help="Optional static ngrok domain for --ngrok (defaults to NGROK_DOMAIN from .env)",
    )
    return parser.parse_args()


def main() -> None:
    """Start the HTTP API server and optional ngrok tunnel."""
    args = parse_args()
    if not args.publisher_id or not args.publisher_key:
        sys.exit("Error: PUBLISHER_ID and PUBLISHER_KEY must be set in .env, environment variables, or CLI flags.")
    state = SharedState(args.publisher_id, args.publisher_key)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    ngrok_proc: subprocess.Popen[bytes] | None = None
    public_url: str | None = None
    if args.ngrok:
        cmd = ["ngrok", "http", "--log=stdout", "--log-level=warn"]
        if args.ngrok_domain:
            domain = args.ngrok_domain.removeprefix("https://").removeprefix("http://").rstrip("/")
            public_url = f"https://{domain}"
            cmd.append(f"--url={public_url}")
        cmd.append(str(args.port))
        ngrok_proc = subprocess.Popen(cmd)

    print(f"API server listening on http://{args.host}:{args.port}", flush=True)
    if public_url:
        print(f"  Public URL:     {public_url}", flush=True)
    print(f"  Public GET:     /Image (with boxes), /Image/raw, /Camera, /Sensor, /JSON (merged), /, /health", flush=True)
    print(f"  Protected POST: /Image, /Camera, /Sensor, /JSON (X-Publisher-Id: {args.publisher_id})", flush=True)
    if not args.ngrok:
        print(f"  Expose with:    ngrok http {args.port}", flush=True)
        print(f"  Static domain:  ngrok http --url=https://<your-domain>.ngrok-free.dev {args.port}", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...", flush=True)
    finally:
        server.server_close()
        if ngrok_proc is not None and ngrok_proc.poll() is None:
            ngrok_proc.terminate()
            try:
                ngrok_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ngrok_proc.kill()


if __name__ == "__main__":
    main()
