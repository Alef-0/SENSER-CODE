"""Side-by-side 720p webcam + drag-and-drop GUI for ESP32-S3 or simulated head detection."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time
import zlib

try:
    import fcntl
except ImportError:
    fcntl = None  # Non-POSIX platforms fall back to index-based OpenCV capture.

from PyQt6.QtCore import QObject, QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
import cv2
import numpy as np
import serial

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from esp32s3_sim.tiling import (
    TILE_OVERLAP,
    TileWindow,
    compute_tile_windows,
    filter_internal_seam_fragments,
    letterbox_bgr,
    merge_boxes_nms_ios,
    unletterbox_xyxy,
)
from train.common import MATCH_IOU, load_weights_thresholds

CHUNK_BYTES = 8192  # Must match CHUNK in firmware/src/usb/commands.h.
MAX_DETECTIONS = 300
MERGE_IOS_THR = 0.65
JPEG_QUALITIES = (90, 80, 70, 60, 50)  # 'F' uses the first one whose JPEG fits on the board.
SNAPSHOT_MIN_SIDE = 1000  # Saved images are enlarged to at least this size so the labels stay readable.
INFO_BAR_H = 52
DEFAULT_SIM_MODEL = PROJECT_ROOT / "new_model/weights/best.pt"
DEFAULT_SIM_IMGSZ = 320

# Light theme; every status color has at least 4.5:1 contrast on WINDOW_BG.
WINDOW_BG, TEXT = "#f4f6f9", "#1f2933"
OK_COLOR, INFO_COLOR, WARN_COLOR, ERR_COLOR = "#17693a", "#0b5cad", "#855300", "#b42318"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class InferConfig:
    """Mutable inference and display settings shared with the worker thread."""

    conf: float = 0.40
    iou: float = 0.45
    trigger_conf: float = 0.10
    max_tiles: int = 4
    unlimited_zooms: bool = False
    runtime_mode: int = 2
    show_tiles: bool = True


class BoardConnectionError(RuntimeError):
    """The request was interrupted (restart, timeout or damaged data), so sending it again may work."""

    def __init__(self, message: str, restarted: bool = False) -> None:
        super().__init__(message)
        self.restarted = restarted  # True if the board already restarted by itself.


class BoardTileClient:
    """USB client for the board's 'I', 'R' and 'F' commands.

    Each request includes everything the board needs, so after a connection failure the client reconnects,
    resetting the board if needed, and sends the request again.
    """

    max_retries = 2  # Per request; 0 reports every failure.
    is_simulated = False
    backend_label = "ESP32-S3"

    def __init__(self, port: str, timeout: float = 45.0) -> None:
        self.port, self.timeout = port, timeout
        self.retries = 0  # Total so far.
        self._open(timeout)

    def _open(self, timeout: float) -> None:
        self.ser = serial.Serial(self.port, 921600, timeout=timeout, write_timeout=timeout)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self) -> None:
        """Close the USB CDC serial port."""
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _read_byte(self, expected: bytes, label: str) -> None:
        """Wait for a single handshake byte from the board."""
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            b = self.ser.read(1)
            if not b:
                continue
            if b == expected:
                return
            if b == b"{":
                rest = self.ser.readline().decode("utf-8", errors="ignore").strip()
                self._raise_board_error(f"ESP32-S3 error during {label}: {{{rest}")
            self.ser.timeout = 0.5  # The rest of a startup message arrives almost immediately.
            text = (b + self.ser.read(400)).decode("utf-8", errors="ignore")
            self.ser.timeout = self.timeout
            if "rst:0x" in text:
                raise self._restart_error(text[text.index("rst:0x") :])
            raise BoardConnectionError(f"Unexpected byte {b!r} during {label} (expected {expected!r})")
        raise BoardConnectionError(f"Timed out waiting for {label} ({expected!r}) on {self.port}")

    @staticmethod
    def _restart_error(reset_line: str) -> BoardConnectionError:
        return BoardConnectionError(f"The board restarted ({reset_line.split(',')[0]})", restarted=True)

    @staticmethod
    def _raise_board_error(message: str) -> None:
        """Raise the board's error. Only incomplete or damaged uploads are worth sending again."""
        if any(code in message for code in ("_timeout", "crc_mismatch")):
            raise BoardConnectionError(message)
        raise RuntimeError(message)

    def _read_json_line(self) -> dict:
        """Read lines until a valid JSON object arrives (ignores ESP-IDF log lines)."""
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            txt = raw.decode("utf-8", errors="ignore").strip()
            if txt.startswith("rst:0x"):  # Printed only at startup, so the reply is never coming.
                raise self._restart_error(txt)
            if txt.startswith("{") and txt.endswith("}"):
                return json.loads(txt)
        raise BoardConnectionError(f"Timed out waiting for JSON reply on {self.port}")

    def _reconnect(self, reset: bool) -> dict:
        """Reopen the port, resetting the board over USB if asked, and wait up to 20 s for it to answer."""
        try:
            self.ser.reset_output_buffer()  # Otherwise the board could read the rest of the upload as commands.
        except OSError:
            pass  # The port is already gone.
        self.close()
        request_timeout = self.timeout
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                self.timeout = 1.0  # Used while polling; the full timeout is restored below.
                self._open(self.timeout)
                if reset:  # Same signals esptool uses; the USB hardware handles them even if the board is frozen.
                    self.ser.dtr = False
                    self.ser.rts = True
                    time.sleep(0.1)
                    self.ser.rts = False
                    reset = False
                    self.close()  # The port can disappear briefly during a reset.
                    time.sleep(1.5)
                    continue
                info = self.info()
                time.sleep(0.2)  # Discard late replies to earlier attempts.
                self.ser.reset_input_buffer()
                self.ser.timeout = self.ser.write_timeout = request_timeout
                return info
            except (OSError, RuntimeError, ValueError):  # Includes serial.SerialException.
                self.close()
                time.sleep(0.5)
            finally:
                self.timeout = request_timeout
        raise BoardConnectionError(f"The board did not come back on {self.port}. Unplug it and plug it back in.")

    def info(self) -> dict:
        """Fetch loaded model and memory metadata from the ESP32-S3."""
        self.ser.reset_input_buffer()
        self.ser.write(b"I")
        self.ser.flush()
        return self._read_json_line()

    def run_tile(self, tile_rgb: np.ndarray, conf: float, iou: float, mode: int, max_det: int = MAX_DETECTIONS) -> dict:
        """Send one square RGB888 tile via 'R' and return board timings and tile-space boxes."""
        h, w = tile_rgb.shape[:2]
        payload = np.ascontiguousarray(tile_rgb, dtype=np.uint8).tobytes()
        hdr = struct.pack("<cHHffHB", b"R", w, h, float(conf), float(iou), int(max_det), int(mode))
        return self._send_and_wait(hdr, payload)

    def run_jpeg(self, jpeg: bytes, cfg: InferConfig) -> dict:
        """Send one JPEG via 'F'; the board decodes it and runs the overview, zoom and merge steps."""
        max_tiles_byte = 255 if cfg.unlimited_zooms else int(cfg.max_tiles)  # 255 = unlimited native-tile zoom.
        hdr = struct.pack(
            "<cfffBBI", b"F", cfg.conf, cfg.iou, cfg.trigger_conf, max_tiles_byte, cfg.runtime_mode, len(jpeg)
        )
        return self._send_and_wait(hdr, jpeg)

    def _send_and_wait(self, hdr: bytes, payload: bytes) -> dict:
        """Send a request and return the reply, reconnecting and trying again after a connection failure."""
        for attempt in range(self.max_retries + 1):
            try:
                return self._send_once(hdr, payload)
            except (BoardConnectionError, OSError, ValueError) as exc:  # ValueError: damaged JSON reply.
                if attempt == self.max_retries:
                    raise
                self.retries += 1
                print(f"{exc}. Reconnecting and trying again ({attempt + 1}/{self.max_retries}).", file=sys.stderr)
                info = self._reconnect(reset=not getattr(exc, "restarted", False))
                if info.get("crashes"):
                    print(
                        f"Board crashes since power-on: {info['crashes']}; the last was during {info['crash_stage']} "
                        f"(reset reason {info['crash_reason']}).",
                        file=sys.stderr,
                    )
        raise AssertionError("unreachable")

    def _send_once(self, hdr: bytes, payload: bytes) -> dict:
        """Send a command header, its payload in acknowledged chunks and its CRC32, then return the reply."""
        self.ser.reset_input_buffer()
        self.ser.write(hdr)
        self.ser.flush()
        self._read_byte(b"G", "payload_ready")

        for off in range(0, len(payload), CHUNK_BYTES):
            self.ser.write(payload[off : off + CHUNK_BYTES])
            self.ser.flush()
            self._read_byte(b"A", f"chunk_ack@{off}")

        crc = zlib.crc32(payload) & 0xFFFFFFFF  # IEEE CRC32 matching esp_rom_crc32_le(0, ...).
        self.ser.write(struct.pack("<I", crc))
        self.ser.flush()
        reply = self._read_json_line()
        if not reply.get("ok"):
            self._raise_board_error(f"ESP32-S3 inference error: {reply}")
        return reply


class SimulatedTileClient:
    """Local Ultralytics model adapter matching BoardTileClient when no ESP32-S3 board is connected."""

    is_simulated = True

    def __init__(self, model_path: Path, imgsz: int | None = None, device: str = "auto") -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Simulation model not found: {model_path}")
        import torch
        from esp32s3_sim.backends import UltralyticsRunner

        self.model_path = model_path
        self.retries = 0
        self._th_meta = load_weights_thresholds(model_path) or {}
        self.imgsz = int(imgsz or self._th_meta.get("imgsz", DEFAULT_SIM_IMGSZ))
        if device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.device_name = "CPU" if self.device.lower() == "cpu" else "CUDA"
        self.backend_label = f"Sim ({self.device_name})"
        self._runner = UltralyticsRunner(model_path, imgsz=self.imgsz, conf=0.10, device=self.device)
        # Warm up once at startup so the first live frame does not stall on kernel init.
        self._runner.predict([np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)], conf=0.10, iou=0.45)

    def info(self) -> dict:
        """Return board-compatible model metadata for the local simulation."""
        return {
            "ok": True,
            "simulated": True,
            "model": self.model_path.name,
            "device": self.device_name,
            "imgsz": self.imgsz,
            "default_conf": float(self._th_meta.get("conf", 0.34)),
            "default_iou": float(self._th_meta.get("iou", MATCH_IOU)),
            "default_trigger_conf": float(self._th_meta.get("trigger_conf", 0.10)),
        }

    def run_tiles_bgr(
        self, tiles_bgr: list[np.ndarray], conf: float, iou: float, max_det: int = MAX_DETECTIONS
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """Run one or more pre-letterboxed BGR tiles in a single batch and return (boxes, scores, inf_ms)."""
        if not tiles_bgr:
            return [], [], 0.0
        t0 = time.perf_counter()
        results = self._runner.predict(tiles_bgr, conf=float(conf), iou=float(iou), max_det=int(max_det))
        boxes_out: list[np.ndarray] = []
        scores_out: list[np.ndarray] = []
        for res in results:
            b = res.boxes
            if b is None or len(b) == 0:
                boxes_out.append(np.zeros((0, 4), dtype=np.float32))
                scores_out.append(np.zeros((0,), dtype=np.float32))
            else:
                boxes_out.append(b.xyxy.cpu().numpy().astype(np.float32))
                scores_out.append(b.conf.cpu().numpy().astype(np.float32))
        return boxes_out, scores_out, (time.perf_counter() - t0) * 1000.0

    def run_tile(self, tile_rgb: np.ndarray, conf: float, iou: float, mode: int, max_det: int = MAX_DETECTIONS) -> dict:
        """Run one square RGB888 tile through the local model (drop-in for BoardTileClient.run_tile)."""
        tile_bgr = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR)
        boxes_list, scores_list, inf_ms = self.run_tiles_bgr([tile_bgr], conf=conf, iou=iou, max_det=max_det)
        boxes = [
            [float(x1), float(y1), float(x2), float(y2), float(sc)]
            for (x1, y1, x2, y2), sc in zip(boxes_list[0].tolist(), scores_list[0].tolist())
        ]
        return {"ok": True, "pre_ms": 0.0, "inf_ms": inf_ms, "dec_ms": 0.0, "boxes": boxes}

    def close(self) -> None:
        """No-op to match BoardTileClient.close()."""


def try_connect_board(port: str, timeout: float) -> tuple[BoardTileClient | None, dict | None, str]:
    """Probe the ESP32-S3 port briefly; return (client, info, '') on success or (None, None, reason)."""
    probe_timeout = min(2.0, timeout)
    try:
        client = BoardTileClient(port, timeout=probe_timeout)
    except Exception as exc:
        return None, None, str(exc)

    info: dict | None = None
    last_err = "no response to 'I' command"
    for _ in range(3):
        try:
            info = client.info()
            if info and info.get("ok"):
                client.timeout = timeout
                client.ser.timeout = timeout
                client.ser.write_timeout = timeout
                return client, info, ""
            last_err = f"invalid info reply: {info}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)

    client.close()
    return None, None, last_err


def shrink_to_fit(frame_bgr: np.ndarray, max_pixels: int) -> np.ndarray:
    """Shrink a frame with more pixels than the board can hold, to the size it would choose. 0 means no limit."""
    h, w = frame_bgr.shape[:2]
    if max_pixels <= 0 or w * h <= max_pixels:
        return frame_bgr
    scale = math.sqrt(max_pixels / (w * h))
    size = (max(8, int(w * scale) // 8 * 8), max(8, int(h * scale) // 8 * 8))  # Same as the board's fit_to_buffer().
    return cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)


def encode_jpeg(frame_bgr: np.ndarray, max_bytes: int) -> bytes:
    """Encode as JPEG, lowering the quality if the file is too large for the board."""
    for quality in JPEG_QUALITIES:
        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Could not encode the image as JPEG")
        if len(jpeg) <= max_bytes:
            return jpeg.tobytes()
    h, w = frame_bgr.shape[:2]
    raise RuntimeError(f"{w}x{h} image is over the board's {max_bytes / 1048576:.0f} MiB limit, even at the lowest JPEG quality")


def infer_frame_jpeg(
    client: BoardTileClient,
    frame_bgr: np.ndarray,
    cfg: InferConfig,
    max_bytes: int,
    max_pixels: int,
    source_label: str = "Webcam",
) -> dict:
    """Upload the frame once, shrunk if it is too large. The board does all zooming and merging.

    The returned boxes and tiles are in the original frame's pixels, not the shrunk one's.
    """
    t_start = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    sent = shrink_to_fit(frame_bgr, max_pixels)
    sent_h, sent_w = sent.shape[:2]
    jpeg = encode_jpeg(sent, max_bytes)
    res = client.run_jpeg(jpeg, cfg)
    if (res["jpeg_width"], res["jpeg_height"]) != (sent_w, sent_h):
        raise RuntimeError(f"Sent {sent_w}x{sent_h}, but the board read {res['jpeg_width']}x{res['jpeg_height']}")
    sx, sy = w / res["width"], h / res["height"]  # Board pixels -> original image pixels.
    boxes = [
        [round(x1 * sx, 1), round(y1 * sy, 1), round(x2 * sx, 1), round(y2 * sy, 1), score]
        for x1, y1, x2, y2, score in res["boxes"]
    ]
    tiles = [
        [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy), is_ov]
        for x1, y1, x2, y2, is_ov in res["tiles"]
    ]
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    timings = {k: res[k] for k in ("jpeg_dec_ms", "pre_ms", "inf_ms", "dec_ms")}
    meta = build_meta(source_label, w, h, tiles, boxes, timings, wall_ms, cfg)
    return meta | {"jpeg_bytes": len(jpeg), "decoded_size": [res["width"], res["height"]]}


def build_meta(
    source: str, w: int, h: int, tiles: list, boxes: list, timings: dict, wall_ms: float, cfg: InferConfig
) -> dict:
    """Combine boxes, tiles, timings and settings into the metadata that is displayed and saved."""
    esp_ms = sum(timings.values())
    return {
        "source": source,
        "width": w,
        "height": h,
        "passes": len(tiles),
        "tiles": tiles,
        "boxes": boxes,
        **{k: round(v, 2) for k, v in timings.items()},
        "esp_ms": round(esp_ms, 2),
        "usb_ms": round(max(0.0, wall_ms - esp_ms), 2),
        "total_ms": round(wall_ms, 2),
        "conf": cfg.conf,
        "iou": cfg.iou,
        "trigger_conf": cfg.trigger_conf,
        "max_tiles": cfg.max_tiles,
        "unlimited_zooms": cfg.unlimited_zooms,
    }


def _native_grid(roi_w: int, roi_h: int, imgsz: int) -> tuple[int, int]:
    """Return (cols, rows) needed to cover (roi_w, roi_h) with <= imgsz tiles at TILE_OVERLAP."""
    step = imgsz * (1.0 - TILE_OVERLAP)
    cols = 1 if roi_w <= imgsz else math.ceil((roi_w - imgsz) / step) + 1
    rows = 1 if roi_h <= imgsz else math.ceil((roi_h - imgsz) / step) + 1
    return cols, rows


MIN_ZOOM_TILES = 4
MAX_ZOOM_TILES = 10


def _best_grid_for_budget(roi_w: int, roi_h: int, imgsz: int, budget: int, min_tiles: int = 1) -> tuple[int, int]:
    """Pick (cols, rows) in [min_tiles, budget] matching ROI proportions and maximizing tile resolution."""
    nat_c, nat_r = _native_grid(roi_w, roi_h, imgsz)
    if min_tiles <= nat_c * nat_r <= budget:
        return nat_c, nat_r
    cap = min_tiles if nat_c * nat_r < min_tiles else budget  # Small ROIs stay at min_tiles instead of over-tiling.
    max_c = min(cap, max(nat_c, min_tiles))
    max_r = min(cap, max(nat_r, min_tiles))
    best = (1, 1)
    best_key = (float("inf"), float("inf"), 1)
    for c in range(1, max_c + 1):
        for r in range(1, min(max_r, cap // c) + 1):
            if c * r < min_tiles:
                continue
            tw = roi_w if c == 1 else roi_w / (c - (c - 1) * TILE_OVERLAP)
            th = roi_h if r == 1 else roi_h / (r - (r - 1) * TILE_OVERLAP)
            aspect_err = abs(math.log(tw / max(1e-6, th)))  # 0 when tile is square (cols/rows matches roi_w/roi_h).
            key = (round(max(tw, th), 1), round(aspect_err, 3), c * r)
            if key < best_key:
                best_key, best = key, (c, r)
    return best


def plan_zoom_windows(
    ov_boxes: np.ndarray,
    ov_scores: np.ndarray,
    width: int,
    height: int,
    imgsz: int,
    max_tiles: int,
    unlimited_zooms: bool,
) -> list[TileWindow]:
    """Plan proportional guided-ROI zoom windows scaled by ROI aspect ratio and size relative to imgsz."""
    if len(ov_boxes) == 0 or (not unlimited_zooms and max_tiles <= 0):
        return []

    ws = ov_boxes[:, 2] - ov_boxes[:, 0]
    hs = ov_boxes[:, 3] - ov_boxes[:, 1]
    max_dim = float(max(width, height))
    small_mask = np.maximum(ws, hs) < (0.10 * max_dim)
    ambig_mask = ov_scores < 0.45
    if len(ov_boxes) <= 3 and not np.any(small_mask) and not np.any(ambig_mask):
        return []
    focus_mask = small_mask | ambig_mask
    pts = ov_boxes[focus_mask] if np.any(focus_mask) else ov_boxes

    clusters: list[np.ndarray] = [pts]
    if len(pts) >= 2 and (unlimited_zooms or max_tiles >= 2):
        order = np.argsort(pts[:, 0])
        sorted_pts = pts[order]
        cum_max_x2 = np.maximum.accumulate(sorted_pts[:, 2])
        gaps = sorted_pts[1:, 0] - cum_max_x2[:-1]
        gap_idx = int(np.argmax(gaps))
        if gaps[gap_idx] >= 0.22 * width:
            clusters = [sorted_pts[: gap_idx + 1], sorted_pts[gap_idx + 1 :]]

    eff_max = max(MIN_ZOOM_TILES, max_tiles)
    budgets: list[int | None]
    min_per_cluster: list[int]
    if unlimited_zooms:
        budgets = [None for _ in clusters]
        min_per_cluster = [MIN_ZOOM_TILES] if len(clusters) == 1 else [2, 2]
    elif len(clusters) == 2:
        left_b = max(1, min(eff_max - 1, int(round(eff_max * len(clusters[0]) / len(pts)))))
        right_b = eff_max - left_b
        budgets = [left_b, right_b]
        min_left = min(left_b, max(1, MIN_ZOOM_TILES - right_b))
        min_per_cluster = [min_left, min(right_b, max(1, MIN_ZOOM_TILES - min_left))]
    else:
        budgets = [eff_max]
        min_per_cluster = [MIN_ZOOM_TILES]

    min_roi = min(64, width, height)
    windows: list[TileWindow] = []
    for c_pts, budget, c_min in zip(clusters, budgets, min_per_cluster):
        rx1 = max(0, int(round(float(np.min(c_pts[:, 0])) - 0.08 * width)))
        ry1 = max(0, int(round(float(np.min(c_pts[:, 1])) - 0.10 * height)))
        rx2 = min(width, int(round(float(np.max(c_pts[:, 2])) + 0.08 * width)))
        ry2 = min(height, int(round(float(np.max(c_pts[:, 3])) + 0.10 * height)))
        if rx2 - rx1 < min_roi:
            cx = 0.5 * (rx1 + rx2)
            rx1 = max(0, min(width - min_roi, int(round(cx - 0.5 * min_roi))))
            rx2 = min(width, rx1 + min_roi)
        if ry2 - ry1 < min_roi:
            cy = 0.5 * (ry1 + ry2)
            ry1 = max(0, min(height - min_roi, int(round(cy - 0.5 * min_roi))))
            ry2 = min(height, ry1 + min_roi)
        roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)

        if budget is None:
            cols, rows = _native_grid(roi_w, roi_h, imgsz)
            if cols * rows < c_min:
                cols, rows = _best_grid_for_budget(roi_w, roi_h, imgsz, c_min, min_tiles=c_min)
        else:
            cols, rows = _best_grid_for_budget(roi_w, roi_h, imgsz, budget, min_tiles=c_min)
        sub_wins = compute_tile_windows(roi_w, roi_h, cols=cols, rows=rows, overlap=TILE_OVERLAP, include_overview=False)
        windows.extend(
            TileWindow(rx1 + sw.x1, ry1 + sw.y1, min(width, rx1 + sw.x2), min(height, ry1 + sw.y2), is_overview=False)
            for sw in sub_wins
        )
    return windows


def infer_frame_guided_roi(
    client: BoardTileClient | SimulatedTileClient,
    frame_bgr: np.ndarray,
    imgsz: int,
    cfg: InferConfig,
    source_label: str = "Webcam",
) -> dict:
    """Run overview + proportional guided-ROI zoom passes via batched local simulation or raw USB tiles."""
    t_start = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    pre_ms = inf_ms = dec_ms = 0.0  # Accumulated timings across all passes.
    tiles_meta: list[list[int]] = []

    def detect_windows(wins: list[TileWindow], conf_thr: float) -> list[tuple[np.ndarray, np.ndarray]]:
        nonlocal pre_ms, inf_ms, dec_ms
        if not wins:
            return []
        for win in wins:
            tiles_meta.append([win.x1, win.y1, win.x2, win.y2, 1 if win.is_overview else 0])

        if isinstance(client, SimulatedTileClient):
            t_pre = time.perf_counter()
            tiles_bgr: list[np.ndarray] = []
            geom: list[tuple[TileWindow, float, int, int]] = []
            for win in wins:
                crop = frame_bgr[win.y1 : win.y2, win.x1 : win.x2]
                lb_bgr, scale, pad_x, pad_y = letterbox_bgr(crop, target_size=imgsz)
                tiles_bgr.append(lb_bgr)
                geom.append((win, scale, pad_x, pad_y))
            pre_ms += (time.perf_counter() - t_pre) * 1000.0

            raw_boxes_list, raw_scores_list, batch_inf_ms = client.run_tiles_bgr(
                tiles_bgr, conf=conf_thr, iou=cfg.iou, max_det=MAX_DETECTIONS
            )
            inf_ms += batch_inf_ms

            t_dec = time.perf_counter()
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for (win, scale, pad_x, pad_y), raw_boxes, raw_scores in zip(geom, raw_boxes_list, raw_scores_list):
                if len(raw_scores) == 0:
                    out.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
                    continue
                mapped = unletterbox_xyxy(
                    raw_boxes, scale, pad_x, pad_y, win.x2 - win.x1, win.y2 - win.y1, win.x1, win.y1
                )
                scores = raw_scores
                if not win.is_overview:
                    cls_zeros = np.zeros((len(scores),), dtype=np.int32)
                    mapped, scores, _ = filter_internal_seam_fragments(mapped, scores, cls_zeros, win, w, h)
                out.append((mapped, scores))
            dec_ms += (time.perf_counter() - t_dec) * 1000.0
            return out

        out = []
        for win in wins:
            crop = frame_bgr[win.y1 : win.y2, win.x1 : win.x2]
            lb_bgr, scale, pad_x, pad_y = letterbox_bgr(crop, target_size=imgsz)
            lb_rgb = cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)
            res = client.run_tile(lb_rgb, conf=conf_thr, iou=cfg.iou, mode=cfg.runtime_mode)
            pre_ms += float(res.get("pre_ms", 0.0))
            inf_ms += float(res.get("inf_ms", 0.0))
            dec_ms += float(res.get("dec_ms", 0.0))

            raw_boxes = res.get("boxes", [])
            if not raw_boxes:
                out.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
                continue
            arr = np.asarray(raw_boxes, dtype=np.float32)
            mapped = unletterbox_xyxy(arr[:, :4], scale, pad_x, pad_y, win.x2 - win.x1, win.y2 - win.y1, win.x1, win.y1)
            scores = arr[:, 4]
            if not win.is_overview:
                cls_zeros = np.zeros((len(scores),), dtype=np.int32)
                mapped, scores, _ = filter_internal_seam_fragments(mapped, scores, cls_zeros, win, w, h)
            out.append((mapped, scores))
        return out

    overview = TileWindow(0, 0, w, h, is_overview=True)
    ov_boxes, ov_scores = detect_windows([overview], min(cfg.conf, cfg.trigger_conf))[0]
    zooms = plan_zoom_windows(ov_boxes, ov_scores, w, h, imgsz, cfg.max_tiles, cfg.unlimited_zooms)

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    if len(ov_scores) > 0:
        keep = ov_scores >= cfg.conf
        if np.any(keep):
            all_boxes.append(ov_boxes[keep])
            all_scores.append(ov_scores[keep])

    for z_boxes, z_scores in detect_windows(zooms, cfg.conf):
        if len(z_scores) > 0:
            all_boxes.append(z_boxes)
            all_scores.append(z_scores)

    t_merge = time.perf_counter()
    final_boxes: list[list[float]] = []
    if all_boxes:
        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_cls = np.zeros((len(cat_scores),), dtype=np.int32)
        kept = merge_boxes_nms_ios(
            cat_boxes, cat_scores, cat_cls, iou_thresh=cfg.iou, ios_thresh=MERGE_IOS_THR, max_det=MAX_DETECTIONS
        )
        for idx in kept.tolist():
            x1, y1, x2, y2 = cat_boxes[idx].tolist()
            final_boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(float(cat_scores[idx]), 4)])
    if isinstance(client, SimulatedTileClient):
        dec_ms += (time.perf_counter() - t_merge) * 1000.0

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    timings = {"pre_ms": pre_ms, "inf_ms": inf_ms, "dec_ms": dec_ms}
    meta = build_meta(source_label, w, h, tiles_meta, final_boxes, timings, wall_ms, cfg)
    if isinstance(client, SimulatedTileClient):
        meta |= {"simulated": True, "device": client.device_name, "model": client.model_path.name}
    return meta


def info_lines(meta: dict) -> str:
    """Return the two lines of result details shown above the image."""
    passes_str = f"{meta['passes']} (unlimited)" if meta.get("unlimited_zooms") else f"{meta['passes']}/{meta['max_tiles'] + 1}"
    if meta.get("simulated"):
        fps = 1000.0 / max(1e-3, meta["total_ms"])
        sim_tag = f"Sim ({meta.get('device', 'PC')}, {meta.get('model', 'model')})"
        return (
            f"Heads: {len(meta['boxes'])}  |  {meta['width']}x{meta['height']}  |  "
            f"Passes: {passes_str}  |  Conf: {meta['conf']:.3f}  |  {sim_tag}\n"
            f"Total: {meta['total_ms']:.1f} ms ({fps:.1f} FPS)  =  "
            f"tile/prep {meta['pre_ms']:.1f} ms, model {meta['inf_ms']:.1f} ms, merge {meta['dec_ms']:.1f} ms"
        )

    jpeg_part = size_part = ""
    retry_part = f"  |  Retries: {meta['retries']}" if meta.get("retries") else ""
    if "jpeg_bytes" in meta:
        jpeg_part = f"JPEG {meta['jpeg_dec_ms']:.0f} ms, "
        size_part = f" sent as a {meta['jpeg_bytes'] / 1024:.0f} KB JPEG"
        if meta["decoded_size"] != [meta["width"], meta["height"]]:
            size_part += f", shrunk to {meta['decoded_size'][0]}x{meta['decoded_size'][1]}"
    return (
        f"Heads: {len(meta['boxes'])}  |  {meta['width']}x{meta['height']}{size_part}  |  "
        f"Passes: {passes_str}  |  Conf: {meta['conf']:.3f}{retry_part}\n"
        f"Total: {meta['total_ms'] / 1000:.2f} s  =  board {meta['esp_ms'] / 1000:.2f} s "
        f"({jpeg_part}input {meta['pre_ms']:.0f} ms, model {meta['inf_ms'] / 1000:.2f} s, "
        f"boxes {meta['dec_ms']:.0f} ms)  +  USB and PC {meta['usb_ms'] / 1000:.2f} s"
    )


def pixel_font(size: int, bold: bool = False) -> QFont:
    """Return the application font at a fixed pixel size."""
    font = QFont()
    font.setPixelSize(size)
    font.setBold(bold)
    return font


def scale_to_qimage(img_bgr: np.ndarray, width: int, height: int) -> QImage:
    """Resize a BGR image with OpenCV (much faster than Qt's smooth scaling) and wrap it in a QImage."""
    h, w = img_bgr.shape[:2]
    if (w, h) != (width, height):
        interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (width, height), interpolation=interp)
    img_bgr = np.ascontiguousarray(img_bgr)
    return QImage(img_bgr.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()


def draw_detections(p: QPainter, view: QRect, meta: dict, show_tiles: bool) -> None:
    """Draw tiles, boxes and scores over the image shown in `view`. Lines and text keep a fixed size."""
    sx, sy = view.width() / meta["width"], view.height() / meta["height"]  # Image pixels -> view pixels.

    def to_view(x1: float, y1: float, x2: float, y2: float) -> QRect:
        left, top = view.x() + round(x1 * sx), view.y() + round(y1 * sy)
        return QRect(left, top, max(1, round((x2 - x1) * sx)), max(1, round((y2 - y1) * sy)))

    p.save()
    p.setClipRect(view)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if show_tiles:
        p.setPen(QPen(QColor("#28beff"), 2))
        for x1, y1, x2, y2, is_overview in meta["tiles"]:
            if not is_overview:
                p.drawRect(to_view(x1, y1, x2, y2))

    font = pixel_font(11)
    metrics = QFontMetrics(font)
    p.setFont(font)
    for x1, y1, x2, y2, score in meta["boxes"]:
        box = to_view(x1, y1, x2, y2)
        p.setPen(QPen(QColor("#5aeb28"), 2))
        p.drawRect(box)
        text = f"{score:.2f}"
        label = QRect(0, 0, metrics.horizontalAdvance(text) + 6, metrics.height())
        label.moveBottomLeft(QPoint(box.left(), max(view.top() + label.height(), box.top()) - 1))
        p.fillRect(label, QColor("#147828"))
        p.setPen(QColor("white"))
        p.drawText(label, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()


def render_snapshot(frame_bgr: np.ndarray, meta: dict, show_tiles: bool) -> QImage:
    """Draw the result for saving, with the details in a bar above the image instead of over it."""
    h, w = frame_bgr.shape[:2]
    scale = max(1.0, SNAPSHOT_MIN_SIDE / max(w, h))
    view_w, view_h = max(1, round(w * scale)), max(1, round(h * scale))
    full_w = max(SNAPSHOT_MIN_SIDE, view_w)  # Keeps the details readable above narrow images.
    view = QRect((full_w - view_w) // 2, INFO_BAR_H, view_w, view_h)

    out = QImage(full_w, INFO_BAR_H + view_h, QImage.Format.Format_RGB888)
    out.fill(QColor(WINDOW_BG))
    p = QPainter(out)
    p.drawImage(view.topLeft(), scale_to_qimage(frame_bgr, view_w, view_h))
    draw_detections(p, view, meta, show_tiles)
    p.setFont(pixel_font(14))
    p.setPen(QColor(TEXT))
    p.drawText(QRect(10, 0, full_w - 20, INFO_BAR_H), Qt.AlignmentFlag.AlignVCenter, info_lines(meta))
    p.end()
    return out


def save_snapshot(save_dir: Path, annotated: QImage, raw_bgr: np.ndarray, meta: dict) -> Path:
    """Save annotated PNG, raw JPG, and JSON metadata with a shared timestamp stem."""
    save_dir.mkdir(parents=True, exist_ok=True)
    prefix = "sim_infer" if meta.get("simulated") else "esp32_infer"
    stem = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")
    png_path = save_dir / f"{stem}_boxes.png"
    if not annotated.save(str(png_path)):
        raise OSError(f"Could not write {png_path}")
    cv2.imwrite(str(save_dir / f"{stem}_raw.jpg"), raw_bgr)
    (save_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return png_path


VIDIOC_QUERYCAP = 0x80685600  # Linux V4L2 ioctl to read card name, bus_info and capabilities.
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
CAMERA_SCAN_MS = 1500  # Poll interval for hot-plugged or disconnected webcams.
BUILTIN_CAMERA_HINTS = ("integrated", "built-in", "internal", "facetime")


@dataclass(frozen=True)
class CameraDevice:
    """One capture-capable local webcam detected via V4L2."""

    device: str
    name: str
    bus: str
    external: bool

    @property
    def label(self) -> str:
        """Short display label for the camera selector and window headers."""
        return f"{self.name} ({Path(self.device).name})"


def _is_external_v4l2(sys_node: Path, name: str) -> bool:
    """Return True for removable/external USB webcams and False for built-in laptop cameras."""
    dev_link = sys_node / "device"
    if dev_link.exists():
        resolved = dev_link.resolve()
        for parent in (resolved, *resolved.parents):
            rem = parent / "removable"
            if rem.exists():
                try:
                    val = rem.read_text(encoding="utf-8", errors="ignore").strip().lower()
                except OSError:
                    break
                if val == "removable":
                    return True
                if val == "fixed":
                    return False
                break
    lower = name.lower()
    return not any(hint in lower for hint in BUILTIN_CAMERA_HINTS)


def list_webcams() -> list[CameraDevice]:
    """List capture-capable Linux V4L2 webcams, deduplicating secondary IR/metadata nodes per USB bus."""
    v4l_root = Path("/sys/class/video4linux")
    if fcntl is None or not v4l_root.is_dir():
        return []

    nodes = sorted(
        (p for p in v4l_root.glob("video*") if p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    cameras: list[CameraDevice] = []
    seen_buses: set[str] = set()
    for node in nodes:
        dev = f"/dev/{node.name}"
        try:
            fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            buf = bytearray(104)
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
            card = buf[16:48].split(b"\0", 1)[0].decode("utf-8", errors="ignore").strip()
            bus = buf[48:80].split(b"\0", 1)[0].decode("utf-8", errors="ignore").strip()
            caps, dev_caps = struct.unpack_from("<II", buf, 84)
        except OSError:
            continue
        finally:
            os.close(fd)

        eff_caps = dev_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
        if not (eff_caps & V4L2_CAP_VIDEO_CAPTURE):
            continue
        if bus and bus in seen_buses:
            continue  # Skip secondary capture nodes (e.g. IR camera) on the same physical webcam.
        if bus:
            seen_buses.add(bus)
        name = card or node.name
        cameras.append(CameraDevice(device=dev, name=name, bus=bus, external=_is_external_v4l2(node, name)))
    return cameras


def normalize_camera_arg(camera: str) -> str:
    """Convert a numeric camera index like '0' to '/dev/video0' on Linux when V4L2 sysfs is present."""
    if camera.isdigit() and Path("/sys/class/video4linux").is_dir():
        return f"/dev/video{camera}"
    return camera


def pick_preferred_camera(cameras: list[CameraDevice]) -> CameraDevice | None:
    """Prefer the most recently added external webcam, falling back to the first available camera."""
    if not cameras:
        return None
    externals = [c for c in cameras if c.external]
    return externals[-1] if externals else cameras[0]


def open_webcam(camera: str, width: int, height: int) -> cv2.VideoCapture | None:
    """Open local webcam by index or device path and request the target resolution."""
    if camera.isdigit():
        src: int | str = int(camera)
    elif camera.startswith("/dev/video") and camera[10:].isdigit():
        if not Path(camera).exists():
            return None
        src = int(camera[10:])  # Integer index avoids V4L2/FFmpeg fallback warnings if unplugged mid-open.
    else:
        src = camera
    cap: cv2.VideoCapture | None = None
    if hasattr(cv2, "CAP_V4L2") and Path("/sys/class/video4linux").is_dir():
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class WebcamReader:
    """Reads the webcam on its own thread, because each read blocks until the next frame arrives."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.frame: np.ndarray | None = None  # Newest frame; replaced, never modified, so sharing it is safe.
        self.disconnected = False  # True after sustained read failures (e.g. unplugged USB webcam).
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        fail_count = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.frame = frame
                fail_count = 0
            else:
                fail_count += 1
                if fail_count >= 30:
                    self.disconnected = True
                self._stop.wait(0.05)
        self.cap.release()  # Released here so it never happens during a read.

    def close(self) -> None:
        """Stop reading and release the webcam."""
        self._stop.set()
        self._thread.join(timeout=2.0)


class ImageCanvas(QWidget):
    """Shows an image scaled to fit, with detections drawn on top at a fixed size."""

    def __init__(self, placeholder: str) -> None:
        super().__init__()
        self._placeholder = placeholder
        self._frame: np.ndarray | None = None
        self._meta: dict | None = None
        self._show_tiles = True
        self._scaled: QImage | None = None  # `_frame` at its on-screen size; None after the image changes.
        self._drop_active = False
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_drop_highlight(self, active: bool) -> None:
        """Toggle the border highlight while an image is dragged over the window."""
        self._drop_active = active
        self.update()

    def set_image(self, img_bgr: np.ndarray, meta: dict | None = None) -> None:
        """Show a BGR image and, optionally, its detections."""
        self._frame, self._meta, self._scaled = img_bgr, meta, None
        self.update()

    def clear(self, placeholder: str | None = None) -> None:
        """Clear the displayed image and optionally update the placeholder text."""
        self._frame, self._meta, self._scaled = None, None, None
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def set_show_tiles(self, show: bool) -> None:
        """Show or hide the zoom tile outlines."""
        self._show_tiles = show
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#dbeafe" if self._drop_active else "#e4e8ee"))
        if self._frame is None:
            p.setFont(pixel_font(14))
            p.setPen(QColor(TEXT))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            p.drawText(self.rect().adjusted(16, 16, -16, -16), flags, self._placeholder)
        else:
            h, w = self._frame.shape[:2]
            scale = min(self.width() / w, self.height() / h)
            view = QRect(0, 0, max(1, round(w * scale)), max(1, round(h * scale)))
            view.moveCenter(self.rect().center())
            dpr = self.devicePixelRatioF()
            pixels = (max(1, round(view.width() * dpr)), max(1, round(view.height() * dpr)))
            if self._scaled is None or (self._scaled.width(), self._scaled.height()) != pixels:
                self._scaled = scale_to_qimage(self._frame, *pixels)
            p.drawImage(view, self._scaled)
            if self._meta is not None:
                draw_detections(p, view, self._meta, self._show_tiles)
        if self._drop_active:
            p.setPen(QPen(QColor(INFO_COLOR), 3, Qt.PenStyle.DashLine))
        else:
            p.setPen(QPen(QColor("#b6c0cc"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.rect().adjusted(1, 1, -2, -2))


def light_palette() -> QPalette:
    """Return a full light palette, so no text color comes from a dark desktop theme."""
    role, group = QPalette.ColorRole, QPalette.ColorGroup
    pal = QPalette(QColor("#e7ebf0"), QColor(WINDOW_BG))  # Button and window; Qt derives the border shades.
    colors = {
        role.WindowText: TEXT, role.Text: TEXT, role.ButtonText: TEXT, role.ToolTipText: TEXT,
        role.Base: "#ffffff", role.AlternateBase: "#eef1f5", role.ToolTipBase: "#ffffff",
        role.PlaceholderText: "#5b6673", role.Highlight: INFO_COLOR, role.HighlightedText: "#ffffff",
    }
    for color_role, color in colors.items():
        pal.setColor(color_role, QColor(color))
    for color_role in (role.WindowText, role.Text, role.ButtonText):
        pal.setColor(group.Disabled, color_role, QColor("#5b6673"))
    return pal


class InferSignals(QObject):
    """Qt signals bridging the background inference thread to the GUI thread."""

    done = pyqtSignal(object, dict, bool)
    loaded = pyqtSignal(str, bool)
    failed = pyqtSignal(str, bool)


class ViewerWindow(QMainWindow):
    """Main side-by-side window: live webcam + drop zone on left, detection result on right."""

    def __init__(
        self,
        client: BoardTileClient | SimulatedTileClient,
        imgsz: int,
        cfg: InferConfig,
        cap: cv2.VideoCapture | None,
        save_dir: Path,
        max_jpeg_bytes: int,
        max_frame_pixels: int,
        board_proportional_zoom: bool = False,
        live_default: bool = False,
        camera_device: str | None = None,
        known_cameras: list[CameraDevice] | None = None,
        cam_width: int = 1280,
        cam_height: int = 720,
        no_camera: bool = False,
    ) -> None:
        super().__init__()
        self.client, self.imgsz, self.cfg = client, imgsz, cfg
        self.is_simulated = bool(getattr(client, "is_simulated", False))
        self.backend_label = str(getattr(client, "backend_label", "ESP32-S3"))
        self.webcam = WebcamReader(cap) if cap is not None else None
        self.current_camera = camera_device if cap is not None else None
        self.known_cameras: list[CameraDevice] = list(known_cameras or [])
        self.cam_width, self.cam_height = cam_width, cam_height
        self.no_camera = no_camera
        self._pending_camera: str | None = None  # Deferred hot-plug device if udev is still initializing it.
        self._live_default = bool(live_default)
        self.save_dir, self.max_jpeg_bytes = save_dir, max_jpeg_bytes  # 0 bytes means send raw tiles.
        self.max_frame_pixels = max_frame_pixels  # Larger images are shrunk before they are sent as JPEG.
        self.board_proportional_zoom = board_proportional_zoom
        self.live_mode = bool(live_default and self.webcam is not None)
        self.busy = False
        self._closing = False
        self.latest_frame: np.ndarray | None = None  # The webcam frame currently on screen.
        self._last_inferred_frame: np.ndarray | None = None
        self._pending_job: tuple[Callable[[], np.ndarray], str] | None = None
        self._live_fps = 0.0
        self._last_live_done_t: float | None = None
        self.result_frame: np.ndarray | None = None
        self.result_meta: dict | None = None
        self._status_color: str | None = None
        self.seq = 0

        self.signals = InferSignals()
        self.signals.done.connect(self._on_infer_done)
        self.signals.failed.connect(self._on_infer_failed)
        self.signals.loaded.connect(self._on_infer_loaded)

        self._work_queue: queue.Queue[tuple[Callable[[], np.ndarray], str, InferConfig, bool] | None] = queue.Queue()
        self._worker_thread = threading.Thread(target=self._infer_worker_loop, daemon=True)
        self._worker_thread.start()

        title_prefix = f"Head Detector [{self.backend_label}]" if self.is_simulated else "ESP32-S3 Head Detector"
        self.setWindowTitle(f"{title_prefix} — Webcam (720p) & Drag-and-Drop")
        self.resize(1520, 760)
        self.setAcceptDrops(True)

        self._build_ui()
        self._refresh_camera_combo()
        self._update_camera_header()
        self._bind_shortcuts()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_webcam)
        if self.webcam is not None:
            self.timer.start(16)

        self.cam_scan_timer = QTimer(self)
        self.cam_scan_timer.timeout.connect(self._scan_webcams)
        if not self.no_camera:
            self.cam_scan_timer.start(CAMERA_SCAN_MS)

    def _build_ui(self) -> None:
        """Assemble the side-by-side panels and bottom control bar."""
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Panel headers + canvases inside a horizontal splitter.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_box, left_hdr = self._make_panel(
            "Live Webcam (720p) — Press L for Live, S to Infer  |  or Drag & Drop Any Image",
            "Webcam unavailable.\n\nDrag & drop an image anywhere here\nor click 'Open Image...' below."
            if self.webcam is None
            else "Starting webcam...",
        )
        right_placeholder = (
            "Starting real-time detection...\n\nDrop an image anytime to pause live mode\nand inspect a still photo."
            if self.live_mode
            else "No inference yet.\n\nPress L for live webcam, S for a single frame,\nor drag & drop an image onto this window."
        )
        right_box, right_hdr = self._make_panel(f"{self.backend_label} Detection Result", right_placeholder)
        self.left_canvas: ImageCanvas = left_box.findChild(ImageCanvas)  # type: ignore[assignment]
        self.right_canvas: ImageCanvas = right_box.findChild(ImageCanvas)  # type: ignore[assignment]
        self.left_title, self.right_title = left_hdr, right_hdr
        self.right_canvas.set_show_tiles(self.cfg.show_tiles)
        self.info_lbl = QLabel("\n")  # Two lines from the start, so the image does not move on the first result.
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setFont(pixel_font(13))
        self.info_lbl.setContentsMargins(4, 0, 4, 0)
        right_box.layout().insertWidget(1, self.info_lbl)
        splitter.addWidget(left_box)
        splitter.addWidget(right_box)
        splitter.setSizes([740, 740])
        layout.addWidget(splitter, stretch=1)

        # Controls bar.
        bar = QFrame()
        bar.setFrameShape(QFrame.Shape.StyledPanel)
        ctrl = QHBoxLayout(bar)
        ctrl.setContentsMargins(10, 6, 10, 6)
        ctrl.setSpacing(10)

        self.chk_live = QCheckBox("Live (L)")
        self.chk_live.setChecked(self.live_mode)
        self.chk_live.setEnabled(self.webcam is not None)
        self.chk_live.toggled.connect(self._on_live_toggled)
        ctrl.addWidget(self.chk_live)

        self.cmb_camera = QComboBox()
        self.cmb_camera.setMinimumWidth(180)
        self.cmb_camera.setToolTip("Detected webcams (new webcams are selected automatically)")
        self.cmb_camera.currentIndexChanged.connect(self._on_camera_selected)
        if not self.no_camera:
            ctrl.addWidget(QLabel("Camera:"))
            ctrl.addWidget(self.cmb_camera)

        self.btn_infer = QPushButton("Infer Webcam (S)")
        self.btn_infer.setEnabled(self.webcam is not None)
        self.btn_infer.clicked.connect(self.infer_webcam)
        ctrl.addWidget(self.btn_infer)

        self.btn_open = QPushButton("Open Image...")
        self.btn_open.clicked.connect(self.open_image_dialog)
        ctrl.addWidget(self.btn_open)

        self.chk_tiles = QCheckBox("Show Tiles (T)")
        self.chk_tiles.setChecked(self.cfg.show_tiles)
        self.chk_tiles.toggled.connect(self._on_tiles_toggled)
        ctrl.addWidget(self.chk_tiles)

        ctrl.addWidget(QLabel("Conf:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.10, 0.90)
        self.spin_conf.setSingleStep(0.025)
        self.spin_conf.setDecimals(3)
        self.spin_conf.setValue(self.cfg.conf)
        self.spin_conf.valueChanged.connect(lambda v: setattr(self.cfg, "conf", round(float(v), 3)))
        ctrl.addWidget(self.spin_conf)

        ctrl.addWidget(QLabel("Max Tiles:"))
        self.spin_tiles = QSpinBox()
        self.spin_tiles.setRange(MIN_ZOOM_TILES, MAX_ZOOM_TILES)
        self.spin_tiles.setValue(max(MIN_ZOOM_TILES, min(MAX_ZOOM_TILES, self.cfg.max_tiles)))
        self.spin_tiles.setEnabled(not self.cfg.unlimited_zooms)
        self.spin_tiles.valueChanged.connect(lambda v: setattr(self.cfg, "max_tiles", int(v)))
        ctrl.addWidget(self.spin_tiles)

        self.chk_unlimited = QCheckBox("Unlimited zooms")
        self.chk_unlimited.setChecked(self.cfg.unlimited_zooms)
        self.chk_unlimited.toggled.connect(self._on_unlimited_toggled)
        ctrl.addWidget(self.chk_unlimited)

        self.btn_save = QPushButton("Save Result (W)")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_last_result)
        ctrl.addWidget(self.btn_save)

        ctrl.addStretch(1)
        self.status_lbl = QLabel()
        if self.live_mode:
            self._set_status(f"{self.backend_label}: waiting for webcam frame...", INFO_COLOR)
        else:
            self._set_status(f"{self.backend_label}: ready — press L for live, S for frame, or drop an image")
        ctrl.addWidget(self.status_lbl)

        layout.addWidget(bar)
        self.setCentralWidget(root)

    def _make_panel(self, title: str, placeholder: str) -> tuple[QWidget, QLabel]:
        """Build one titled image panel."""
        box = QWidget()
        vbox = QVBoxLayout(box)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(4)
        hdr = QLabel(title)
        hdr.setFont(pixel_font(13, bold=True))
        hdr.setContentsMargins(4, 2, 4, 2)
        canvas = ImageCanvas(placeholder)
        vbox.addWidget(hdr)
        vbox.addWidget(canvas, stretch=1)
        return box, hdr

    def _bind_shortcuts(self) -> None:
        """Bind global window keyboard shortcuts matching usb_viewer.py conventions."""
        QShortcut(QKeySequence("L"), self, activated=self._toggle_live_shortcut)
        QShortcut(QKeySequence("S"), self, activated=self.infer_webcam)
        QShortcut(QKeySequence("T"), self, activated=self.chk_tiles.toggle)
        QShortcut(QKeySequence("W"), self, activated=self.save_last_result)
        QShortcut(QKeySequence("+"), self, activated=lambda: self._bump_conf(0.025))
        QShortcut(QKeySequence("="), self, activated=lambda: self._bump_conf(0.025))
        QShortcut(QKeySequence("-"), self, activated=lambda: self._bump_conf(-0.025))
        QShortcut(QKeySequence("Q"), self, activated=self.close)
        QShortcut(QKeySequence("Escape"), self, activated=self.close)

    def _toggle_live_shortcut(self) -> None:
        if self.chk_live.isEnabled():
            self.chk_live.toggle()

    def _set_live_mode(self, enabled: bool) -> None:
        """Update live mode state and keep the checkbox synchronized."""
        target = bool(enabled and self.webcam is not None)
        if self.chk_live.isChecked() != target:
            self.chk_live.setChecked(target)
        else:
            self.live_mode = target

    def _bump_conf(self, delta: float) -> None:
        self.spin_conf.setValue(round(max(0.10, min(0.90, self.cfg.conf + delta)), 3))
        self._set_status(f"Next conf={self.cfg.conf:.3f}", TEXT)

    def _set_status(self, text: str, color: str = OK_COLOR) -> None:
        self.status_lbl.setText(text)
        if color != self._status_color:
            self._status_color = color
            self.status_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _camera_name(self, device: str | None) -> str:
        """Return a friendly display name for a camera device path."""
        if not device:
            return "Unavailable"
        for cam in self.known_cameras:
            if cam.device == device:
                return cam.label
        return device

    def _update_camera_header(self) -> None:
        """Update the left panel title with the active camera name and resolution."""
        if self.webcam is None:
            self.left_title.setText("Live Webcam — Press L for Live, S to Infer  |  or Drag & Drop Any Image")
            return
        act_w = int(self.webcam.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        act_h = int(self.webcam.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        res_str = f"{act_w}x{act_h}" if act_w > 0 and act_h > 0 else f"{self.cam_width}x{self.cam_height}"
        self.left_title.setText(
            f"Live Webcam — {self._camera_name(self.current_camera)} ({res_str}) — "
            "Press L for Live, S to Infer  |  or Drag & Drop Any Image"
        )

    def _refresh_camera_combo(self) -> None:
        """Rebuild the camera selector dropdown without triggering a camera switch."""
        self.cmb_camera.blockSignals(True)
        self.cmb_camera.clear()
        if not self.known_cameras:
            if self.current_camera:
                self.cmb_camera.addItem(self.current_camera, self.current_camera)
                self.cmb_camera.setEnabled(True)
            else:
                self.cmb_camera.addItem("No webcam detected", None)
                self.cmb_camera.setEnabled(False)
        else:
            for cam in self.known_cameras:
                self.cmb_camera.addItem(cam.label, cam.device)
            self.cmb_camera.setEnabled(True)
            if self.current_camera:
                idx = self.cmb_camera.findData(self.current_camera)
                if idx >= 0:
                    self.cmb_camera.setCurrentIndex(idx)
        self.cmb_camera.blockSignals(False)

    def _on_camera_selected(self, index: int) -> None:
        """Switch to the webcam chosen manually from the dropdown."""
        if self._closing or index < 0:
            return
        device = self.cmb_camera.itemData(index)
        if not device or device == self.current_camera:
            return
        self._pending_camera = None
        self._switch_camera(str(device), reason="Switched to")

    def _detach_camera(self) -> None:
        """Release the current webcam cleanly when no camera is available."""
        self.timer.stop()
        if self.webcam is not None:
            self.webcam.close()
            self.webcam = None
        self.current_camera = None
        self.latest_frame = None
        self._last_inferred_frame = None
        if self.live_mode:
            self._set_live_mode(False)
        self.chk_live.setEnabled(False)
        self.btn_infer.setEnabled(False)
        self.left_canvas.clear("Webcam unavailable.\n\nConnect a webcam, drag & drop an image,\nor click 'Open Image...' below.")
        self._update_camera_header()
        self._refresh_camera_combo()
        self._set_status("Webcam disconnected — waiting for a webcam or dropped image", WARN_COLOR)

    def _switch_camera(self, device: str, reason: str = "Switched to") -> bool:
        """Open a new webcam device and replace the active WebcamReader."""
        was_missing = self.webcam is None
        cap = open_webcam(device, self.cam_width, self.cam_height)
        if cap is None:
            return False
        if self.webcam is not None:
            self.webcam.close()
        self.webcam = WebcamReader(cap)
        self.current_camera = device
        self._pending_camera = None
        self.latest_frame = None
        self._last_inferred_frame = None
        self.left_canvas.clear(f"Starting {self._camera_name(device)}...")
        self.chk_live.setEnabled(True)
        if not self.busy:
            self.btn_infer.setEnabled(True)
        if not self.timer.isActive():
            self.timer.start(16)
        self._update_camera_header()
        self._refresh_camera_combo()
        act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        label = self._camera_name(device)
        print(f"{reason} webcam -> {label} at {act_w}x{act_h} (requested {self.cam_width}x{self.cam_height})")
        if was_missing and self._live_default and not self.live_mode:
            self._set_live_mode(True)
        self._set_status(f"{reason}: {label}", INFO_COLOR)
        return True

    def _scan_webcams(self) -> None:
        """Detect hot-plugged or disconnected webcams and switch automatically."""
        if self._closing or self.no_camera:
            return
        cameras = list_webcams()
        prev_devs = {c.device for c in self.known_cameras}
        cur_devs = {c.device for c in cameras}
        added = [c for c in cameras if c.device not in prev_devs]
        removed = prev_devs - cur_devs

        if [c.device for c in cameras] != [c.device for c in self.known_cameras]:
            self.known_cameras = cameras
            self._refresh_camera_combo()

        if self._pending_camera is not None:
            if self._pending_camera not in cur_devs:
                self._pending_camera = None
            elif self._switch_camera(self._pending_camera, reason="Detected"):
                return

        if added:
            target = pick_preferred_camera(added)
            if target is not None and target.device != self.current_camera:
                if not self._switch_camera(target.device, reason="Detected"):
                    self._pending_camera = target.device
                return

        current_lost = (
            self.current_camera in removed
            or self.webcam is None
            or self.webcam.disconnected
        )
        if current_lost:
            fallback = pick_preferred_camera(cameras)
            if fallback is not None:
                if fallback.device != self.current_camera or self.webcam is None or self.webcam.disconnected:
                    reason = "Detected" if self.webcam is None else "Switched to"
                    if not self._switch_camera(fallback.device, reason=reason):
                        self._pending_camera = fallback.device
            elif self.webcam is not None:
                self._detach_camera()

    def _poll_webcam(self) -> None:
        """Show the newest webcam frame and kick off live inference when enabled."""
        frame = self.webcam.frame if self.webcam is not None else None
        if frame is not None and frame is not self.latest_frame:
            self.latest_frame = frame
            self.left_canvas.set_image(frame)
        self._maybe_infer_live()

    def _maybe_infer_live(self) -> None:
        """Start the next live webcam inference if live mode is on and a fresh frame is ready."""
        if self._closing or not self.live_mode or self.busy:
            return
        frame = self.latest_frame
        if frame is None or frame is self._last_inferred_frame:
            return
        self._last_inferred_frame = frame
        self._start_infer(lambda f=frame: f, "Webcam", is_live=True)

    def _on_infer_loaded(self, name: str, is_live: bool) -> None:
        if not self._closing and not is_live:
            self._set_status(f"Inferring {name} on {self.backend_label}...", INFO_COLOR)

    def _infer_worker_loop(self) -> None:
        """Run all inference jobs on one persistent thread so CUDA/PyTorch/Qt per-thread state never leaks."""
        while True:
            job = self._work_queue.get()
            if job is None or self._closing:
                return
            load_frame, source_label, job_cfg, is_live = job
            try:
                frame = load_frame()
                if self._closing:
                    return
                self.signals.loaded.emit(source_label, is_live)
                retries_before = self.client.retries
                use_jpeg = (
                    isinstance(self.client, BoardTileClient)
                    and self.max_jpeg_bytes > 0
                    and (self.board_proportional_zoom or (not job_cfg.unlimited_zooms and job_cfg.max_tiles == 0))
                )
                if use_jpeg:
                    meta = infer_frame_jpeg(
                        self.client, frame, job_cfg, self.max_jpeg_bytes, self.max_frame_pixels, source_label
                    )
                else:
                    meta = infer_frame_guided_roi(self.client, frame, self.imgsz, job_cfg, source_label)
                meta["retries"] = self.client.retries - retries_before
                if not self._closing:
                    self.signals.done.emit(frame, meta, is_live)
            except Exception as exc:
                if not self._closing:
                    self.signals.failed.emit(str(exc), is_live)

    def _start_infer(self, load_frame: Callable[[], np.ndarray], source_label: str, is_live: bool = False) -> None:
        """Queue a frame for inference on the persistent background worker thread."""
        if self._closing:
            return
        if self.busy:
            if not is_live:
                self._pending_job = (load_frame, source_label)
                self._set_status(f"Queued {source_label} (finishing current frame)...", INFO_COLOR)
            return
        self.busy = True
        if not is_live:
            self.btn_infer.setEnabled(False)
            self.btn_open.setEnabled(False)
            self._set_status(f"Loading {source_label}...", INFO_COLOR)
        job_cfg = replace(self.cfg)  # A copy, so changing the controls does not affect a running job.
        self._work_queue.put((load_frame, source_label, job_cfg, is_live))

    def infer_webcam(self) -> None:
        """Pause live mode (if active) and run a single inference on the current webcam frame."""
        frame = self.latest_frame
        if frame is None:
            self._set_status("No webcam frame available — drop an image instead", WARN_COLOR)
            return
        if self.live_mode:
            self._set_live_mode(False)
        self._start_infer(lambda f=frame: f, "Webcam", is_live=False)

    def infer_image_path(self, path: Path) -> None:
        """Pause live mode (if active) and run inference on an image file."""
        if self.live_mode:
            self._set_live_mode(False)

        def load() -> np.ndarray:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read image: {path.name}")
            return img

        self._start_infer(load, path.name, is_live=False)

    def open_image_dialog(self) -> None:
        """Open a file chooser to pick an image for inference."""
        fname, _ = QFileDialog.getOpenFileName(
            self,
            f"Select Image for {self.backend_label} Inference",
            str(PROJECT_ROOT),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
        )
        if fname:
            self.infer_image_path(Path(fname))

    def _on_infer_done(self, frame_bgr: np.ndarray, meta: dict, is_live: bool) -> None:
        """Render the finished detection result on the right panel and schedule the next live frame."""
        if self._closing:
            return
        self.busy = False
        self.btn_infer.setEnabled(self.webcam is not None)
        self.btn_open.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.result_frame = frame_bgr
        self.result_meta = meta
        self.seq += 1

        self.right_canvas.set_image(frame_bgr, meta)
        self.info_lbl.setText(info_lines(meta))

        n_heads = len(meta["boxes"])
        if is_live:
            now = time.perf_counter()
            if self._last_live_done_t is not None:
                inst_fps = 1.0 / max(1e-3, now - self._last_live_done_t)
                self._live_fps = inst_fps if self._live_fps == 0.0 else (0.75 * self._live_fps + 0.25 * inst_fps)
            self._last_live_done_t = now
            fps_disp = self._live_fps if self._live_fps > 0.0 else (1000.0 / max(1e-3, meta["total_ms"]))
            self.right_title.setText(
                f"{self.backend_label} Live — {n_heads} heads ({meta['total_ms']:.0f} ms, {fps_disp:.1f} FPS)"
            )
            self._set_status(f"Live [{self.backend_label}]: {n_heads} heads @ {fps_disp:.1f} FPS")
        elif meta.get("simulated"):
            fps = 1000.0 / max(1e-3, meta["total_ms"])
            self.right_title.setText(
                f"{self.backend_label} Result #{self.seq} — {meta['source']} ({n_heads} heads, {meta['total_ms']:.1f} ms)"
            )
            self._set_status(f"Done [{self.backend_label}]: {n_heads} heads in {meta['total_ms']:.1f} ms ({fps:.1f} FPS)")
            print(
                f"#{self.seq} [{self.backend_label} | {meta['source']}] heads={n_heads:2d} passes={meta['passes']} "
                f"total={meta['total_ms']:.1f}ms (prep={meta['pre_ms']:.1f}ms model={meta['inf_ms']:.1f}ms merge={meta['dec_ms']:.1f}ms)"
            )
        else:
            self.right_title.setText(
                f"ESP32-S3 Result #{self.seq} — {meta['source']} ({n_heads} heads, {meta['total_ms'] / 1000:.2f}s)"
            )
            self._set_status(
                f"Done: {n_heads} heads in {meta['total_ms'] / 1000:.2f}s (ESP {meta['esp_ms'] / 1000:.2f}s)"
            )
            print(
                f"#{self.seq} [{meta['source']}] heads={n_heads:2d} passes={meta['passes']} "
                f"total={meta['total_ms'] / 1000:.2f}s (esp={meta['esp_ms'] / 1000:.2f}s usb+tile={meta['usb_ms'] / 1000:.2f}s)"
            )

        if self._pending_job is not None:
            load_fn, label = self._pending_job
            self._pending_job = None
            self._start_infer(load_fn, label, is_live=False)
        elif self.live_mode:
            QTimer.singleShot(0, self._maybe_infer_live)

    def _on_infer_failed(self, err: str, is_live: bool) -> None:
        """Handle inference errors without crashing the GUI."""
        if self._closing:
            return
        self.busy = False
        self.btn_infer.setEnabled(self.webcam is not None)
        self.btn_open.setEnabled(True)
        if is_live:
            self._set_live_mode(False)
        self._set_status(f"ERR: {err}", ERR_COLOR)
        print(f"{self.backend_label} inference error: {err}", file=sys.stderr)
        if self._pending_job is not None:
            load_fn, label = self._pending_job
            self._pending_job = None
            self._start_infer(load_fn, label, is_live=False)

    def _on_live_toggled(self, checked: bool) -> None:
        self.live_mode = bool(checked and self.webcam is not None)
        self._last_live_done_t = None
        self._live_fps = 0.0
        if self.live_mode:
            self._last_inferred_frame = None
            self._set_status(f"Live [{self.backend_label}] active", INFO_COLOR)
            self._maybe_infer_live()
        else:
            self._set_status("Live paused — press L to resume, S for frame, or drop an image", TEXT)

    def _on_tiles_toggled(self, checked: bool) -> None:
        self.cfg.show_tiles = bool(checked)
        self.right_canvas.set_show_tiles(self.cfg.show_tiles)

    def _on_unlimited_toggled(self, checked: bool) -> None:
        self.cfg.unlimited_zooms = bool(checked)
        self.spin_tiles.setEnabled(not checked)

    def save_last_result(self) -> None:
        """Save the latest result PNG, raw JPG, and JSON metadata."""
        if self.result_frame is None or self.result_meta is None:
            return
        annotated = render_snapshot(self.result_frame, self.result_meta, self.cfg.show_tiles)
        try:
            out = save_snapshot(self.save_dir, annotated, self.result_frame, self.result_meta)
        except OSError as exc:
            self._set_status(f"ERR: {exc}", ERR_COLOR)
            return
        self._set_status(f"Saved {out.name}")
        print(f"Saved snapshot -> {out}")

    @staticmethod
    def _first_image_url(event) -> Path | None:
        """Extract the first dropped local image path from a Qt drag/drop event."""
        mime = event.mimeData()
        if not mime or not mime.hasUrls():
            return None
        for url in mime.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    return p
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._first_image_url(event) is not None:
            self.left_canvas.set_drop_highlight(True)
            self.right_canvas.set_drop_highlight(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.left_canvas.set_drop_highlight(False)
        self.right_canvas.set_drop_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.left_canvas.set_drop_highlight(False)
        self.right_canvas.set_drop_highlight(False)
        img_path = self._first_image_url(event)
        if img_path is not None:
            event.acceptProposedAction()
            self.infer_image_path(img_path)
        else:
            event.ignore()

    def closeEvent(self, event) -> None:
        self._closing = True
        self.live_mode = False
        self.timer.stop()
        self.cam_scan_timer.stop()
        self._work_queue.put(None)
        if self.webcam is not None:
            self.webcam.close()
        self._worker_thread.join(timeout=2.0)
        self.client.close()
        super().closeEvent(event)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="720p webcam + drag-and-drop GUI for ESP32-S3 or simulated head detection.")
    p.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32-S3 native USB CDC device.")
    p.add_argument("--simulate", action="store_true", help="Run local model simulation even if an ESP32-S3 board is connected.")
    p.add_argument("--model", type=Path, default=DEFAULT_SIM_MODEL, help="Local .pt model path for simulation fallback.")
    p.add_argument("--device", type=str, default="auto", help="Simulation device: 'auto' (CUDA if available), 'cpu', or '0'.")
    p.add_argument("--live", action="store_true", help="Auto-start continuous live webcam inference on startup.")
    p.add_argument("--no-live", action="store_true", help="Keep simulation on-demand instead of auto-starting live mode.")
    p.add_argument(
        "--camera",
        type=str,
        default="auto",
        help="Webcam: 'auto' (prefers external webcam and auto-switches), index (e.g. 0), or path (e.g. /dev/video0).",
    )
    p.add_argument("--no-camera", action="store_true", help="Start without opening a webcam (drag-and-drop / Open Image only).")
    p.add_argument("--width", type=int, default=1280, help="Requested webcam width (default: 1280).")
    p.add_argument("--height", type=int, default=720, help="Requested webcam height (default: 720).")
    p.add_argument("--thresholds", type=Path, default=None, help="Path to weights/ or thresholds.json.")
    p.add_argument("--conf", type=float, default=None, help="Detection conf (defaults to thresholds.json or board default).")
    p.add_argument("--iou", type=float, default=None, help="NMS IoU (defaults to thresholds.json or board default).")
    p.add_argument("--trigger-conf", type=float, default=None, help="Pass-1 zoom trigger conf (defaults to thresholds.json or board default).")
    p.add_argument("--max-tiles", type=int, default=4, choices=range(MIN_ZOOM_TILES, MAX_ZOOM_TILES + 1), help="Max guided-ROI zoom tiles (4..10).")
    p.add_argument("--unlimited-zooms", action="store_true", help="Tile guided ROIs at native model resolution without a tile cap.")
    p.add_argument("--mode", type=int, default=2, choices=[0, 1, 2], help="ESP-DL runtime: 0=AUTO, 1=SINGLE, 2=MULTI.")
    p.add_argument("--hide-tiles", action="store_true", help="Hide guided-ROI tile rectangles on startup.")
    p.add_argument("--raw-tiles", action="store_true", help="Send raw tiles ('R') instead of one JPEG ('F'); adds about 0.65 s per pass.")
    p.add_argument("--save-dir", type=Path, default=Path("runs/webcam_esp32_captures"), help="Directory for saved snapshots.")
    p.add_argument("--timeout", type=float, default=45.0, help="Serial read/write timeout in seconds.")
    return p.parse_args()


def main() -> None:
    """Connect to the ESP32-S3 (or fall back to local simulation), open the webcam, and launch the GUI."""
    args = parse_args()
    th_meta = load_weights_thresholds(args.thresholds) if args.thresholds else None
    if th_meta:
        print(
            f"Loaded thresholds from {args.thresholds}: conf={th_meta.get('conf')} "
            f"trigger_conf={th_meta.get('trigger_conf')} iou={th_meta.get('iou')}"
        )

    eff_conf = args.conf if args.conf is not None else (float(th_meta["conf"]) if th_meta and "conf" in th_meta else None)
    eff_trig = (
        args.trigger_conf if args.trigger_conf is not None
        else (float(th_meta["trigger_conf"]) if th_meta and "trigger_conf" in th_meta else None)
    )
    eff_iou = args.iou if args.iou is not None else (float(th_meta["iou"]) if th_meta and "iou" in th_meta else None)

    client: BoardTileClient | SimulatedTileClient | None = None
    info: dict | None = None
    if not args.simulate:
        client, info, err = try_connect_board(args.port, timeout=args.timeout)
        if client is None:
            print(f"ESP32-S3 board not detected on {args.port} ({err}); falling back to local model simulation.")

    if client is None or info is None:
        sim_imgsz = int(th_meta["imgsz"]) if th_meta and "imgsz" in th_meta else None
        client = SimulatedTileClient(args.model, imgsz=sim_imgsz, device=args.device)
        info = client.info()

    imgsz = int(info["imgsz"])  # Square model input side (e.g. 320).
    cfg = InferConfig(
        conf=eff_conf if eff_conf is not None else float(info.get("default_conf", 0.40)),
        iou=eff_iou if eff_iou is not None else float(info.get("default_iou", MATCH_IOU)),
        trigger_conf=eff_trig if eff_trig is not None else float(info.get("default_trigger_conf", 0.10)),
        max_tiles=args.max_tiles,
        unlimited_zooms=args.unlimited_zooms,
        runtime_mode=args.mode,
        show_tiles=not args.hide_tiles,
    )

    if client.is_simulated:
        print(
            f"Running local simulation ({client.backend_label}, {args.model.name}): "
            f"imgsz={imgsz} conf={cfg.conf:.3f} trigger={cfg.trigger_conf:.3f} iou={cfg.iou:.3f}"
        )
        max_jpeg_bytes = 0
        board_proportional_zoom = False
        max_frame_pixels = 0
    else:
        print(
            f"Connected to ESP32-S3: imgsz={imgsz} conf={cfg.conf:.3f} trigger={cfg.trigger_conf:.3f} "
            f"iou={cfg.iou:.3f} free_psram={info['free_psram'] / 1048576:.2f}MiB"
        )
        # The board's JPEG buffers are only allocated when its own camera starts.
        max_jpeg_bytes = int(info.get("max_upload_jpeg", 0)) if info.get("cam_ok") else 0
        if not max_jpeg_bytes:
            reason = (
                "its camera did not start"
                if "max_upload_jpeg" in info
                else "its firmware is too old (update with usb_viewer.py --flash-firmware --flash-only --thresholds <weights folder>)"
            )
            print(f"Warning: the board cannot receive JPEGs because {reason}. Sending raw tiles, about 0.65 s slower per pass.")
        if args.raw_tiles:
            max_jpeg_bytes = 0
        board_proportional_zoom = bool(info.get("proportional_zoom", False))
        if max_jpeg_bytes and not board_proportional_zoom:
            print("Warning: the board's firmware does not have this app's zoom planner. Sending raw tiles, about 0.65 s slower per pass.")
        max_frame_pixels = int(info.get("max_frame_pixels", 0))

    known_cameras: list[CameraDevice] = [] if args.no_camera else list_webcams()
    cap: cv2.VideoCapture | None = None
    active_camera: str | None = None
    if not args.no_camera:
        if known_cameras:
            listed = ", ".join(f"{c.label}{'[ext]' if c.external else ''}" for c in known_cameras)
            print(f"Detected webcams: {listed}")
        candidates: list[str] = []
        if args.camera.lower() != "auto":
            candidates.append(normalize_camera_arg(args.camera))
        externals = [c.device for c in reversed(known_cameras) if c.external]
        internals = [c.device for c in known_cameras if not c.external]
        for dev in (*externals, *internals):
            if dev not in candidates:
                candidates.append(dev)
        if not candidates:
            candidates.append("0")

        for dev in candidates:
            cap = open_webcam(dev, args.width, args.height)
            if cap is not None:
                active_camera = dev
                break

    if cap is not None and active_camera is not None:
        act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cam_name = next((c.label for c in known_cameras if c.device == active_camera), active_camera)
        print(f"Webcam {cam_name} opened at {act_w}x{act_h} (requested {args.width}x{args.height})")
    elif not args.no_camera:
        print(f"Warning: could not open webcam ({args.camera!r}); waiting for hot-plug or drag-and-drop / Open Image.")

    live_default = bool((client.is_simulated and not args.no_live) or args.live)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # Unlike some desktop styles, Fusion uses every color in the palette.
    app.setPalette(light_palette())
    win = ViewerWindow(
        client,
        imgsz,
        cfg,
        cap,
        args.save_dir,
        max_jpeg_bytes,
        max_frame_pixels,
        board_proportional_zoom,
        live_default,
        camera_device=active_camera,
        known_cameras=known_cameras,
        cam_width=args.width,
        cam_height=args.height,
        no_camera=args.no_camera,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
