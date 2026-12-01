"""Live USB-OTG viewer for ESP32-S3-CAM SXGA JPEG capture and on-device INT8 head detection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib

import cv2
import numpy as np
import serial

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common import MATCH_IOU, load_weights_thresholds

MODEL_PART_OFFSET = "0x310000"  # Matches firmware/partitions_16mb.csv.
ESPTOOL_BIN = Path.home() / ".platformio" / "packages" / "tool-esptool" / "esptool"
PIO_BIN = Path(shutil.which("pio") or (Path.home() / ".local" / "bin" / "pio"))


@dataclass
class StreamConfig:
    """Mutable runtime settings shared between the UI loop and USB worker thread."""

    conf: float = 0.40
    iou: float = 0.45
    trigger_conf: float = 0.10
    max_tiles: int = 4
    runtime_mode: int = 2
    overlap: bool = True
    jpeg_quality: int = 12
    show_tiles: bool = True
    paused: bool = False


class BoardCameraClient:
    """USB CDC client for querying board info and streaming SXGA JPEG frames with boxes."""

    def __init__(self, port: str, timeout: float = 45.0) -> None:
        self.port, self.timeout = port, timeout
        self.ser = serial.Serial(port, 921600, timeout=timeout, write_timeout=timeout)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self) -> None:
        """Close the USB CDC serial port."""
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _read_exact(self, n: int) -> bytes:
        """Read exactly `n` bytes from serial before timeout."""
        buf = bytearray()
        deadline = time.monotonic() + self.timeout
        while len(buf) < n:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out reading binary payload ({len(buf)}/{n} bytes)")
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf)

    def _read_json_line(self) -> dict:
        """Read lines until a valid JSON object arrives (ignores ESP-IDF log lines)."""
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            txt = raw.decode("utf-8", errors="ignore").strip()
            if txt.startswith("{") and txt.endswith("}"):
                return json.loads(txt)
        raise TimeoutError(f"Timed out waiting for JSON reply on {self.port}")

    def info(self) -> dict:
        """Fetch loaded model, camera, and memory metadata from the ESP32-S3."""
        self.ser.reset_input_buffer()
        self.ser.write(b"I")
        self.ser.flush()
        return self._read_json_line()

    def capture_and_infer(self, cfg: StreamConfig, send_image: bool = True) -> tuple[np.ndarray | None, bytes, dict]:
        """Trigger SXGA capture + guided-ROI inference on-device and return (bgr, jpeg_bytes, meta)."""
        pkt = struct.pack(
            "<cfffBBBBB",
            b"C",
            float(cfg.conf),
            float(cfg.iou),
            float(cfg.trigger_conf),
            int(max(0, min(4, cfg.max_tiles))),
            int(cfg.runtime_mode),
            1 if cfg.overlap else 0,
            int(max(4, min(63, cfg.jpeg_quality))),
            1 if send_image else 0,
        )
        t0 = time.perf_counter()
        self.ser.reset_input_buffer()
        self.ser.write(pkt)
        self.ser.flush()
        meta = self._read_json_line()
        if not meta.get("ok"):
            raise RuntimeError(f"ESP32-S3 camera inference error: {meta}")

        jpg_len = int(meta.get("jpeg_len", 0))
        jpg_bytes = b""
        frame_bgr = None
        if send_image and jpg_len > 0:
            self.ser.write(b"J")
            self.ser.flush()
            jpg_bytes = self._read_exact(jpg_len)
            calc_crc = zlib.crc32(jpg_bytes) & 0xFFFFFFFF
            exp_crc = int(meta.get("jpeg_crc", 0)) & 0xFFFFFFFF
            if calc_crc != exp_crc:
                raise RuntimeError(f"JPEG CRC mismatch: got 0x{calc_crc:08x}, expected 0x{exp_crc:08x}")
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        meta["usb_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return frame_bgr, jpg_bytes, meta


def render_overlay(frame_bgr: np.ndarray, meta: dict, cfg: StreamConfig, status_note: str = "") -> np.ndarray:
    """Draw head bounding boxes, optional guided-ROI tile rectangles, and telemetry banner."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if cfg.show_tiles:
        for tile in meta.get("tiles", []):
            x1, y1, x2, y2, is_ov = (int(v) for v in tile)
            if is_ov:
                continue
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 190, 40), 2)

    boxes = meta.get("boxes", [])
    for bx in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in bx[:4])
        score = float(bx[4])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 235, 90), 2)
        lbl = f"{score:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), (20, 120, 40), -1)
        cv2.putText(canvas, lbl, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Top telemetry bar.
    bar_h = 68
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)

    ov_tag = "OVL" if meta.get("overlapped") else "SEQ"
    line1 = (
        f"Heads: {len(boxes)}  |  {w}x{h} JPEG ({meta.get('jpeg_len', 0) / 1024:.0f} KB)  |  "
        f"Passes: {meta.get('passes', 0)}/{cfg.max_tiles + 1}  |  Conf: {cfg.conf:.3f}  |  Cap: {ov_tag}"
    )
    line2 = (
        f"Total: {meta.get('total_ms', 0.0) / 1000:.2f}s "
        f"(cap_wait={meta.get('cap_wait_ms', 0.0):.0f}ms bg={meta.get('cap_bg_ms', 0.0):.0f}ms "
        f"jdec={meta.get('jpeg_dec_ms', 0.0):.0f}ms inf={meta.get('inf_ms', 0.0) / 1000:.2f}s)  |  "
        f"PSRAM free: {meta.get('free_psram', 0) / 1048576:.2f} MiB  SRAM: {meta.get('free_sram', 0) / 1024:.0f} KB"
    )
    cv2.putText(canvas, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (185, 215, 240), 1, cv2.LINE_AA)

    footer = "[Q] Quit  [S] Save  [T] Tiles  [O] Overlap  [+/-] Conf  [Space] Pause"
    if status_note:
        footer = f"{status_note}   |   {footer}"
    cv2.rectangle(canvas, (0, h - 28), (w, h), (18, 22, 28), -1)
    cv2.putText(canvas, footer, (12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 210, 220), 1, cv2.LINE_AA)
    return canvas


def save_snapshot(save_dir: Path, annotated: np.ndarray, jpg_bytes: bytes, meta: dict) -> Path:
    """Save annotated PNG, raw SXGA JPEG, and JSON metadata with a shared timestamp stem."""
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("esp32_sxga_%Y%m%d_%H%M%S")
    png_path = save_dir / f"{stem}_boxes.png"
    cv2.imwrite(str(png_path), annotated)
    if jpg_bytes:
        (save_dir / f"{stem}_raw.jpg").write_bytes(jpg_bytes)
    (save_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return png_path


def wait_for_port(port: str, timeout_s: float = 20.0) -> None:
    """Wait for native USB-OTG CDC port to re-enumerate after a board reset."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if Path(port).exists():
            time.sleep(1.5)
            return
        time.sleep(0.25)
    raise RuntimeError(f"Serial port {port} did not reappear after flashing")


def flash_firmware_with_thresholds(
    port: str, conf: float, trigger_conf: float, iou: float, continuous_camera: bool = False
) -> None:
    """Build and upload firmware/ with the thresholds and camera mode baked in."""
    env = os.environ.copy()
    flags = f"-DDEFAULT_DET_CONF={conf:.4f}f -DDEFAULT_TRIGGER_CONF={trigger_conf:.4f}f -DDEFAULT_NMS_IOU={iou:.4f}f"
    if continuous_camera:
        flags += " -DCAMERA_CONTINUOUS=1"
    env["PLATFORMIO_BUILD_FLAGS"] = f"{env.get('PLATFORMIO_BUILD_FLAGS', '').strip()} {flags}".strip()
    cmd = [str(PIO_BIN), "run", "-d", str(PROJECT_ROOT / "firmware"), "-t", "upload", "--upload-port", port]
    print(f"Uploading firmware with {flags} -> {port}")
    subprocess.run(cmd, env=env, check=True)
    wait_for_port(port)


def flash_model_partition(port: str, espdl_path: Path) -> None:
    """Flash a quantized .espdl model to the ESP32-S3 'model' partition and wait for reboot."""
    if not espdl_path.exists():
        raise FileNotFoundError(f"Missing .espdl model: {espdl_path}")
    cmd = [
        str(ESPTOOL_BIN),
        "--chip", "esp32s3", "--port", port, "--baud", "921600",
        "--before", "default-reset", "--after", "hard-reset",
        "write-flash", "-z", MODEL_PART_OFFSET, str(espdl_path),
    ]
    print(f"Flashing {espdl_path.name} ({espdl_path.stat().st_size / 1024:.1f} KiB) -> {port} @ {MODEL_PART_OFFSET}")
    subprocess.run(cmd, check=True)
    wait_for_port(port)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Live USB viewer and flasher for ESP32-S3-CAM SXGA JPEG + INT8 head detection.")
    p.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32-S3 native USB CDC device.")
    p.add_argument("--flash-model", type=Path, default=None, help="Flash this .espdl to 0x310000 and auto-load its thresholds.json.")
    p.add_argument("--flash-firmware", action="store_true", help="Build & upload firmware/ with conf/trigger baked in.")
    p.add_argument("--continuous-camera", action="store_true", help="With --flash-firmware: capture all the time, not only on request.")
    p.add_argument("--flash-only", action="store_true", help="Exit after flashing firmware/model without starting viewer.")
    p.add_argument("--thresholds", type=Path, default=None, help="Path to weights/ or thresholds.json (auto-detected from --flash-model).")
    p.add_argument("--conf", type=float, default=None, help="Detection conf (defaults to thresholds.json or board default).")
    p.add_argument("--iou", type=float, default=None, help="NMS IoU (defaults to thresholds.json or board default).")
    p.add_argument("--trigger-conf", type=float, default=None, help="Pass-1 zoom trigger conf (defaults to thresholds.json or board default).")
    p.add_argument("--max-tiles", type=int, default=4, choices=range(0, 5), help="Max guided-ROI zoom tiles (0..4).")
    p.add_argument("--jpeg-quality", type=int, default=12, help="OV2640 JPEG quality (4..63; lower = higher quality).")
    p.add_argument("--mode", type=int, default=2, choices=[0, 1, 2], help="ESP-DL runtime: 0=AUTO, 1=SINGLE, 2=MULTI.")
    p.add_argument("--no-overlap", action="store_true", help="Disable overlapped next-frame GDMA capture.")
    p.add_argument("--hide-tiles", action="store_true", help="Hide guided-ROI tile rectangles on startup.")
    p.add_argument("--once", action="store_true", help="Capture and display/save a single frame, then exit.")
    p.add_argument("--no-gui", action="store_true", help="Run headless (print results and optionally save frames).")
    p.add_argument("--save-dir", type=Path, default=Path("runs/esp32_captures"), help="Directory for snapshots.")
    p.add_argument("--timeout", type=float, default=45.0, help="Serial read/write timeout in seconds.")
    return p.parse_args()


def main() -> None:
    """Optionally flash firmware/model with weights/thresholds.json, then render live SXGA detections."""
    args = parse_args()
    th_src = args.thresholds or args.flash_model
    th_meta = load_weights_thresholds(th_src) if th_src else None
    if th_meta:
        print(
            f"Loaded thresholds from {th_src}: conf={th_meta.get('conf')} "
            f"trigger_conf={th_meta.get('trigger_conf')} iou={th_meta.get('iou')} (source={th_meta.get('source', '')})"
        )

    eff_conf = args.conf if args.conf is not None else (float(th_meta["conf"]) if th_meta and "conf" in th_meta else None)
    eff_trig = (
        args.trigger_conf if args.trigger_conf is not None
        else (float(th_meta["trigger_conf"]) if th_meta and "trigger_conf" in th_meta else None)
    )
    eff_iou = args.iou if args.iou is not None else (float(th_meta["iou"]) if th_meta and "iou" in th_meta else None)

    if args.flash_firmware:
        flash_firmware_with_thresholds(
            args.port,
            conf=eff_conf if eff_conf is not None else 0.40,
            trigger_conf=eff_trig if eff_trig is not None else 0.10,
            iou=eff_iou if eff_iou is not None else MATCH_IOU,
            continuous_camera=args.continuous_camera,
        )
    if args.flash_model is not None:
        flash_model_partition(args.port, args.flash_model)
    if args.flash_only:
        return

    client = BoardCameraClient(args.port, timeout=args.timeout)
    try:
        info = None
        for _ in range(8):
            try:
                info = client.info()
                break
            except Exception:
                time.sleep(0.5)
        if not info or not info.get("ok"):
            raise RuntimeError(f"ESP32-S3 init check failed: {info}")
        cfg = StreamConfig(
            conf=eff_conf if eff_conf is not None else float(info.get("default_conf", 0.40)),
            iou=eff_iou if eff_iou is not None else float(info.get("default_iou", MATCH_IOU)),
            trigger_conf=eff_trig if eff_trig is not None else float(info.get("default_trigger_conf", 0.10)),
            max_tiles=args.max_tiles,
            runtime_mode=args.mode,
            overlap=not args.no_overlap,
            jpeg_quality=args.jpeg_quality,
            show_tiles=not args.hide_tiles,
        )
        print(
            f"Connected: imgsz={info['imgsz']} cam_ok={info.get('cam_ok')} "
            f"res={info.get('cam_res')} fmt={info.get('cam_fmt')}@{info.get('cam_xclk_mhz')}MHz "
            f"conf={cfg.conf:.3f} trigger={cfg.trigger_conf:.3f} "
            f"model_psram={info['model_psram'] / 1048576:.2f}MiB free_psram={info['free_psram'] / 1048576:.2f}MiB"
        )
        if not info.get("cam_ok"):
            raise RuntimeError(f"Camera not initialized on ESP32-S3: {info.get('cam_err')}")

        if args.no_gui:
            while True:
                frame, jpg, meta = client.capture_and_infer(cfg, send_image=True)
                print(
                    f"heads={len(meta['boxes']):2d} passes={meta['passes']} "
                    f"total={meta['total_ms'] / 1000:.2f}s (cap_wait={meta['cap_wait_ms']:.0f}ms "
                    f"jdec={meta['jpeg_dec_ms']:.0f}ms inf={meta['inf_ms'] / 1000:.2f}s) "
                    f"ovl={meta['overlapped']} jpeg={meta['jpeg_len'] / 1024:.0f}KB"
                )
                if frame is not None and args.once:
                    out = save_snapshot(args.save_dir, render_overlay(frame, meta, cfg), jpg, meta)
                    print(f"Saved snapshot -> {out}")
                if args.once:
                    break
            return

        win_name = "ESP32-S3-CAM SXGA Head Counter"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1024, 820)

        lock = threading.Lock()
        stop_ev = threading.Event()
        state: dict[str, object] = {"frame": None, "jpg": b"", "meta": None, "err": None, "seq": 0}

        def worker() -> None:
            while not stop_ev.is_set():
                if cfg.paused:
                    time.sleep(0.05)
                    continue
                try:
                    frame, jpg, meta = client.capture_and_infer(cfg, send_image=True)
                    with lock:
                        state["frame"], state["jpg"], state["meta"] = frame, jpg, meta
                        state["err"] = None
                        state["seq"] = int(state["seq"]) + 1
                    print(
                        f"#{state['seq']} heads={len(meta['boxes']):2d} passes={meta['passes']} "
                        f"total={meta['total_ms'] / 1000:.2f}s (cap_wait={meta['cap_wait_ms']:.0f}ms "
                        f"jdec={meta['jpeg_dec_ms']:.0f}ms inf={meta['inf_ms'] / 1000:.2f}s) "
                        f"ovl={meta['overlapped']}"
                    )
                    if args.once:
                        cfg.paused = True
                except Exception as exc:
                    with lock:
                        state["err"] = str(exc)
                    time.sleep(0.5)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        status_note = "Waiting for first SXGA frame from ESP32-S3..."
        note_until = 0.0
        while True:
            with lock:
                frame = state["frame"]
                jpg = state["jpg"]
                meta = state["meta"]
                err = state["err"]

            if frame is not None and meta is not None:
                note = status_note if time.monotonic() < note_until else ("PAUSED" if cfg.paused else "")
                if err:
                    note = f"ERR: {err}"
                view = render_overlay(frame, meta, cfg, status_note=note)
            else:
                view = np.full((640, 800, 3), 24, dtype=np.uint8)
                msg = f"ERR: {err}" if err else status_note
                cv2.putText(view, msg, (28, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 240), 2, cv2.LINE_AA)

            cv2.imshow(win_name, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("t"), ord("T")):
                cfg.show_tiles = not cfg.show_tiles
            elif key in (ord("o"), ord("O")):
                cfg.overlap = not cfg.overlap
                status_note = f"Overlap={'ON' if cfg.overlap else 'OFF'}"
                note_until = time.monotonic() + 2.5
            elif key in (ord("+"), ord("=")):
                cfg.conf = round(min(0.90, cfg.conf + 0.025), 3)
                status_note = f"Next conf={cfg.conf:.3f}"
                note_until = time.monotonic() + 2.5
            elif key in (ord("-"), ord("_")):
                cfg.conf = round(max(0.10, cfg.conf - 0.025), 3)
                status_note = f"Next conf={cfg.conf:.3f}"
                note_until = time.monotonic() + 2.5
            elif key == ord(" "):
                cfg.paused = not cfg.paused
            elif key in (ord("s"), ord("S")) and frame is not None and meta is not None:
                out = save_snapshot(args.save_dir, render_overlay(frame, meta, cfg), jpg, meta)
                status_note = f"Saved {out.name}"
                note_until = time.monotonic() + 3.0
                print(f"Saved snapshot -> {out}")

        stop_ev.set()
        t.join(timeout=2.0)
        cv2.destroyAllWindows()
    finally:
        client.close()


if __name__ == "__main__":
    main()
