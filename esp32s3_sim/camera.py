"""Webcam, video, image-folder, and OV2640 camera sensor emulation."""

from dataclasses import dataclass
from pathlib import Path
import threading
import time
import cv2
import numpy as np

from .hardware import (
    BOARD_PROFILES,
    OV2640_PRESETS,
    PIXEL_FORMATS,
    XCLK_OPTIONS_MHZ,
    BoardSpec,
    OV2640Preset,
    camera_dma_check,
    frame_buffer_bytes,
)

IMG_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class OV2640Config:
    """Runtime configuration for the emulated OV2640 camera pipeline."""

    preset: str = "uxga"
    pixel_format: str = "RGB565"
    jpeg_quality: int = 85
    xclk_mhz: float = 10.0  # 10 MHz keeps raw UXGA RGB565 under ESP32-S3 DMA limits.
    sensor_noise: bool = True
    apply_degradation: bool = True
    fb_count: int = 1

    def current_preset(self) -> OV2640Preset:
        """Return the active OV2640 resolution preset."""
        return OV2640_PRESETS[self.preset]

    def cycle_preset(self) -> str:
        """Advance to the next OV2640 resolution preset."""
        keys = list(OV2640_PRESETS.keys())  # Ordered preset keys.
        self.preset = keys[(keys.index(self.preset) + 1) % len(keys)]
        return self.preset

    def cycle_format(self) -> str:
        """Advance to the next OV2640 pixel format."""
        idx = PIXEL_FORMATS.index(self.pixel_format.upper())  # Current format index.
        self.pixel_format = PIXEL_FORMATS[(idx + 1) % len(PIXEL_FORMATS)]
        return self.pixel_format

    def cycle_xclk(self) -> float:
        """Advance to the next OV2640 XCLK option (MHz)."""
        nearest = min(range(len(XCLK_OPTIONS_MHZ)), key=lambda i: abs(XCLK_OPTIONS_MHZ[i] - self.xclk_mhz))
        self.xclk_mhz = XCLK_OPTIONS_MHZ[(nearest + 1) % len(XCLK_OPTIONS_MHZ)]
        return self.xclk_mhz


@dataclass
class CameraFrame:
    """Single emulated OV2640 frame along with capture and DMA telemetry."""

    image_bgr: np.ndarray
    frame_id: int
    timestamp: float
    capture_ms: float
    readout_ms: float
    fb_bytes: int
    jpeg_bytes: int | None
    dropped_since_last: int
    total_dropped: int
    dma_ok: bool = True
    dma_warning: str | None = None


def _center_crop_resize(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Crop frame to match target aspect ratio before scaling like a sensor."""
    src_h, src_w = frame.shape[:2]  # Source frame dimensions.
    target_aspect = target_w / target_h  # Desired OV2640 aspect ratio.
    src_aspect = src_w / src_h  # Source aspect ratio.
    if src_aspect > target_aspect:
        new_w = int(round(src_h * target_aspect))  # Cropped width matching aspect.
        x0 = max(0, (src_w - new_w) // 2)
        cropped = frame[:, x0 : x0 + new_w]
    else:
        new_h = int(round(src_w / target_aspect))  # Cropped height matching aspect.
        y0 = max(0, (src_h - new_h) // 2)
        cropped = frame[y0 : y0 + new_h, :]
    interp = cv2.INTER_AREA if cropped.shape[1] >= target_w else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _apply_rgb565(frame_bgr: np.ndarray) -> np.ndarray:
    """Quantize 24-bit BGR into 16-bit RGB565 and expand back to 8-bit BGR."""
    out = frame_bgr.copy()
    out[:, :, 0] = (out[:, :, 0] & 0xF8) | (out[:, :, 0] >> 5)  # Blue: 5 bits.
    out[:, :, 1] = (out[:, :, 1] & 0xFC) | (out[:, :, 1] >> 6)  # Green: 6 bits.
    out[:, :, 2] = (out[:, :, 2] & 0xF8) | (out[:, :, 2] >> 5)  # Red: 5 bits.
    return out


def _build_noise_tiles(rng: np.random.Generator, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Precompute positive and negative uint8 CMOS read-noise tiles (sigma=2.2)."""
    noise = np.clip(np.round(rng.normal(0.0, 2.2, size=(size, size, 3))), -12, 12).astype(np.int8)
    return np.maximum(noise, 0).astype(np.uint8), np.maximum(-noise, 0).astype(np.uint8)


def _apply_ov2640_noise(
    frame_bgr: np.ndarray,
    rng: np.random.Generator,
    pos_tile: np.ndarray,
    neg_tile: np.ndarray,
) -> np.ndarray:
    """Add mild CMOS sensor read noise via fast saturating tile arithmetic."""
    th, tw = pos_tile.shape[:2]
    h, w = frame_bgr.shape[:2]
    oy, ox = int(rng.integers(0, th)), int(rng.integers(0, tw))
    ry, rx = (h // th) + 2, (w // tw) + 2
    pos = cv2.repeat(pos_tile, ry, rx)[oy : oy + h, ox : ox + w]
    neg = cv2.repeat(neg_tile, ry, rx)[oy : oy + h, ox : ox + w]
    return cv2.subtract(cv2.add(frame_bgr, pos), neg)


def _generate_synthetic_frame(width: int, height: int, tick: int) -> np.ndarray:
    """Generate a moving synthetic test frame when using --source test."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    bars = [(235, 235, 235), (0, 235, 235), (235, 235, 0), (0, 235, 0), (235, 0, 235), (0, 0, 235), (235, 0, 0)]
    bar_w = max(1, width // len(bars))
    for idx, color in enumerate(bars):
        canvas[:, idx * bar_w : min(width, (idx + 1) * bar_w)] = color
    grad_y = int(height * 0.65)
    ramp = np.linspace(0, 255, width, dtype=np.uint8)
    canvas[grad_y:, :, 0] = ramp
    canvas[grad_y:, :, 1] = ramp // 2
    canvas[grad_y:, :, 2] = 255 - ramp
    cx = int((tick * 7) % max(1, width))
    cy = int(height * 0.35 + (height * 0.15) * np.sin(tick * 0.15))
    cv2.circle(canvas, (cx, cy), max(12, min(width, height) // 10), (30, 30, 30), -1)
    cv2.circle(canvas, (cx, cy), max(8, min(width, height) // 14), (240, 240, 240), 2)
    cv2.putText(canvas, f"TEST FRAME #{tick}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


class OV2640Emulator:
    """Captures host frames asynchronously (webcam, video, images, or synthetic) and emulates OV2640."""

    def __init__(
        self,
        source: str | int = 0,
        config: OV2640Config | None = None,
        board: BoardSpec | None = None,
    ) -> None:
        self.source = source  # Camera index, device path, video path, image/folder, or 'test'.
        self.config = config or OV2640Config()
        self.board = board or BOARD_PROFILES["esp32-s3-n16r8"]
        self._rng = np.random.default_rng()
        self._noise_pos, self._noise_neg = _build_noise_tiles(self._rng)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._image_paths: list[Path] = []
        self._image_idx: int = 0
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._captured_count: int = 0
        self._last_read_count: int = 0
        self._total_dropped: int = 0
        self._is_synthetic = str(source).lower() == "test"

    def open(self) -> None:
        """Open the capture source and start the background frame-grabber thread."""
        if not self._is_synthetic:
            src_path = Path(str(self.source))
            if src_path.is_dir():
                self._image_paths = sorted(p for p in src_path.rglob("*") if p.suffix.lower() in IMG_EXTS)
                if not self._image_paths:
                    raise RuntimeError(f"No images found in directory '{self.source}'.")
            elif src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
                self._image_paths = [src_path]
            else:
                src: int | str = int(self.source) if str(self.source).isdigit() else str(self.source)
                self._cap = cv2.VideoCapture(src)
                if not self._cap.isOpened():
                    raise RuntimeError(
                        f"Could not open video source '{self.source}'. "
                        "Check webcam permissions or pass --source test."
                    )
                if isinstance(src, int) or str(src).startswith("/dev/"):
                    self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    for req_w, req_h in ((1600, 1200), (1280, 720), (640, 480)):
                        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                        self._cap.set(cv2.CAP_PROP_FPS, 30)
                        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
                        if fps <= 0.0 or fps >= 15.0:
                            break
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the reader thread and release the capture device."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _reader_loop(self) -> None:
        """Continuously grab frames so slow inference drops stale frames."""
        tick = 0
        while not self._stop_event.is_set():
            if self._is_synthetic:
                preset = self.config.current_preset()
                frame = _generate_synthetic_frame(max(640, preset.width), max(480, preset.height), tick)
                tick += 1
                time.sleep(1.0 / 30.0)
            elif self._image_paths:
                img_path = self._image_paths[self._image_idx % len(self._image_paths)]
                self._image_idx += 1
                frame = cv2.imread(str(img_path))
                if frame is None:
                    time.sleep(0.05)
                    continue
                time.sleep(0.5 if len(self._image_paths) > 1 else 0.1)
            else:
                assert self._cap is not None
                ok, frame = self._cap.read()
                if not ok:
                    if not str(self.source).isdigit() and not str(self.source).startswith("/dev/"):
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.01)
                    continue
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = time.perf_counter()
                self._captured_count += 1

    def grab_emulated(self, timeout_s: float = 2.0) -> CameraFrame | None:
        """Return the latest raw frame transformed through the OV2640 pipeline."""
        deadline = time.perf_counter() + timeout_s
        raw_frame: np.ndarray | None = None
        captured_id = 0
        ts = 0.0
        while time.perf_counter() < deadline:
            with self._lock:
                if self._latest_frame is not None and self._captured_count > self._last_read_count:
                    raw_frame = self._latest_frame.copy()
                    captured_id = self._captured_count
                    ts = self._latest_ts
                    break
            time.sleep(0.002)

        if raw_frame is None:
            return None

        dropped = max(0, captured_id - self._last_read_count - 1)
        self._last_read_count = captured_id
        self._total_dropped += dropped
        return self.emulate_frame(raw_frame, captured_id, ts, dropped)

    def emulate_frame(
        self,
        raw_bgr: np.ndarray,
        frame_id: int,
        timestamp: float,
        dropped_since_last: int = 0,
    ) -> CameraFrame:
        """Apply OV2640 resolution, color-format, noise, and DMA checks to a frame."""
        preset = self.config.current_preset()
        img = _center_crop_resize(raw_bgr, preset.width, preset.height)
        jpeg_bytes: int | None = None
        fmt = self.config.pixel_format.upper()

        if self.config.apply_degradation:
            if self.config.sensor_noise:
                img = _apply_ov2640_noise(img, self._rng, self._noise_pos, self._noise_neg)
            if fmt == "RGB565":
                img = _apply_rgb565(img)
            elif fmt == "GRAY":
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            elif fmt == "JPEG":
                params = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
                ok, encoded = cv2.imencode(".jpg", img, params)
                if ok:
                    jpeg_bytes = int(encoded.size)
                    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if decoded is not None:
                        img = decoded

        fb_bytes = frame_buffer_bytes(
            preset.width, preset.height, fmt, fb_count=self.config.fb_count, jpeg_bytes=jpeg_bytes
        )
        dma = camera_dma_check(
            preset.width, preset.height, fmt, self.config.xclk_mhz, self.board, base_capture_ms=preset.capture_ms
        )
        if fmt == "JPEG" and self.config.apply_degradation:
            px_ratio = (preset.width * preset.height) / float(1600 * 1200)
            extra_decode_ms = 6.5 + 88.5 * px_ratio  # Software JPEG decode on ESP32-S3.
        else:
            extra_decode_ms = 0.0
        return CameraFrame(
            image_bgr=img,
            frame_id=frame_id,
            timestamp=timestamp,
            capture_ms=dma.readout_ms + extra_decode_ms,
            readout_ms=dma.readout_ms,
            fb_bytes=fb_bytes,
            jpeg_bytes=jpeg_bytes,
            dropped_since_last=dropped_since_last,
            total_dropped=self._total_dropped,
            dma_ok=dma.ok,
            dma_warning=dma.warning,
        )
