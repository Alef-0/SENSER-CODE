"""ESP32-S3-CAM hardware profiles, OV2640 presets, DMA limits, and ESP-DL constants."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BoardSpec:
    """Hardware limits and ESP-DL compute constants for an ESP32-S3 board."""

    key: str
    name: str
    cpu_mhz: int = 240
    cores: int = 2
    sram_total_kb: int = 512
    sram_usable_kb: int = 320
    psram_total_mb: float = 8.0
    psram_usable_mb: float = 7.5
    psram_bandwidth_mbs: float = 60.0
    dma_safe_mbs: float = 24.0  # Sustained LCD_CAM -> PSRAM DMA ceiling before FIFO overflow.
    flash_total_mb: float = 16.0
    flash_usable_mb: float = 12.0
    # Calibrated against Espressif ESP-DL ESP32-S3 benchmarks at 240 MHz:
    # ESPDet-Pico 224 (~132 ms) / 416 (~437 ms), MobileFaceNet INT8 (~300 ms),
    # YOLO11n 320 (~7.7 s) / 640 (~26 s).
    int8_conv_mmacs: float = 320.0
    int8_dwconv_mmacs: float = 160.0
    int8_gemm_mmacs: float = 260.0
    int16_scale: float = 0.52
    fp32_scale: float = 0.055
    psram_compute_penalty: float = 0.36  # Layer activations spill to PSRAM.
    psram_weight_penalty: float = 0.50  # Model weights stream from PSRAM.
    op_overhead_ms: float = 0.14
    non_simd_op_ms: float = 0.50

    @property
    def sram_usable_bytes(self) -> int:
        """Return usable internal SRAM in bytes."""
        return self.sram_usable_kb * 1024

    @property
    def psram_usable_bytes(self) -> int:
        """Return usable external PSRAM in bytes."""
        return int(self.psram_usable_mb * 1024 * 1024)

    @property
    def flash_usable_bytes(self) -> int:
        """Return usable Flash partition budget in bytes."""
        return int(self.flash_usable_mb * 1024 * 1024)


@dataclass(frozen=True)
class OV2640Preset:
    """Resolution and capture timing profile for the OV2640 2MP camera sensor."""

    key: str
    label: str
    width: int
    height: int
    max_fps: float
    capture_ms: float  # Base rolling-shutter readout time at XCLK=20 MHz.


@dataclass(frozen=True)
class CameraDmaCheck:
    """DMA bandwidth feasibility and rolling-shutter readout estimate for OV2640."""

    ok: bool
    peak_mbs: float
    limit_mbs: float
    readout_ms: float
    warning: str | None = None


BOARD_PROFILES: dict[str, BoardSpec] = {
    "esp32-s3-n16r8": BoardSpec(
        key="esp32-s3-n16r8",
        name="ESP32-S3-CAM N16R8 + OV2640",
        sram_total_kb=512,
        sram_usable_kb=320,
        psram_total_mb=8.0,
        psram_usable_mb=7.5,
        psram_bandwidth_mbs=60.0,
        dma_safe_mbs=24.0,
        flash_total_mb=16.0,
        flash_usable_mb=12.0,
    ),
    "esp32-s3-n8r8": BoardSpec(
        key="esp32-s3-n8r8",
        name="ESP32-S3-CAM N8R8 + OV2640",
        sram_total_kb=512,
        sram_usable_kb=320,
        psram_total_mb=8.0,
        psram_usable_mb=7.5,
        psram_bandwidth_mbs=60.0,
        dma_safe_mbs=24.0,
        flash_total_mb=8.0,
        flash_usable_mb=5.5,
    ),
    "esp32-s3-n8r2": BoardSpec(
        key="esp32-s3-n8r2",
        name="ESP32-S3-CAM N8R2 + OV2640",
        sram_total_kb=512,
        sram_usable_kb=320,
        psram_total_mb=2.0,
        psram_usable_mb=1.7,
        psram_bandwidth_mbs=30.0,
        dma_safe_mbs=14.0,
        flash_total_mb=8.0,
        flash_usable_mb=5.5,
    ),
    "esp32-s3-no-psram": BoardSpec(
        key="esp32-s3-no-psram",
        name="ESP32-S3 (No PSRAM) + OV2640",
        sram_total_kb=512,
        sram_usable_kb=320,
        psram_total_mb=0.0,
        psram_usable_mb=0.0,
        psram_bandwidth_mbs=0.0,
        dma_safe_mbs=12.0,
        flash_total_mb=8.0,
        flash_usable_mb=5.5,
    ),
}

OV2640_PRESETS: dict[str, OV2640Preset] = {
    "qqvga": OV2640Preset("qqvga", "QQVGA", 160, 120, max_fps=30.0, capture_ms=14.0),
    "hqvga": OV2640Preset("hqvga", "HQVGA", 240, 176, max_fps=25.0, capture_ms=18.0),
    "240x240": OV2640Preset("240x240", "240x240", 240, 240, max_fps=25.0, capture_ms=20.0),
    "qvga": OV2640Preset("qvga", "QVGA", 320, 240, max_fps=25.0, capture_ms=22.0),
    "cif": OV2640Preset("cif", "CIF", 400, 296, max_fps=20.0, capture_ms=28.0),
    "vga": OV2640Preset("vga", "VGA", 640, 480, max_fps=15.0, capture_ms=42.0),
    "svga": OV2640Preset("svga", "SVGA", 800, 600, max_fps=12.5, capture_ms=65.0),
    "xga": OV2640Preset("xga", "XGA", 1024, 768, max_fps=10.0, capture_ms=95.0),
    "hd": OV2640Preset("hd", "HD", 1280, 720, max_fps=10.0, capture_ms=105.0),
    "sxga": OV2640Preset("sxga", "SXGA", 1280, 1024, max_fps=7.5, capture_ms=135.0),
    "uxga": OV2640Preset("uxga", "UXGA", 1600, 1200, max_fps=6.0, capture_ms=165.0),
}

PIXEL_FORMATS: tuple[str, ...] = ("RGB565", "GRAY", "JPEG", "RGB888")
PRECISIONS: tuple[str, ...] = ("INT8", "INT16", "FP32")
XCLK_OPTIONS_MHZ: tuple[float, ...] = (20.0, 12.0, 10.0, 8.0)


def frame_buffer_bytes(
    width: int,
    height: int,
    pixel_format: str,
    fb_count: int = 1,
    jpeg_bytes: int | None = None,
) -> int:
    """Estimate ESP-Camera DMA frame buffer allocation in bytes."""
    pixels = width * height  # Total pixels per frame.
    fmt = pixel_format.upper()  # Normalized pixel format key.
    if fmt == "RGB565":
        per_frame = pixels * 2
    elif fmt == "RGB888":
        per_frame = pixels * 3
    elif fmt == "GRAY":
        per_frame = pixels
    elif fmt == "JPEG":
        # ESP-Camera allocates a working JPEG buffer (~width*height/5 or actual size).
        per_frame = max(jpeg_bytes or 0, pixels // 5)
    else:
        per_frame = pixels * 2
    return per_frame * max(1, fb_count)


def camera_dma_check(
    width: int,
    height: int,
    pixel_format: str,
    xclk_mhz: float,
    board: BoardSpec,
    base_capture_ms: float = 165.0,
) -> CameraDmaCheck:
    """Check whether OV2640 pixel streaming fits the ESP32-S3 LCD_CAM DMA ceiling."""
    xclk = max(4.0, float(xclk_mhz))  # Clamped sensor input clock (MHz).
    fmt = pixel_format.upper()
    # Active-line PCLK tracks XCLK (~0.9x for UXGA raw; compressed JPEG averages much lower).
    bytes_per_px = {"GRAY": 1.0, "RGB565": 2.0, "RGB888": 3.0, "JPEG": 0.18}.get(fmt, 2.0)
    res_factor = 1.0 if max(width, height) >= 1200 else 0.75  # Subsampled modes clock slower.
    peak_mbs = xclk * 0.9 * bytes_per_px * res_factor  # Peak DMA byte rate during active rows.
    readout_ms = base_capture_ms * (20.0 / xclk)  # Slower XCLK lengthens rolling-shutter readout.
    ok = peak_mbs <= board.dma_safe_mbs
    warning = None
    if not ok:
        warning = (
            f"DMA overflow risk: {width}x{height} {fmt} @ {xclk:.0f}MHz XCLK "
            f"(~{peak_mbs:.1f} MB/s > {board.dma_safe_mbs:.0f} MB/s). "
            "Lower XCLK (<=10 MHz) or use GRAY/JPEG."
        )
    return CameraDmaCheck(ok=ok, peak_mbs=peak_mbs, limit_mbs=board.dma_safe_mbs, readout_ms=readout_ms, warning=warning)


def estimate_preprocess_ms(
    src_w: int,
    src_h: int,
    dst_size: int,
    pixel_format: str,
    passes: float,
    board: BoardSpec,
) -> float:
    """Estimate ESP32-S3 CPU time (ms) to crop, unpack, and letterbox tiles from PSRAM."""
    fmt = pixel_format.upper()
    px_scale = (src_w * src_h) / float(1600 * 1200)  # Frame pixel ratio relative to UXGA.
    dst_scale = (dst_size * dst_size) / float(256 * 256)  # Output tile ratio relative to 256x256.
    cpu_scale = 240.0 / max(40, board.cpu_mhz)
    fmt_factor = {"GRAY": 0.65, "RGB565": 1.0, "RGB888": 1.15, "JPEG": 1.0}.get(fmt, 1.0)
    ov_ms = 65.0 * px_scale * fmt_factor * cpu_scale  # Pass-1 full-frame downsample from PSRAM.
    zoom_passes = max(0.0, float(passes) - 1.0)
    tile_ms = 24.0 * max(0.35, 0.35 * px_scale) * dst_scale * fmt_factor * cpu_scale
    return ov_ms + zoom_passes * tile_ms
