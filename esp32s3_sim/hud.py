"""OpenCV live telemetry HUD for the ESP32-S3-CAM head-counting simulator."""

from dataclasses import dataclass
import cv2
import numpy as np

from .backends import Detection
from .camera import CameraFrame, OV2640Config
from .hardware import BoardSpec
from .profiler import ModelProfile
from .tiling import TileWindow


@dataclass
class LoopStats:
    """Live timing and throughput counters rendered in the HUD."""

    sim_fps: float
    host_fps: float
    capture_ms: float
    preprocess_ms: float
    infer_sim_ms: float
    infer_host_ms: float
    total_sim_ms: float
    budget_ms: float
    pacing_enabled: bool
    runner_name: str
    summary_text: str


def _draw_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    label: str,
    value_text: str,
) -> None:
    """Draw a labeled memory utilization bar."""
    clamped = max(0.0, min(1.0, ratio))
    if ratio > 1.0:
        color = (50, 50, 235)  # Red: overflow.
    elif ratio > 0.8:
        color = (40, 175, 245)  # Amber: near limit.
    else:
        color = (80, 210, 100)  # Green: healthy.
    cv2.putText(canvas, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, value_text, (x + w - 135, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 220, 240), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (65, 65, 75), -1)
    fill_w = int(round(w * clamped))
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (120, 120, 130), 1)


def render_hud(
    cam_frame: CameraFrame,
    detections: list[Detection],
    board: BoardSpec,
    cam_cfg: OV2640Config,
    profile: ModelProfile,
    stats: LoopStats,
    target_view_w: int = 640,
    tile_windows: list[TileWindow] | None = None,
) -> np.ndarray:
    """Compose the scaled OV2640 feed, head boxes, and ESP32-S3 telemetry panel."""
    src_h, src_w = cam_frame.image_bgr.shape[:2]
    view_box_w = max(320, int(target_view_w))
    view_box_h = max(460, int(round(view_box_w * 0.75)))
    scale = min(view_box_w / float(src_w), view_box_h / float(src_h))
    view_w = max(1, int(round(src_w * scale)))
    view_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_NEAREST if scale >= 1.0 else cv2.INTER_AREA
    view = cv2.resize(cam_frame.image_bgr, (view_w, view_h), interpolation=interp)

    if tile_windows:
        for win in tile_windows:
            if win.is_overview:
                continue
            cv2.rectangle(
                view,
                (int(round(win.x1 * scale)), int(round(win.y1 * scale))),
                (int(round(win.x2 * scale)), int(round(win.y2 * scale))),
                (140, 120, 55),
                1,
            )

    for det in detections:
        x1, y1 = int(round(det.bbox[0] * scale)), int(round(det.bbox[1] * scale))
        x2, y2 = int(round(det.bbox[2] * scale)), int(round(det.bbox[3] * scale))
        box_color = (60, 200, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), box_color, 2)
        tag = f"{det.label} {det.score:.2f}"
        cv2.rectangle(view, (x1, max(0, y1 - 18)), (x1 + max(72, len(tag) * 7), y1), box_color, -1)
        cv2.putText(view, tag, (x1 + 3, max(13, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA)

    # Head count badge on viewport.
    cv2.rectangle(view, (8, 8), (150, 38), (20, 24, 30), -1)
    cv2.rectangle(view, (8, 8), (150, 38), (80, 210, 100), 1)
    cv2.putText(view, f"HEADS: {len(detections)}", (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 240, 140), 2, cv2.LINE_AA)

    panel_w, header_h, footer_h = 360, 36, 30
    total_w, total_h = view_box_w + panel_w, header_h + view_box_h + footer_h
    canvas = np.full((total_h, total_w, 3), (24, 26, 30), dtype=np.uint8)
    x_off = (view_box_w - view_w) // 2
    y_off = header_h + (view_box_h - view_h) // 2
    canvas[y_off : y_off + view_h, x_off : x_off + view_w] = view

    cv2.rectangle(canvas, (0, 0), (total_w, header_h), (36, 40, 48), -1)
    preset = cam_cfg.current_preset()
    deg_tag = "OV2640 ON" if cam_cfg.apply_degradation else "RAW"
    pace_tag = "PACED" if stats.pacing_enabled else "UNPACED"
    header = (
        f"{board.name} | {preset.label} ({preset.width}x{preset.height}) "
        f"{cam_cfg.pixel_format} @{cam_cfg.xclk_mhz:.0f}MHz | {deg_tag} | {pace_tag}"
    )
    cv2.putText(canvas, header, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    px, py, bw = view_box_w + 16, header_h + 24, panel_w - 32
    within_budget = stats.total_sim_ms <= stats.budget_ms
    ok_all = profile.feasible and cam_frame.dma_ok and within_budget
    badge_text = "PASS" if ok_all else ("OOM" if not profile.feasible else ("DMA OVF" if not cam_frame.dma_ok else "SLOW"))
    badge_color = (60, 190, 90) if ok_all else (50, 50, 225)
    cv2.putText(canvas, "ESP32-S3 TELEMETRY", (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 210, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (px + bw - 82, py - 16), (px + bw, py + 4), badge_color, -1)
    cv2.putText(canvas, badge_text, (px + bw - 74, py - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA)

    py += 24
    info_rows = [
        f"Mode       : {stats.runner_name[:28]}",
        f"Precision  : {profile.precision} (ESP-DL sim)",
        f"Check Time : {stats.total_sim_ms / 1000.0:.2f}s / {stats.budget_ms / 1000.0:.1f}s budget",
        f"  OV2640   : {stats.capture_ms:6.1f} ms (readout {cam_frame.readout_ms:.0f})",
        f"  Preproc  : {stats.preprocess_ms:6.1f} ms",
        f"  Detect   : {stats.infer_sim_ms:6.1f} ms (host {stats.infer_host_ms:.0f})",
        f"DMA Status : {'OK' if cam_frame.dma_ok else 'OVERFLOW RISK'} (XCLK {cam_cfg.xclk_mhz:.0f}MHz)",
        f"Camera FB  : {cam_frame.fb_bytes / 1024:.0f} KB ({cam_cfg.fb_count}x {cam_cfg.pixel_format})",
        f"Dropped Fr : {cam_frame.total_dropped} (+{cam_frame.dropped_since_last})",
        f"Output     : {stats.summary_text[:28]}",
    ]
    for row in info_rows:
        cv2.putText(canvas, row, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 220, 225), 1, cv2.LINE_AA)
        py += 19

    py += 10
    sram_ratio = profile.sram_used_bytes / max(1, board.sram_usable_bytes)
    _draw_bar(canvas, px, py, bw, 12, sram_ratio, "Internal SRAM", f"{profile.sram_used_bytes / 1024:.0f}/{board.sram_usable_kb} KB")
    py += 32
    mib = 1024.0 * 1024.0
    if board.psram_usable_bytes > 0:
        psram_ratio = profile.psram_used_bytes / board.psram_usable_bytes
        psram_val = f"{profile.psram_used_bytes / mib:.2f}/{board.psram_usable_mb:.1f} MiB"
    else:
        psram_ratio = 1.1 if profile.psram_used_bytes > 0 else 0.0
        psram_val = "0.0/0.0 MiB (None)"
    _draw_bar(canvas, px, py, bw, 12, psram_ratio, "OPI PSRAM", psram_val)
    py += 32
    flash_ratio = profile.flash_used_bytes / max(1, board.flash_usable_bytes)
    _draw_bar(canvas, px, py, bw, 12, flash_ratio, "Flash Partition", f"{profile.flash_used_bytes / mib:.2f}/{board.flash_usable_mb:.1f} MiB")

    fy = header_h + view_box_h
    cv2.rectangle(canvas, (0, fy), (total_w, total_h), (36, 40, 48), -1)
    keys_hint = "[Q] Quit [R] Res [F] Fmt [X] XCLK [T] Tiles [D] Deg [N] Noise [P] Pace [B] Prec [S] Snap"
    cv2.putText(canvas, keys_hint, (12, fy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 205, 215), 1, cv2.LINE_AA)
    return canvas
