"""CLI entry point for the ESP32-S3-CAM head-counting simulator and static profiler."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2

from .backends import BaseRunner, OnnxRunner, PassthroughRunner, TiledRunner, UltralyticsRunner
from .camera import OV2640Config, OV2640Emulator
from .hardware import BOARD_PROFILES, OV2640_PRESETS, PIXEL_FORMATS, PRECISIONS, frame_buffer_bytes
from .hud import LoopStats, render_hud
from .profiler import (
    empty_camera_profile,
    estimate_pipeline_ms,
    format_profile_report,
    profile_model,
)
from .tiling import GUIDED_MAX_TILES, TILE_OVERLAP, TILE_SIZE, parse_tiles_arg, validate_imgsz


def _build_runner(args: argparse.Namespace) -> BaseRunner:
    """Instantiate the requested inference runner (and optional SAHI tiling wrapper)."""
    if not args.model:
        return PassthroughRunner()
    path = Path(args.model)
    if path.suffix.lower() == ".onnx":
        inner: BaseRunner = OnnxRunner(path, task="yolo", conf=args.conf, imgsz=args.imgsz)
    else:
        inner = UltralyticsRunner(path, imgsz=args.imgsz, conf=args.conf, device=args.device)
    if args.tiles == "1x1":
        return inner
    if args.tiles == "guided":
        return TiledRunner(inner, zoom_strategy="guided_roi", guided_max_tiles=args.max_tiles, imgsz=args.imgsz)
    cols, rows = parse_tiles_arg(args.tiles)
    return TiledRunner(inner, cols=cols, rows=rows, overlap=TILE_OVERLAP, zoom_strategy="fixed", imgsz=args.imgsz)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    p = argparse.ArgumentParser(description="ESP32-S3-CAM OV2640 head-counting simulator and profiler.")
    p.add_argument("--model", type=Path, default=None, help="Path to .pt or .onnx detector (omit for camera-only).")
    p.add_argument("--imgsz", type=int, default=TILE_SIZE, help="Detector input size, multiple of 32 (256, 288, 320).")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    p.add_argument("--tiles", type=str, default="guided", help="'guided', '1x1', or fixed 'CxR' (e.g. '2x2').")
    p.add_argument("--max-tiles", type=int, default=GUIDED_MAX_TILES, help="Max zoom tiles in guided mode.")
    p.add_argument("--board", choices=list(BOARD_PROFILES), default="esp32-s3-n16r8")
    p.add_argument("--preset", choices=list(OV2640_PRESETS), default="uxga")
    p.add_argument("--format", dest="pixel_format", choices=list(PIXEL_FORMATS), default="RGB565")
    p.add_argument("--xclk", type=float, default=10.0, help="OV2640 XCLK frequency in MHz (default 10).")
    p.add_argument("--precision", choices=list(PRECISIONS), default="INT8")
    p.add_argument("--budget-s", type=float, default=10.0, help="Target verification interval in seconds.")
    p.add_argument("--source", type=str, default="test", help="Webcam index, video file, image/folder, or 'test'.")
    p.add_argument("--device", type=str, default="cpu", help="Host inference device for .pt models ('cpu' or '0').")
    p.add_argument("--profile-only", action="store_true", help="Print ESP32-S3 profile/timing report and exit.")
    p.add_argument("--passes", type=float, default=None, help="Pass count override for --profile-only.")
    p.add_argument("--save-snapshot", type=Path, default=None, help="Run one frame headlessly, save HUD PNG, and exit.")
    p.add_argument("--no-pace", action="store_true", help="Disable real-time ESP32-S3 latency pacing in live view.")
    return p.parse_args()


def main() -> None:
    """Run static profiling, single-frame headless snapshot, or interactive OpenCV HUD loop."""
    args = parse_args()
    args.imgsz = validate_imgsz(args.imgsz)
    board = BOARD_PROFILES[args.board]
    cam_cfg = OV2640Config(preset=args.preset, pixel_format=args.pixel_format, xclk_mhz=args.xclk)
    preset = cam_cfg.current_preset()

    def build_profile(prec: str, fb_bytes: int):
        if args.model is None:
            return empty_camera_profile(board, fb_bytes, precision=prec)
        return profile_model(args.model, board, precision=prec, camera_fb_bytes=fb_bytes, input_size=args.imgsz)

    fb_est = frame_buffer_bytes(preset.width, preset.height, cam_cfg.pixel_format, fb_count=cam_cfg.fb_count)
    prof = build_profile(args.precision, fb_est)

    if args.profile_only:
        if args.passes is not None:
            passes = args.passes
        elif args.tiles == "1x1":
            passes = 1.0
        elif args.tiles == "guided":
            passes = float(args.max_tiles + 1)  # Worst-case: overview + max zoom tiles.
        else:
            c, r = parse_tiles_arg(args.tiles)
            passes = float(c * r + 1)
        pipe = estimate_pipeline_ms(
            prof, board, preset.width, preset.height, cam_cfg.pixel_format,
            passes=passes, xclk_mhz=cam_cfg.xclk_mhz, base_capture_ms=preset.capture_ms,
            budget_s=args.budget_s,
        )
        print(format_profile_report(prof, board, pipeline=pipe))
        return

    runner = _build_runner(args)
    emu = OV2640Emulator(source=args.source, config=cam_cfg, board=board)
    emu.open()
    pacing = not args.no_pace
    prec_idx = PRECISIONS.index(args.precision)
    use_tiles = isinstance(runner, TiledRunner)
    last_loop_t = time.perf_counter()

    try:
        while True:
            t_start = time.perf_counter()
            frame = emu.grab_emulated(timeout_s=3.0)
            if frame is None:
                continue
            active_runner = runner if use_tiles or not isinstance(runner, TiledRunner) else runner._inner
            res = active_runner.run(frame.image_bgr)
            dets = res.detections

            cur_preset = cam_cfg.current_preset()
            prof = build_profile(PRECISIONS[prec_idx], frame.fb_bytes)
            pipe = estimate_pipeline_ms(
                prof, board, cur_preset.width, cur_preset.height, cam_cfg.pixel_format,
                passes=res.passes, xclk_mhz=cam_cfg.xclk_mhz, base_capture_ms=cur_preset.capture_ms,
                budget_s=args.budget_s,
            )
            now = time.perf_counter()
            host_fps = 1.0 / max(1e-3, now - last_loop_t)
            last_loop_t = now
            stats = LoopStats(
                sim_fps=1000.0 / max(1.0, pipe.total_ms),
                host_fps=host_fps,
                capture_ms=frame.capture_ms,
                preprocess_ms=pipe.preprocess_ms,
                infer_sim_ms=pipe.detect_ms,
                infer_host_ms=res.host_ms,
                total_sim_ms=pipe.total_ms,
                budget_ms=args.budget_s * 1000.0,
                pacing_enabled=pacing,
                runner_name=active_runner.name,
                summary_text=res.summary,
            )
            wins = runner.last_windows if (use_tiles and isinstance(runner, TiledRunner)) else None
            hud = render_hud(frame, dets, board, cam_cfg, prof, stats, tile_windows=wins)

            if args.save_snapshot is not None:
                args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_snapshot), hud)
                print(format_profile_report(prof, board, pipeline=pipe))
                print(f"Saved snapshot -> {args.save_snapshot} ({len(dets)} dets)")
                return

            cv2.imshow("ESP32-S3-CAM Head Counter Simulator", hud)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            wait_ms = max(1, int(min(1000.0, pipe.total_ms - elapsed_ms))) if pacing else 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                cam_cfg.cycle_preset()
            elif key in (ord("f"), ord("F")):
                cam_cfg.cycle_format()
            elif key in (ord("x"), ord("X")):
                cam_cfg.cycle_xclk()
            elif key in (ord("t"), ord("T")) and isinstance(runner, TiledRunner):
                use_tiles = not use_tiles
            elif key in (ord("d"), ord("D")):
                cam_cfg.apply_degradation = not cam_cfg.apply_degradation
            elif key in (ord("n"), ord("N")):
                cam_cfg.sensor_noise = not cam_cfg.sensor_noise
            elif key in (ord("p"), ord("P")):
                pacing = not pacing
            elif key in (ord("b"), ord("B")):
                prec_idx = (prec_idx + 1) % len(PRECISIONS)
            elif key in (ord("s"), ord("S")):
                out = Path(f"snapshot_{int(time.time())}.png")
                cv2.imwrite(str(out), hud)
                print(f"Saved {out}")
    finally:
        emu.close()
        if args.save_snapshot is None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
