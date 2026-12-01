"""Shared letterboxing, SAHI tile windowing, and IoU/IoS box merging."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

# Deployment pipeline defaults shared by dataset prep, training fitness, evaluation, and the simulator.
TILE_SIZE = 256  # Default detector input side (supports any stride-32 size, e.g. 256, 288, 320).
VALID_TILE_SIZES: tuple[int, ...] = (256, 288, 320)
TILE_OVERLAP = 0.20  # Overlap between adjacent zoom tiles.
GUIDED_MAX_TILES = 4  # Max Pass-2 zoom tiles per frame (1-5 passes total).
TRIGGER_CONF = 0.10  # Pass-1 overview confidence that triggers zooming.
MIN_PROPOSAL_CONF = 0.10  # Lowest detector conf cached for threshold sweeps.


def validate_imgsz(imgsz: int, stride: int = 32) -> int:
    """Validate that imgsz is a positive multiple of the detector stride (e.g. 256, 288, 320)."""
    if imgsz < stride or imgsz % stride != 0:
        nearest = max(stride, int(round(imgsz / stride)) * stride)
        raise ValueError(f"imgsz={imgsz} must be divisible by stride {stride} (nearest valid: {nearest}).")
    return int(imgsz)


@dataclass(frozen=True)
class TileWindow:
    """Source-frame crop rectangle used during SAHI tiled training and inference."""

    x1: int
    y1: int
    x2: int
    y2: int
    is_overview: bool = False


def parse_tiles_arg(spec: str) -> tuple[int, int]:
    """Parse a 'CxR' grid specification such as '2x2' or '3x2' into (cols, rows)."""
    cleaned = spec.strip().lower()
    if "x" not in cleaned:
        raise ValueError(f"Invalid --tiles '{spec}'. Expected 'CxR' format such as '2x2'.")
    c_str, r_str = cleaned.split("x", 1)
    cols, rows = int(c_str), int(r_str)
    if cols < 1 or rows < 1:
        raise ValueError(f"Grid dimensions must be >= 1, got {cols}x{rows}.")
    return cols, rows


def count_tile_passes(cols: int, rows: int, include_overview: bool) -> int:
    """Return total sequential detector passes per frame for a CxR grid."""
    if cols == 1 and rows == 1:
        return 1
    return cols * rows + (1 if include_overview else 0)


def compute_tile_windows(
    width: int,
    height: int,
    cols: int = 2,
    rows: int = 2,
    overlap: float = 0.20,
    include_overview: bool = True,
) -> list[TileWindow]:
    """Generate overlapping CxR tile windows plus an optional full-frame overview pass."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {width}x{height}.")
    if cols == 1 and rows == 1:
        return [TileWindow(0, 0, width, height, is_overview=True)]

    ov = max(0.0, min(0.50, float(overlap)))  # Clamp overlap ratio to [0.0, 0.5].
    tile_w = width if cols == 1 else min(width, max(16, int(round(width / (cols - (cols - 1) * ov)))))
    tile_h = height if rows == 1 else min(height, max(16, int(round(height / (rows - (rows - 1) * ov)))))

    xs = [0] if cols == 1 else [int(round(i * (width - tile_w) / (cols - 1))) for i in range(cols)]
    ys = [0] if rows == 1 else [int(round(j * (height - tile_h) / (rows - 1))) for j in range(rows)]

    windows = [
        TileWindow(x0, y0, min(width, x0 + tile_w), min(height, y0 + tile_h), is_overview=False)
        for y0 in ys
        for x0 in xs
    ]
    if include_overview:
        windows.append(TileWindow(0, 0, width, height, is_overview=True))
    return windows


def compute_guided_roi_windows(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray | None,
    width: int,
    height: int,
    overlap: float = 0.20,
    max_zoom_tiles: int = 4,
    small_ratio: float = 0.10,
    ambig_high: float = 0.45,
    pad_x: float = 0.08,
    pad_y: float = 0.10,
    allow_split: bool = True,
) -> list[TileWindow]:
    """Build 0..max_zoom_tiles coarse-to-fine ROI zoom windows around occupied/small regions."""
    if len(boxes_xyxy) == 0 or max_zoom_tiles <= 0:
        return []
    ws = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
    hs = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    max_dim = float(max(width, height))
    small_mask = np.maximum(ws, hs) < (small_ratio * max_dim)

    if scores is not None:
        ambig_mask = scores < ambig_high  # Low/medium-confidence proposals worth zooming into.
        if len(boxes_xyxy) <= 3 and not np.any(small_mask) and not np.any(ambig_mask):
            return []  # Close-up scene with large confident subjects -> skip zoom to avoid seams.
        focus_mask = small_mask | ambig_mask
        pts = boxes_xyxy[focus_mask] if np.any(focus_mask) else boxes_xyxy
    else:
        pts = boxes_xyxy  # Ground-truth mode during dataset preparation uses all labeled boxes.

    # Split seated rows separated by a wide empty vertical aisle into two tighter cluster ROIs.
    if allow_split and len(pts) >= 2 and max_zoom_tiles >= 2:
        order = np.argsort(pts[:, 0])
        sorted_pts = pts[order]
        cum_max_x2 = np.maximum.accumulate(sorted_pts[:, 2])  # Rightmost edge of left prefix cluster.
        gaps = sorted_pts[1:, 0] - cum_max_x2[:-1]  # True empty horizontal aisle gap between clusters.
        gap_idx = int(np.argmax(gaps))
        if gaps[gap_idx] >= 0.22 * width:
            left_pts = sorted_pts[: gap_idx + 1]
            right_pts = sorted_pts[gap_idx + 1 :]
            budget_l = max(1, min(max_zoom_tiles - 1, int(round(max_zoom_tiles * len(left_pts) / len(pts)))))
            budget_r = max_zoom_tiles - budget_l
            return compute_guided_roi_windows(
                left_pts, None, width, height, overlap, budget_l, small_ratio, ambig_high, pad_x, pad_y, False
            ) + compute_guided_roi_windows(
                right_pts, None, width, height, overlap, budget_r, small_ratio, ambig_high, pad_x, pad_y, False
            )

    rx1 = max(0, int(round(float(np.min(pts[:, 0])) - pad_x * width)))
    ry1 = max(0, int(round(float(np.min(pts[:, 1])) - pad_y * height)))
    rx2 = min(width, int(round(float(np.max(pts[:, 2])) + pad_x * width)))
    ry2 = min(height, int(round(float(np.max(pts[:, 3])) + pad_y * height)))
    min_roi = min(64, width, height)  # Guarantee valid non-degenerate ROI crop dimensions.
    if rx2 - rx1 < min_roi:
        cx = 0.5 * (rx1 + rx2)
        rx1 = max(0, min(width - min_roi, int(round(cx - 0.5 * min_roi))))
        rx2 = min(width, rx1 + min_roi)
    if ry2 - ry1 < min_roi:
        cy = 0.5 * (ry1 + ry2)
        ry1 = max(0, min(height - min_roi, int(round(cy - 0.5 * min_roi))))
        ry2 = min(height, ry1 + min_roi)
    roi_w = max(1, rx2 - rx1)
    roi_h = max(1, ry2 - ry1)

    if len(pts) <= 2 and max(roi_w, roi_h) <= 0.45 * max_dim:
        return [TileWindow(rx1, ry1, rx2, ry2, is_overview=False)]

    aspect = roi_w / float(max(1, roi_h))
    if aspect >= 2.2:
        cols, rows = min(4, max_zoom_tiles), 1
    elif aspect >= 1.5 and len(pts) <= 10:
        cols, rows = min(3, max_zoom_tiles), 1
    elif max_zoom_tiles == 1:
        cols, rows = 1, 1
    elif max_zoom_tiles == 2:
        cols, rows = (2, 1) if aspect >= 1.0 else (1, 2)
    elif max_zoom_tiles == 3:
        cols, rows = 3, 1
    else:
        cols, rows = 2, 2

    sub_wins = compute_tile_windows(roi_w, roi_h, cols=cols, rows=rows, overlap=overlap, include_overview=False)
    return [
        TileWindow(rx1 + sw.x1, ry1 + sw.y1, min(width, rx1 + sw.x2), min(height, ry1 + sw.y2), is_overview=False)
        for sw in sub_wins
    ]


def filter_internal_seam_fragments(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    cls_ids: np.ndarray,
    win: TileWindow,
    frame_w: int,
    frame_h: int,
    large_ratio: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop large partial detections clipped by internal tile borders (covered whole by overview)."""
    if len(boxes_xyxy) == 0 or win.is_overview:
        return boxes_xyxy, scores, cls_ids
    tw = max(1, win.x2 - win.x1)
    th = max(1, win.y2 - win.y1)
    margin_x = max(3.0, 0.015 * tw)  # Horizontal proximity threshold to internal tile seam.
    margin_y = max(3.0, 0.015 * th)  # Vertical proximity threshold to internal tile seam.
    size_cut = large_ratio * float(max(frame_w, frame_h))
    keep = np.ones((len(boxes_xyxy),), dtype=bool)
    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = boxes_xyxy[i]
        touches_int = (
            (win.x1 > 0 and x1 <= win.x1 + margin_x)
            or (win.x2 < frame_w and x2 >= win.x2 - margin_x)
            or (win.y1 > 0 and y1 <= win.y1 + margin_y)
            or (win.y2 < frame_h and y2 >= win.y2 - margin_y)
        )
        if touches_int and max(x2 - x1, y2 - y1) >= size_cut:
            keep[i] = False
    return boxes_xyxy[keep], scores[keep], cls_ids[keep]


def letterbox_bgr(
    img: np.ndarray,
    target_size: int = 256,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Resize BGR image preserving aspect ratio and pad to (target_size, target_size)."""
    h, w = img.shape[:2]
    scale = min(target_size / float(max(1, w)), target_size / float(max(1, h)))  # Isotropic resize factor.
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    pad_x = (target_size - new_w) // 2  # Left letterbox border in pixels.
    pad_y = (target_size - new_h) // 2  # Top letterbox border in pixels.
    if new_w == target_size and new_h == target_size:
        return resized, scale, 0, 0
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def unletterbox_xyxy(
    boxes: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> np.ndarray:
    """Map (N, 4) xyxy boxes from letterboxed space back to clamped full-frame coordinates."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = np.empty((len(boxes), 4), dtype=np.float32)
    out[:, 0] = np.clip((boxes[:, 0] - pad_x) / scale, 0.0, float(orig_w)) + offset_x
    out[:, 1] = np.clip((boxes[:, 1] - pad_y) / scale, 0.0, float(orig_h)) + offset_y
    out[:, 2] = np.clip((boxes[:, 2] - pad_x) / scale, 0.0, float(orig_w)) + offset_x
    out[:, 3] = np.clip((boxes[:, 3] - pad_y) / scale, 0.0, float(orig_h)) + offset_y
    return out


def merge_boxes_nms_ios(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    cls_ids: np.ndarray,
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.75,
    max_det: int = 300,
) -> np.ndarray:
    """Return kept indices sorted by descending score using per-class IoU + IoS suppression."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    areas = np.maximum(1.0, (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]))
    kept: list[int] = []

    for idx in order.tolist():
        if len(kept) >= max_det:
            break
        cid = int(cls_ids[idx])
        same = [k for k in kept if int(cls_ids[k]) == cid]
        if same:
            k_arr = np.array(same, dtype=np.int64)
            k_boxes = boxes_xyxy[k_arr]
            bx = boxes_xyxy[idx]
            ix1 = np.maximum(bx[0], k_boxes[:, 0])
            iy1 = np.maximum(bx[1], k_boxes[:, 1])
            ix2 = np.minimum(bx[2], k_boxes[:, 2])
            iy2 = np.minimum(bx[3], k_boxes[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            k_areas = areas[k_arr]
            iou = inter / (areas[idx] + k_areas - inter + 1e-6)
            ios = inter / (np.minimum(areas[idx], k_areas) + 1e-6)  # Suppress seam fragments inside full boxes.
            if bool(np.any((iou >= iou_thresh) | (ios >= ios_thresh))):
                continue
        kept.append(idx)

    return np.array(kept, dtype=np.int64)


def _run_window_batches(
    model,
    frames_bgr: list[np.ndarray],
    windows_per_frame: list[list[TileWindow]],
    imgsz: int,
    conf: float,
    iou: float,
    classes: list[int] | None,
    device: str,
    tile_batch: int,
    max_det: int,
    anti_frag_gate: bool,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], list[list[np.ndarray]]]:
    """Run batched YOLO inference over per-frame TileWindow lists and return unletterboxed parts."""
    tile_imgs: list[np.ndarray] = []
    tile_meta: list[tuple[int, TileWindow, float, int, int, int, int]] = []
    for frame_idx, (frame, wins) in enumerate(zip(frames_bgr, windows_per_frame)):
        for win in wins:
            crop = frame[win.y1 : win.y2, win.x1 : win.x2]
            if crop.size == 0:
                continue
            lb, scale, pad_x, pad_y = letterbox_bgr(crop, target_size=imgsz)
            tile_imgs.append(lb)
            tile_meta.append((frame_idx, win, scale, pad_x, pad_y, win.x2 - win.x1, win.y2 - win.y1))

    per_cls: list[list[np.ndarray]] = [[] for _ in frames_bgr]
    per_conf: list[list[np.ndarray]] = [[] for _ in frames_bgr]
    per_xyxy: list[list[np.ndarray]] = [[] for _ in frames_bgr]

    for start in range(0, len(tile_imgs), max(1, tile_batch)):
        chunk_imgs = tile_imgs[start : start + tile_batch]
        chunk_meta = tile_meta[start : start + tile_batch]
        preds = model.predict(
            source=chunk_imgs,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=classes,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for res, (f_idx, win, scale, pad_x, pad_y, tw, th) in zip(preds, chunk_meta):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            b_cls = res.boxes.cls.cpu().numpy().astype(np.int32)
            b_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
            b_xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            mapped = unletterbox_xyxy(b_xyxy, scale, pad_x, pad_y, tw, th, offset_x=win.x1, offset_y=win.y1)
            if anti_frag_gate:
                fh, fw = frames_bgr[f_idx].shape[:2]
                mapped, b_conf, b_cls = filter_internal_seam_fragments(mapped, b_conf, b_cls, win, fw, fh)
            if len(b_cls) > 0:
                per_cls[f_idx].append(b_cls)
                per_conf[f_idx].append(b_conf)
                per_xyxy[f_idx].append(mapped)
    return per_cls, per_conf, per_xyxy


def predict_tiled_yolo(
    model,
    frames_bgr: list[np.ndarray],
    imgsz: int = TILE_SIZE,
    cols: int = 2,
    rows: int = 2,
    overlap: float = TILE_OVERLAP,
    include_overview: bool = True,
    conf: float = 0.25,
    iou: float = 0.45,
    ios: float = 0.75,
    classes: list[int] | None = None,
    device: str = "0",
    tile_batch: int = 32,
    max_det: int = 300,
    zoom_strategy: str = "guided_roi",
    anti_frag_gate: bool = True,
    guided_max_tiles: int = GUIDED_MAX_TILES,
    guided_trigger_conf: float = TRIGGER_CONF,
    return_pass_stats: bool = False,
    windows_out: list | None = None,
):
    """Run batched SAHI guided-ROI (default) or fixed-grid tiled YOLO inference; return merged (cls, conf, xyxy).

    Each frame's output is sorted by descending confidence. The fixed grid ('2x2 + overview') exists for ablations.
    `model` is anything with an Ultralytics-style predict(source=[256x256 BGR tiles], conf, iou, ...) (YOLO, the
    simulator runners, the INT8 adapter). If `windows_out` is a list, each frame's executed windows are appended.
    """
    if not frames_bgr:
        return ([], 0) if return_pass_stats else []
    eff_ios = min(ios, 0.65) if anti_frag_gate else ios
    total_passes = 0  # Exact tile forward passes executed across frames_bgr.

    if zoom_strategy == "guided_roi":
        ov_wins = [[TileWindow(0, 0, f.shape[1], f.shape[0], is_overview=True)] for f in frames_bgr]
        total_passes += sum(len(w) for w in ov_wins)
        ov_conf = min(conf, guided_trigger_conf)  # Low overview conf catches small/ambiguous cues.
        per_cls, per_conf, per_xyxy = _run_window_batches(
            model, frames_bgr, ov_wins, imgsz, ov_conf, iou, classes, device, tile_batch, max_det, False
        )
        zoom_wins: list[list[TileWindow]] = []
        for f_idx, frame in enumerate(frames_bgr):
            fh, fw = frame.shape[:2]
            if per_xyxy[f_idx]:
                bx = np.concatenate(per_xyxy[f_idx], axis=0)
                sc = np.concatenate(per_conf[f_idx], axis=0)
                zoom_wins.append(compute_guided_roi_windows(bx, sc, fw, fh, overlap=overlap, max_zoom_tiles=guided_max_tiles))
            else:
                zoom_wins.append([])
        total_passes += sum(len(w) for w in zoom_wins)
        if windows_out is not None:
            windows_out.extend(o + z for o, z in zip(ov_wins, zoom_wins))
        z_cls, z_conf, z_xyxy = _run_window_batches(
            model, frames_bgr, zoom_wins, imgsz, conf, iou, classes, device, tile_batch, max_det, anti_frag_gate
        )
        for f_idx in range(len(frames_bgr)):
            if per_conf[f_idx]:
                # Filter Pass-1 overview detections back to requested conf before merging.
                ov_c = np.concatenate(per_cls[f_idx], axis=0)
                ov_s = np.concatenate(per_conf[f_idx], axis=0)
                ov_b = np.concatenate(per_xyxy[f_idx], axis=0)
                keep = ov_s >= conf
                per_cls[f_idx] = [ov_c[keep]] if np.any(keep) else []
                per_conf[f_idx] = [ov_s[keep]] if np.any(keep) else []
                per_xyxy[f_idx] = [ov_b[keep]] if np.any(keep) else []
            per_cls[f_idx].extend(z_cls[f_idx])
            per_conf[f_idx].extend(z_conf[f_idx])
            per_xyxy[f_idx].extend(z_xyxy[f_idx])
    else:
        fixed_wins = [
            compute_tile_windows(f.shape[1], f.shape[0], cols=cols, rows=rows, overlap=overlap, include_overview=include_overview)
            for f in frames_bgr
        ]
        total_passes += sum(len(w) for w in fixed_wins)
        if windows_out is not None:
            windows_out.extend(fixed_wins)
        per_cls, per_conf, per_xyxy = _run_window_batches(
            model, frames_bgr, fixed_wins, imgsz, conf, iou, classes, device, tile_batch, max_det, anti_frag_gate
        )

    outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f_idx in range(len(frames_bgr)):
        if not per_cls[f_idx]:
            outputs.append(
                (np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32), np.zeros((0, 4), dtype=np.float32))
            )
            continue
        all_cls = np.concatenate(per_cls[f_idx], axis=0)
        all_conf = np.concatenate(per_conf[f_idx], axis=0)
        all_xyxy = np.concatenate(per_xyxy[f_idx], axis=0)
        kept = merge_boxes_nms_ios(all_xyxy, all_conf, all_cls, iou_thresh=iou, ios_thresh=eff_ios, max_det=max_det)
        outputs.append((all_cls[kept], all_conf[kept], all_xyxy[kept]))
    return (outputs, total_passes) if return_pass_stats else outputs
