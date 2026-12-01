"""Shared constants, scene grouping/splits, and label helpers for the seated-head pipeline."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from esp32s3_sim.tiling import TILE_SIZE, TRIGGER_CONF, validate_imgsz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
SEATED_DOMAINS: tuple[str, ...] = ("PartA", "PartB", "bus")
ALL_DOMAINS: tuple[str, ...] = (*SEATED_DOMAINS, "neg")
MATCH_IOU = 0.45  # GT matching / NMS IoU used by every metric.
NEG_FP_CAP = 0.05  # Max false heads per empty scene a selected config may produce.
THRESHOLDS_FILENAME = "thresholds.json"  # Per-model conf/trigger note saved inside weights/.
TESTED_ULTRALYTICS = "8.4."  # Trainer/distillation hooks rely on these internals.
_CLIP_RE = re.compile(r"^(.+?)_f\d+_")  # Roboflow video-frame stems: '<clip>_f<frame>_jpg.rf.<hash>'.


def stable_bucket(key: str) -> float:
    """Map a string to a deterministic float in [0, 1)."""
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / float(0x100000000)


def clip_id(raw_stem: str) -> str:
    """Return the source video clip of a frame stem (or the stem itself for stills/screenshots)."""
    m = _CLIP_RE.match(raw_stem)
    return m.group(1) if m else raw_stem


def scene_domain(name: str) -> str:
    """Return the evaluation domain ('PartA', 'PartB', 'bus', 'neg', 'ch', 'extra') of a scene file/stem."""
    prefix = Path(name).name.split("_")[0]
    return {"xhead": "extra"}.get(prefix, prefix)


def scene_group(stem: str) -> str:
    """Group near-duplicate scenes (same bus clip / nearby SCUT frame block) so they never straddle splits."""
    domain = scene_domain(stem)
    if domain in ("bus", "extra"):
        return f"{domain}:{clip_id(stem.split('_', 2)[-1])}"  # Strip 'bus_00012_' enumeration prefix.
    if domain in ("PartA", "PartB"):
        idx = stem.split("_", 1)[-1]
        return f"{domain}:{int(idx) // 25}" if idx.isdigit() else stem
    return stem


def eval_subset(stem: str) -> str:
    """Assign a validation scene to 'tune' (selection) or 'test' (reporting only), grouped by scene_group."""
    return "tune" if stable_bucket(f"tune:{scene_group(stem)}") < 0.5 else "test"


def list_val_scenes(yolo_root: Path, subset: str = "tune") -> list[tuple[Path, Path]]:
    """List (image, label) pairs of full-resolution val scenes in subset 'tune', 'test', or 'all'."""
    img_dir = yolo_root / "full_val" / "head" / "images" / "val"
    lbl_dir = yolo_root / "full_val" / "head" / "labels" / "val"
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing {img_dir}. Run train/prepare_datasets.py first.")
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if subset != "all":
        imgs = [p for p in imgs if eval_subset(p.stem) == subset]
    return [(p, lbl_dir / f"{p.stem}.txt") for p in imgs]


def yolo_lines_to_xyxy(lines: list[str], img_w: int, img_h: int) -> np.ndarray:
    """Decode normalized YOLO label lines into an (N, 4) pixel xyxy array (class column ignored)."""
    rows: list[list[float]] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 5:
            xc, yc, bw, bh = (float(v) for v in parts[1:5])
            rows.append([(xc - 0.5 * bw) * img_w, (yc - 0.5 * bh) * img_h, (xc + 0.5 * bw) * img_w, (yc + 0.5 * bh) * img_h])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)


def load_label_xyxy(lbl_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load a YOLO label file into pixel xyxy boxes (empty array if the file is missing)."""
    if not lbl_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    return yolo_lines_to_xyxy(lbl_path.read_text(encoding="utf-8").splitlines(), img_w, img_h)


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the (N, M) IoU matrix between two xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def greedy_match(iou_rows: np.ndarray, iou_thr: float = MATCH_IOU) -> np.ndarray:
    """Greedily match score-ordered detections (rows) to GT; return matched GT index per row (-1 = none)."""
    n_det, n_gt = iou_rows.shape
    out = np.full((n_det,), -1, dtype=np.int64)
    if n_gt == 0:
        return out
    free = np.ones((n_gt,), dtype=bool)
    for i in range(n_det):
        cand = np.where(free, iou_rows[i], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            out[i] = g
            free[g] = False
    return out


def dataset_imgsz(yolo_root: Path, override: int | None = None) -> int:
    """Resolve detector imgsz from CLI override, build_info.json, or TILE_SIZE default."""
    if override is not None:
        return validate_imgsz(override)
    info = yolo_root / "build_info.json"
    if info.exists():
        data = json.loads(info.read_text(encoding="utf-8"))
        if "imgsz" in data:
            return validate_imgsz(int(data["imgsz"]))
    return TILE_SIZE


def check_ultralytics_version() -> None:
    """Warn when the installed Ultralytics differs from the version the trainer hooks were tested on."""
    import ultralytics

    if not ultralytics.__version__.startswith(TESTED_ULTRALYTICS):
        warnings.warn(
            f"ultralytics {ultralytics.__version__} != tested {TESTED_ULTRALYTICS}x; "
            "verify trainer/distillation hooks before trusting training results.",
            stacklevel=2,
        )


def recommend_trigger_conf(trigger_rows: list[dict[str, Any]], default: float = TRIGGER_CONF, max_miss_ratio: float = 0.01) -> float:
    """Pick the highest Pass-1 trigger conf that misses <= max_miss_ratio of occupied scenes."""
    best = float(default)
    for row in sorted(trigger_rows, key=lambda r: float(r.get("trigger", 0.0))):
        occ = int(row.get("occupied_scenes", 0))
        missed = int(row.get("occupied_no_zoom", 0))
        if occ > 0 and (missed / float(occ)) <= max_miss_ratio:
            best = float(row["trigger"])
    return round(best, 4)


def save_weights_thresholds(
    weights_path: Path,
    *,
    conf: float,
    trigger_conf: float = TRIGGER_CONF,
    iou: float = MATCH_IOU,
    imgsz: int | None = None,
    source: str = "",
    recommended_trigger_conf: float | None = None,
    metrics: dict[str, Any] | None = None,
    quant: dict[str, Any] | None = None,
    history_only: bool = False,
) -> Path:
    """Write or update weights/thresholds.json; history_only records a result without changing the deployed values."""
    weights_dir = weights_path if weights_path.is_dir() else weights_path.parent
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_path = weights_dir / THRESHOLDS_FILENAME
    data: dict[str, Any] = {}
    if out_path.exists():
        try:
            data = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if history_only:
        if source and metrics:
            clean = {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in metrics.items()}
            data.setdefault("history", {})[source] = {"conf": round(float(conf), 4), "trigger_conf": round(float(trigger_conf), 4), **clean}
        out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return out_path
    data["conf"] = round(float(conf), 4)
    data["trigger_conf"] = round(float(trigger_conf), 4)
    data["iou"] = round(float(iou), 4)
    if imgsz is not None:
        data["imgsz"] = int(imgsz)
    if recommended_trigger_conf is not None:
        data["recommended_trigger_conf"] = round(float(recommended_trigger_conf), 4)
    if quant is not None:
        data["quant"] = quant  # train.espdl_quant.QuantConfig used for best.espdl; tests rebuild the same graph.
    if source:
        data["source"] = source
    data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    if metrics:
        clean = {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in metrics.items()}
        data["metrics"] = clean
        history = data.setdefault("history", {})
        if source:
            history[source] = {"conf": data["conf"], "trigger_conf": data["trigger_conf"], **clean}
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_weights_thresholds(path: Path) -> dict[str, Any] | None:
    """Load thresholds.json from a weights file, weights/ folder, or thresholds.json path."""
    p = Path(path)
    cand = p if p.name == THRESHOLDS_FILENAME else (p / THRESHOLDS_FILENAME if p.is_dir() else p.parent / THRESHOLDS_FILENAME)
    if not cand.exists():
        return None
    return json.loads(cand.read_text(encoding="utf-8"))
