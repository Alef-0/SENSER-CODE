"""Inference backends (passthrough, ONNX, Ultralytics, and tiled SAHI)."""

from dataclasses import dataclass, field
from pathlib import Path
import time
import cv2
import numpy as np

from .tiling import (
    GUIDED_MAX_TILES,
    TILE_OVERLAP,
    TILE_SIZE,
    TRIGGER_CONF,
    TileWindow,
    compute_tile_windows,
    letterbox_bgr,
    merge_boxes_nms_ios,
    predict_tiled_yolo,
    unletterbox_xyxy,
)


@dataclass
class Detection:
    """Single head detection result on the OV2640 frame."""

    bbox: tuple[int, int, int, int]
    score: float
    label: str
    class_id: int = 0


@dataclass
class InferenceResult:
    """Unified output returned by a simulator backend."""

    detections: list[Detection] = field(default_factory=list)
    host_ms: float = 0.0
    summary: str = ""
    passes: int = 1


class BaseRunner:
    """Abstract interface for model execution inside the ESP32-S3 simulator."""

    name: str = "NONE"

    def run(self, frame_bgr: np.ndarray) -> InferenceResult:
        """Execute inference on an OV2640 BGR frame."""
        raise NotImplementedError


class PassthroughRunner(BaseRunner):
    """Camera-only runner used when no ML model is loaded."""

    name: str = "CAMERA ONLY"

    def run(self, frame_bgr: np.ndarray) -> InferenceResult:
        """Return empty detections with zero host compute time."""
        return InferenceResult(detections=[], host_ms=0.0, summary="No model loaded", passes=0)


class _NpTensor:
    """Minimal stand-in for a torch tensor so predict_tiled_yolo can call .cpu().numpy()."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_NpTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class TileResult:
    """Ultralytics-like per-tile result holding .boxes.{xyxy, conf, cls} in tile pixels."""

    class _Boxes:
        def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
            self.xyxy, self.conf, self.cls = _NpTensor(xyxy), _NpTensor(conf), _NpTensor(cls)
            self._n = len(conf)

        def __len__(self) -> int:
            return self._n

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.boxes = TileResult._Boxes(xyxy.astype(np.float32), conf.astype(np.float32), cls.astype(np.float32))


def _plain_nms(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, iou: float, max_det: int) -> np.ndarray:
    """Class-aware greedy IoU NMS; IoS merging is reserved for cross-tile fusion."""
    return merge_boxes_nms_ios(xyxy, conf, cls.astype(np.int32), iou_thresh=iou, ios_thresh=1.01, max_det=max_det)


def _to_detections(cls: np.ndarray, conf: np.ndarray, xyxy: np.ndarray, names: dict[int, str]) -> list[Detection]:
    """Convert (cls, conf, xyxy) arrays into Detection objects."""
    dets: list[Detection] = []
    for c, sc, b in zip(cls.tolist(), conf.tolist(), xyxy.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        if x2 > x1 and y2 > y1:
            dets.append(Detection(bbox=(x1, y1, x2, y2), score=float(sc), label=names.get(int(c), "head"), class_id=int(c)))
    return dets


class UltralyticsRunner(BaseRunner):
    """CPU/GPU runner for Ultralytics .pt models using INTER_AREA square letterboxing."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = TILE_SIZE,
        conf: float = 0.25,
        classes: list[int] | None = None,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.name = Path(model_path).name
        self._model = YOLO(str(model_path))
        self._imgsz = int(imgsz)
        self._conf = conf
        self._classes = classes
        self._device = device
        self.names = {int(k): str(v) for k, v in (self._model.names or {}).items()}

    def predict(
        self,
        source: list[np.ndarray],
        conf: float | None = None,
        iou: float = 0.45,
        max_det: int = 300,
        **_,
    ) -> list:
        """Run pre-letterboxed square tiles (the interface predict_tiled_yolo expects)."""
        return self._model.predict(
            source,
            imgsz=self._imgsz,
            conf=self._conf if conf is None else conf,
            iou=iou,
            classes=self._classes,
            max_det=max_det,
            device=self._device,
            verbose=False,
        )

    def run(self, frame_bgr: np.ndarray, conf_override: float | None = None) -> InferenceResult:
        """Single-pass inference on the whole frame."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        tile, scale, pad_x, pad_y = letterbox_bgr(frame_bgr, target_size=self._imgsz)
        res = self.predict([tile], conf=conf_override)[0]
        b = res.boxes
        xyxy = unletterbox_xyxy(b.xyxy.cpu().numpy(), scale, pad_x, pad_y, w, h)
        dets = _to_detections(b.cls.cpu().numpy(), b.conf.cpu().numpy(), xyxy, self.names)
        return InferenceResult(detections=dets, host_ms=(time.perf_counter() - t0) * 1000.0, summary=f"{len(dets)} head(s)", passes=1)


def _preprocess_onnx_image(
    frame_bgr: np.ndarray,
    input_shape: tuple[int, ...],
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox and format a BGR frame to match an ONNX NCHW or NHWC tensor."""
    if len(input_shape) != 4:
        raise ValueError(f"Expected 4D image input, got shape {input_shape}")
    if input_shape[1] in (1, 3):  # NCHW vs NHWC layout.
        _, c, h, w = input_shape
        nchw = True
    else:
        _, h, w, c = input_shape
        nchw = False
    h = h if h > 0 else frame_bgr.shape[0]
    w = w if w > 0 else frame_bgr.shape[1]
    if h == w:
        resized, scale, pad_x, pad_y = letterbox_bgr(frame_bgr, target_size=w)
    else:
        resized = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        scale, pad_x, pad_y = min(w / float(frame_bgr.shape[1]), h / float(frame_bgr.shape[0])), 0, 0
    arr = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[..., None] if c == 1 else cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = arr.astype(np.float32) / 255.0
    if nchw:
        arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0), scale, pad_x, pad_y


class OnnxRunner(BaseRunner):
    """CPU ONNX Runtime runner for classification or YOLO (decoded (1, 4+C, N) output) models."""

    def __init__(
        self,
        model_path: str | Path,
        task: str = "yolo",
        conf: float = 0.25,
        person_only: bool = False,
        imgsz: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.name = Path(model_path).name
        self._task = task
        self._conf = conf
        self._person_only = person_only
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2  # Mirror dual-core Xtensa LX7.
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_shape = tuple(d if isinstance(d, int) and d > 0 else -1 for d in inp.shape)
        inferred = self._input_shape[2] if len(self._input_shape) == 4 and self._input_shape[1] in (1, 3) else self._input_shape[1]
        self._imgsz = int(imgsz or (inferred if inferred > 0 else TILE_SIZE))
        self.names = {0: "head"} if person_only else {}

    def _raw_boxes(self, raw: np.ndarray, conf: float, iou: float, max_det: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode a YOLO11/v8 (1, 4+C, N) output into NMS-filtered (xyxy, conf, cls) in input pixels."""
        empty = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32))
        arr = np.squeeze(raw, axis=0)
        if arr.ndim != 2:
            return empty
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T  # (N, 4+C)
        if arr.shape[1] < 5:
            return empty
        scores_all = arr[:, 4:]
        cls = np.argmax(scores_all, axis=1).astype(np.int32)
        scores = scores_all[np.arange(len(arr)), cls].astype(np.float32)
        keep = scores >= conf
        if self._person_only:
            keep &= cls == 0
        if not np.any(keep):
            return empty
        xywh, scores, cls = arr[keep, :4], scores[keep], cls[keep]
        xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1).astype(np.float32)
        k = _plain_nms(xyxy, scores, cls, iou, max_det)
        return xyxy[k], scores[k], cls[k]

    def predict(self, source: list[np.ndarray], conf: float | None = None, iou: float = 0.45, max_det: int = 300, **_) -> list[TileResult]:
        """Run pre-letterboxed square tiles (the interface predict_tiled_yolo expects)."""
        out = []
        for tile in source:
            tensor, _, _, _ = _preprocess_onnx_image(tile, self._input_shape)
            raw = self._session.run(None, {self._input_name: tensor})[0]
            out.append(TileResult(*self._raw_boxes(raw, self._conf if conf is None else conf, iou, max_det)))
        return out

    def run(self, frame_bgr: np.ndarray, conf_override: float | None = None) -> InferenceResult:
        """Execute single-pass ONNX Runtime CPU inference and decode task outputs."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = _preprocess_onnx_image(frame_bgr, self._input_shape)
        outputs = self._session.run(None, {self._input_name: tensor})
        host_ms = (time.perf_counter() - t0) * 1000.0
        dets: list[Detection] = []
        summary = f"out[0]={tuple(outputs[0].shape)}"
        if self._task == "classify" and outputs:
            logits = outputs[0].reshape(-1)
            probs = np.exp(logits - np.max(logits))
            probs = probs / np.sum(probs)
            top_id = int(np.argmax(probs))
            summary = f"cls {top_id}: {probs[top_id]:.2f}"
        elif self._task in ("yolo", "person", "head") and outputs:
            xyxy, conf, cls = self._raw_boxes(outputs[0], self._conf if conf_override is None else conf_override, 0.45, 300)
            dets = _to_detections(cls, conf, unletterbox_xyxy(xyxy, scale, pad_x, pad_y, w, h), self.names)
            summary = f"{len(dets)} head(s)"
        return InferenceResult(detections=dets, host_ms=host_ms, summary=summary, passes=1)


class TiledRunner(BaseRunner):
    """SAHI runner calling predict_tiled_yolo with the inner runner's configured imgsz."""

    def __init__(
        self,
        inner: BaseRunner,
        cols: int = 2,
        rows: int = 2,
        overlap: float = TILE_OVERLAP,
        include_overview: bool = True,
        zoom_strategy: str = "guided_roi",
        anti_frag_gate: bool = True,
        guided_max_tiles: int = GUIDED_MAX_TILES,
        guided_trigger_conf: float = TRIGGER_CONF,
        imgsz: int | None = None,
    ) -> None:
        if not hasattr(inner, "predict"):
            raise TypeError(f"{type(inner).__name__} has no predict(); TiledRunner needs a YOLO-style runner.")
        self._inner = inner
        self._imgsz = int(imgsz or getattr(inner, "_imgsz", TILE_SIZE))
        self.cols, self.rows, self.overlap, self.include_overview = cols, rows, overlap, include_overview
        self.zoom_strategy, self.anti_frag_gate = zoom_strategy, anti_frag_gate
        self.guided_max_tiles, self.guided_trigger_conf = guided_max_tiles, guided_trigger_conf
        self.last_windows: list[TileWindow] = []
        self.last_passes: int = 1
        if zoom_strategy == "guided_roi":
            self.name = f"{inner.name} [{self._imgsz} guided<={guided_max_tiles + 1}p]"
        else:
            ov_tag = "+ov" if (include_overview and not (cols == 1 and rows == 1)) else ""
            self.name = f"{inner.name} [{self._imgsz} {cols}x{rows}{ov_tag}]"

    def windows_for_shape(self, width: int, height: int) -> list[TileWindow]:
        """Windows executed on the last frame (fixed grid before the first frame)."""
        if self.last_windows:
            return self.last_windows
        return compute_tile_windows(width, height, cols=self.cols, rows=self.rows, overlap=self.overlap, include_overview=self.include_overview)

    def run(self, frame_bgr: np.ndarray) -> InferenceResult:
        """Run guided-ROI or fixed SAHI through predict_tiled_yolo and return merged detections."""
        t0 = time.perf_counter()
        windows: list[list[TileWindow]] = []
        outs, passes = predict_tiled_yolo(
            self._inner,
            [frame_bgr],
            imgsz=self._imgsz,
            cols=self.cols,
            rows=self.rows,
            overlap=self.overlap,
            include_overview=self.include_overview,
            conf=float(getattr(self._inner, "_conf", 0.25)),
            device=str(getattr(self._inner, "_device", "cpu")),
            zoom_strategy=self.zoom_strategy,
            anti_frag_gate=self.anti_frag_gate,
            guided_max_tiles=self.guided_max_tiles,
            guided_trigger_conf=self.guided_trigger_conf,
            return_pass_stats=True,
            windows_out=windows,
        )
        self.last_windows, self.last_passes = (windows[0] if windows else []), passes
        cls, conf, xyxy = outs[0]
        dets = _to_detections(cls, conf, xyxy, getattr(self._inner, "names", {}) or {})
        return InferenceResult(
            detections=dets,
            host_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"{len(dets)} head(s) ({passes}p)",
            passes=passes,
        )
