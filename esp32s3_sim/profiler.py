"""Static ONNX/PyTorch model profiler and calibrated ESP32-S3 roofline estimator."""

from dataclasses import dataclass, field
import math
from pathlib import Path

from .hardware import BoardSpec, camera_dma_check, estimate_preprocess_ms

# Operators natively supported by Espressif ESP-DL (v3.x) on ESP32-S3.
ESP_DL_SUPPORTED_OPS: set[str] = {
    "Add", "AveragePool", "BatchNormalization", "Cast", "Clip", "Concat", "Constant",
    "ConstantOfShape", "Conv", "ConvInteger", "ConvTranspose", "DequantizeLinear",
    "Div", "Dropout", "Elu", "Equal", "Exp", "Flatten", "Gather", "Gemm",
    "GlobalAveragePool", "GlobalMaxPool", "HardSigmoid", "HardSwish", "Identity",
    "LeakyRelu", "Log", "MatMul", "Max", "MaxPool", "Min", "Mul", "Neg", "Pad",
    "Pow", "PRelu", "QLinearAdd", "QLinearConv", "QLinearMatMul", "QuantizeLinear",
    "ReduceMean", "Relu", "Reshape", "Resize", "Shape", "Sigmoid", "Slice",
    "Softmax", "Split", "Sqrt", "Squeeze", "Sub", "Tanh", "Transpose", "Unsqueeze",
}

NON_SIMD_HEAVY_OPS: set[str] = {
    "Sigmoid", "Softmax", "Resize", "Transpose", "Exp", "Pow", "Sqrt",
    "HardSwish", "Tanh", "Elu", "Div",
}


@dataclass
class LayerEstimate:
    """Estimated resource cost and latency for a single graph operator."""

    name: str
    op_type: str
    macs: int
    weight_bytes: int
    activation_bytes: int
    spills_to_psram: bool
    est_ms: float


@dataclass
class ModelProfile:
    """Static feasibility and latency estimate of a model on ESP32-S3-CAM."""

    model_path: str
    model_format: str
    precision: str
    input_shape: tuple[int, ...] = ()
    total_params: int = 0
    total_macs: int = 0
    weight_bytes: int = 0
    peak_activation_bytes: int = 0
    sram_used_bytes: int = 0
    psram_used_bytes: int = 0
    flash_used_bytes: int = 0
    est_compute_ms: float = 0.0
    est_memory_ms: float = 0.0
    est_overhead_ms: float = 0.0
    est_inference_ms: float = 0.0
    fits_sram_only: bool = True
    fits_psram: bool = True
    fits_flash: bool = True
    feasible: bool = True
    unsupported_ops: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    layers: list[LayerEstimate] = field(default_factory=list)


@dataclass
class PipelineEstimate:
    """End-to-end single-verification timing breakdown on ESP32-S3-CAM."""

    capture_ms: float
    preprocess_ms: float
    detect_ms: float
    total_ms: float
    passes: float
    budget_ms: float
    within_budget: bool
    dma_ok: bool
    dma_warning: str | None = None


def _bytes_per_element(precision: str) -> int:
    """Return tensor element width in bytes for target ESP-DL precision."""
    prec = precision.upper()
    if prec == "INT8":
        return 1
    if prec == "INT16":
        return 2
    return 4


def _precision_compute_scale(board: BoardSpec, precision: str) -> float:
    """Return compute throughput multiplier relative to INT8 PIE SIMD."""
    prec = precision.upper()
    if prec == "INT8":
        return 1.0
    if prec == "INT16":
        return board.int16_scale
    return board.fp32_scale


def _estimate_layer_ms(
    op_type: str,
    macs: int,
    weight_bytes: int,
    act_bytes: int,
    is_depthwise: bool,
    board: BoardSpec,
    precision: str,
    weights_in_psram: bool = False,
) -> tuple[float, float, float, bool]:
    """Compute roofline compute, memory, and overhead latency (ms) for one op."""
    working_set = weight_bytes + act_bytes  # Bytes actively touched by this layer.
    spills = working_set > int(board.sram_usable_bytes * 0.75)  # Activations exceed SRAM scratchpad.
    scale = _precision_compute_scale(board, precision)
    cpu_scale = max(0.15, board.cpu_mhz / 240.0)  # Clock scaling relative to 240 MHz nominal.

    if op_type in ("Conv", "QLinearConv", "ConvInteger", "ConvTranspose"):
        base_mmacs = board.int8_dwconv_mmacs if is_depthwise else board.int8_conv_mmacs
    elif op_type in ("Gemm", "MatMul", "QLinearMatMul"):
        base_mmacs = board.int8_gemm_mmacs
    else:
        base_mmacs = board.int8_dwconv_mmacs

    eff_mmacs = max(1.0, base_mmacs * scale * cpu_scale)
    if spills:
        eff_mmacs *= board.psram_compute_penalty
    elif weights_in_psram and weight_bytes > 0:
        eff_mmacs *= board.psram_weight_penalty

    compute_ms = (macs / (eff_mmacs * 1e6)) * 1000.0 if macs > 0 else 0.0
    memory_ms = 0.0
    if board.psram_bandwidth_mbs > 0:
        if spills:
            memory_ms = ((weight_bytes + act_bytes) / (board.psram_bandwidth_mbs * 1e6)) * 1000.0
        elif weights_in_psram and weight_bytes > 0:
            memory_ms = (weight_bytes / (board.psram_bandwidth_mbs * 1e6)) * 1000.0

    overhead_ms = board.op_overhead_ms / cpu_scale
    if op_type in NON_SIMD_HEAVY_OPS:
        overhead_ms += (board.non_simd_op_ms / cpu_scale) * (act_bytes / (64 * 1024) + 0.25)

    return compute_ms, memory_ms, overhead_ms, spills or (weights_in_psram and weight_bytes > 0)


def _finalize_profile(profile: ModelProfile, board: BoardSpec, camera_fb_bytes: int) -> ModelProfile:
    """Assign SRAM/PSRAM/Flash budgets and feasibility verdicts."""
    bpe = _bytes_per_element(profile.precision)
    profile.flash_used_bytes = int(profile.weight_bytes * 1.08) + 64 * 1024  # FlatBuffer overhead.

    runtime_sram = 48 * 1024  # ESP-DL interpreter + stack overhead.
    total_runtime_ram = profile.peak_activation_bytes + profile.weight_bytes + camera_fb_bytes
    sram_budget = board.sram_usable_bytes

    if total_runtime_ram + runtime_sram <= sram_budget:
        profile.sram_used_bytes = total_runtime_ram + runtime_sram
        profile.psram_used_bytes = 0
        profile.fits_sram_only = True
    else:
        profile.sram_used_bytes = min(sram_budget, runtime_sram + min(profile.peak_activation_bytes, 192 * 1024))
        profile.psram_used_bytes = total_runtime_ram - (profile.sram_used_bytes - runtime_sram)
        profile.fits_sram_only = False

    profile.fits_psram = profile.psram_used_bytes <= board.psram_usable_bytes
    profile.fits_flash = profile.flash_used_bytes <= board.flash_usable_bytes
    profile.feasible = profile.fits_psram and profile.fits_flash

    mib = 1024.0 * 1024.0
    if not profile.fits_flash:
        profile.warnings.append(
            f"Flash overflow: needs {profile.flash_used_bytes / mib:.2f} MiB > {board.flash_usable_mb:.1f} MiB usable."
        )
    if not profile.fits_psram:
        profile.warnings.append(
            f"RAM/PSRAM overflow: needs {profile.psram_used_bytes / mib:.2f} MiB PSRAM > {board.psram_usable_mb:.1f} MiB usable."
        )
    if not profile.fits_sram_only and board.psram_usable_bytes > 0:
        if profile.model_format == "none":
            profile.warnings.append("OV2640 frame buffer placed in external PSRAM.")
        else:
            profile.warnings.append("Activations/weights spill to external PSRAM (higher latency than SRAM).")
    if profile.precision.upper() == "FP32":
        profile.warnings.append("Simulating FP32: ESP32-S3 has no FP32 SIMD; quantize to INT8 via ESP-PPQ.")
    if profile.unsupported_ops:
        ops_str = ", ".join(sorted(set(profile.unsupported_ops))[:8])
        profile.warnings.append(f"Non-standard ESP-DL ops detected: {ops_str}")
    if bpe == 1 and profile.model_format == "pt":
        profile.warnings.append("PyTorch .pt runs in host FP32 while timing/memory simulate ESP-DL INT8.")
    return profile


def empty_camera_profile(board: BoardSpec, camera_fb_bytes: int, precision: str = "INT8") -> ModelProfile:
    """Build a baseline telemetry profile when running in camera-only mode."""
    profile = ModelProfile(model_path="none", model_format="none", precision=precision.upper())
    return _finalize_profile(profile, board, camera_fb_bytes)


def estimate_pipeline_ms(
    profile: ModelProfile,
    board: BoardSpec,
    src_w: int,
    src_h: int,
    pixel_format: str = "RGB565",
    passes: float = 1.0,
    xclk_mhz: float = 10.0,
    base_capture_ms: float = 165.0,
    budget_s: float = 10.0,
) -> PipelineEstimate:
    """Combine OV2640 capture, PSRAM crop/letterbox, and multi-pass detection latency."""
    dma = camera_dma_check(src_w, src_h, pixel_format, xclk_mhz, board, base_capture_ms=base_capture_ms)
    decode_ms = (6.5 + 88.5 * (src_w * src_h) / float(1600 * 1200)) if pixel_format.upper() == "JPEG" else 0.0
    capture_ms = dma.readout_ms + decode_ms
    dst_size = int(profile.input_shape[-1]) if len(profile.input_shape) >= 2 and profile.input_shape[-1] > 0 else 256
    prep_ms = estimate_preprocess_ms(src_w, src_h, dst_size, pixel_format, passes, board) if passes > 0 else 0.0
    detect_ms = profile.est_inference_ms * max(0.0, float(passes))
    total_ms = capture_ms + prep_ms + detect_ms
    budget_ms = budget_s * 1000.0
    return PipelineEstimate(
        capture_ms=capture_ms,
        preprocess_ms=prep_ms,
        detect_ms=detect_ms,
        total_ms=total_ms,
        passes=float(passes),
        budget_ms=budget_ms,
        within_budget=total_ms <= budget_ms,
        dma_ok=dma.ok,
        dma_warning=dma.warning,
    )


def _tensor_shape_from_vi(value_info) -> tuple[int, ...] | None:
    """Extract concrete positive integer dimensions from an ONNX ValueInfoProto."""
    ttype = value_info.type.tensor_type
    if not ttype.HasField("shape"):
        return None
    dims: list[int] = []
    for dim in ttype.shape.dim:
        dims.append(int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else 1)
    return tuple(dims) if dims else None


def profile_onnx_model(
    model_path: str | Path,
    board: BoardSpec,
    precision: str = "INT8",
    camera_fb_bytes: int = 0,
) -> ModelProfile:
    """Analyze an ONNX model graph for ESP32-S3 memory feasibility and latency."""
    import onnx
    from onnx import shape_inference

    path = Path(model_path)
    model = onnx.load(str(path))
    try:
        model = shape_inference.infer_shapes(model)
    except Exception:
        pass

    graph = model.graph
    bpe = _bytes_per_element(precision)
    shapes: dict[str, tuple[int, ...]] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        shp = _tensor_shape_from_vi(vi)
        if shp is not None:
            shapes[vi.name] = shp

    initializers: dict[str, tuple[int, ...]] = {}
    total_params = 0
    for init in graph.initializer:
        dims = tuple(int(d) for d in init.dims) if init.dims else (1,)
        initializers[init.name] = dims
        shapes[init.name] = dims
        total_params += math.prod(dims)

    weights_in_psram = (total_params * bpe) > int(board.sram_usable_bytes * 0.6)
    input_shape: tuple[int, ...] = ()
    for inp in graph.input:
        if inp.name not in initializers and inp.name in shapes:
            input_shape = shapes[inp.name]
            break

    last_use: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for name in node.input:
            if name and name not in initializers:
                last_use[name] = idx
    for out in graph.output:
        last_use[out.name] = len(graph.node)

    live_tensors: dict[str, int] = {}
    for inp in graph.input:
        if inp.name not in initializers and inp.name in shapes:
            live_tensors[inp.name] = math.prod(shapes[inp.name]) * bpe

    peak_act_bytes = sum(live_tensors.values())
    total_macs = 0
    total_c = total_m = total_o = 0.0
    unsupported: list[str] = []
    layers: list[LayerEstimate] = []

    for idx, node in enumerate(graph.node):
        op = node.op_type
        if op not in ESP_DL_SUPPORTED_OPS:
            unsupported.append(op)

        w_bytes = sum(math.prod(initializers[n]) * bpe for n in node.input if n in initializers)
        out_bytes = 0
        out_shape: tuple[int, ...] = ()
        for out_name in node.output:
            if out_name in shapes:
                sz = math.prod(shapes[out_name]) * bpe
                out_bytes += sz
                live_tensors[out_name] = sz
                if not out_shape:
                    out_shape = shapes[out_name]

        in_bytes = sum(math.prod(shapes[n]) * bpe for n in node.input if n not in initializers and n in shapes)
        macs, is_dw = 0, False
        if op in ("Conv", "QLinearConv", "ConvInteger", "ConvTranspose"):
            w_shape = shapes.get(node.input[1] if len(node.input) > 1 else "", ())
            groups = next((int(a.i) for a in node.attribute if a.name == "group"), 1)
            if len(w_shape) == 4 and len(out_shape) == 4:
                c_out, c_in_per_g, kh, kw = w_shape
                _, _, oh, ow = out_shape
                macs = c_out * c_in_per_g * kh * kw * oh * ow
                is_dw = groups > 1 and c_in_per_g == 1
        elif op in ("Gemm", "MatMul", "QLinearMatMul"):
            a_shape = shapes.get(node.input[0], ()) if len(node.input) > 0 else ()
            b_shape = shapes.get(node.input[1], ()) if len(node.input) > 1 else ()
            if len(a_shape) >= 2 and len(b_shape) >= 2:
                macs = math.prod(a_shape[:-1]) * a_shape[-1] * b_shape[-1]
        elif op in ("AveragePool", "GlobalAveragePool", "BatchNormalization") and out_shape:
            macs = math.prod(out_shape)

        c_ms, m_ms, o_ms, spills = _estimate_layer_ms(
            op, macs, w_bytes, in_bytes + out_bytes, is_dw, board, precision, weights_in_psram=weights_in_psram
        )
        total_macs += macs
        total_c += c_ms
        total_m += m_ms
        total_o += o_ms
        layers.append(
            LayerEstimate(
                name=node.name or f"{op}_{idx}",
                op_type=op,
                macs=macs,
                weight_bytes=w_bytes,
                activation_bytes=in_bytes + out_bytes,
                spills_to_psram=spills,
                est_ms=c_ms + m_ms + o_ms,
            )
        )
        peak_act_bytes = max(peak_act_bytes, sum(live_tensors.values()))
        for dead in [k for k in live_tensors if last_use.get(k, -1) <= idx]:
            live_tensors.pop(dead, None)

    profile = ModelProfile(
        model_path=str(path),
        model_format="onnx",
        precision=precision.upper(),
        input_shape=input_shape,
        total_params=total_params,
        total_macs=total_macs,
        weight_bytes=total_params * bpe,
        peak_activation_bytes=peak_act_bytes,
        est_compute_ms=total_c,
        est_memory_ms=total_m,
        est_overhead_ms=total_o,
        est_inference_ms=total_c + total_m + total_o,
        unsupported_ops=sorted(set(unsupported)),
        layers=layers,
    )
    return _finalize_profile(profile, board, camera_fb_bytes)


def profile_torch_module(
    module,
    input_shape: tuple[int, ...],
    board: BoardSpec,
    model_path: str = "<torch.nn.Module>",
    precision: str = "INT8",
    camera_fb_bytes: int = 0,
) -> ModelProfile:
    """Profile a PyTorch nn.Module via a single CPU forward hook pass."""
    import torch
    import torch.nn as nn

    bpe = _bytes_per_element(precision)
    total_params = sum(p.numel() for p in module.parameters())
    weights_in_psram = (total_params * bpe) > int(board.sram_usable_bytes * 0.6)
    layers: list[LayerEstimate] = []
    handles = []
    peak_act_bytes = math.prod(input_shape) * bpe
    total_macs = 0
    total_c = total_m = total_o = 0.0

    def _hook(mod: nn.Module, inputs, output) -> None:
        nonlocal peak_act_bytes, total_macs, total_c, total_m, total_o
        in_t = inputs[0] if inputs and isinstance(inputs[0], torch.Tensor) else None
        out_t = output if isinstance(output, torch.Tensor) else None
        in_bytes = int(in_t.numel()) * bpe if in_t is not None else 0
        out_bytes = int(out_t.numel()) * bpe if out_t is not None else 0
        # Factor 1.6 approximates concurrent skip/concat liveness missing in leaf hooks.
        peak_act_bytes = max(peak_act_bytes, int((in_bytes + out_bytes) * 1.6))

        macs, is_dw = 0, False
        op = type(mod).__name__
        w_bytes = sum(p.numel() for p in mod.parameters(recurse=False)) * bpe
        if isinstance(mod, nn.Conv2d) and out_t is not None:
            op = "Conv"
            _, _, oh, ow = out_t.shape
            kh, kw = mod.kernel_size
            macs = mod.out_channels * (mod.in_channels // mod.groups) * kh * kw * oh * ow
            is_dw = mod.groups == mod.in_channels and mod.groups > 1
        elif isinstance(mod, nn.Linear) and out_t is not None:
            op = "Gemm"
            macs = mod.in_features * mod.out_features * (out_t.numel() // mod.out_features)
        elif isinstance(mod, (nn.BatchNorm2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)) and out_t is not None:
            op = "BatchNormalization" if isinstance(mod, nn.BatchNorm2d) else "AveragePool"
            macs = int(out_t.numel())
        elif isinstance(mod, (nn.SiLU, nn.Sigmoid, nn.Softmax)):
            op = "HardSwish" if isinstance(mod, nn.SiLU) else type(mod).__name__

        c_ms, m_ms, o_ms, spills = _estimate_layer_ms(
            op, macs, w_bytes, in_bytes + out_bytes, is_dw, board, precision, weights_in_psram=weights_in_psram
        )
        total_macs += macs
        total_c += c_ms
        total_m += m_ms
        total_o += o_ms
        layers.append(
            LayerEstimate(
                name=op,
                op_type=op,
                macs=macs,
                weight_bytes=w_bytes,
                activation_bytes=in_bytes + out_bytes,
                spills_to_psram=spills,
                est_ms=c_ms + m_ms + o_ms,
            )
        )

    for m in module.modules():
        if len(list(m.children())) == 0:
            handles.append(m.register_forward_hook(_hook))

    try:
        module.eval()
        with torch.no_grad():
            module(torch.zeros(*input_shape, dtype=torch.float32))
    finally:
        for h in handles:
            h.remove()

    profile = ModelProfile(
        model_path=model_path,
        model_format="pt",
        precision=precision.upper(),
        input_shape=input_shape,
        total_params=total_params,
        total_macs=total_macs,
        weight_bytes=total_params * bpe,
        peak_activation_bytes=peak_act_bytes,
        est_compute_ms=total_c,
        est_memory_ms=total_m,
        est_overhead_ms=total_o,
        est_inference_ms=total_c + total_m + total_o,
        layers=layers,
    )
    return _finalize_profile(profile, board, camera_fb_bytes)


def profile_model(
    model_path: str | Path,
    board: BoardSpec,
    precision: str = "INT8",
    camera_fb_bytes: int = 0,
    input_size: int = 320,
    in_channels: int = 3,
) -> ModelProfile:
    """Dispatch profiling for .onnx, .pt, or Ultralytics .yaml models."""
    path = Path(model_path)
    ext = path.suffix.lower()
    if ext == ".onnx":
        return profile_onnx_model(path, board, precision=precision, camera_fb_bytes=camera_fb_bytes)
    if ext in (".pt", ".yaml", ".yml"):
        from ultralytics import YOLO

        yolo = YOLO(str(path))
        return profile_torch_module(
            yolo.model,
            input_shape=(1, in_channels, input_size, input_size),
            board=board,
            model_path=str(path),
            precision=precision,
            camera_fb_bytes=camera_fb_bytes,
        )
    raise ValueError(f"Unsupported model extension '{ext}'. Use .onnx, .pt, or .yaml.")


def format_profile_report(
    profile: ModelProfile,
    board: BoardSpec,
    pipeline: PipelineEstimate | None = None,
) -> str:
    """Format a human-readable ESP32-S3 feasibility and latency summary."""
    mib = 1024.0 * 1024.0
    status = "PASS (FEASIBLE)" if profile.feasible else "FAIL (EXCEEDS BOARD LIMITS)"
    lines = [
        f"=== ESP32-S3-CAM Model Profile [{status}] ===",
        f"Board       : {board.name} ({board.cpu_mhz} MHz)",
        f"Model       : {profile.model_path} ({profile.model_format}, sim={profile.precision})",
        f"Input Shape : {profile.input_shape or 'N/A'}",
        f"Params      : {profile.total_params / 1e6:.3f} M  |  MACs: {profile.total_macs / 1e6:.2f} M",
        f"SRAM Used   : {profile.sram_used_bytes / 1024:.1f} KB / {board.sram_usable_kb} KB usable",
        f"PSRAM Used  : {profile.psram_used_bytes / mib:.2f} MiB / {board.psram_usable_mb:.1f} MiB usable",
        f"Flash Used  : {profile.flash_used_bytes / mib:.2f} MiB / {board.flash_usable_mb:.1f} MiB usable",
        (
            f"1-Tile Est  : {profile.est_inference_ms:.1f} ms "
            f"(compute={profile.est_compute_ms:.1f}, mem={profile.est_memory_ms:.1f}, "
            f"overhead={profile.est_overhead_ms:.1f})"
        ),
    ]
    if pipeline is not None:
        budget_tag = "PASS" if pipeline.within_budget else "OVER BUDGET"
        dma_tag = "OK" if pipeline.dma_ok else "DMA OVERFLOW RISK"
        lines.append(
            f"Full Check  : {pipeline.total_ms / 1000.0:.2f} s / {pipeline.budget_ms / 1000.0:.1f} s [{budget_tag}] "
            f"({pipeline.passes:.1f}p: cap={pipeline.capture_ms:.0f}ms prep={pipeline.preprocess_ms:.0f}ms "
            f"det={pipeline.detect_ms:.0f}ms)"
        )
        lines.append(f"Camera DMA  : {dma_tag}")
        if pipeline.dma_warning:
            lines.append(f"  ! {pipeline.dma_warning}")
    elif profile.est_inference_ms > 0:
        lines.append(f"Est Max FPS : {1000.0 / profile.est_inference_ms:.2f} FPS (1-tile inference only)")
    if profile.warnings:
        lines.append("Warnings:")
        for w in profile.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)
