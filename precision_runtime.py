"""Unified FP8 / NVFP4 / FP16 precision configuration, switching runtime, and GPU benchmark helpers.

This module acts as the shared backend for both `gui_switcher.py` (PySide6 desktop switcher)
and user scripts that want to automatically honor the precision chosen in the GUI.

Example:
    from precision_runtime import load_config, convert_model, convert_linear
    cfg = load_config()                    # reads precision_config.json updated by GUI
    model, stats = convert_model(model, cfg)  # converts Linear layers to FP8 or NVFP4
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
DEMOS_DIR = ROOT_DIR / "demos"
if str(DEMOS_DIR) not in sys.path:
    sys.path.insert(0, str(DEMOS_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tfp8
from tfp8 import _ext
from tfp8.examples.demo_image import Pipeline as DiTPipeline, psnr as img_psnr, sample as dit_sample, ssim as img_ssim
from tfp8.linear import FP8Linear
import nvfp4_demo
from nvfp4_demo import (
    DemoLLM,
    E2M1_LUT,
    NVFP4Linear,
    bench_cg_decode,
    dequantize_nvfp4_ref,
    quantize_nvfp4_cuda,
    quantize_nvfp4_ref,
)
import w4a16_formats as w4f
from w4a16_formats import W4A16Linear

DEFAULT_CONFIG_PATH = ROOT_DIR / "precision_config.json"

VALID_MODES = ("fp8", "nvfp4", "fp16")
VALID_FP8_FMTS = ("e4m3fn", "e5m2", "e4m3fnuz", "e5m2fnuz", "e4m3_ieee", "e3m4", "e2m5")
VALID_FP8_GROUPS = (None, 128, 32)
VALID_W4_FMTS = ("nvfp4", "mxfp4", "nf4", "int4_sym", "int4_asym")
VALID_W4_GROUPS = (None, 32, 64, 128)
VALID_NATIVE_FMTS = ("fp16", "bf16", "fp32", "tf32", "tbf16")
VALID_ADALN_MODES = ("fp8", "nvfp4", "fp16")

FP8_FORMAT_CATALOG = [
    ("e4m3fn",    "E4M3FN · NVIDIA/OCP/DeepSeek 默认 (4e3m, max 448)"),
    ("e5m2",      "E5M2 · OCP/梯度与高动态范围 (5e2m, 含 Inf, max 57344)"),
    ("e4m3fnuz",  "E4M3FNUZ · PyTorch/AMD MI300/ONNX (bias=8, 无负零, max 240)"),
    ("e5m2fnuz",  "E5M2FNUZ · PyTorch/AMD MI300/ONNX 梯度 (bias=16, 无负零)"),
    ("e4m3_ieee", "E4M3-IEEE · 经典 IEEE 带 Inf/NaN (bias=7, max 240)"),
    ("e3m4",      "E3M4 · 高精度权重量化 (4-bit 尾数, max 30, +6 dB SNR)"),
    ("e2m5",      "E2M5 · 超高精度权重量化 (5-bit 尾数, max 7.75, +10 dB SNR)"),
]

FP8_GROUP_CATALOG = [
    (None, "Per-Channel (每输出通道·最快)"),
    (128,  "G=128 (DeepSeek-V3 细粒度块缩放)"),
    (32,   "G=32 (MXFP8 · OCP E8M0 2的幂块缩放)"),
]

W4_FORMAT_CATALOG = [
    ("nvfp4",     "NVFP4 · NVIDIA Blackwell (E2M1 + G=16 E4M3 + FP32, 4.50 b/w)"),
    ("mxfp4",     "MXFP4 · OCP Microscaling (E2M1 + G=32 E8M0 2的幂, 4.25 b/w)"),
    ("nf4",       "NF4 · QLoRA / bitsandbytes (16档正态分位点 + FP16 块缩放)"),
    ("int4_sym",  "INT4-Sym · GPTQ / llama.cpp Q4_0 (对称 [-7..+7] + FP16 缩放)"),
    ("int4_asym", "INT4-Asym · AWQ / MLX Q4_1 (非对称 uint4 + scale + min)"),
]

W4_GROUP_CATALOG = [
    (None, "自动标准 (NVFP4=16, MXFP4=32, NF4=64, INT4=128)"),
    (32,   "G=32 (Q4_0 / Q4_1 / MXFP4 细粒度)"),
    (64,   "G=64 (QLoRA NF4 标准块)"),
    (128,  "G=128 (AWQ / GPTQ 标准块)"),
]

NATIVE_FORMAT_CATALOG = [
    ("fp16",  "FP16 · IEEE Half (1s5e10m, 半精度)"),
    ("bf16",  "BF16 · Brain Float16 (1s8e7m, LLM/DiT 现代默认大动态范围)"),
    ("tbf16", "TBF16 · 逐行缩放 FP16 (扩展动态范围)"),
    ("fp32",  "FP32 · IEEE Single (1s8e23m, 全精度无损参考基准)"),
    ("tf32",  "TF32 · TensorFloat-32 策略 (Ampere+ 加速 / 早期架构使用 FP32)"),
]


class NativePrecisionLinear(nn.Module):
    """Unified high-precision Linear supporting FP16, BF16, TBF16 (scaled Turing TC), FP32, TF32."""

    def __init__(self, in_features: int, out_features: int, fmt: str = "fp16", bias: bool = True, device="cuda"):
        super().__init__()
        if fmt not in VALID_NATIVE_FMTS:
            raise ValueError(f"Unsupported native format: {fmt}")
        self.in_features = in_features
        self.out_features = out_features
        self.fmt = fmt
        if fmt == "fp16":
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float16, device=device))
            self.register_buffer("bias_buf", torch.zeros(out_features, dtype=torch.float16, device=device) if bias else None)
        elif fmt == "bf16":
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.bfloat16, device=device))
            self.register_buffer("bias_buf", torch.zeros(out_features, dtype=torch.bfloat16, device=device) if bias else None)
        elif fmt in ("fp32", "tf32"):
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float32, device=device))
            self.register_buffer("bias_buf", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)
        else:  # tbf16: lossless power-of-two per-row scaled FP16 weights + FP32 row scales
            self.register_buffer("w16", torch.empty(out_features, in_features, dtype=torch.float16, device=device))
            self.register_buffer("ws", torch.ones(out_features, dtype=torch.float32, device=device))
            self.register_buffer("bias_buf", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)

    @classmethod
    def from_linear(cls, lin: nn.Linear, fmt: str = "fp16") -> "NativePrecisionLinear":
        N, K = lin.weight.shape
        m = cls(K, N, fmt=fmt, bias=lin.bias is not None, device=lin.weight.device)
        w = lin.weight.data
        if fmt == "fp16":
            m.weight.copy_(w.half())
            if lin.bias is not None:
                m.bias_buf.copy_(lin.bias.data.half())
        elif fmt == "bf16":
            m.weight.copy_(w.bfloat16())
            if lin.bias is not None:
                m.bias_buf.copy_(lin.bias.data.bfloat16())
        elif fmt in ("fp32", "tf32"):
            m.weight.copy_(w.float())
            if lin.bias is not None:
                m.bias_buf.copy_(lin.bias.data.float())
        else:  # tbf16
            w16, ws = tfp8.quantize.activation_to_fp16(w.bfloat16())
            m.w16.copy_(w16)
            m.ws.copy_(ws)
            if lin.bias is not None:
                m.bias_buf.copy_(lin.bias.data.float())
        return m

    def weight_bytes(self) -> int:
        if self.fmt == "tbf16":
            b = self.w16.numel() * 2 + self.ws.numel() * 4
        else:
            b = self.weight.numel() * self.weight.element_size()
        if self.bias_buf is not None:
            b += self.bias_buf.numel() * self.bias_buf.element_size()
        return b

    def dequantize_ref(self) -> torch.Tensor:
        if self.fmt == "tbf16":
            return self.w16.double() * self.ws.double()[:, None]
        return self.weight.double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dt = x.dtype
        if self.fmt == "fp16":
            y = F.linear(x if x.dtype == torch.float16 else x.half(), self.weight, self.bias_buf)
            return y if y.dtype == in_dt else y.to(in_dt)
        if self.fmt == "bf16":
            if x.is_cuda and torch.cuda.get_device_capability(x.device) < (7, 5):
                bias = None if self.bias_buf is None else self.bias_buf.float()
                y = F.linear(x.bfloat16().float(), self.weight.float(), bias).bfloat16()
            else:
                y = F.linear(x.bfloat16(), self.weight, self.bias_buf)
            return y if y.dtype == in_dt else y.to(in_dt)
        if self.fmt in ("fp32", "tf32"):
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = (self.fmt == "tf32")
            try:
                y = F.linear(x.float(), self.weight, self.bias_buf)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
            return y if y.dtype == in_dt else y.to(in_dt)
        # tbf16: exact power-of-two activation scaling + FP16 TC (FP32 accum) + fused scale/bias
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        if x.is_cuda and _ext.available(x.get_device()):
            x16, xs = _ext._prepare_for_gemm(x2)
            acc = torch.mm(x16, self.w16.t(), out_dtype=torch.float32)
        else:
            x16, xs = tfp8.quantize.activation_to_fp16(x2)
            acc = torch.mm(x16.float(), self.w16.float().t())
        acc.mul_(self.ws[None, :])
        if xs is not None:
            acc.mul_(xs[:, None])
        if self.bias_buf is not None:
            acc.add_(self.bias_buf[None, :])
        y = acc.to(in_dt)
        return y if x.dim() == 2 else y.reshape(*shape[:-1], self.out_features)

MODEL_PRESETS = {
    "llm_7b": {
        "title": "Llama-3-8B 级 LLM (7.11B, 32L)",
        "category": "llm",
        "params_b": 7.11,
        "fp16_gb": 13.8,
        "fp8_gb": 7.6,
        "nvfp4_gb": 4.7,
        "notes": "FP8 精度近无损 (31.5 dB)；NVFP4 再省 2.9 GB 显存且单并发对话提速 +13.5%",
    },
    "llm_14b": {
        "title": "Qwen2.5-14B 级 LLM (13.4B, 48L)",
        "category": "llm",
        "params_b": 13.4,
        "fp16_gb": 25.6,
        "fp8_gb": 13.0,
        "nvfp4_gb": 8.45,
        "notes": "10.8 GB 显卡上 FP16 与 FP8 均 OOM；NVFP4 零 Offload 全卡运行 (40 tok/s)",
    },
    "dit_2b": {
        "title": "SD3.5-Medium 级画图 DiT (1.81B, 1024²)",
        "category": "image",
        "params_b": 1.81,
        "fp16_gb": 3.74,
        "fp8_gb": 2.12,
        "nvfp4_gb": 1.40,
        "notes": "显存充裕，优先 FP8（画质 51 dB 肉眼无损）或原生 FP16",
    },
    "dit_8b": {
        "title": "SD3.5-Large 级画图 DiT (8.17B, 1024²)",
        "category": "image",
        "params_b": 8.17,
        "fp16_gb": 15.8,
        "fp8_gb": 8.41,
        "nvfp4_gb": 4.98,
        "notes": "FP16 会 OOM；FP8 保高画质，若需同时挂 T5/VAE/ControlNet 推荐 NVFP4",
    },
    "flux_12b": {
        "title": "FLUX.1-dev 画图 DiT (11.83B, 1024²)",
        "category": "image",
        "params_b": 11.83,
        "fp16_gb": 22.8,
        "fp8_gb": 11.6,
        "nvfp4_gb": 7.08,
        "nvfp4_hybrid_gb": 8.43,
        "notes": "10.8 GB 卡上 FP16/FP8 双双 OOM；推荐 NVFP4（或 NVFP4 + adaLN=FP8 保画质）",
    },
}


@dataclass
class PrecisionConfig:
    mode: str = "fp8"                      # "fp8" (8-bit) | "nvfp4" (4-bit) | "fp16" (native high-precision)
    profile: str = "llm"                   # "llm" | "image"
    # FP8 settings (TFP8, 7 ML formats)
    fp8_fmt: str = "e4m3fn"
    fp8_group_size: int | None = None      # None (per-channel) | 128 | 32 (MXFP8)
    fp8_large_m: int = 1024                # chunked crossover M
    fp8_large_m_backend: str = "chunked"   # "chunked" | "fused"
    fp8_workspace_mb: int = 32
    fp8_nan_check: bool = False
    # 4-bit settings (5 ML formats: nvfp4, mxfp4, nf4, int4_sym, int4_asym)
    w4_fmt: str = "nvfp4"
    w4_group_size: int | None = None       # None (auto std) | 32 | 64 | 128
    nvfp4_large_m: int = 513               # chunked crossover M for nvfp4
    nvfp4_workspace_mb: int = 32
    nvfp4_adaln_mode: str = "fp8"          # "fp8" | "nvfp4" | "fp16" for image adaLN/mod layers
    # Native high-precision settings (5 ML formats: fp16, bf16, tbf16, fp32, tf32)
    native_fmt: str = "fp16"
    # Common skip patterns
    skip_keys: list[str] = field(default_factory=lambda: ["embed", "lm_head", "norm", "t_embed", "proj_out", "vae"])

    def validate(self) -> "PrecisionConfig":
        if self.mode not in VALID_MODES:
            self.mode = "fp8"
        if self.fp8_fmt not in VALID_FP8_FMTS:
            self.fp8_fmt = "e4m3fn"
        if self.fp8_group_size not in VALID_FP8_GROUPS:
            self.fp8_group_size = None
        if self.w4_fmt not in VALID_W4_FMTS:
            self.w4_fmt = "nvfp4"
        if self.w4_group_size not in VALID_W4_GROUPS:
            self.w4_group_size = None
        if self.native_fmt not in VALID_NATIVE_FMTS:
            self.native_fmt = "fp16"
        if self.fp8_large_m_backend not in ("chunked", "fused"):
            self.fp8_large_m_backend = "chunked"
        if self.nvfp4_adaln_mode not in VALID_ADALN_MODES:
            self.nvfp4_adaln_mode = "fp8"
        self.fp8_large_m = max(1, int(self.fp8_large_m))
        self.nvfp4_large_m = max(1, int(self.nvfp4_large_m))
        self.fp8_workspace_mb = max(4, int(self.fp8_workspace_mb))
        self.nvfp4_workspace_mb = max(4, int(self.nvfp4_workspace_mb))
        return self

    def effective_w4_group(self) -> int:
        if self.w4_fmt == "nvfp4":
            return 16
        if self.w4_fmt == "mxfp4":
            return 32
        if self.w4_group_size is not None:
            return self.w4_group_size
        return 64 if self.w4_fmt == "nf4" else 128

    def active_short_label(self) -> str:
        if self.mode == "fp8":
            g = "MXFP8" if self.fp8_group_size == 32 else (f"G{self.fp8_group_size}" if self.fp8_group_size else "PC")
            return f"FP8 · {self.fp8_fmt.upper()} ({g})"
        if self.mode == "nvfp4":
            return f"4-bit · {self.w4_fmt.upper()} (G{self.effective_w4_group()})"
        return f"原生 · {self.native_fmt.upper()}"


_ACTIVE_CONFIG: PrecisionConfig | None = None


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> PrecisionConfig:
    global _ACTIVE_CONFIG
    p = Path(path)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            valid_fields = {f for f in PrecisionConfig.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            cfg = PrecisionConfig(**filtered).validate()
            _ACTIVE_CONFIG = cfg
            return cfg
        except Exception:
            pass
    cfg = PrecisionConfig().validate()
    _ACTIVE_CONFIG = cfg
    return cfg


def save_config(cfg: PrecisionConfig, path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
    global _ACTIVE_CONFIG
    cfg.validate()
    p = Path(path)
    p.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _ACTIVE_CONFIG = cfg
    return p


def get_active_config() -> PrecisionConfig:
    if _ACTIVE_CONFIG is None:
        return load_config()
    return _ACTIVE_CONFIG


def set_active_precision(mode: str, path: Path | str = DEFAULT_CONFIG_PATH, **overrides) -> PrecisionConfig:
    cfg = load_config(path)
    cfg.mode = mode
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.validate()
    save_config(cfg, path)
    return cfg


def get_gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {
            "available": False,
            "name": "No CUDA GPU Detected",
            "arch": "CPU",
            "total_gb": 0.0,
            "used_gb": 0.0,
            "free_gb": 0.0,
            "torch_alloc_mb": 0.0,
            "nvfp4_compiled": False,
        }
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    used_b = total_b - free_b
    major, minor = torch.cuda.get_device_capability(dev)
    return {
        "available": True,
        "name": props.name,
        "arch": f"sm_{major}{minor}",
        "sm_count": props.multi_processor_count,
        "total_gb": total_b / (1024 ** 3),
        "used_gb": used_b / (1024 ** 3),
        "free_gb": free_b / (1024 ** 3),
        "torch_alloc_mb": torch.cuda.memory_allocated(dev) / (1024 ** 2),
        "nvfp4_compiled": dev in nvfp4_demo._load_kernels.modules,
        "portable": (not _ext.fused_candidate(dev) or _ext.last_error(dev) is not None
                     or nvfp4_demo._load_kernels.functions.get(dev) == {}),
    }


def recommend_precision(preset_key: str, total_vram_gb: float | None = None) -> dict:
    info = MODEL_PRESETS[preset_key]
    vram = total_vram_gb if total_vram_gb is not None else get_gpu_info()["total_gb"]
    if vram <= 0:
        vram = 10.8
    margin = 0.4  # leave small driver headroom
    fits_fp16 = info["fp16_gb"] + margin <= vram
    fits_fp8 = info["fp8_gb"] + margin <= vram
    fits_nvfp4 = info["nvfp4_gb"] + margin <= vram

    if not fits_nvfp4:
        rec = "nvfp4"
        reason = (f"即使使用 4-bit 权重，预计也需要约 {info['nvfp4_gb']:.1f} GB 加运行空间。"
                  "建议选择更小的模型或使用 CPU Offload。")
    elif not fits_fp8:
        rec = "nvfp4"
        reason = f"当前显存 {vram:.1f} GiB 装不下 FP8 (~{info['fp8_gb']:.1f} GB)，必须切换 NVFP4 (~{info['nvfp4_gb']:.1f} GB) 才能免 Offload 运行。"
    elif info["category"] == "image" and info["fp8_gb"] > vram * 0.78:
        rec = "nvfp4"
        reason = f"FP8 预计占用 {info['fp8_gb']:.1f} GB，建议选择 NVFP4，为 VAE 和文本编码器预留显存。"
    else:
        rec = "fp8"
        reason = f"显存足以容纳 FP8 权重（约 {info['fp8_gb']:.1f} GB）。如需进一步节省显存，可选 NVFP4。"

    return {
        "preset": info,
        "vram_gb": vram,
        "fits_fp16": fits_fp16,
        "fits_fp8": fits_fp8,
        "fits_nvfp4": fits_nvfp4,
        "recommended": rec,
        "reason": reason,
    }


def convert_linear(lin: nn.Linear, cfg: PrecisionConfig | None = None, name: str = "") -> nn.Module:
    """Convert a single nn.Linear according to active PrecisionConfig."""
    cfg = cfg or get_active_config()
    mode = cfg.mode
    lname = name.lower()
    if mode == "nvfp4" and cfg.profile == "image" and ("adaln" in lname or "_mod" in lname or lname.endswith(".mod")):
        mode = cfg.nvfp4_adaln_mode

    if mode == "fp16":
        if cfg.native_fmt == "fp16":
            return lin.to(dtype=torch.float16)
        return NativePrecisionLinear.from_linear(lin, fmt=cfg.native_fmt)

    if mode == "fp8":
        m = FP8Linear.from_linear(
            lin,
            fmt=cfg.fp8_fmt,
            group_size=cfg.fp8_group_size,
            nan_check=cfg.fp8_nan_check,
            large_m=cfg.fp8_large_m,
            large_m_backend=cfg.fp8_large_m_backend,
            workspace_mb=cfg.fp8_workspace_mb,
        )
        m.out_dtype = torch.float16
        return m

    if mode == "nvfp4":
        g_req = cfg.effective_w4_group()
        if lin.in_features % g_req != 0 or (cfg.w4_fmt == "nvfp4" and lin.in_features % 32):
            if lin.in_features % 32 == 0:
                return NVFP4Linear.from_linear(lin, large_m=cfg.nvfp4_large_m, workspace_mb=cfg.nvfp4_workspace_mb)
            return lin.to(dtype=torch.float16)
        if cfg.w4_fmt == "nvfp4":
            return NVFP4Linear.from_linear(
                lin,
                large_m=cfg.nvfp4_large_m,
                workspace_mb=cfg.nvfp4_workspace_mb,
            )
        return W4A16Linear.from_linear(
            lin,
            fmt=cfg.w4_fmt,
            group_size=g_req,
            workspace_mb=cfg.nvfp4_workspace_mb,
        )

    raise ValueError(f"Unknown precision mode: {mode}")


def convert_model(model: nn.Module, cfg: PrecisionConfig | None = None) -> tuple[nn.Module, dict]:
    """In-place convert Linear layers of a PyTorch model using PrecisionConfig."""
    cfg = cfg or get_active_config()
    skip = tuple(k.lower() for k in cfg.skip_keys)
    converted = 0
    skipped = 0
    # Snapshot only names. Holding module objects would retain all original
    # weights while allocating the converted model alongside them.
    paths = [(path, name) for path, mod in model.named_modules()
             for name, child in mod.named_children() if isinstance(child, nn.Linear)]
    for path, cname in paths:
        full = f"{path}.{cname}" if path else cname
        parent = model.get_submodule(path)
        child = getattr(parent, cname)
        low = full.lower()
        if any(k in low for k in skip) or child.in_features < 64:
            skipped += 1
            continue
        setattr(parent, cname, convert_linear(child, cfg, name=full))
        del child
        converted += 1
    return model, {"mode": cfg.mode, "converted": converted, "skipped": skipped}


def _interleaved_us(fns: list[Callable], warmup: int = 8, iters: int = 30, rounds: int = 5) -> list[float]:
    for _ in range(warmup):
        for f in fns:
            f()
    torch.cuda.synchronize()
    samples = [[] for _ in fns]
    for _ in range(rounds):
        for i, f in enumerate(fns):
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters):
                f()
            b.record()
            b.synchronize()
            samples[i].append(a.elapsed_time(b) / iters * 1e3)
    return [statistics.median(s) for s in samples]


def _weight_bytes_of(mod: nn.Module) -> int:
    if isinstance(mod, (NVFP4Linear, W4A16Linear, NativePrecisionLinear)):
        return mod.weight_bytes()
    if isinstance(mod, FP8Linear):
        b = mod.qweight.numel() + mod.weight_scale.numel() * 4
        if mod.bias_f32 is not None:
            b += mod.bias_f32.numel() * 4
        return b
    if isinstance(mod, nn.Linear):
        b = mod.weight.numel() * mod.weight.element_size()
        if mod.bias is not None:
            b += mod.bias.numel() * mod.bias.element_size()
        return b
    return 0


def _dequant_ref_double(mod: nn.Module) -> torch.Tensor:
    if isinstance(mod, NVFP4Linear):
        return dequantize_nvfp4_ref(mod.qweight, mod.block_scale, mod.s_global)
    if isinstance(mod, (W4A16Linear, NativePrecisionLinear)):
        return mod.dequantize_ref()
    if isinstance(mod, FP8Linear):
        return tfp8.dequantize_weight(mod.qweight, mod.weight_scale, mod.fmt, mod.group_size).double()
    if isinstance(mod, nn.Linear):
        return mod.weight.data.double()
    raise TypeError(type(mod))


@torch.no_grad()
def benchmark_single_layer(
    N: int,
    K: int,
    M: int,
    cfg: PrecisionConfig,
    compare_all: bool = True,
    with_outliers: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run real CUDA layer benchmark (speed + bandwidth + TFLOPS + quantization accuracy)."""
    modes = ["fp16"]
    for key in ("fp8", "nvfp4"):
        if compare_all or cfg.mode == key:
            modes.append(key)
    if "nvfp4" in modes:
        alignment = max(32, cfg.effective_w4_group())
        if K % alignment:
            raise ValueError(f"所选 4-bit 内核要求 K={K} 是 {alignment} 的倍数")
    if progress_cb:
        progress_cb(f"正在准备 {N}×{K} (M={M}) 测试矩阵并预热 CUDA 核函数...")
    gc.collect()
    torch.cuda.empty_cache()

    torch.manual_seed(42)
    # Build source weights in FP32 so even FP16 / BF16 / TBF16 report real SNR vs exact FP32!
    lin_f32 = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        lin_f32.weight.normal_(std=0.02)
        if with_outliers:
            mask = torch.rand_like(lin_f32.weight, dtype=torch.float32) < 0.005
            lin_f32.weight.copy_(torch.where(mask, lin_f32.weight * 8.0, lin_f32.weight))
            del mask

    w_ref_f64 = lin_f32.weight.double()
    lin_f16 = None
    if len(modes) > 1:
        lin_f16 = nn.Linear(K, N, bias=False, device="meta", dtype=torch.float16).to_empty(device="cuda")
        lin_f16.weight.copy_(lin_f32.weight)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    x_eval = x[: min(M, 32)]
    y_ref = x_eval.double() @ w_ref_f64.t()

    # Build target modules: always include native (using cfg.native_fmt), plus fp8 & 4-bit
    mods: dict[str, nn.Module] = {}
    for m_key in modes:
        c_tmp = PrecisionConfig(**asdict(cfg))
        c_tmp.mode = m_key
        src_lin = lin_f32 if m_key == "fp16" else lin_f16
        mods[m_key] = convert_linear(src_lin, c_tmp)
    del src_lin, lin_f32, lin_f16

    if progress_cb:
        labels = {"fp16": cfg.native_fmt, "fp8": cfg.fp8_fmt, "nvfp4": cfg.w4_fmt}
        progress_cb("正在 GPU 上计时 (" + " vs ".join(labels[k].upper() for k in modes) + ")...")

    iters = 50 if M <= 32 else (20 if M <= 256 else 10)
    fns = [lambda mod=mods[m_key]: mod(x) for m_key in modes]
    times_us = _interleaved_us(fns, warmup=8, iters=iters, rounds=5)

    results = {}
    t_native = times_us[0]
    w_bytes_native = _weight_bytes_of(mods["fp16"])

    for m_key, t_us in zip(modes, times_us):
        mod = mods[m_key]
        # Measure a warmed forward outside the timing loop. Exclude the returned
        # tensor and pre-existing allocations (model weights, inputs and references).
        torch.cuda.reset_peak_memory_stats(x.device)
        before = torch.cuda.memory_allocated(x.device)
        out = mod(x)
        temp_bytes = torch.cuda.max_memory_allocated(x.device) - before - out.nbytes
        del out
        w_bytes = _weight_bytes_of(mod)
        bw_gbs = (w_bytes + M * K * 2 + M * N * 2) / (t_us * 1e-6) / 1e9
        tflops = (2.0 * M * N * K) / (t_us * 1e-6) / 1e12
        w_dq = _dequant_ref_double(mod)
        w_err = ((w_dq - w_ref_f64).norm() / w_ref_f64.norm()).item()
        y_dq = x_eval.double() @ w_dq.t()
        y_err = ((y_dq - y_ref).norm() / y_ref.norm()).item()
        cos = F.cosine_similarity(y_ref.reshape(-1), y_dq.reshape(-1), dim=0).item()
        snr = float("inf") if y_err < 1e-11 else 20.0 * math.log10(1.0 / y_err)
        del w_dq, y_dq
        results[m_key] = {
            "mode": m_key,
            "us": t_us,
            "bw_gbs": bw_gbs,
            "tflops": tflops,
            "weight_mb": w_bytes / (1024 ** 2),
            "peak_temp_mb": temp_bytes / (1024 ** 2),
            "vram_saving_pct": (1.0 - w_bytes / w_bytes_native) * 100.0,
            "speedup_vs_fp16": t_native / t_us,
            "w_err_pct": w_err * 100.0,
            "y_err_pct": y_err * 100.0,
            "cos": cos,
            "snr_db": snr,
        }

    del mods, w_ref_f64, x, x_eval, y_ref
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "N": N, "K": K, "M": M,
        "active_mode": cfg.mode,
        "native_fmt": cfg.native_fmt,
        "fp8_fmt": cfg.fp8_fmt,
        "fp8_group_size": cfg.fp8_group_size,
        "w4_fmt": cfg.w4_fmt,
        "w4_group": cfg.effective_w4_group(),
        "results": results,
    }


def _tensor_to_rgb_u8(img: torch.Tensor) -> np.ndarray:
    """Convert [1, 3, H, W] image tensor (roughly [-1, 1] or [0, 1]) into displayable HxWx3 uint8."""
    t = img[0].detach().float().cpu()
    lo, hi = t.min(), t.max()
    if (hi - lo) > 1e-6:
        t = (t - lo) / (hi - lo)
    else:
        t = t.clamp(0.0, 1.0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _diff_to_heatmap_u8(ref: torch.Tensor, cur: torch.Tensor, gain: float = 10.0) -> np.ndarray:
    """Create a false-color RGB heatmap of |cur - ref| * gain."""
    diff = (cur[0].detach().float() - ref[0].detach().float()).abs().mean(dim=0).cpu().numpy()
    v = np.clip(diff * gain, 0.0, 1.0)
    # Simple inferno-like colormap: dark indigo -> orange -> bright yellow
    r = np.clip(v * 2.2, 0.0, 1.0)
    g = np.clip((v - 0.35) * 1.9, 0.0, 1.0)
    b = np.clip(0.18 + (0.5 - np.abs(v - 0.25)) * 1.2 - v * 0.6, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.ascontiguousarray((rgb * 255.0).clip(0, 255).astype(np.uint8))


def run_image_fidelity_demo(
    cfg: PrecisionConfig,
    steps: int = 20,
    size: int = 64,
    dim: int = 512,
    depth: int = 8,
    heads: int = 8,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run real 20-step Flow-Matching DiT on FP16 ref vs active precision (FP8 or NVFP4)."""
    gc.collect()
    torch.cuda.empty_cache()

    if progress_cb:
        progress_cb(f"正在运行 FP16 参考基准 DiT ({steps} 步采样)...")
    torch.manual_seed(0)
    ref_pipe = DiTPipeline(size, dim, depth, heads).to(dtype=torch.float16, device="cuda").eval()
    dit_sample(ref_pipe, 2, seed=1, img=size)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    img_ref = dit_sample(ref_pipe, steps, seed=1, img=size)
    torch.cuda.synchronize()
    t_ref = (time.perf_counter() - t0) * 1000.0 / steps
    w_ref_mb = sum(tfp8.weight_bytes(ref_pipe).values()) / (1024 ** 2)
    peak_ref_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del ref_pipe
    gc.collect()
    torch.cuda.empty_cache()

    mode_label = cfg.active_short_label()
    if cfg.mode == "nvfp4":
        mode_label = f"{cfg.w4_fmt.upper()}(G{cfg.effective_w4_group()}, adaLN={cfg.nvfp4_adaln_mode.upper()})"

    if progress_cb:
        progress_cb(f"正在构建并运行 {mode_label} DiT ({steps} 步采样)...")

    torch.manual_seed(0)
    cur_pipe = DiTPipeline(size, dim, depth, heads).to(dtype=torch.float16, device="cuda").eval()
    c_img = PrecisionConfig(**asdict(cfg))
    c_img.profile = "image"
    c_img.skip_keys = ["t_embed", "proj_out", "vae"]
    if cfg.mode == "fp8":
        cur_pipe = tfp8.prepare_model(
            cur_pipe,
            "image",
            tfp8.FP8Config(
                profile="image_safe",
                fmt=cfg.fp8_fmt,
                weight_group=cfg.fp8_group_size,
                large_m=cfg.fp8_large_m,
                large_m_backend=cfg.fp8_large_m_backend,
                workspace_mb=cfg.fp8_workspace_mb,
                nan_check=cfg.fp8_nan_check,
            ),
        )
    else:
        if cfg.mode == "nvfp4":
            nvfp4_demo._load_kernels()
            if cfg.w4_fmt != "nvfp4":
                w4f.load_w4_kernels()
        convert_model(cur_pipe, c_img)

    dit_sample(cur_pipe, 2, seed=1, img=size)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    img_cur = dit_sample(cur_pipe, steps, seed=1, img=size)
    torch.cuda.synchronize()
    t_cur = (time.perf_counter() - t0) * 1000.0 / steps
    peak_cur_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    w_cur_bytes = 0
    for m in cur_pipe.modules():
        if isinstance(m, (NVFP4Linear, W4A16Linear, NativePrecisionLinear, FP8Linear, nn.Linear)):
            w_cur_bytes += _weight_bytes_of(m)
        elif isinstance(m, nn.Conv2d):
            w_cur_bytes += m.weight.numel() * m.weight.element_size()
    w_cur_mb = w_cur_bytes / (1024 ** 2)

    p_val = img_psnr(img_ref, img_cur)
    s_val = img_ssim(img_ref, img_cur)
    rel_l2 = ((img_cur - img_ref).norm() / img_ref.norm()).item() * 100.0
    max_d = (img_cur - img_ref).abs().max().item()

    ref_rgb = _tensor_to_rgb_u8(img_ref)
    cur_rgb = _tensor_to_rgb_u8(img_cur)
    diff_rgb = _diff_to_heatmap_u8(img_ref, img_cur, gain=10.0)

    del cur_pipe, img_ref, img_cur
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode_label": mode_label,
        "steps": steps,
        "psnr_db": p_val,
        "ssim": s_val,
        "rel_l2_pct": rel_l2,
        "max_diff": max_d,
        "ms_step_ref": t_ref,
        "ms_step_cur": t_cur,
        "w_ref_mb": w_ref_mb,
        "w_cur_mb": w_cur_mb,
        "peak_ref_mb": peak_ref_mb,
        "peak_cur_mb": peak_cur_mb,
        "ref_rgb": ref_rgb,
        "cur_rgb": cur_rgb,
        "diff_rgb": diff_rgb,
    }


def run_llm_benchmark(
    model_key: str,
    cfg: PrecisionConfig,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run real end-to-end 7.1B or 13.4B LLM CUDA Graph Decode benchmark using active precision."""
    gpu = get_gpu_info()
    rec = recommend_precision(model_key, gpu["total_gb"])
    mode = cfg.mode

    if mode == "nvfp4" and not rec["fits_nvfp4"] and progress_cb:
        progress_cb(rec["reason"])
    if mode == "fp16" and not rec["fits_fp16"]:
        raise RuntimeError(
            f"当前显存 {gpu['total_gb']:.1f} GiB 无法容纳 FP16 模式的 {rec['preset']['title']} "
            f"(约需 {rec['preset']['fp16_gb']:.1f} GB)，请先切换到 FP8 或 NVFP4！"
        )
    if mode == "fp8" and not rec["fits_fp8"]:
        raise RuntimeError(
            f"当前显存 {gpu['total_gb']:.1f} GiB 无法容纳 FP8 模式的 {rec['preset']['title']} "
            f"(约需 {rec['preset']['fp8_gb']:.1f} GB)，请先一键切换到 NVFP4 (仅需 {rec['preset']['nvfp4_gb']:.1f} GB)！"
        )

    if model_key == "llm_7b":
        dims = (4096, 32, 32, 8, 14336, 32000)
    elif model_key == "llm_14b":
        dims = (5120, 48, 40, 8, 13824, 32000)
    else:
        raise ValueError(f"Unsupported LLM preset: {model_key}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if mode == "nvfp4":
        nvfp4_demo._load_kernels()

    if progress_cb:
        progress_cb(f"正在 GPU 上逐层构建并量化 {rec['preset']['title']} [{mode.upper()}]...")
    torch.manual_seed(0)
    t0 = time.perf_counter()
    dim, n_layers, n_heads, n_kv, ffn, vocab = dims
    c_llm = PrecisionConfig(**asdict(cfg))
    c_llm.profile = "llm"

    class _ActiveDemoLLM(DemoLLM):
        def __init__(self):
            nn.Module.__init__(self)
            self.cfg = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv=n_kv, ffn=ffn, vocab=vocab)
            self.embed = nn.Embedding(vocab, dim).to(device="cuda", dtype=torch.float16)
            self.norm = nvfp4_demo.RMSNorm(dim).to(device="cuda", dtype=torch.float16)
            self.lm_head = nn.Linear(dim, vocab, bias=False).to(device="cuda", dtype=torch.float16)
            self.lm_head.weight = self.embed.weight
            nn.init.normal_(self.embed.weight, std=0.02)
            hd = dim // n_heads
            inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
            pos = torch.arange(0, 1024, device="cuda").float()
            ang = torch.outer(pos, inv)
            self.register_buffer("cos_cache", ang.cos()[None, :, None, :].half())
            self.register_buffer("sin_cache", ang.sin()[None, :, None, :].half())

            def make_lin(in_f: int, out_f: int):
                lin = nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16)
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2.0 * n_layers))
                return convert_linear(lin, c_llm)

            self.layers = nn.ModuleList(
                [nvfp4_demo.NVFP4Block(dim, n_heads, n_kv, ffn, make_lin) for _ in range(n_layers)]
            )

    m = _ActiveDemoLLM().eval()
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    w_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    if progress_cb:
        progress_cb(f"权重加载完成 ({w_mb:.0f} MB, 耗时 {build_s:.1f}s)，正在测 Prefill 512...")
    ids512 = torch.randint(0, 32000, (1, 512), device="cuda")
    for _ in range(2):
        _ = m(ids512)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(4):
        _ = m(ids512)
    b.record()
    b.synchronize()
    prefill_ms = a.elapsed_time(b) / 4.0
    prefill_tps = 512000.0 / prefill_ms

    repeats = 20 if model_key == "llm_7b" else 12
    if progress_cb:
        progress_cb("正在捕获并实测 CUDA Graph Decode B=1 / B=4 / B=8 (@ctx=512)...")
    d1 = bench_cg_decode(m, 1, 512, repeats=repeats)
    d4 = bench_cg_decode(m, 4, 512, repeats=repeats)
    d8 = bench_cg_decode(m, 8, 512, repeats=repeats)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    del m, ids512
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "title": rec["preset"]["title"],
        "mode": mode,
        "mode_label": cfg.active_short_label(),
        "build_s": build_s,
        "weights_mb": w_mb,
        "peak_mb": peak_mb,
        "prefill512_ms": prefill_ms,
        "prefill512_tps": prefill_tps,
        "decode_b1_ms": d1[0],
        "decode_b1_tps": d1[1],
        "decode_b4_ms": d4[0],
        "decode_b4_tps": d4[1],
        "decode_b8_ms": d8[0],
        "decode_b8_tps": d8[1],
    }


class _FluxDoubleBlock(nn.Module):
    def __init__(self, dim: int, heads: int, cfg: PrecisionConfig):
        super().__init__()
        self.h = heads
        self.hd = dim // heads
        c_img = PrecisionConfig(**asdict(cfg))
        c_img.profile = "image"

        def mk(in_f: int, out_f: int, name: str):
            lin = nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16)
            nn.init.normal_(lin.weight, std=0.02)
            return convert_linear(lin, c_img, name=name)

        self.img_mod = mk(dim, dim * 6, "img_mod")
        self.txt_mod = mk(dim, dim * 6, "txt_mod")
        self.img_qkv = mk(dim, dim * 3, "img_qkv")
        self.txt_qkv = mk(dim, dim * 3, "txt_qkv")
        self.img_proj = mk(dim, dim, "img_proj")
        self.txt_proj = mk(dim, dim, "txt_proj")
        self.img_fc1 = mk(dim, dim * 4, "img_fc1")
        self.img_fc2 = mk(dim * 4, dim, "img_fc2")
        self.txt_fc1 = mk(dim, dim * 4, "txt_fc1")
        self.txt_fc2 = mk(dim * 4, dim, "txt_fc2")
        self.n = nn.LayerNorm(dim, elementwise_affine=False).cuda().half()

    def forward(self, img, txt, vec):
        B, Ti, D = img.shape
        Tt = txt.shape[1]
        v = F.silu(vec)
        is1, ib1, ig1, is2, ib2, ig2 = self.img_mod(v)[:, None].chunk(6, -1)
        ts1, tb1, tg1, ts2, tb2, tg2 = self.txt_mod(v)[:, None].chunk(6, -1)
        iqkv = self.img_qkv((1 + is1) * self.n(img) + ib1).view(B, Ti, 3, self.h, self.hd)
        tqkv = self.txt_qkv((1 + ts1) * self.n(txt) + tb1).view(B, Tt, 3, self.h, self.hd)
        q = torch.cat([tqkv[:, :, 0], iqkv[:, :, 0]], dim=1).transpose(1, 2)
        k = torch.cat([tqkv[:, :, 1], iqkv[:, :, 1]], dim=1).transpose(1, 2)
        v_ = torch.cat([tqkv[:, :, 2], iqkv[:, :, 2]], dim=1).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v_).transpose(1, 2).reshape(B, Tt + Ti, D)
        txt = txt + tg1 * self.txt_proj(o[:, :Tt])
        img = img + ig1 * self.img_proj(o[:, Tt:])
        txt = txt + tg2 * self.txt_fc2(F.gelu(self.txt_fc1((1 + ts2) * self.n(txt) + tb2), approximate="tanh"))
        img = img + ig2 * self.img_fc2(F.gelu(self.img_fc1((1 + is2) * self.n(img) + ib2), approximate="tanh"))
        return img, txt


class _FluxSingleBlock(nn.Module):
    def __init__(self, dim: int, heads: int, cfg: PrecisionConfig):
        super().__init__()
        self.h = heads
        self.hd = dim // heads
        c_img = PrecisionConfig(**asdict(cfg))
        c_img.profile = "image"

        def mk(in_f: int, out_f: int, name: str):
            lin = nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16)
            nn.init.normal_(lin.weight, std=0.02)
            return convert_linear(lin, c_img, name=name)

        self.mod = mk(dim, dim * 3, "single.mod")
        self.linear1 = mk(dim, dim * 7, "single.linear1")
        self.linear2 = mk(dim * 5, dim, "single.linear2")
        self.n = nn.LayerNorm(dim, elementwise_affine=False).cuda().half()

    def forward(self, x, vec):
        B, T, D = x.shape
        s, b, g = self.mod(F.silu(vec))[:, None].chunk(3, -1)
        qkv_mlp = self.linear1((1 + s) * self.n(x) + b)
        qkv = qkv_mlp[:, :, : 3 * D].view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        mlp = F.gelu(qkv_mlp[:, :, 3 * D :], approximate="tanh")
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).permute(0, 2, 1, 3).reshape(B, T, D)
        return x + g * self.linear2(torch.cat([attn, mlp], dim=-1))


def run_flux_benchmark(
    cfg: PrecisionConfig,
    resolution: int = 1024,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run exact 11.83B FLUX.1-dev DiT (19D+38S) benchmark with active precision."""
    gpu = get_gpu_info()
    if cfg.mode == "nvfp4" and progress_cb:
        rec = recommend_precision("flux_12b", gpu["total_gb"])
        if not rec["fits_nvfp4"]:
            progress_cb(rec["reason"])
    if cfg.mode != "nvfp4" and gpu["total_gb"] < 12.5:
        raise RuntimeError(
            f"FLUX.1-dev (11.83B) 在 {cfg.mode.upper()} 模式下需 ~{22.8 if cfg.mode=='fp16' else 11.6:.1f} GB 显存，"
            f"当前卡 {gpu['total_gb']:.1f} GiB 会直接 OOM！请切换到 NVFP4 模式。"
        )
    nvfp4_demo._load_kernels()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    img_tokens = (resolution // 16) ** 2
    txt_tokens = 512
    tag = (
        f"{cfg.w4_fmt.upper()}(G{cfg.effective_w4_group()}, adaLN={cfg.nvfp4_adaln_mode.upper()})"
        if cfg.mode == "nvfp4"
        else cfg.active_short_label()
    )

    if progress_cb:
        progress_cb(f"正在构建完整 11.83B FLUX.1-dev DiT (19双流+38单流) [{tag}]...")
    t0 = time.perf_counter()
    doubles = nn.ModuleList([_FluxDoubleBlock(3072, 24, cfg) for _ in range(19)]).eval()
    singles = nn.ModuleList([_FluxSingleBlock(3072, 24, cfg) for _ in range(38)]).eval()
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    w_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    img = torch.randn(1, img_tokens, 3072, device="cuda", dtype=torch.float16)
    txt = torch.randn(1, txt_tokens, 3072, device="cuda", dtype=torch.float16)
    vec = torch.randn(1, 3072, device="cuda", dtype=torch.float16)

    if progress_cb:
        progress_cb(f"构建完成 ({w_mb:.0f} MB, {build_s:.1f}s)，正在测 {resolution}×{resolution} 单步去噪耗时...")

    with torch.no_grad():
        def step():
            im, tx = img, txt
            for blk in doubles:
                im, tx = blk(im, tx, vec)
            x = torch.cat([tx, im], dim=1)
            for blk in singles:
                x = blk(x, vec)
            return x

        _ = step()
        torch.cuda.synchronize()
        ts = []
        for _ in range(4):
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            _ = step()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))

    ms_step = statistics.median(ts)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    doubles = singles = img = txt = vec = None
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "resolution": resolution,
        "build_s": build_s,
        "weights_mb": w_mb,
        "peak_mb": peak_mb,
        "ms_step": ms_step,
        "it_s": 1000.0 / ms_step,
        "schnell_4s": ms_step * 4.0 / 1000.0,
        "dev_20s": ms_step * 20.0 / 1000.0,
        "dev_28s": ms_step * 28.0 / 1000.0,
    }


def run_kernel_audit(progress_cb: Callable[[str], None] | None = None) -> dict:
    """Run full NVFP4 + W4A16 (MXFP4/NF4/INT4) + TFP8 (7 formats) + Native (5 formats) audit."""
    logs: list[str] = []

    def log(msg: str):
        logs.append(msg)
        if progress_cb:
            progress_cb(msg)

    info = get_gpu_info()
    log(f"[1/5] {info['name']} ({info['arch']}) 检查 4-bit 后端")
    funcs = nvfp4_demo._load_kernels()
    kernels = []
    if funcs and w4f.load_w4_kernels():
        from torch.cuda._utils import _get_gpu_runtime_library
        lib = _get_gpu_runtime_library()
        cuFuncGetAttribute = lib.cuFuncGetAttribute
        cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        cuFuncGetAttribute.restype = ctypes.c_int

        all_zero_spill = True
        for name in nvfp4_demo._KERNEL_NAMES:
            fn = funcs[name]
            vals = []
            for attr in (4, 3, 1):
                v = ctypes.c_int()
                assert cuFuncGetAttribute(ctypes.byref(v), attr, fn) == 0
                vals.append(v.value)
            if vals[1] != 0:
                all_zero_spill = False
            kernels.append({"name": name, "regs": vals[0], "local_b": vals[1], "smem_b": vals[2]})
        for k in w4f.audit_w4_kernels():
            if k["local_b"] != 0:
                all_zero_spill = False
            kernels.append(k)
        log(f"  -> 全部 {len(kernels)} 个 4-bit 核函数审计完成：{'全部 0 字节溢出 (PASS)' if all_zero_spill else '发现溢出 (FAIL)'}")

        log("[2/5] 验证 NVFP4 全部 16 个 E2M1 码点 (含 ±0) + GPU 融合量化器按位一致...")
        out16 = torch.empty(16, dtype=torch.float16, device="cuda")
        nvfp4_demo._launch_fp4("nvfp4_test_dec16", (1, 1, 1), (32, 1, 1), [out16], ("t",))
        got = out16.float().cpu()
        dec16_ok = bool(torch.equal(got, E2M1_LUT) and torch.equal(torch.signbit(got), torch.signbit(E2M1_LUT)))
    else:
        all_zero_spill = None
        log("PyTorch 兼容路径，跳过 CUDA 寄存器审计。")
        log("[2/5] 验证 NVFP4 解码和量化")
        codes = torch.arange(16, dtype=torch.uint8, device="cuda")
        packed = codes[::2] | (codes[1::2] << 4)
        layer = NVFP4Linear(32, 1, device="cuda")
        layer.qweight.copy_(packed.repeat(2))
        layer.block_scale.fill_(0x38)
        got = layer._decode(0, 1).flatten()[:16].cpu()
        dec16_ok = torch.equal(got, E2M1_LUT) and torch.equal(torch.signbit(got), torch.signbit(E2M1_LUT))
    torch.manual_seed(0)
    w = torch.randn(128, 512, device="cuda", dtype=torch.float16) * 1.7
    w[0, 5] = 42.0
    w[3, 16:32] = 0.0
    qw_g, bs_g, sg_g = quantize_nvfp4_cuda(w)
    qw_r, bs_r, sg_r = quantize_nvfp4_ref(w.cpu())
    quant_ok = abs(sg_g - sg_r) < 1e-12 and torch.equal(bs_g.cpu(), bs_r) and torch.equal(qw_g.cpu(), qw_r)
    log(f"  -> E2M1 解码：{'PASS' if dec16_ok else 'FAIL'} | NVFP4 量化器一致性：{'PASS' if quant_ok else 'FAIL'}")

    log("[3/5] 验证全部 5 种 4-bit ML 格式 (NVFP4 / MXFP4 / NF4 / INT4-Sym / INT4-Asym) FP64 精度门控...")
    fp4_acc_ok = True
    for w4_name in VALID_W4_FMTS:
        gs_list = (None,) if w4_name in ("nvfp4", "mxfp4") else (32, 64, 128)
        for gs in gs_list:
            torch.manual_seed(17)
            lin = nn.Linear(512, 200, bias=True, device="cuda", dtype=torch.float16)
            m = NVFP4Linear.from_linear(lin) if w4_name == "nvfp4" else W4A16Linear.from_linear(lin, fmt=w4_name, group_size=gs)
            w_ref = _dequant_ref_double(m)
            b_ref = m.bias_f32.double()
            # Exercise both dimensions of the chunked backend, including NVFP4.
            m.workspace_mb = 0
            for M in (1, 2, 4, 8, 16, 64, 301):
                x = torch.randn(M, 512, device="cuda", dtype=torch.float16)
                y = m(x).double()
                ref = x.double() @ w_ref.t() + b_ref
                tol = 2.0 ** -9 * ref.abs() + 1e-3 * ref.abs().max() + 1e-4
                if ((y - ref).abs() > tol).any().item():
                    fp4_acc_ok = False
                    log(f"  !! 4-bit {w4_name} (G={gs}) M={M} mismatch")
    log(f"  -> 全部 5 种 4-bit 格式数值检查：{'PASS' if fp4_acc_ok else 'FAIL'}")

    log("[4/5] 验证 TFP8 全部 7 种常用 ML FP8 格式 + MXFP8 (G=32) 核函数精度门控...")
    fp8_ok = True
    for fmt in VALID_FP8_FMTS:
        f_obj = tfp8.get_format(fmt)
        if f_obj.torch_dtype is not None:
            codes = torch.arange(256, dtype=torch.uint8)
            got_f = tfp8.decode(codes, fmt)
            ref_f = codes.view(f_obj.torch_dtype).float()
            same_nan = torch.equal(torch.isnan(got_f), torch.isnan(ref_f))
            fin = ~torch.isnan(ref_f)
            same_val = torch.equal(got_f[fin], ref_f[fin]) and torch.equal(torch.signbit(got_f[fin]), torch.signbit(ref_f[fin]))
            if not (same_nan and same_val):
                fp8_ok = False
                log(f"  !! {fmt} decode mismatch vs {f_obj.torch_dtype}")
        torch.manual_seed(11)
        lin = nn.Linear(512, 256, bias=True, device="cuda", dtype=torch.float16)
        gs = 32 if fmt == "e4m3fn" else None
        m8 = FP8Linear.from_linear(lin, fmt=fmt, group_size=gs, nan_check=False, large_m=256, large_m_backend="chunked")
        m8.workspace_mb = 0
        m8.out_dtype = torch.float16
        w_ref = tfp8.dequantize_weight(m8.qweight, m8.weight_scale, fmt, m8.group_size).double()
        b_ref = m8.bias_f32.double()
        for M in (1, 4, 16, 64, 300):
            x = torch.randn(M, 512, device="cuda", dtype=torch.float16)
            y = m8(x).double()
            ref = x.double() @ w_ref.t() + b_ref
            tol = 2.0 ** -9 * ref.abs() + 1e-3 * ref.abs().max() + 1e-4
            if ((y - ref).abs() > tol).any().item():
                fp8_ok = False
                log(f"  !! {fmt} kernel mismatch at M={M}")
    log(f"  -> TFP8 全部 7 种 FP8 格式 + MXFP8(G=32)：{'PASS' if fp8_ok else 'FAIL'}")

    log("[5/5] 验证全部 5 种原生高精度格式 (FP16 / BF16 / TBF16 / FP32 / TF32，含 1e12 动态范围防溢出)...")
    native_ok = True
    for nfmt in VALID_NATIVE_FMTS:
        torch.manual_seed(3)
        lin = nn.Linear(256, 128, bias=True, device="cuda", dtype=torch.float32)
        if nfmt == "tbf16":
            lin.weight.data.mul_(1e6)  # exceeds FP16 max=65504, tests TBF16 row-scale overflow safety!
        mn = NativePrecisionLinear.from_linear(lin, fmt=nfmt)
        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16 if nfmt == "tbf16" else torch.float16)
        if nfmt == "tbf16":
            x = x * 1e6
        y = mn(x)
        if not torch.isfinite(y).all().item():
            native_ok = False
            log(f"  !! Native {nfmt} produced non-finite output!")
    log(f"  -> 原生 5 种格式 ({', '.join(VALID_NATIVE_FMTS)})：{'PASS' if native_ok else 'FAIL'}")

    gc.collect()
    torch.cuda.empty_cache()

    return {
        "kernels": kernels,
        "all_zero_spill": all_zero_spill,
        "dec16_ok": dec16_ok,
        "quant_ok": quant_ok,
        "fp4_acc_ok": fp4_acc_ok,
        "fp8_ok": fp8_ok,
        "native_ok": native_ok,
        "all_passed": all_zero_spill is not False and dec16_ok and quant_ok and fp4_acc_ok and fp8_ok and native_ok,
        "logs": logs,
    }


def generate_usage_snippet(cfg: PrecisionConfig) -> str:
    """Return ready-to-paste Python code matching the current GUI selection."""
    if cfg.mode == "fp8":
        direct = (
            f"from tfp8 import FP8Linear\n"
            f"layer = FP8Linear.from_linear(\n"
            f"    linear, fmt={cfg.fp8_fmt!r}, group_size={cfg.fp8_group_size!r},\n"
            f"    large_m={cfg.fp8_large_m}, large_m_backend={cfg.fp8_large_m_backend!r},\n"
            f"    workspace_mb={cfg.fp8_workspace_mb}, nan_check={cfg.fp8_nan_check},\n"
            f")\n"
        )
    elif cfg.mode == "nvfp4":
        if cfg.w4_fmt == "nvfp4":
            direct = (
                f"from demos.nvfp4_demo import NVFP4Linear\n"
                f"layer = NVFP4Linear.from_linear(\n"
                f"    linear, large_m={cfg.nvfp4_large_m}, workspace_mb={cfg.nvfp4_workspace_mb}\n"
                f")  # 画图敏感 adaLN 层策略: {cfg.nvfp4_adaln_mode.upper()}\n"
            )
        else:
            direct = (
                f"from w4a16_formats import W4A16Linear\n"
                f"layer = W4A16Linear.from_linear(\n"
                f"    linear, fmt={cfg.w4_fmt!r}, group_size={cfg.effective_w4_group()},\n"
                f"    workspace_mb={cfg.nvfp4_workspace_mb},\n"
                f")\n"
            )
    else:
        direct = (
            f"from precision_runtime import NativePrecisionLinear\n"
            f"layer = NativePrecisionLinear.from_linear(linear, fmt={cfg.native_fmt!r})\n"
        )
    return (
        f"# 方式 1：直接跟随 GUI 实时切换的配置 (precision_config.json)\n"
        f"from precision_runtime import load_config, convert_model, convert_linear\n\n"
        f"cfg = load_config()          # 当前已选: {cfg.active_short_label()}\n"
        f"model, stats = convert_model(model, cfg)\n"
        f"print(stats)\n\n"
        f"# 方式 2：显式按当前 GUI 参数构造单层\n"
        + direct
    )
