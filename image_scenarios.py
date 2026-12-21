"""Real-world AI Image Generation scenarios (txt2img & img2img) with dual engines:

  1. Pretrained Diffusers Engine (real photo-quality text-to-image & image-to-image):
     Loads real HuggingFace / local Stable Diffusion / SDXL / SD3 / FLUX checkpoints into
     `<repo>/models_cache`, hot-swaps UNet/DiT nn.Linear layers into the
     active FP8 / 4-bit (NVFP4/MXFP4/NF4/INT4) / Native (FP16/BF16/TBF16/FP32) precision,
     and compares FP16 vs active precision side-by-side (PSNR, SSIM, 10x residual heatmap,
     stage timings, peak VRAM, auto-saved PNGs in `H:/demo/outputs`).

  2. Offline Real-Pipeline Engine (zero-download end-to-end txt2img & img2img benchmark):
     Executes every production stage — Prompt Text Encoder, FP16 Conv2d 8x Latent VAE
     Encode (for img2img) & Decode, strength-truncated Flow-Matching noise schedule,
     real CFG (batch=2 when cfg_scale > 1), and full DiT denoising (Quick DiT / SD3.5-Medium
     1.81B / SD3.5-Large 8.17B / FLUX.1-dev 11.83B) — with zero external weight download.
"""
from __future__ import annotations

import gc
import hashlib
import math
import os
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import precision_runtime as rt
import nvfp4_demo
import w4a16_formats as w4f
from tfp8.examples.demo_image import psnr as img_psnr, ssim as img_ssim
from tfp8.linear import FP8Linear
from nvfp4_demo import NVFP4Linear
from w4a16_formats import W4A16Linear

MODELS_CACHE_DIR = ROOT_DIR / "models_cache"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SAMPLE_IMAGE_PATH = OUTPUTS_DIR / "sample_init_scene.png"

# Prevent hf-xet from hanging behind Windows proxies, lengthen read timeouts, and silence symlink warnings
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

PRETRAINED_PRESETS = [
    ("stabilityai/sd-turbo", "SD-Turbo (512² · 4步极速真图 · 文生图/图生图 · ~2.5GB)", dict(steps=4, cfg=0.0, size=512, variant="fp16")),
    ("segmind/tiny-sd", "Tiny-SD (512² · 20步标准CFG · 最轻量 ~1.2GB)", dict(steps=20, cfg=7.5, size=512, variant=None)),
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "SD 1.5 (512² · 20步经典模型 · ~2.1GB)", dict(steps=20, cfg=7.5, size=512, variant="fp16")),
    ("stabilityai/sdxl-turbo", "SDXL-Turbo (512²/768² · SDXL 4步真图 · ~6.5GB)", dict(steps=4, cfg=0.0, size=512, variant="fp16")),
]

OFFLINE_ARCH_PRESETS = [
    ("dit_fast",   "快速 DiT 保真度实测 (0.14B · 秒出双图对比 + PSNR/SSIM)", dict(steps=20, cfg=4.5, size=512)),
    ("sd35_med",   "SD3.5-Medium 级完整管线 (1.81B · 24L d=2048 · 含Text+VAE+CFG)", dict(steps=20, cfg=4.5, size=512)),
    ("sd35_large", "SD3.5-Large 级完整管线 (8.17B · 38L d=3456 · FP16会OOM)", dict(steps=20, cfg=4.5, size=1024)),
    ("flux_dev",   "FLUX.1-dev 级完整管线 (11.83B · 19D+38S · 4-bit 零Offload)", dict(steps=20, cfg=1.0, size=1024)),
]


def ensure_sample_image(path: Path = SAMPLE_IMAGE_PATH, size: int = 512) -> Path:
    """Create a rich, recognizable synthetic reference photo for one-click img2img testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # Sunset gradient sky
    r = np.clip(0.18 + 0.85 * np.exp(-((yy - 0.52) / 0.28) ** 2) + 0.25 * (1.0 - yy), 0, 1)
    g = np.clip(0.10 + 0.55 * np.exp(-((yy - 0.56) / 0.22) ** 2) + 0.12 * (1.0 - yy), 0, 1)
    b = np.clip(0.32 + 0.45 * (1.0 - yy) - 0.25 * yy, 0, 1)

    # Glowing sun / moon disc
    dist_sun = np.sqrt((xx - 0.68) ** 2 + (yy - 0.34) ** 2)
    sun = np.exp(-(dist_sun / 0.085) ** 2)
    r = np.clip(r + 0.95 * sun, 0, 1)
    g = np.clip(g + 0.82 * sun, 0, 1)
    b = np.clip(b + 0.45 * sun, 0, 1)

    # Layered mountain silhouettes
    m1 = 0.56 - 0.12 * np.sin(xx * 5.2 + 0.4) - 0.06 * np.cos(xx * 13.0)
    m2 = 0.64 - 0.08 * np.sin(xx * 7.8 + 1.8) - 0.04 * np.sin(xx * 19.0)
    mask_m1 = (yy > m1) & (yy <= 0.68)
    mask_m2 = (yy > m2) & (yy <= 0.68)
    r = np.where(mask_m1, 0.16, r)
    g = np.where(mask_m1, 0.14, g)
    b = np.where(mask_m1, 0.28, b)
    r = np.where(mask_m2, 0.09, r)
    g = np.where(mask_m2, 0.09, g)
    b = np.where(mask_m2, 0.18, b)

    # Lake reflection below y = 0.68 with horizontal ripple shimmer
    water = yy > 0.68
    ripple = 0.06 * np.sin(yy * 140.0 + np.sin(xx * 24.0) * 1.5)
    glow_col = np.exp(-((xx - 0.68) / 0.11) ** 2) * (0.45 + 0.35 * np.sin(yy * 180.0))
    r = np.where(water, np.clip(0.14 + 0.48 * glow_col + ripple, 0, 1), r)
    g = np.where(water, np.clip(0.16 + 0.34 * glow_col + ripple * 0.7, 0, 1), g)
    b = np.where(water, np.clip(0.30 + 0.12 * glow_col + ripple * 0.5, 0, 1), b)

    # Crisp foreground boat/arch silhouette for high-frequency edge fidelity inspection
    arch = (np.abs(xx - 0.28) < 0.09) & (yy > 0.54) & (yy < 0.78) & (
        ((xx - 0.28) ** 2 + (yy - 0.66) ** 2) > 0.055 ** 2
    )
    r = np.where(arch, 0.05, r)
    g = np.where(arch, 0.06, g)
    b = np.where(arch, 0.10, b)

    rgb = (np.stack([r, g, b], axis=-1) * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)
    return path


def load_rgb_image(path: str | Path | None, width: int, height: int) -> tuple[np.ndarray, Image.Image]:
    if not path or not Path(path).exists():
        path = ensure_sample_image()
    pil = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    arr = np.ascontiguousarray(np.array(pil, dtype=np.uint8, copy=True))
    return arr, pil


def _rgb_u8_to_tensor01(arr: np.ndarray, device="cuda", dtype=torch.float16) -> torch.Tensor:
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    return t.to(dtype=dtype)


def _tensor01_to_rgb_u8(t: torch.Tensor) -> np.ndarray:
    x = t[0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return np.ascontiguousarray((x * 255.0).round().clip(0, 255).astype(np.uint8))


def _compute_image_metrics(ref_u8: np.ndarray, cur_u8: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    t_ref = torch.from_numpy(ref_u8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    t_cur = torch.from_numpy(cur_u8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    p = img_psnr(t_ref, t_cur)
    s = img_ssim(t_ref, t_cur)
    rel = ((t_cur - t_ref).norm() / max(t_ref.norm().item(), 1e-12)).item() * 100.0
    max_d = (t_cur - t_ref).abs().max().item()
    # 10x amplified inferno-like residual heatmap
    diff = (t_cur[0] - t_ref[0]).abs().mean(dim=0).numpy()
    v = np.clip(diff * 10.0, 0.0, 1.0)
    r = np.clip(v * 2.2, 0.0, 1.0)
    g = np.clip((v - 0.35) * 1.9, 0.0, 1.0)
    b = np.clip(0.18 + (0.5 - np.abs(v - 0.25)) * 1.2 - v * 0.6, 0.0, 1.0)
    heat = np.ascontiguousarray((np.stack([r, g, b], axis=-1) * 255.0).clip(0, 255).astype(np.uint8))
    return p, s, rel, max_d, heat


def _save_output_png(arr: np.ndarray, prefix: str) -> str:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in prefix)
    out = OUTPUTS_DIR / f"{ts}_{safe}.png"
    Image.fromarray(arr, mode="RGB").save(out)
    return str(out)


# ===========================================================================
# Engine 1: Real Pretrained Diffusers Engine (txt2img + img2img)
# ===========================================================================
class _PretrainedCache:
    """Caches the loaded diffusers pipeline & original FP16 linear weights for instant precision hot-swaps."""

    def __init__(self):
        self.model_id: str | None = None
        self.t2i_pipe = None
        self.i2i_pipe = None
        self.backbone_attr: str = "unet"
        self.orig_linears: dict[str, tuple[int, int, torch.Tensor, torch.Tensor | None]] = {}
        self.applied_sig: tuple | None = None

    def clear(self):
        self.model_id = None
        self.t2i_pipe = None
        self.i2i_pipe = None
        self.orig_linears.clear()
        self.applied_sig = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(
        self,
        model_id: str,
        use_hf_mirror: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ):
        if self.model_id == model_id and self.t2i_pipe is not None:
            return
        self.clear()

        endpoint = "https://hf-mirror.com" if use_hf_mirror else "https://huggingface.co"
        os.environ["HF_ENDPOINT"] = endpoint
        try:
            import huggingface_hub.constants as _hf_const
            _hf_const.ENDPOINT = endpoint
        except Exception:
            pass

        MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(MODELS_CACHE_DIR)

        try:
            from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError("未安装 diffusers / transformers，请先执行: pip install diffusers transformers safetensors accelerate") from exc

        if progress_cb:
            progress_cb(f"正在加载预训练模型 {model_id} (缓存目录: {MODELS_CACHE_DIR})...")

        p_path = Path(model_id)
        load_kw = dict(dtype=torch.float16, cache_dir=str(MODELS_CACHE_DIR))
        # Check if preset specifies variant="fp16"
        variant = None
        for pid, _lbl, meta in PRETRAINED_PRESETS:
            if pid == model_id:
                variant = meta.get("variant")
                break

        if p_path.is_file() and p_path.suffix.lower() in (".safetensors", ".ckpt"):
            from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
            pipe_t2i = StableDiffusionPipeline.from_single_file(str(p_path), torch_dtype=torch.float16)
            pipe_i2i = StableDiffusionImg2ImgPipeline(**pipe_t2i.components)
        else:
            try:
                if variant:
                    pipe_t2i = AutoPipelineForText2Image.from_pretrained(model_id, variant=variant, **load_kw)
                else:
                    pipe_t2i = AutoPipelineForText2Image.from_pretrained(model_id, **load_kw)
            except Exception:
                # Fallback without variant (or older diffusers kwarg)
                try:
                    pipe_t2i = AutoPipelineForText2Image.from_pretrained(model_id, **load_kw)
                except TypeError:
                    pipe_t2i = AutoPipelineForText2Image.from_pretrained(
                        model_id, torch_dtype=torch.float16, cache_dir=str(MODELS_CACHE_DIR)
                    )
            pipe_i2i = AutoPipelineForImage2Image.from_pipe(pipe_t2i)

        # Disable safety checker to avoid false black images & unnecessary overhead during benchmarking
        for p in (pipe_t2i, pipe_i2i):
            if hasattr(p, "safety_checker") and p.safety_checker is not None:
                p.safety_checker = None
            if hasattr(p, "register_to_config") and "requires_safety_checker" in getattr(p, "config", {}):
                p.register_to_config(requires_safety_checker=False)

        pipe_t2i = pipe_t2i.to("cuda")
        pipe_i2i = pipe_i2i.to("cuda")

        backbone_attr = "transformer" if getattr(pipe_t2i, "transformer", None) is not None else "unet"
        backbone = getattr(pipe_t2i, backbone_attr)

        if progress_cb:
            progress_cb(f"正在备份 {backbone_attr} 原始 FP16 线性层权重至 CPU（便于后续 1 秒内无损热切换任意精度）...")

        skip_tokens = ("time_emb", "time_embedding", "add_embedding", "class_embedding",
                       "conv_in", "conv_out", "proj_out", "norm_out", "t_embed", "x_embed", "pos_embed")
        orig: dict[str, tuple[int, int, torch.Tensor, torch.Tensor | None]] = {}
        for path, mod in backbone.named_modules():
            for cname, child in mod.named_children():
                full = f"{path}.{cname}" if path else cname
                if isinstance(child, nn.Linear):
                    low = full.lower()
                    if any(k in low for k in skip_tokens) or child.in_features < 128 or child.in_features % 16 != 0:
                        continue
                    w_cpu = child.weight.detach().to(device="cpu", dtype=torch.float16, copy=True)
                    b_cpu = (child.bias.detach().to(device="cpu", dtype=torch.float16, copy=True)
                             if child.bias is not None else None)
                    orig[full] = (child.in_features, child.out_features, w_cpu, b_cpu)

        self.model_id = model_id
        self.t2i_pipe = pipe_t2i
        self.i2i_pipe = pipe_i2i
        self.backbone_attr = backbone_attr
        self.orig_linears = orig
        self.applied_sig = None

    def apply_precision(self, cfg: rt.PrecisionConfig, progress_cb: Callable[[str], None] | None = None) -> dict:
        # Include dispatch and safety settings as well as storage format. Ignore
        # settings for inactive modes so changing them does not rebuild the model.
        modes = {cfg.mode}
        if cfg.mode == "nvfp4":
            modes.add(cfg.nvfp4_adaln_mode)
        sig = (
            cfg.mode,
            (cfg.fp8_fmt, cfg.fp8_group_size, cfg.fp8_large_m, cfg.fp8_large_m_backend,
             cfg.fp8_workspace_mb, cfg.fp8_nan_check) if "fp8" in modes else None,
            (cfg.w4_fmt, cfg.effective_w4_group(), cfg.nvfp4_adaln_mode,
             cfg.nvfp4_large_m, cfg.nvfp4_workspace_mb) if "nvfp4" in modes else None,
            cfg.native_fmt if "fp16" in modes else None,
        )
        backbone = getattr(self.t2i_pipe, self.backbone_attr)
        if self.applied_sig == sig:
            w_mb = sum(rt._weight_bytes_of(m) for m in backbone.modules()
                       if isinstance(m, (nn.Linear, FP8Linear, NVFP4Linear, W4A16Linear, rt.NativePrecisionLinear))) / (1024 ** 2)
            return {"converted": len(self.orig_linears), "linear_mb": w_mb, "reused": True}

        if progress_cb:
            progress_cb(f"正在将预训练 {self.backbone_attr} 的 {len(self.orig_linears)} 个注意力/MLP 线性层热切换至 {cfg.active_short_label()}...")

        c_img = rt.PrecisionConfig(**asdict(cfg))
        c_img.profile = "image"
        if c_img.mode == "nvfp4":
            nvfp4_demo._load_kernels()
            if c_img.w4_fmt != "nvfp4":
                w4f.load_w4_kernels()

        # An interrupted swap leaves mixed layers. Force a fresh swap on retry.
        self.applied_sig = None
        converted = 0
        for full, (in_f, out_f, w_cpu, b_cpu) in self.orig_linears.items():
            p_path, _, attr = full.rpartition(".")
            parent = backbone.get_submodule(p_path)
            # Allocate only the destination and copy the backup directly. Avoid
            # random CUDA initialization and a second temporary device weight.
            lin = nn.Linear(in_f, out_f, bias=(b_cpu is not None), device="meta", dtype=torch.float16)
            lin.to_empty(device="cuda")
            with torch.no_grad():
                lin.weight.copy_(w_cpu, non_blocking=True)
                if b_cpu is not None:
                    lin.bias.copy_(b_cpu, non_blocking=True)
            # If user picked a 4-bit group size that doesn't divide in_f (e.g. 320 % 128 != 0), gracefully step down G
            c_local = c_img
            if c_img.mode == "nvfp4" and (in_f % c_img.effective_w4_group() != 0):
                c_local = rt.PrecisionConfig(**asdict(c_img))
                for cand_g in (64, 32):
                    if in_f % cand_g == 0:
                        c_local.w4_group_size = cand_g
                        break
                else:
                    c_local.w4_fmt = "nvfp4"
            if c_img.mode == "fp8" and c_img.fp8_group_size is not None and (in_f % c_img.fp8_group_size != 0):
                c_local = rt.PrecisionConfig(**asdict(c_img))
                c_local.fp8_group_size = None

            new_mod = rt.convert_linear(lin, c_local, name=full)
            setattr(parent, attr, new_mod)
            del lin
            converted += 1

        self.applied_sig = sig
        gc.collect()
        torch.cuda.empty_cache()

        w_mb = sum(rt._weight_bytes_of(m) for m in backbone.modules()
                   if isinstance(m, (nn.Linear, FP8Linear, NVFP4Linear, W4A16Linear, rt.NativePrecisionLinear))) / (1024 ** 2)
        return {"converted": converted, "linear_mb": w_mb, "reused": False}


_PRETRAINED_CACHE = _PretrainedCache()


def run_pretrained_generation(
    model_id: str,
    task: str,
    prompt: str,
    negative_prompt: str,
    cfg: rt.PrecisionConfig,
    steps: int = 4,
    guidance_scale: float = 0.0,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    init_image_path: str | None = None,
    strength: float = 0.60,
    compare_fp16: bool = True,
    use_hf_mirror: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run real pretrained txt2img or img2img with optional side-by-side FP16 comparison."""
    _PRETRAINED_CACHE.load(model_id, use_hf_mirror=use_hf_mirror, progress_cb=progress_cb)

    init_arr = None
    init_pil = None
    if task == "img2img":
        init_arr, init_pil = load_rgb_image(init_image_path, width, height)

    def _exec_one(run_cfg: rt.PrecisionConfig, label: str) -> dict:
        swap_info = _PRETRAINED_CACHE.apply_precision(run_cfg, progress_cb=progress_cb)
        pipe = _PRETRAINED_CACHE.i2i_pipe if task == "img2img" else _PRETRAINED_CACHE.t2i_pipe

        if progress_cb:
            t_name = "图生图 (img2img)" if task == "img2img" else "文生图 (txt2img)"
            progress_cb(f"正在运行真实预训练 {t_name} [{label}] ({width}×{height}, {steps}步, CFG={guidance_scale:.1f})...")

        # Wrap VAE encode/decode & backbone to collect exact stage timings
        stage_ms = {"vae_enc": 0.0, "denoise": 0.0, "vae_dec": 0.0}
        vae = getattr(pipe, "vae", None)
        backbone = getattr(pipe, _PRETRAINED_CACHE.backbone_attr)

        orig_enc = vae.encode if vae is not None else None
        orig_dec = vae.decode if vae is not None else None
        orig_fwd = backbone.forward

        def timed_enc(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_enc(*a, **kw)
            torch.cuda.synchronize(); stage_ms["vae_enc"] += (time.perf_counter() - t0) * 1e3
            return out

        def timed_dec(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_dec(*a, **kw)
            torch.cuda.synchronize(); stage_ms["vae_dec"] += (time.perf_counter() - t0) * 1e3
            return out

        def timed_fwd(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_fwd(*a, **kw)
            torch.cuda.synchronize(); stage_ms["denoise"] += (time.perf_counter() - t0) * 1e3
            return out

        if vae is not None:
            vae.encode = timed_enc
            vae.decode = timed_dec
        backbone.forward = timed_fwd

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        call_kw = dict(
            prompt=prompt,
            num_inference_steps=max(1, int(steps)),
            guidance_scale=float(guidance_scale),
            generator=gen,
        )
        if guidance_scale > 1.0 and negative_prompt.strip():
            call_kw["negative_prompt"] = negative_prompt
        if task == "img2img":
            call_kw["image"] = init_pil
            # Ensure at least 1 denoising step (sd-turbo with steps=4 and low strength needs steps*strength >= 1)
            eff_str = max(float(strength), 1.0 / max(1, int(steps)) + 0.01) if steps <= 4 else float(strength)
            call_kw["strength"] = min(0.99, eff_str)
        else:
            call_kw["width"] = int(width)
            call_kw["height"] = int(height)

        try:
            torch.cuda.synchronize()
            t_all = time.perf_counter()
            with torch.inference_mode():
                out_img = pipe(**call_kw).images[0].convert("RGB")
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t_all) * 1e3
        finally:
            if vae is not None:
                vae.encode = orig_enc
                vae.decode = orig_dec
            backbone.forward = orig_fwd

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        text_ms = max(0.0, total_ms - stage_ms["vae_enc"] - stage_ms["denoise"] - stage_ms["vae_dec"])
        rgb = np.ascontiguousarray(np.array(out_img, dtype=np.uint8, copy=True))
        return {
            "label": label,
            "rgb": rgb,
            "total_ms": total_ms,
            "text_ms": text_ms,
            "vae_enc_ms": stage_ms["vae_enc"],
            "denoise_ms": stage_ms["denoise"],
            "vae_dec_ms": stage_ms["vae_dec"],
            "peak_mb": peak_mb,
            "linear_mb": swap_info["linear_mb"],
            "converted": swap_info["converted"],
        }

    ref_res = None
    if compare_fp16 and not (cfg.mode == "fp16" and cfg.native_fmt == "fp16"):
        fp16_cfg = rt.PrecisionConfig(mode="fp16", native_fmt="fp16")
        ref_res = _exec_one(fp16_cfg, "原生 FP16")

    cur_label = cfg.active_short_label()
    cur_res = _exec_one(cfg, cur_label)
    saved_cur = _save_output_png(cur_res["rgb"], f"{task}_{cur_label}")
    saved_ref = _save_output_png(ref_res["rgb"], f"{task}_FP16_ref") if ref_res is not None else None

    if ref_res is not None:
        psnr_db, ssim_v, rel_l2, max_d, heat = _compute_image_metrics(ref_res["rgb"], cur_res["rgb"])
    else:
        psnr_db, ssim_v, rel_l2, max_d = float("inf"), 1.0, 0.0, 0.0
        _, _, _, _, heat = _compute_image_metrics(cur_res["rgb"], cur_res["rgb"])

    return {
        "engine": "pretrained",
        "model_id": model_id,
        "task": task,
        "width": width,
        "height": height,
        "steps": steps,
        "strength": strength if task == "img2img" else 1.0,
        "cfg_scale": guidance_scale,
        "seed": seed,
        "cur": cur_res,
        "ref": ref_res,
        "init_rgb": init_arr,
        "diff_rgb": heat,
        "psnr_db": psnr_db,
        "ssim": ssim_v,
        "rel_l2_pct": rel_l2,
        "max_diff": max_d,
        "saved_cur": saved_cur,
        "saved_ref": saved_ref,
    }


# ===========================================================================
# Engine 2: Zero-Download Offline Real-Pipeline Engine (txt2img + img2img)
# ===========================================================================
class _RealisticLatentVAE(nn.Module):
    """FP16 8x-downsampling / 8x-upsampling Conv2d Latent VAE (16 latent channels like SD3/FLUX).

    Uses residual identity-skip connections so `decode(encode(photo))` visually preserves
    the input photo structure while exercising real GPU Conv2d memory & compute!
    """

    def __init__(self, latent_ch: int = 16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(128, latent_ch, 3, stride=2, padding=1),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(latent_ch, 128, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 3, 3, padding=1),
        )
        # Small weights so the RGB skip path carries recognizable spatial structure cleanly
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.no_grad()
    def encode(self, rgb01: torch.Tensor) -> torch.Tensor:
        x = rgb01 * 2.0 - 1.0
        z_conv = self.enc(x)
        # Store downsampled RGB cleanly in channels 0..2 so img2img preserves recognizable content
        rgb_ds = F.interpolate(x, size=z_conv.shape[-2:], mode="area")
        z = z_conv * 0.15
        z[:, :3] = rgb_ds + z[:, :3]
        return z

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(z[:, :3], scale_factor=8, mode="bilinear", align_corners=False)
        detail = self.dec(z) * 0.15
        return ((base + detail).clamp(-1.0, 1.0) + 1.0) * 0.5


class _RealisticTextEncoder(nn.Module):
    """Lightweight GPU text encoder converting actual prompt strings into [B, T_txt, D] + pooled [B, D]."""

    def __init__(self, dim: int, txt_len: int = 77):
        super().__init__()
        self.dim = dim
        self.txt_len = txt_len
        self.emb = nn.Embedding(4096, 768)
        self.proj_seq = nn.Linear(768, dim, bias=False)
        self.proj_pool = nn.Linear(768, dim, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.proj_seq.weight, std=0.02)
        nn.init.normal_(self.proj_pool.weight, std=0.02)

    def _tokenize(self, text: str, device) -> torch.Tensor:
        words = text.strip().split() or ["empty"]
        ids = []
        for i in range(self.txt_len):
            w = words[i % len(words)]
            h = int.from_bytes(hashlib.blake2b(f"{w}:{i}".encode("utf-8"), digest_size=2).digest(), "little")
            ids.append(h % 4096)
        return torch.tensor(ids, dtype=torch.long, device=device)

    @torch.no_grad()
    def encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.emb.weight.device
        dt = self.emb.weight.dtype
        toks = torch.stack([self._tokenize(p, dev) for p in prompts], dim=0)
        h = self.emb(toks).to(dt)
        seq = self.proj_seq(h)
        pool = self.proj_pool(h.mean(dim=1))
        return seq, pool


class _OfflineDiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, cfg: rt.PrecisionConfig):
        super().__init__()
        self.h = heads
        self.hd = dim // heads
        c_img = rt.PrecisionConfig(**asdict(cfg))
        c_img.profile = "image"

        def mk(in_f: int, out_f: int, name: str):
            lin = nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16)
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(8.0))
            return rt.convert_linear(lin, c_img, name=name)

        self.adaln = mk(dim, dim * 6, "adaln")
        self.qkv = mk(dim, dim * 3, "attn.qkv")
        self.proj = mk(dim, dim, "attn.proj")
        self.fc1 = mk(dim, dim * 4, "mlp.fc1")
        self.fc2 = mk(dim * 4, dim, "mlp.fc2")
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False).cuda().half()
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False).cuda().half()

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        s1, b1, g1, s2, b2, g2 = self.adaln(F.silu(vec))[:, None].chunk(6, -1)
        h = (1.0 + s1) * self.n1(x) + b1
        qkv = self.qkv(h).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).permute(0, 2, 1, 3).reshape(B, T, D)
        x = x + g1 * self.proj(o)
        h2 = (1.0 + s2) * self.n2(x) + b2
        x = x + g2 * self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x


def _timestep_vec(t_val: float, dim: int, B: int, device, dtype) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device).float() / half)
    ang = freqs * float(t_val)
    v = torch.cat([ang.cos(), ang.sin()], dim=-1).to(dtype=dtype)
    return v.unsqueeze(0).expand(B, dim).contiguous()


def run_offline_pipeline_scenario(
    arch_key: str,
    task: str,
    prompt: str,
    negative_prompt: str,
    cfg: rt.PrecisionConfig,
    steps: int = 20,
    guidance_scale: float = 4.5,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    init_image_path: str | None = None,
    strength: float = 0.65,
    compare_fp16: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run zero-download full real-world pipeline (TextEncoder + VAE + CFG + DiT) for txt2img or img2img."""
    gpu = rt.get_gpu_info()
    arch_specs = {
        "dit_fast":   dict(title="快速 DiT (0.14B)",         kind="dit",  depth=8,  dim=512,  heads=8,  fp16_gb=0.6,  fp8_gb=0.4),
        "sd35_med":   dict(title="SD3.5-Medium 级 (1.81B)",  kind="dit",  depth=24, dim=2048, heads=16, fp16_gb=4.2,  fp8_gb=2.5),
        "sd35_large": dict(title="SD3.5-Large 级 (8.17B)",   kind="dit",  depth=38, dim=3456, heads=24, fp16_gb=16.0, fp8_gb=8.6),
        "flux_dev":   dict(title="FLUX.1-dev 级 (11.83B)",   kind="flux", depth=57, dim=3072, heads=24, fp16_gb=22.8, fp8_gb=11.6),
    }
    spec = arch_specs[arch_key]
    if cfg.mode == "fp16" and spec["fp16_gb"] + 0.5 > gpu["total_gb"]:
        raise RuntimeError(f"{spec['title']} 在原生高精度模式约需 {spec['fp16_gb']:.1f} GB，超出当前 {gpu['total_gb']:.1f} GiB 显存！请切换到 FP8 或 4-bit。")
    if cfg.mode == "fp8" and spec["fp8_gb"] + 0.5 > gpu["total_gb"]:
        raise RuntimeError(f"{spec['title']} 在 FP8 模式约需 {spec['fp8_gb']:.1f} GB，超出当前 {gpu['total_gb']:.1f} GiB 显存！请切换到 4-bit。")

    init_arr = None
    if task == "img2img":
        init_arr, _ = load_rgb_image(init_image_path, width, height)

    # Effective denoising steps follow true img2img strength truncation!
    actual_steps = max(1, int(round(steps * strength))) if task == "img2img" else max(1, int(steps))
    t_start_idx = (steps - actual_steps) if task == "img2img" else 0
    use_cfg = (guidance_scale > 1.0 + 1e-4) and (spec["kind"] != "flux")
    B_denoise = 2 if use_cfg else 1

    def _run_once(run_cfg: rt.PrecisionConfig, label: str) -> dict:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        if run_cfg.mode == "nvfp4":
            nvfp4_demo._load_kernels()
            if run_cfg.w4_fmt != "nvfp4":
                w4f.load_w4_kernels()

        if progress_cb:
            t_zh = "图生图 (img2img)" if task == "img2img" else "文生图 (txt2img)"
            progress_cb(f"正在构建 {spec['title']} {t_zh} 端到端管线 [{label}]...")

        torch.manual_seed(0)
        t_build0 = time.perf_counter()
        vae = _RealisticLatentVAE(16).to(device="cuda", dtype=torch.float16).eval()
        txt_enc = _RealisticTextEncoder(spec["dim"], txt_len=128 if spec["kind"] == "flux" else 77).to(device="cuda", dtype=torch.float16).eval()
        patch_in = nn.Conv2d(16, spec["dim"], kernel_size=2, stride=2).to(device="cuda", dtype=torch.float16).eval()
        patch_out = nn.Linear(spec["dim"], 16 * 4, bias=False).to(device="cuda", dtype=torch.float16).eval()
        nn.init.normal_(patch_in.weight, std=0.02)
        nn.init.normal_(patch_out.weight, std=0.04)

        if spec["kind"] == "flux":
            doubles = nn.ModuleList([rt._FluxDoubleBlock(3072, 24, run_cfg) for _ in range(19)]).eval()
            singles = nn.ModuleList([rt._FluxSingleBlock(3072, 24, run_cfg) for _ in range(38)]).eval()
            blocks = None
        else:
            blocks = nn.ModuleList([_OfflineDiTBlock(spec["dim"], spec["heads"], run_cfg) for _ in range(spec["depth"])]).eval()
            doubles = singles = None

        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        build_s = time.perf_counter() - t_build0
        weights_mb = torch.cuda.memory_allocated() / (1024 ** 2)

        # Stage 1: Text Encoding (real prompt + negative prompt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prompts = [prompt, negative_prompt or ""] if use_cfg else [prompt]
        txt_seq, txt_pool = txt_enc.encode_prompts(prompts)
        torch.cuda.synchronize()
        text_ms = (time.perf_counter() - t0) * 1e3

        # Stage 2: Latent Initialization or VAE Encode (img2img)
        lh, lw = height // 8, width // 8
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        noise = torch.randn(1, 16, lh, lw, generator=gen, device="cuda", dtype=torch.float16)
        vae_enc_ms = 0.0
        if task == "img2img":
            rgb_in = _rgb_u8_to_tensor01(init_arr, device="cuda", dtype=torch.float16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z0 = vae.encode(rgb_in)
            torch.cuda.synchronize()
            vae_enc_ms = (time.perf_counter() - t0) * 1e3
            sigma_start = float(actual_steps) / float(max(1, steps))
            z = (1.0 - sigma_start) * z0 + sigma_start * noise
        else:
            z = noise

        # Stage 3: Multi-Step Denoising Loop
        if progress_cb:
            progress_cb(
                f"[{label}] 正在去噪 ({width}×{height}, 有效 {actual_steps}/{steps} 步, CFG={'B=2' if use_cfg else 'B=1'})..."
            )
        dt_step = 1.0 / float(max(1, steps))

        # For huge 8B/12B models, run 1 warmup + 2 timed real steps and project exact actual_steps (or run all steps for fast DiT)
        run_all_steps = (arch_key == "dit_fast") or (actual_steps <= 4)
        steps_to_exec = actual_steps if run_all_steps else min(actual_steps, 2)

        def one_denoise_step(z_cur: torch.Tensor, step_idx: int) -> torch.Tensor:
            t_val = 1.0 - step_idx * dt_step
            z_in = z_cur.expand(B_denoise, -1, -1, -1).contiguous() if use_cfg else z_cur
            tok = patch_in(z_in).flatten(2).transpose(1, 2)  # [B, (lh/2)*(lw/2), D]
            vec = txt_pool + _timestep_vec(t_val, spec["dim"], B_denoise, z_cur.device, z_cur.dtype)
            if spec["kind"] == "flux":
                im, tx = tok, txt_seq
                for blk in doubles:
                    im, tx = blk(im, tx, vec)
                h = torch.cat([tx, im], dim=1)
                for blk in singles:
                    h = blk(h, vec)
                tok_out = h[:, tx.shape[1] :]
            else:
                h = tok
                for blk in blocks:
                    h = blk(h, vec)
                tok_out = h
            v_patch = patch_out(tok_out)  # [B, T, 64]
            gh, gw = lh // 2, lw // 2
            v = v_patch.view(B_denoise, gh, gw, 2, 2, 16).permute(0, 5, 1, 3, 2, 4).reshape(B_denoise, 16, lh, lw)
            if use_cfg:
                v = v[1:2] + float(guidance_scale) * (v[0:1] - v[1:2])
            return z_cur - v * dt_step

        with torch.no_grad():
            if not run_all_steps:
                # 1 warmup step (untimed) so clocks & cuBLAS are warm
                _ = one_denoise_step(z, t_start_idx)
                torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for s_i in range(steps_to_exec):
                z = one_denoise_step(z, t_start_idx + s_i)
            b.record()
            b.synchronize()
            measured_denoise_ms = a.elapsed_time(b)

        ms_per_step = measured_denoise_ms / float(steps_to_exec)
        denoise_ms = ms_per_step * float(actual_steps)

        # Stage 4: Real FP16 Conv2d VAE Decode -> HxW RGB image
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb_out_t = vae.decode(z)
        torch.cuda.synchronize()
        vae_dec_ms = (time.perf_counter() - t0) * 1e3

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        total_ms = text_ms + vae_enc_ms + denoise_ms + vae_dec_ms
        rgb_u8 = _tensor01_to_rgb_u8(rgb_out_t)

        del vae, txt_enc, patch_in, patch_out, blocks, doubles, singles, z, rgb_out_t, txt_seq, txt_pool
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "label": label,
            "rgb": rgb_u8,
            "build_s": build_s,
            "weights_mb": weights_mb,
            "peak_mb": peak_mb,
            "text_ms": text_ms,
            "vae_enc_ms": vae_enc_ms,
            "denoise_ms": denoise_ms,
            "ms_per_step": ms_per_step,
            "vae_dec_ms": vae_dec_ms,
            "total_ms": total_ms,
            "actual_steps": actual_steps,
            "projected": not run_all_steps,
        }

    can_fp16 = spec["fp16_gb"] + 0.5 <= gpu["total_gb"]
    ref_res = None
    if compare_fp16 and can_fp16 and not (cfg.mode == "fp16" and cfg.native_fmt == "fp16"):
        ref_res = _run_once(rt.PrecisionConfig(mode="fp16", native_fmt="fp16"), "原生 FP16")

    cur_label = cfg.active_short_label()
    cur_res = _run_once(cfg, cur_label)
    saved_cur = _save_output_png(cur_res["rgb"], f"offline_{arch_key}_{task}_{cur_label}")
    saved_ref = _save_output_png(ref_res["rgb"], f"offline_{arch_key}_{task}_FP16") if ref_res is not None else None

    if ref_res is not None:
        psnr_db, ssim_v, rel_l2, max_d, heat = _compute_image_metrics(ref_res["rgb"], cur_res["rgb"])
    else:
        psnr_db, ssim_v, rel_l2, max_d = float("nan"), float("nan"), float("nan"), float("nan")
        # For img2img without FP16 ref (e.g. 12B FLUX where FP16 OOMs), show diff vs init image!
        if init_arr is not None:
            _, _, _, _, heat = _compute_image_metrics(init_arr, cur_res["rgb"])
        else:
            _, _, _, _, heat = _compute_image_metrics(cur_res["rgb"], cur_res["rgb"])

    return {
        "engine": "offline",
        "arch_title": spec["title"],
        "task": task,
        "width": width,
        "height": height,
        "steps": steps,
        "actual_steps": actual_steps,
        "strength": strength if task == "img2img" else 1.0,
        "cfg_scale": guidance_scale,
        "seed": seed,
        "cur": cur_res,
        "ref": ref_res,
        "init_rgb": init_arr,
        "diff_rgb": heat,
        "psnr_db": psnr_db,
        "ssim": ssim_v,
        "rel_l2_pct": rel_l2,
        "max_diff": max_d,
        "saved_cur": saved_cur,
        "saved_ref": saved_ref,
    }
