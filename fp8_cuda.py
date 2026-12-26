"""Bridge from PyTorch to the fused FP8 GEMM kernel (fp8_gemm_kernel.cu), compiled with NVRTC via ctypes."""
import ctypes
import glob
import os
import threading

import torch


def _cuda_root():
    """CUDA_PATH / CUDA_HOME if set, else the newest toolkit under the default Windows install dir."""
    for var in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(var):
            return os.environ[var]
    base = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                        "NVIDIA GPU Computing Toolkit", "CUDA")
    found = sorted(glob.glob(os.path.join(base, "v*")))
    if not found:
        raise RuntimeError("CUDA toolkit not found: set CUDA_PATH")
    return found[-1]


KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp8_gemm_kernel.cu")

FORMATS = {  # name -> (torch dtype, max finite)
    "e4m3": (torch.float8_e4m3fn, 448.0),
    "e5m2": (torch.float8_e5m2, 57344.0),
}
BLOCK = 32

_init_lock = threading.Lock()
_cu = _launch = _stream = None
_mods = {}   # device index -> CUmodule
_fns = {}    # (device index, name) -> CUfunction
_luts = {}


def _dev_key(device) -> str:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(d)


def _find_nvrtc(cuda_bin: str) -> str:
    for d in (cuda_bin, os.path.join(os.path.dirname(torch.__file__), "lib")):
        if os.path.isdir(d):
            hits = sorted(glob.glob(os.path.join(d, "nvrtc64_*_0.dll")))
            if hits:
                return hits[-1]
    raise RuntimeError(f"nvrtc64_*_0.dll not found under {cuda_bin!r} or torch/lib")


def _init(dev: int | None = None):
    global _cu, _launch, _stream
    if dev is None:
        dev = torch.cuda.current_device()
    if dev in _mods:
        return _mods[dev]
    with _init_lock:
        if dev in _mods:
            return _mods[dev]
        with torch.cuda.device(dev):
            torch.zeros(1, device=f"cuda:{dev}")  # ensure primary context is current on this thread
            root = _cuda_root()
            cuda_bin = os.path.join(root, "bin")
            cuda_inc = os.path.join(root, "include")
            if hasattr(os, "add_dll_directory") and os.path.isdir(cuda_bin):
                os.add_dll_directory(cuda_bin)
            nvrtc = ctypes.CDLL(_find_nvrtc(cuda_bin))
            if _cu is None:
                _cu = ctypes.CDLL("nvcuda.dll")
                _launch = _cu.cuLaunchKernel
                _launch.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [
                    ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
                _launch.restype = ctypes.c_int
                _stream = torch._C._cuda_getCurrentRawStream

            major, minor = torch.cuda.get_device_capability(dev)
            with open(KERNEL, "rb") as fh:
                src = fh.read()
            prog = ctypes.c_void_p()
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"fp8_gemm_kernel.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
            try:
                opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17", b"-default-device",
                        b"-I" + cuda_inc.encode()]
                arr = (ctypes.c_char_p * len(opts))(*opts)
                rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
                n = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
                log_txt = ""
                if n.value > 1:
                    log = ctypes.create_string_buffer(n.value)
                    nvrtc.nvrtcGetProgramLog(prog, log)
                    log_txt = log.value.decode(errors="replace")
                    print(log_txt)
                if rc != 0:
                    raise RuntimeError(f"NVRTC compile failed (rc={rc}): {log_txt}")
                rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(n))
                if rc != 0:
                    raise RuntimeError(f"nvrtcGetCUBINSize failed: {rc}")
                cubin = ctypes.create_string_buffer(n.value)
                rc = nvrtc.nvrtcGetCUBIN(prog, cubin)
                if rc != 0:
                    raise RuntimeError(f"nvrtcGetCUBIN failed: {rc}")
            finally:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            mod = ctypes.c_void_p()
            rc = _cu.cuModuleLoadData(ctypes.byref(mod), cubin)
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData failed: {rc}")
            _mods[dev] = mod
            return mod


def lut(fmt, device="cuda"):
    """uint8 -> fp16 table (bit-identical to fp8.h's LUT, see tests/verify_lut.py)."""
    key = (fmt, _dev_key(device))
    t = _luts.get(key)
    if t is None:
        dt, _ = FORMATS[fmt]
        t = _luts[key] = torch.arange(256, dtype=torch.uint8, device=device).view(dt).to(torch.float16)
    return t


def quantize_k(x, fmt, ue8m0=False):
    """Quantize x (R, K) in blocks of 32 along K. Returns uint8 codes (R,K), scales (R,K/32).
    Scales are FP32, or UE8M0 bytes (value 2^(e-127)) when ue8m0."""
    dt, mx = FORMATS[fmt]
    if not x.is_cuda:
        raise ValueError("quantize_k: x must be a CUDA tensor")
    if x.dim() != 2:
        raise ValueError(f"quantize_k: expected 2D tensor (R, K), got shape {tuple(x.shape)}")
    R, K = x.shape
    if K % BLOCK:
        raise ValueError(f"quantize_k: K={K} must be a multiple of {BLOCK}")
    xb = x.float().reshape(R, K // BLOCK, BLOCK)
    s = (xb.abs().amax(-1) / mx).clamp_min(1e-12)
    if ue8m0:
        e = torch.ceil(torch.log2(s)).clamp(-127, 127)
        s = torch.exp2(e)
        s_out = (e + 127).to(torch.uint8)
    else:
        s_out = s
    q = (xb / s[..., None]).clamp(-mx, mx).to(dt).view(torch.uint8).reshape(R, K)
    return q, s_out


class Fp8Weight:
    """B (K,N) quantized along K per output column; scales laid out (K/32, N)."""

    def __init__(self, w, fmt="e4m3", ue8m0=False):
        if not w.is_cuda:
            raise ValueError("Fp8Weight: w must be a CUDA tensor")
        if w.dim() != 2:
            raise ValueError(f"Fp8Weight: expected 2D tensor (K, N), got shape {tuple(w.shape)}")
        if w.shape[0] % BLOCK:
            raise ValueError(f"Fp8Weight: K={w.shape[0]} must be a multiple of {BLOCK}")
        q, s = quantize_k(w.t().contiguous(), fmt, ue8m0)
        self.q, self.s = q.t().contiguous(), s.t().contiguous()
        self.fmt, self.ue8m0 = fmt, ue8m0
        self.K, self.N = w.shape


def fp8_linear(x, w, bias, act_fmt=None):
    """x (M,K) float -> fused FP8 GEMM -> (M,N) fp32 (+bias). Activations are quantized
    dynamically per row and 32-wide K block, in the same format family as the weights."""
    if x.dim() != 2:
        raise ValueError(f"fp8_linear: expected 2D x (M, K), got shape {tuple(x.shape)}")
    act_fmt = act_fmt or w.fmt
    M, K = x.shape
    if not (x.is_cuda and w.q.is_cuda and w.s.is_cuda and (bias is None or bias.is_cuda)):
        raise ValueError("fp8_linear: x, weights and bias must all be CUDA tensors")
    if not (x.device == w.q.device == w.s.device and (bias is None or x.device == bias.device)):
        raise ValueError(f"fp8_linear: tensors on different devices ({x.device}, {w.q.device}, "
                         f"{w.s.device}, {None if bias is None else bias.device})")
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != w.N):
        raise ValueError(f"fp8_linear: bias shape {tuple(bias.shape)} must be ({w.N},)")
    if M % 32 or K % 32 or w.N % 32 or K != w.K:
        raise ValueError(f"fp8_linear: need M, K, N multiples of 32 and K == w.K; "
                         f"got M={M} K={K} N={w.N} w.K={w.K}")
    if M == 0 or w.N == 0:
        return torch.empty(M, w.N, dtype=torch.float32, device=x.device)
    dev = x.get_device()
    from tfp8 import _ext
    aq, sa = quantize_k(x, act_fmt, w.ue8m0)
    if not _ext.fused_candidate(dev):
        from tfp8._chunked import portable_linear

        def unpack(codes, scales, fmt):
            values = lut(fmt, x.device)[codes.long()].float()
            scales = torch.exp2(scales.float() - 127) if w.ue8m0 else scales.float()
            return (values.reshape(*scales.shape, BLOCK) * scales.unsqueeze(-1)).flatten(1)

        def decode(j, end):
            return unpack(w.q[:, j:end].t(), w.s[:, j:end].t(), w.fmt)

        return portable_linear(unpack(aq, sa, act_fmt), w.N, bias, torch.float32, 32, decode)
    mod = _init(dev)
    aq, sa = aq.contiguous(), sa.contiguous()
    la, lb = lut(act_fmt, x.device), lut(w.fmt, x.device)
    out = torch.empty(M, w.N, dtype=torch.float32, device=x.device)
    bias_c = bias.float().contiguous() if bias is not None else None
    name = b"gemm_block_" + (b"ue8m0" if w.ue8m0 else b"fp32")
    fn = _fns.get((dev, name))
    if fn is None:
        fn = ctypes.c_void_p()
        rc = _cu.cuModuleGetFunction(ctypes.byref(fn), mod, name)
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({name!r}) failed: {rc}")
        _fns[(dev, name)] = fn
    ptrs = [ctypes.c_void_p(0 if t is None else t.data_ptr())
            for t in (aq, w.q, la, lb, sa, w.s, bias_c, out)]
    ints = [ctypes.c_int(v) for v in (M, w.N, K)]
    args = (ctypes.c_void_p * 11)(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in ptrs + ints])
    if dev != torch.cuda.current_device():
        with torch.cuda.device(dev):
            rc = _launch(fn, w.N // 32, M // 32, 1, 128, 1, 1, 0, _stream(dev), args, None)
    else:
        rc = _launch(fn, w.N // 32, M // 32, 1, 128, 1, 1, 0, _stream(dev), args, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
    return out


def dequant_ref(q, s, fmt, ue8m0, k_axis_last):
    """float64 dequantization used as the reference. q,s as produced above (A layout if k_axis_last)."""
    v = lut(fmt, q.device)[q.long()].double()
    sc = torch.exp2(s.double() - 127) if ue8m0 else s.double()
    if k_axis_last:  # (R,K), scales (R,K/32)
        return v * sc.repeat_interleave(BLOCK, dim=1)
    return v * sc.repeat_interleave(BLOCK, dim=0)  # (K,N), scales (K/32,N)
