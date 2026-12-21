"""Runtime (NVRTC) compilation of csrc/tfp8_kernels.cu and thin launch wrappers.

NVRTC needs no host C++ compiler, which sidesteps the MSVC/nvcc version mismatch on Windows.
The kernel ABI is uint8 for FP8 codes (not torch.float8_*), as the design doc recommends.
Launch cost matters at M=1 (a whole token step is ~1 ms), so each call is one or two launches.
"""
import hashlib
import os
import tempfile
import threading

import torch

from .formats import FORMATS

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "tfp8_kernels.cu")

# Row widths that get their own kernel instantiation (must match GEMV_TAG in the .cu).
GEMV_MT = (1, 2, 4, 8)


def gemv_name(x_tag: str, out_tag: str, M: int) -> str:
    """Exported GEMV symbol for M rows: the narrowest width that covers it."""
    mt = next((w for w in GEMV_MT if w >= M), GEMV_MT[-1])
    return f"tfp8_gemv_in_{x_tag}_m{mt}_{out_tag}"


_NAMES = (
    [f"tfp8_gemv_in_{i}_m{m}_{o}"
     for m in GEMV_MT for i in ("f16", "bf16", "f32") for o in ("f16", "bf16", "f32")]
    + [f"tfp8_tc{bm}_{i}{sk}"
       for bm in (16, 32) for i in ("f16", "bf16", "f32") for sk in ("", "_sk")]
    + [f"tfp8_tc{bm}_{i}_pc{sk}"
       for bm in (16, 32) for i in ("f16", "bf16") for sk in ("", "_sk")]
    + ["tfp8_gemm_f16", "tfp8_gemm_bf16", "tfp8_gemm_f32", "tfp8_gemm64_sk",
       "tfp8_gemm128_pc", "tfp8_gemm128_g", "tfp8_sk_reduce",
       "tfp8_dequant_f16", "tfp8_dequant_f32",
       "tfp8_epilogue_f16", "tfp8_epilogue_bf16", "tfp8_epilogue_f32",
       "tfp8_prep_bf16", "tfp8_prep_f32", "tfp8_prep_f16",
       *[f"tfp8_quant_g{g}_{tag}" for g in (32, 64, 128) for tag in ("f16", "bf16", "f32")],
       "tfp8_quant_blk_f16", "tfp8_quant_blk_bf16", "tfp8_quant_blk_f32"]
)
_lock = threading.Lock()
_slot_lock = threading.Lock()
_kernels = {}  # device index -> {name: kernel}
_error = None

GEMV_MAXM = 8
GEMV_WARPS = 4
GEMV_ROWS = 2      # output channels per warp (must match GEMV_ROWS in tfp8_kernels.cu)
BM = BN = 64
# Decode flags have only two bits. Other formats use the layer's LUT (id 2).
FMT_ID = {"e4m3fn": 0, "e5m2": 1}
_PREP = {torch.float16: "tfp8_prep_f16", torch.bfloat16: "tfp8_prep_bf16", torch.float32: "tfp8_prep_f32"}
_TAG = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}


def available() -> bool:
    """True when the CUDA kernels are compiled and loaded. A compile/load failure is recorded in
    last_error() and reported once on stderr -- never silently downgraded to the torch path."""
    global _error
    if not torch.cuda.is_available():
        return False
    try:
        _get(torch.cuda.current_device())
        return True
    except Exception as e:  # noqa: BLE001
        if _error is None:
            _error = e
            import sys
            print(f"[tfp8] FATAL: CUDA kernels unavailable, falling back to the torch reference "
                  f"path: {e}", file=sys.stderr)
        return False


def last_error():
    return _error


def _cache_path(src: str, major: int, minor: int) -> str | None:
    if os.environ.get("TFP8_NO_CACHE") == "1":
        return None
    h = hashlib.sha256()
    h.update(src.encode("utf-8"))
    h.update(f"|sm_{major}{minor}|{torch.version.cuda}|{torch.__version__}|".encode("utf-8"))
    h.update(",".join(_NAMES).encode("utf-8"))
    cache_dir = os.environ.get("TFP8_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "tfp8_cubin_cache")
    return os.path.join(cache_dir, f"tfp8_{h.hexdigest()[:24]}_sm{major}{minor}.cubin")


def _get(dev: int):
    with _lock:
        if dev not in _kernels:
            from torch.cuda._utils import _cuda_load_module, _nvrtc_compile
            with torch.cuda.device(dev):
                major, minor = torch.cuda.get_device_capability(dev)
                if major * 10 + minor < 75:
                    raise RuntimeError(
                        f"tfp8 CUDA kernels require sm_75+ (Turing or newer), got sm_{major}{minor}"
                    )
                with open(_SRC, encoding="utf-8") as fh:
                    src = fh.read()
                cpath = _cache_path(src, major, minor)
                if cpath and os.path.isfile(cpath):
                    try:
                        with open(cpath, "rb") as fh:
                            binary = fh.read()
                        _kernels[dev] = _cuda_load_module(binary, _NAMES)
                        return _kernels[dev]
                    except Exception:  # noqa: BLE001
                        pass  # stale or corrupt cache entry; recompile cleanly
                binary, _ = _nvrtc_compile(src, _NAMES[0], f"{major}{minor}", None, ["--std=c++17"])
                _kernels[dev] = _cuda_load_module(binary, _NAMES)
                if cpath:
                    tmp = f"{cpath}.{os.getpid()}.{threading.get_ident()}.tmp"
                    try:
                        os.makedirs(os.path.dirname(cpath), exist_ok=True)
                        with open(tmp, "wb") as fh:
                            fh.write(binary)
                        os.replace(tmp, cpath)
                    except OSError:
                        try:
                            if os.path.exists(tmp):
                                os.remove(tmp)
                        except OSError:
                            pass
        return _kernels[dev]


_DRV = {}   # driver function table, cached per process
_CUR_DEV = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_F16 = torch.float16
_F32 = torch.float32
_U8 = torch.uint8


def _driver():
    """cuLaunchKernel bound once, with argtypes set (untyped calls are much slower)."""
    if not _DRV:
        import ctypes
        from torch.cuda._utils import _get_gpu_runtime_library
        launch = _get_gpu_runtime_library().cuLaunchKernel
        launch.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 3 + [ctypes.c_uint] * 3 + [
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        launch.restype = ctypes.c_int
        _DRV["launch"] = launch
        _DRV["ctypes"] = ctypes
        _DRV["stream"] = torch._C._cuda_getCurrentRawStream
        _DRV["slots"] = {}
    return _DRV


_LAUNCH = {}   # (dev, name) -> CUfunction handle


def _kinds(args):
    return tuple("t" if (a is None or isinstance(a, torch.Tensor))
                 else "f" if isinstance(a, float) else "i"
                 for a in args)


def _holders(ctypes, kinds):
    holders = [ctypes.c_void_p(0) if k == "t" else
               ctypes.c_float(0.0) if k == "f" else ctypes.c_int(0) for k in kinds]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p)
                                             for h in holders])
    return holders, arr


# Argument-kind signatures of the internal launches (avoids per-call isinstance scans).
K_W8A16 = ("t",) * 7 + ("i",) * 6          # x, w, lut, ws, xs/partials, bias, y, M, N, K, G, has_bias, fmt/flags
K_SK_RED = ("t",) * 5 + ("i",) * 6         # partials, ws, xs, bias, y, M, N, ng, split_k, has_bias, out_dt
K_PREP = ("t", "t", "t", "i", "i", "f")    # x, x16, xs, M, K, target
K_DEQ_F32 = ("t", "t", "t", "t", "i", "i")
K_DEQ = K_DEQ_F32 + ("i", "i")
K_EPI = ("t", "t", "t", "t", "i", "i", "i", "i", "i")
_Q_FORMAT = ("i", "i", "i", "f", "i")  # mbits, bias, nan_code, max_finite, pow2
K_QWARP = ("t", "t", "t", "i") + _Q_FORMAT       # w, q, s, num_groups, ...
K_QBLK = ("t", "t", "t", "i", "i") + _Q_FORMAT  # w, q, s, num_groups, G, ...

_GEMM_SUFFIX = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}
_OUT_DT_ID = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


def _aligned_contig(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    """Return a contiguous tensor whose base pointer is `align`-byte aligned (required for uint4
    vector loads; a 1D slice with non-zero storage_offset can be contiguous yet misaligned)."""
    if not t.is_contiguous():
        t = t.contiguous()
    if align and (t.data_ptr() & (align - 1)) and t.numel():
        t = t.clone()
    return t


def _check_cuda_dev(*tensors) -> int:
    """Verify all non-None tensors live on the same CUDA device and return its device index."""
    dev = -1
    for t in tensors:
        if t is None:
            continue
        d = t.get_device()
        if d < 0:
            raise ValueError(f"tfp8 CUDA kernel expected CUDA tensors, got {t.device}")
        if dev < 0:
            dev = d
        elif d != dev:
            raise ValueError(f"tfp8 CUDA kernel expected tensors on the same GPU, got cuda:{dev} and cuda:{d}")
    return _CUR_DEV() if dev < 0 else dev


def _launch(name, grid, block, args, shared=0, kinds=None, dev=None):
    drv = _DRV or _driver()
    ctypes = drv["ctypes"]
    if dev is None:
        for a in args:
            if isinstance(a, torch.Tensor):
                d = a.get_device()
                if d >= 0:
                    dev = d
                    break
        if dev is None:
            dev = _CUR_DEV()
    fn = _LAUNCH.get((dev, name))
    if fn is None:
        fn = _LAUNCH[(dev, name)] = _get(dev)[name].func
    if kinds is None:
        kinds = _kinds(args)
    key = (dev, name, kinds)
    with _slot_lock:
        slot = drv["slots"].get(key)
        if slot is None:
            slot = drv["slots"][key] = _holders(ctypes, kinds)
        holders = slot[0]
        for h, a in zip(holders, args):
            h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
        if dev != _CUR_DEV():
            with torch.cuda.device(dev):
                rc = drv["launch"](fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared,
                                   drv["stream"](dev), slot[1], None)
        else:
            rc = drv["launch"](fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared,
                               drv["stream"](dev), slot[1], None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel({name}) failed: {rc}")


class GemvLaunch:
    """Prepared small-M (M <= 8) launch for one layer with its argument block built once.

    M = 1..2 (or narrow N < 256): fused GEMV (512B coalesced row bursts, ld.global.cs).
    M = 3..8 (N >= 256):          coalesced 256B-burst compact-FP8 Tensor Core (tfp8_tc16_*),
                                  sharing the exact same 13-arg ctypes block.
    Uses a per-instance lock (each GemvLaunch owns its own holders/arr).
    """
    __slots__ = ("fn_by_m", "grid_by_m", "flags_by_m", "dev", "device", "holders", "arr",
                 "q", "ws", "bias", "lut", "q_ptr", "ws_ptr", "b_ptr", "group_size", "fmt",
                 "out_dtype", "N", "_lock", "_launch_fn", "_stream_fn", "_h0", "_h6", "_h7", "_h12")

    def __init__(self, x_dtype, qweight, lut16, wscale, bias, out_dtype, group_size, fmt):
        N, K = qweight.shape
        if K % 32 != 0 or group_size <= 0 or group_size % 32 != 0 or K % group_size != 0:
            raise ValueError(f"GemvLaunch requires K%32==0, G%32==0, K%G==0; got K={K}, G={group_size}")
        if qweight.dtype != torch.uint8 or wscale.dtype != torch.float32:
            raise ValueError(f"GemvLaunch expected uint8 qweight & float32 wscale, got {qweight.dtype}/{wscale.dtype}")
        if bias is not None and bias.dtype != torch.float32:
            raise ValueError(f"GemvLaunch expected float32 bias, got {bias.dtype}")
        if not (qweight.is_contiguous() and wscale.is_contiguous()
                and (bias is None or bias.is_contiguous()) and lut16.is_contiguous()):
            raise ValueError("GemvLaunch requires contiguous buffers")
        if qweight.numel() and (qweight.data_ptr() % 16) != 0:
            raise ValueError("GemvLaunch requires 16-byte aligned qweight")
        drv = _DRV or _driver()
        self.dev = _check_cuda_dev(qweight, lut16, wscale, bias)
        self.device = qweight.device
        xt, ot = _TAG[x_dtype], _TAG[out_dtype]
        fmt_id = FMT_ID.get(fmt, 2)
        tc_flags = fmt_id | (_OUT_DT_ID[out_dtype] << 2)
        use_tc = (N >= 256)

        def _get_fn(name):
            fn = _LAUNCH.get((self.dev, name))
            if fn is None:
                fn = _LAUNCH[(self.dev, name)] = _get(self.dev)[name].func
            return fn

        gemv_fns = {mt: _get_fn(f"tfp8_gemv_in_{xt}_m{mt}_{ot}") for mt in GEMV_MT}
        pc_tag = "_pc" if (fmt_id == 0 and group_size == K and x_dtype is not _F32) else ""
        tc16_fn = _get_fn(f"tfp8_tc16_{xt}{pc_tag}") if use_tc else None
        grid_gemv = (N + GEMV_WARPS * GEMV_ROWS - 1) // (GEMV_WARPS * GEMV_ROWS)
        grid_tc = (N + 31) // 32

        self.fn_by_m = []
        self.grid_by_m = []
        self.flags_by_m = []
        for m in range(GEMV_MAXM + 1):
            if use_tc and m >= 3:
                self.fn_by_m.append(tc16_fn)
                self.grid_by_m.append(grid_tc)
                self.flags_by_m.append(tc_flags)
            else:
                self.fn_by_m.append(gemv_fns[next(w for w in GEMV_MT if w >= m)])
                self.grid_by_m.append(grid_gemv)
                self.flags_by_m.append(fmt_id)
        self.N = N
        self.holders, self.arr = _holders(drv["ctypes"], K_W8A16)
        b = bias if bias is not None else wscale
        for h, a in zip(self.holders, [None, qweight, lut16, wscale, wscale, b, None, 0, N, K,
                                       group_size, int(bias is not None), fmt_id]):
            h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
        self._h0, self._h6, self._h7, self._h12 = (
            self.holders[0], self.holders[6], self.holders[7], self.holders[12]
        )
        self._lock = threading.Lock()
        self._launch_fn = drv["launch"]
        self._stream_fn = drv["stream"]
        self.q, self.ws, self.bias, self.lut, self.out_dtype = qweight, wscale, bias, lut16, out_dtype
        self.q_ptr = qweight.data_ptr()
        self.ws_ptr = wscale.data_ptr()
        self.b_ptr = bias.data_ptr() if bias is not None else 0
        self.group_size = group_size
        self.fmt = fmt

    def __call__(self, x, M, out_shape=None):
        """x: contiguous 16B-aligned CUDA tensor of the bound dtype on this layer's device holding
        M rows of K (any rank: only its data pointer is used). out_shape: shape of y, default (M, N)."""
        y = torch.empty(out_shape or (M, self.N), dtype=self.out_dtype, device=self.device)
        with self._lock:
            self._h0.value = x.data_ptr()
            self._h6.value = y.data_ptr()
            self._h7.value = M
            self._h12.value = self.flags_by_m[M]
            rc = self._launch_fn(self.fn_by_m[M], self.grid_by_m[M], 1, 1, 32 * GEMV_WARPS, 1, 1, 0,
                                 self._stream_fn(self.dev), self.arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(gemv) failed: {rc}")
        return y


def prepare_activations(x):
    """(x16 fp16 [M,K], xs f32 [M]) in one kernel launch. Power-of-two row scale, exact.
    Native FP16 inputs pass through with unit scales (no redundant rescaling pass).
    """
    dev = x.get_device()
    if dev < 0:
        raise ValueError(f"prepare_activations expected CUDA tensor, got {x.device}")
    M, K = x.shape
    if M == 0:
        return (torch.empty(0, K, dtype=_F16, device=x.device),
                torch.empty(0, dtype=_F32, device=x.device))
    if x.dtype is _F16:
        xc = x if x.is_contiguous() else x.contiguous()
        if xc.data_ptr() & 15:
            xc = xc.clone()
        return xc, torch.ones(M, dtype=_F32, device=x.device)
    xc = x if x.is_contiguous() else x.contiguous()
    x16 = torch.empty(M, K, dtype=_F16, device=x.device)
    xs = torch.empty(M, dtype=_F32, device=x.device)
    block = 256 if K >= 256 else 64
    _launch(_PREP[xc.dtype], (M, 1, 1), (block, 1, 1), [xc, x16, xs, M, K, 8.0], kinds=K_PREP, dev=dev)
    return x16, xs


def _prepare_for_gemm(x):
    """Like prepare_activations, but returns (x, None) for contiguous 16B-aligned FP16 inputs
    (zero alloc, zero kernel launch; downstream GEMM/epilogue treat xs=None as 1.0)."""
    if x.dtype is _F16:
        xc = x if x.is_contiguous() else x.contiguous()
        if (xc.data_ptr() & 15) and xc.numel():
            xc = xc.clone()
        return xc, None
    return prepare_activations(x)


def _validate_w8a16(K, N, qweight, wscale, bias, group_size):
    if (K & 31) or group_size <= 0 or (group_size & 31) or (K % group_size):
        raise ValueError(f"w8a16 CUDA kernels require K%32==0, G%32==0, K%G==0; got K={K}, G={group_size}")
    if qweight.dtype is not _U8 or qweight.shape != (N, K):
        raise ValueError(f"qweight must be uint8[N,K], got {qweight.dtype}{tuple(qweight.shape)}")
    ng = K // group_size
    if wscale.dtype is not _F32 or wscale.shape != (N, ng):
        raise ValueError(f"wscale must be float32[{N},{ng}], got {wscale.dtype}{tuple(wscale.shape)}")
    if bias is not None and (bias.dtype is not _F32 or bias.shape != (N,)):
        raise ValueError(f"bias must be float32[{N}], got {bias.dtype}{tuple(bias.shape)}")


def w8a16(x, qweight, lut16, wscale, bias, out_dtype, group_size, fmt="e4m3fn"):
    """y = x @ dequant(qweight).T + bias.

    M <= 2 (or N < 256, M <= 8)  fused GEMV (512B coalesced bursts + ld.global.cs)
    3 <= M <= 16                 coalesced 256B-burst compact-FP8 TC (zero prep, Online-TBF16)
    17 <= M <= 32                coalesced 128B-burst compact-FP8 TC (+ Split-K when N <= 6144)
    M > 32                       fused PTX MMA GEMM (64x64 + Split-K for M<=64, 128x128 GM=4 L2)
    """
    dev = x.get_device()
    if (dev < 0 or qweight.get_device() != dev or wscale.get_device() != dev
            or lut16.get_device() != dev or (bias is not None and bias.get_device() != dev)):
        _check_cuda_dev(x, qweight, lut16, wscale, bias)
    M, K = x.shape
    N = qweight.shape[0]
    if ((K & 31) or group_size <= 0 or (group_size & 31) or (K % group_size)
            or qweight.dtype is not _U8 or qweight.shape[1] != K
            or wscale.dtype is not _F32 or wscale.shape != (N, K // group_size)
            or (bias is not None and (bias.dtype is not _F32 or bias.shape != (N,)))):
        _validate_w8a16(K, N, qweight, wscale, bias, group_size)
    y = torch.empty(M, N, dtype=out_dtype, device=x.device)
    if M == 0 or N == 0:
        return y
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if qweight.data_ptr() & 15:
        qweight = qweight.clone()
    if not wscale.is_contiguous():
        wscale = wscale.contiguous()
    if not lut16.is_contiguous():
        lut16 = lut16.contiguous()
    has_bias = bias is not None
    if has_bias:
        b = bias if bias.is_contiguous() else bias.contiguous()
    else:
        b = wscale
    fmt_id = FMT_ID.get(fmt, 2)
    out_dt_id = _OUT_DT_ID[out_dtype]

    if M <= 2 or (M <= GEMV_MAXM and N < 256):
        xc = x if x.is_contiguous() else x.contiguous()
        if xc.data_ptr() & 15:
            xc = xc.clone()
        args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                int(has_bias), fmt_id]
        grids = (N + GEMV_WARPS * GEMV_ROWS - 1) // (GEMV_WARPS * GEMV_ROWS)
        _launch(gemv_name(_TAG[xc.dtype], _TAG[out_dtype], M), (grids, 1, 1),
                (32 * GEMV_WARPS, 1, 1), args, kinds=K_W8A16, dev=dev)
        return y

    if M <= 16:
        xc = x if x.is_contiguous() else x.contiguous()
        if xc.data_ptr() & 15:
            xc = xc.clone()
        gx = (N + 31) >> 5
        pc_tag = "_pc" if (fmt_id == 0 and group_size == K and xc.dtype is not _F32) else ""
        # Keep M <= 8 on single-launch (matches GemvLaunch bit-for-bit). For M = 9..16, BN = 32
        # already gives gx >= 64 CTAs when N >= 2048; only split K on very narrow N (< 2048) with long K.
        sk = 2 if (M > GEMV_MAXM and gx < 64 and K >= 8192) else 1
        flags = fmt_id | (out_dt_id << 2) | (sk << 4)
        if sk == 1:
            args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            _launch(f"tfp8_tc16_{_TAG[xc.dtype]}{pc_tag}", (gx, 1, 1), (128, 1, 1),
                    args, kinds=K_W8A16, dev=dev)
        else:
            partials = torch.empty(sk, M, N, dtype=_F32, device=x.device)
            args = [xc, qweight, lut16, wscale, partials, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            _launch(f"tfp8_tc16_{_TAG[xc.dtype]}{pc_tag}_sk", (gx, 1, sk), (128, 1, 1),
                    args, kinds=K_W8A16, dev=dev)
            _launch("tfp8_sk_reduce", ((N + 255) >> 8, M, 1), (256, 1, 1),
                    [partials, wscale, None, b if has_bias else None, y, M, N, K // group_size,
                     sk, int(has_bias), out_dt_id], kinds=K_SK_RED, dev=dev)
        return y

    if M <= 32 or (M <= 64 and x.dtype is _F16 and ((N + 63) >> 6) <= 64 and K >= 8192):
        xc = x if x.is_contiguous() else x.contiguous()
        if xc.data_ptr() & 15:
            xc = xc.clone()
        gx = (N + 63) >> 6
        gy = (M + 31) >> 5
        pc_tag = "_pc" if (fmt_id == 0 and group_size == K and xc.dtype is not _F32) else ""
        # Split-K only when 1 M-tile * N-tiles under-saturates 68 SMs and K is long enough to
        # amortize the reduction launch (e.g. 4096x11008 M=17..32); for M=33..64 FP16, gy=2
        # already produces 2*gx CTAs in a single launch with 128B coalesced weight bursts.
        sk = 2 if (gy == 1 and gx <= 64 and K >= 8192) else 1
        flags = fmt_id | (out_dt_id << 2) | (sk << 4)
        if sk == 1:
            args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            _launch(f"tfp8_tc32_{_TAG[xc.dtype]}{pc_tag}", (gx, gy, 1), (128, 1, 1),
                    args, kinds=K_W8A16, dev=dev)
        else:
            partials = torch.empty(sk, M, N, dtype=_F32, device=x.device)
            args = [xc, qweight, lut16, wscale, partials, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            _launch(f"tfp8_tc32_{_TAG[xc.dtype]}{pc_tag}_sk", (gx, 1, sk), (128, 1, 1),
                    args, kinds=K_W8A16, dev=dev)
            _launch("tfp8_sk_reduce", ((N + 255) >> 8, M, 1), (256, 1, 1),
                    [partials, wscale, None, b if has_bias else None, y, M, N, K // group_size,
                     sk, int(has_bias), out_dt_id], kinds=K_SK_RED, dev=dev)
        return y

    x16, xs = _prepare_for_gemm(x)
    _gemm_launch(x16, xs, qweight, lut16, wscale, b, y, M, N, K, group_size, has_bias, fmt_id,
                 out_dtype, dev=dev)
    return y


def _gemm_launch(x16, xs, qweight, lut16, wscale, b, y, M, N, K, group_size, has_bias, fmt_id,
                 out_dtype, dev=None):
    # Use the 128x128x32 specialized E4M3FN tile (GM=4 L2-resident swizzle) when M and N tiles
    # saturate SMs (~60-68 TF); Split-K 64x64 when M<=64, narrow N and long K under-saturate SMs; else 64x64.
    grid128 = ((M + 127) // 128) * ((N + 127) // 128)
    if fmt_id == 0 and ((M > 128 and grid128 >= 48) or (M > 64 and grid128 >= 68)):
        tag = "pc" if group_size == K else "g"
        args = [x16, qweight, lut16, wscale, xs, b, y, M, N, K, group_size, int(has_bias),
                _OUT_DT_ID[out_dtype]]
        _launch(f"tfp8_gemm128_{tag}", ((N + 127) // 128, (M + 127) // 128, 1), (256, 1, 1),
                args, kinds=K_W8A16, dev=dev)
    elif M <= 64 and ((N + BN - 1) // BN) <= 64 and K >= 8192:
        sk = 2
        partials = torch.empty(sk, M, N, dtype=_F32, device=x16.device)
        args = [x16, qweight, lut16, wscale, xs, b, partials, M, N, K, group_size, int(has_bias),
                fmt_id | (sk << 2)]
        _launch("tfp8_gemm64_sk", ((N + BN - 1) // BN, (M + BM - 1) // BM, sk), (128, 1, 1),
                args, kinds=K_W8A16, dev=dev)
        _launch("tfp8_sk_reduce", ((N + 255) >> 8, M, 1), (256, 1, 1),
                [partials, wscale, xs, b if has_bias else None, y, M, N, K // group_size,
                 sk, int(has_bias), _OUT_DT_ID[out_dtype]], kinds=K_SK_RED, dev=dev)
    else:
        suffix = _GEMM_SUFFIX[out_dtype]
        args = [x16, qweight, lut16, wscale, xs, b, y, M, N, K, group_size, int(has_bias), fmt_id]
        _launch(f"tfp8_gemm_{suffix}", ((N + BN - 1) // BN, (M + BM - 1) // BM, 1), (128, 1, 1),
                args, kinds=K_W8A16, dev=dev)


def gemm_prepared(x16, xs, qweight, lut16, wscale, bias, out_dtype, group_size, fmt="e4m3fn"):
    """GEMM on an already-prepared FP16 activation (tests / benchmarks)."""
    dev = _check_cuda_dev(x16, xs, qweight, lut16, wscale, bias)
    M, K = x16.shape
    N = qweight.shape[0]
    _validate_w8a16(K, N, qweight, wscale, bias, group_size)
    y = torch.empty(M, N, dtype=out_dtype, device=x16.device)
    if M == 0 or N == 0:
        return y
    x16 = _aligned_contig(x16, 16)
    xs = xs if (xs is None or xs.is_contiguous()) else xs.contiguous()
    qweight = _aligned_contig(qweight, 16)
    wscale = wscale if wscale.is_contiguous() else wscale.contiguous()
    lut16 = lut16 if lut16.is_contiguous() else lut16.contiguous()
    has_bias = bias is not None
    b = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else wscale
    _gemm_launch(x16, xs, qweight, lut16, wscale, b, y, M, N, K,
                 group_size, has_bias, FMT_ID.get(fmt, 2), out_dtype, dev=dev)
    return y


_EPI = {torch.float16: "tfp8_epilogue_f16", torch.bfloat16: "tfp8_epilogue_bf16",
        torch.float32: "tfp8_epilogue_f32"}


def epilogue_into(y, acc, xs, bias, n0=0):
    """y[:, n0:n0+n] = (acc * xs[:, None] + bias[n0:n0+n]).to(y.dtype) in one launch.

    xs may be None (treated as 1.0).
    """
    dev = y.get_device()
    if (dev < 0 or acc.get_device() != dev or (xs is not None and xs.get_device() != dev)
            or (bias is not None and bias.get_device() != dev)):
        _check_cuda_dev(y, acc, xs, bias)
    M, n = acc.shape
    if M == 0 or n == 0:
        return y
    if not y.is_contiguous():
        raise ValueError("epilogue_into requires contiguous y")
    if not acc.is_contiguous():
        acc = acc.contiguous()
    if xs is not None and not xs.is_contiguous():
        xs = xs.contiguous()
    ldy = y.shape[1]
    if n0 < 0 or n0 + n > ldy:
        raise ValueError(f"epilogue_into slice [{n0}:{n0 + n}] out of bounds for ldy={ldy}")
    has_bias = bias is not None
    if has_bias:
        bview = bias[n0:n0 + n]
        if not bview.is_contiguous():
            bview = bview.contiguous()
    else:
        bview = None
    yv = y[:, n0:] if n0 else y
    vec = int((n & 3) == 0 and (ldy & 3) == 0 and (n0 & 3) == 0
              and (yv.data_ptr() & (4 * y.element_size() - 1)) == 0 and (acc.data_ptr() & 15) == 0
              and (not has_bias or (bview.data_ptr() & 15) == 0))
    per = 4 if vec else 1
    gx = max(1, min((n + 256 * per - 1) // (256 * per), 65535))
    _launch(_EPI[y.dtype], (gx, min(M, 65535), 1), (256, 1, 1),
            [acc, xs, bview, yv, M, n, ldy, int(has_bias), vec], kinds=K_EPI, dev=dev)
    return y


def dequant_into(out16, qweight, lut16, wscale, group_size, fmt="e4m3fn"):
    """Decode + scale qweight [n,K] into the fp16 buffer out16 [n,K] (workspace slice)."""
    dev = out16.get_device()
    if dev < 0 or qweight.get_device() != dev or lut16.get_device() != dev or wscale.get_device() != dev:
        _check_cuda_dev(out16, qweight, lut16, wscale)
    N, K = qweight.shape
    if N == 0 or K == 0:
        return out16
    if (K & 15) or group_size <= 0 or (group_size & 15) or (K % group_size):
        raise ValueError(f"dequant_into requires K%16==0, G%16==0, K%G==0; got K={K}, G={group_size}")
    if out16.dtype is not _F16 or out16.shape != (N, K) or not out16.is_contiguous() or (out16.data_ptr() & 15):
        raise ValueError(f"dequant_into expected contiguous 16B-aligned float16[{N},{K}], got {out16.dtype}{tuple(out16.shape)}")
    if qweight.dtype is not _U8 or wscale.dtype is not _F32:
        raise ValueError(f"dequant_into expected uint8 qweight & float32 wscale, got {qweight.dtype}/{wscale.dtype}")
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if qweight.data_ptr() & 15:
        qweight = qweight.clone()
    if not wscale.is_contiguous():
        wscale = wscale.contiguous()
    if not lut16.is_contiguous():
        lut16 = lut16.contiguous()
    nchunk = K >> 4
    gx = max(1, min((nchunk + 127) >> 7, 65535))
    _launch("tfp8_dequant_f16", (gx, min(N, 65535), 1), (128, 1, 1),
            [qweight, lut16, wscale, out16, N, K, group_size, FMT_ID.get(fmt, 2)], kinds=K_DEQ, dev=dev)
    return out16


def dequantize_f32_cuda(q, table, scales, group_size):
    """Aligned contiguous inputs, validated by dequantize_weight."""
    packs = q.numel() // 4
    out = torch.empty(q.shape, dtype=_F32, device=q.device)
    _launch("tfp8_dequant_f32", (min(65535, (packs + 255) // 256), 1, 1), (256, 1, 1),
            [q, table, scales, out, packs, group_size // 4], kinds=K_DEQ_F32, dev=q.get_device())
    return out


def quantize_weight_cuda(w, fmt, group_size, pow2_scale):
    """Fused GPU weight quantization: amax + scale + saturating RNE FP8 encode in one kernel."""
    dev = w.get_device()
    if dev < 0:
        raise ValueError(f"quantize_weight_cuda expected CUDA tensor, got {w.device}")
    N, K = w.shape
    G = K if group_size is None else group_size
    ng = K // G
    num_groups = N * ng
    q = torch.empty(N, K, dtype=_U8, device=w.device)
    s = torch.empty(N, ng, dtype=_F32, device=w.device)
    if num_groups == 0:
        return q, s, G
    wc = w if w.is_contiguous() else w.contiguous()
    tag = _TAG[wc.dtype]
    f = FORMATS[fmt]
    # Use the native cast's NaN for torch dtypes, and encode()'s for custom formats.
    nan_code = 0x80 if f.fnuz else (0x7E if f.has_inf and f.torch_dtype is None else 0x7F)
    params = (f.mbits, f.bias, nan_code, f.max_finite, int(bool(pow2_scale)))
    if G in (32, 64, 128) and (wc.data_ptr() & (4 * wc.element_size() - 1)) == 0:
        groups = 512 // G  # 128 threads, four elements per lane
        _launch(f"tfp8_quant_g{G}_{tag}", ((num_groups + groups - 1) // groups, 1, 1), (128, 1, 1),
                [wc, q, s, num_groups, *params], kinds=K_QWARP, dev=dev)
    else:
        # The vectorized block kernel consumes eight values per thread.
        if G % 8 == 0 and wc.data_ptr() % 16 == 0:
            block = min(256, ((G + 255) // 256) * 32)
        else:
            block = 256 if G >= 256 else 64
        _launch(f"tfp8_quant_blk_{tag}", (num_groups, 1, 1), (block, 1, 1),
                [wc, q, s, num_groups, G, *params], kinds=K_QBLK, dev=dev)
    return q, s, G
