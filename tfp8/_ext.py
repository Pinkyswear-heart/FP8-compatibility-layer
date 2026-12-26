"""Runtime (NVRTC) compilation of csrc/tfp8_kernels.cu and thin launch wrappers.

NVRTC needs no host C++ compiler, which sidesteps the MSVC/nvcc version mismatch on Windows.
The kernel ABI is uint8 for FP8 codes (not torch.float8_*), as the design doc recommends.
Launch cost matters at M=1 (a whole token step is ~1 ms), so each call is one or two launches.
"""
from functools import lru_cache
import hashlib
import warnings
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
    + [f"tfp8_warp64_{bm}_{tag}" for bm in (128, 256) for tag in ("pc", "g128", "group")]
    + [f"tfp8_pipe{bm}_{tag}" for bm in (64, 128) for tag in ("pc", "g", "group")]
    + ["tfp8_gemv_pc_f16", "tfp8_gemv_g128_f16", "tfp8_gemv2_pc_f16", "tfp8_gemv2_g128_f16",
       "tfp8_gemv_group_f16", "tfp8_gemv2_group_f16", "tfp8_gemv3_g128_f16",
       "tfp8_tc8_g128_f16", "tfp8_tc16_g128_f16", "tfp8_tc16_group_f16",
       "tfp8_tc32_g128_f16", "tfp8_tc32_group_f16", "tfp8_tc32_narrow_pc",
       "tfp8_tc16_long_group_f16", "tfp8_tc16_long_g128_f16",
       "tfp8_dequant_e4m3_ldmatrix", "tfp8_dequant_packed_t",
       "tfp8_gemm_f16", "tfp8_gemm_bf16", "tfp8_gemm_f32", "tfp8_gemm64_sk",
       "tfp8_gemm128_pc", "tfp8_gemm128_g", "tfp8_sk_reduce",
       "tfp8_dequant_f16", "tfp8_dequant_e4m3_t", "tfp8_dequant_f32", "tfp8_train_cast",
       "tfp8_epilogue_f16", "tfp8_epilogue_bf16", "tfp8_epilogue_f32",
       "tfp8_prep_bf16", "tfp8_prep_f32", "tfp8_prep_f16",
       *[f"tfp8_quant_g{g}_{tag}" for g in (32, 64, 128) for tag in ("f16", "bf16", "f32")],
       "tfp8_quant_blk_f16", "tfp8_quant_blk_bf16", "tfp8_quant_blk_f32"]
)
_lock = threading.Lock()
_slot_lock = threading.Lock()
_kernels = {}  # device index -> {name: kernel}
_errors = {}

GEMV_MAXM = 8
PREPARED_MAXM = 128
GEMV_WARPS = 4
GEMV_ROWS = 2      # output channels per warp (must match GEMV_ROWS in tfp8_kernels.cu)
BM = BN = 64
# Decode flags have only two bits. Other formats use the layer's LUT (id 2).
FMT_ID = {"e4m3fn": 0, "e5m2": 1}
_PREP = {torch.float16: "tfp8_prep_f16", torch.bfloat16: "tfp8_prep_bf16", torch.float32: "tfp8_prep_f32"}
_TAG = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}


def supports_fused(major, minor, name):
    # GTX 16 exposes the same SM version as RTX 20. Use the portable path
    # on the GTX products instead of relying on Tensor Core throughput.
    return (major, minor) >= (7, 5) and "GTX16" not in name.upper().replace(" ", "")


@lru_cache(None)
def fused_candidate(dev):
    props = torch.cuda.get_device_properties(dev)
    return (os.getenv("TFP8_FORCE_TORCH") != "1"
            and supports_fused(props.major, props.minor, props.name))


def available(dev=None) -> bool:
    """Probe the tensor's GPU, never a different current GPU."""
    if not torch.cuda.is_available():
        return False
    dev = torch.cuda.current_device() if dev is None else dev
    if not fused_candidate(dev) or dev in _errors:
        return False
    try:
        _get(dev)
        return True
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError) as exc:
        _errors[dev] = str(exc)
        warnings.warn(f"cuda:{dev}: FP8 using PyTorch fallback: {exc}", RuntimeWarning)
        return False


def last_error(dev=None):
    if dev is None and torch.cuda.is_available():
        dev = torch.cuda.current_device()
    return _errors.get(dev)


class KernelGroup:
    """Keep each 4-bit module and its function handles alive in its own CUDA context."""
    def __init__(self, source, names):
        self.source, self.names = source, names
        self.modules = {}
        self.functions = {}

    def __call__(self, dev=None):
        dev = torch.cuda.current_device() if dev is None else dev
        if not fused_candidate(dev):
            return {}
        if dev in self.functions:
            return self.functions[dev]
        # Chunked 4-bit inference also needs the FP8 module's epilogue.
        if not available(dev):
            return {}
        with _lock, torch.cuda.device(dev):
            if dev not in self.functions:
                major, minor = torch.cuda.get_device_capability(dev)
                try:
                    mod = _load_cached(self.source, self.names, major, minor)
                    self.modules[dev] = mod
                    self.functions[dev] = {name: mod[name].func for name in self.names}
                except (RuntimeError, OSError, AttributeError, TypeError) as exc:
                    warnings.warn(f"cuda:{dev}: {self.names[0]} using PyTorch fallback: {exc}",
                                  RuntimeWarning)
                    self.functions[dev] = {}
        return self.functions[dev]

    def launch(self, name, grid, block, args, kinds):
        dev = _check_cuda_dev(*(a for a in args if isinstance(a, torch.Tensor)))
        _launch(name, grid, block, args, kinds=kinds, dev=dev, fn=self(dev)[name])


def _cache_path(src: str, major: int, minor: int, names=_NAMES) -> str | None:
    if os.environ.get("TFP8_NO_CACHE") == "1":
        return None
    h = hashlib.sha256()
    h.update(src.encode("utf-8"))
    h.update(f"|sm_{major}{minor}|{torch.version.cuda}|{torch.__version__}|".encode("utf-8"))
    h.update(",".join(names).encode("utf-8"))
    cache_dir = os.environ.get("TFP8_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "tfp8_cubin_cache")
    return os.path.join(cache_dir, f"tfp8_{h.hexdigest()[:24]}_sm{major}{minor}.cubin")


def _load_cached(src, names, major, minor):
    """Reuse a compiled CUDA module across runs, loading it in the current context."""
    from torch.cuda._utils import _cuda_load_module, _nvrtc_compile
    cpath = _cache_path(src, major, minor, names)
    if cpath and os.path.isfile(cpath):
        try:
            with open(cpath, "rb") as fh:
                binary = fh.read()
            module = _cuda_load_module(binary, names)
            return module
        except Exception:  # noqa: BLE001
            pass  # stale or corrupt cache entry; recompile cleanly
    binary, _ = _nvrtc_compile(src, names[0], f"{major}{minor}", None, ["--std=c++17"])
    module = _cuda_load_module(binary, names)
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
    return module


def _get(dev: int):
    with _lock:
        if dev not in _kernels:
            _driver()
            with torch.cuda.device(dev):
                major, minor = torch.cuda.get_device_capability(dev)
                if major * 10 + minor < 75:
                    raise RuntimeError(
                        f"tfp8 CUDA kernels require sm_75+ (Turing or newer), got sm_{major}{minor}"
                    )
                with open(_SRC, encoding="utf-8") as fh:
                    src = fh.read()
                _kernels[dev] = _load_cached(src, _NAMES, major, minor)
        return _kernels[dev]


_DRV = {}   # driver function table, cached per process
_CUR_DEV = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_F16 = torch.float16
_F32 = torch.float32
_U8 = torch.uint8
# The same allocation helper used by Inductor. It allocates on the current
# device, so only use it after the input and current device checks in forward.
try:
    _empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
except AttributeError:
    _empty_strided_cuda = None


def _driver():
    """cuLaunchKernel bound once, with argtypes set (untyped calls are much slower)."""
    if not _DRV:
        import ctypes
        from torch.cuda._utils import _get_gpu_runtime_library
        launch = _get_gpu_runtime_library().cuLaunchKernel
        launch.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 3 + [ctypes.c_uint] * 3 + [
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        launch.restype = ctypes.c_int
        _DRV.update(launch=launch, ctypes=ctypes, stream=torch._C._cuda_getCurrentRawStream, slots={})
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
K_PC = ("t",) * 5 + ("i",) * 4
K_SK_RED = ("t",) * 5 + ("i",) * 6         # partials, ws, xs, bias, y, M, N, ng, split_k, has_bias, out_dt
K_PREP = ("t", "t", "t", "i", "i", "f")    # x, x16, xs, M, K, target
K_TRAIN_CAST = ("t",) * 5 + ("i",) * 4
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


def _launch(name, grid, block, args, shared=0, kinds=None, dev=None, fn=None):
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
    if fn is None:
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


def _pc_gemv(x_dtype, out_dtype, fmt, group_size, K):
    return x_dtype is _F16 and out_dtype is _F16 and fmt == "e4m3fn"


def _short_gemv_name(m, group, k):
    tag = "pc" if group == k else "g128" if group == 128 else "group"
    return f"tfp8_gemv{'' if m == 1 else '2'}_{tag}_f16"


def _three_token_gemv(dev, n, k, group):
    # Turing TC16 remains faster for per-channel scales and larger batches.
    return group == 128 and group != k and n >= 256 and _is_turing(dev)


def _grouped_tc(dev, n, k, group):
    return (group != k and k >= 1024 and k % 128 == 0
            and n >= 1024 and n % 32 == 0 and _is_turing(dev))


def _grouped_tc_name(m, group, k):
    if m > 16:
        return "tfp8_tc32_g128_f16" if group == 128 else "tfp8_tc32_group_f16"
    if k >= 8192 and (group != 128 or m > 8):
        return "tfp8_tc16_long_g128_f16" if group == 128 else "tfp8_tc16_long_group_f16"
    if group != 128:
        return "tfp8_tc16_group_f16"
    return "tfp8_tc8_g128_f16" if m <= 8 else "tfp8_tc16_g128_f16"


def _narrow_pc(dev, n, k):
    return 1024 <= n <= 4096 and n % 32 == 0 and 1024 <= k < 8192 and _is_turing(dev)


def _pipe_kernel(tile, n, k, group):
    """Return the 128-thread entry and grid width for a full output tile."""
    tag = "pc" if group == k else "g" if group == 128 else "group"
    return f"tfp8_pipe{tile}_{tag}", n // 64


def _tc32_split_k(n, k):
    return 2 if n <= 4096 and k >= 8192 else 1


def _tc16_split_k(n, k):
    # Below 64 thread blocks, a long K benefits from a second reduction pass.
    return 2 if (n + 31) // 32 < 64 and k >= 8192 else 1


class GemvLaunch:
    """Prepared small-M launch for one layer with its argument block built once.

    M = 1..2 FP16 E4M3FN with aligned groups: one channel per warp.
    Other M = 1..2 (or narrow N < 256): fused GEMV (512B coalesced row bursts, ld.global.cs).
    M = 3 for Turing FP16 E4M3FN G=128: reuse each weight across three rows.
    M = 4..16 for aligned Turing G=128: register TC8 or fixed-group TC16 without split K.
    M = 9..128 for Turing FP16 E4M3FN: prepare only single-launch Tensor Core paths.
    Remaining M = 3..8 (N >= 256): coalesced 256B-burst compact-FP8 Tensor Core (tfp8_tc16_*),
                                  sharing the exact same 13-arg ctypes block.
    Uses a per-instance lock (each GemvLaunch owns its own holders/arr).
    """
    __slots__ = ("fn_by_m", "grid_by_m", "flags_by_m", "dev", "device", "holders", "arr",
                 "q", "ws", "bias", "lut", "q_ptr", "ws_ptr", "b_ptr", "group_size", "fmt",
                 "out_dtype", "N", "_lock", "_launch_fn", "_stream_fn", "_pc", "_pc_fast", "_pc_bias", "_pc_has_bias",
                 "_pc_size", "_pc_stride", "_pc_name", "_pc_k", "_batch_fast", "_h0", "_h6", "_h7", "_h12")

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
        self._pc = self._pc_fast = self._batch_fast = None
        if _pc_gemv(x_dtype, out_dtype, fmt, group_size, K):
            self._pc_name = _short_gemv_name(1, group_size, K)
            self._pc_k = K
            fn = _get_fn(self._pc_name)
            self.grid_by_m[1] = (N + GEMV_WARPS - 1) // GEMV_WARPS
            self.fn_by_m[1] = fn
            self.grid_by_m[2] = self.grid_by_m[1]
            self.fn_by_m[2] = _get_fn(_short_gemv_name(2, group_size, K))
            if _three_token_gemv(self.dev, N, K, group_size):
                self.fn_by_m[3] = _get_fn("tfp8_gemv3_g128_f16")
                self.grid_by_m[3] = self.grid_by_m[1]
            grouped = _grouped_tc(self.dev, N, K, group_size)
            if grouped:
                # M=3, G=128 keeps the preceding three-token GEMV.
                small = _get_fn(_grouped_tc_name(8, group_size, K))
                for m in range(4 if group_size == 128 else 3, GEMV_MAXM + 1):
                    self.fn_by_m[m] = small
            # Prepared launches have no temporary for partial reductions. Stop
            # at the first M requiring split-K and leave those to w8a16.
            if (grouped or (use_tc and group_size == K and _is_turing(self.dev))) and _tc16_split_k(N, K) == 1:
                for rows in (16, 32, 64, PREPARED_MAXM):
                    if rows == 32 and _tc32_split_k(N, K) != 1:
                        break
                    if rows > 32:
                        # A prepared launch has grid.y == 1. Keep multi-tile
                        # projections and split reductions on the general path.
                        if _pipe_tile(rows, N, K, group_size) != rows:
                            break
                        name, blocks = _pipe_kernel(rows, N, K, group_size)
                    elif grouped:
                        name, blocks = _grouped_tc_name(rows, group_size, K), grid_tc
                    elif rows == 32 and _narrow_pc(self.dev, N, K):
                        name, blocks = "tfp8_tc32_narrow_pc", grid_tc
                    else:
                        name = f"tfp8_tc{rows}_f16_pc"
                        blocks = grid_tc if rows == 16 else (N + 63) // 64
                    count = rows + 1 - len(self.fn_by_m)
                    self.fn_by_m.extend([_get_fn(name)] * count)
                    self.grid_by_m.extend([blocks] * count)
                    self.flags_by_m.extend([tc_flags] * count)
            self._pc = fn
            self._pc_size, self._pc_stride = (1, N), (N, 1)
            self._pc_bias = bias if bias is not None else wscale
            self._pc_has_bias = int(bias is not None)
            # PyTorch's optional native launcher packs tensor arguments in C.
            # Keep the ctypes launch for older PyTorch releases.
            fast = getattr(torch._C, "_FastCudaLauncher", None)
            if fast is not None:
                try:
                    self._pc_fast = fast(fn.value, GEMV_WARPS, 0, "OOOOOiiii", 0)
                    # Several batch sizes share the same Tensor Core entry.
                    launchers = {ptr: fast(ptr, GEMV_WARPS, 0, "OOOOOOOiiiiii", 0)
                                 for ptr in {f.value for f in self.fn_by_m[2:]}}
                    self._batch_fast = [None, None] + [launchers[f.value] for f in self.fn_by_m[2:]]
                except (AttributeError, TypeError, RuntimeError):
                    pass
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

    def launch_pc(self, x, y=None):
        """M=1 FP16 token on the current device. Caller validates any supplied output."""
        if y is None:
            if _empty_strided_cuda is not None:
                y = _empty_strided_cuda(self._pc_size, self._pc_stride, _F16)
            else:
                y = x.new_empty(self._pc_size)
        if self._pc_fast is not None:
            self._pc_fast(self.grid_by_m[1], 1, 1, self._stream_fn(self.dev),
                          x, self.q, self.ws, self._pc_bias, y, self.N, self._pc_k, self._pc_has_bias, self.group_size)
        else:
            _launch(self._pc_name, (self.grid_by_m[1], 1, 1), (32 * GEMV_WARPS, 1, 1),
                    [x, self.q, self.ws, self._pc_bias, y, self.N, self._pc_k, self._pc_has_bias, self.group_size],
                    kinds=K_PC, dev=self.dev, fn=self._pc)
        return y

    def __call__(self, x, M, out_shape=None, *, out=None):
        """Launch M aligned rows. The caller validates any supplied output buffer."""
        y = out
        if M == 1 and self._pc is not None:
            if y is None and out_shape is not None:
                y = x.new_empty(out_shape)
            return self.launch_pc(x, y)
        if M >= 2 and self._batch_fast is not None:
            if y is None:
                shape = out_shape or (M, self.N)
                y = (_empty_strided_cuda((M, self.N), self._pc_stride, _F16)
                     if shape == (M, self.N) and _empty_strided_cuda is not None else x.new_empty(shape))
            self._batch_fast[M](self.grid_by_m[M], 1, 1, self._stream_fn(self.dev),
                                x, self.q, self.lut, self.ws, self.ws, self._pc_bias, y,
                                M, self.N, self._pc_k, self.group_size, self._pc_has_bias, self.flags_by_m[M])
            return y
        if y is None:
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

    triple = (M == 3 and _pc_gemv(x.dtype, out_dtype, fmt, group_size, K)
              and _three_token_gemv(dev, N, K, group_size))
    if M <= 2 or (M <= GEMV_MAXM and N < 256) or triple:
        xc = x if x.is_contiguous() else x.contiguous()
        if xc.data_ptr() & 15:
            xc = xc.clone()
        if M == 1 and _pc_gemv(xc.dtype, out_dtype, fmt, group_size, K):
            name = _short_gemv_name(1, group_size, K)
            _launch(name, ((N + GEMV_WARPS - 1) // GEMV_WARPS, 1, 1),
                    (32 * GEMV_WARPS, 1, 1), [xc, qweight, wscale, b, y, N, K, int(has_bias), group_size],
                    kinds=K_PC, dev=dev)
            return y
        args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                int(has_bias), fmt_id]
        if triple:
            name = "tfp8_gemv3_g128_f16"
            grids = (N + GEMV_WARPS - 1) // GEMV_WARPS
        elif M == 2 and _pc_gemv(xc.dtype, out_dtype, fmt, group_size, K):
            name = _short_gemv_name(2, group_size, K)
            grids = (N + GEMV_WARPS - 1) // GEMV_WARPS
        else:
            name = gemv_name(_TAG[xc.dtype], _TAG[out_dtype], M)
            grids = (N + GEMV_WARPS * GEMV_ROWS - 1) // (GEMV_WARPS * GEMV_ROWS)
        _launch(name, (grids, 1, 1),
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
        sk = _tc16_split_k(N, K) if M > GEMV_MAXM else 1
        flags = fmt_id | (out_dt_id << 2) | (sk << 4)
        if sk == 1:
            args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            name = f"tfp8_tc16_{_TAG[xc.dtype]}{pc_tag}"
            if (fmt_id == 0 and xc.dtype is out_dtype is _F16
                    and _grouped_tc(dev, N, K, group_size)):
                name = _grouped_tc_name(M, group_size, K)
            _launch(name, (gx, 1, 1), (128, 1, 1),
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
        sk = _tc32_split_k(N, K) if gy == 1 else 1
        flags = fmt_id | (out_dt_id << 2) | (sk << 4)
        if sk == 1:
            args = [xc, qweight, lut16, wscale, wscale, b, y, M, N, K, group_size,
                    int(has_bias), flags]
            name = f"tfp8_tc32_{_TAG[xc.dtype]}{pc_tag}"
            if (M <= 32 and fmt_id == 0 and xc.dtype is out_dtype is _F16
                    and _grouped_tc(dev, N, K, group_size)):
                name = _grouped_tc_name(M, group_size, K)
                gx = N // 32
            elif (M <= 32 and fmt_id == 0 and xc.dtype is out_dtype is _F16
                  and group_size == K and _narrow_pc(dev, N, K)):
                name, gx = "tfp8_tc32_narrow_pc", N // 32
            _launch(name, (gx, gy, 1), (128, 1, 1),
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


@lru_cache(None)
def _is_turing(dev):
    return torch.cuda.get_device_capability(dev) == (7, 5)


def _warp64_tile(m, n, k, group_size):
    # A full grid of 128x128 tiles is needed to amortize the wider warp.
    # Never launch the unmasked kernel on a partial tile.
    if (m < 256 or min(n, k) < 2048 or (m | n | k) & 127
            or m * n < 64 * 128 * 128):
        return 0
    if group_size == 128 and m < 512 and (n != 4096 or k != 4096):
        return 0
    if group_size not in (128, k) and not (
            group_size in (32, 64, 256) and k == 4096 and n == 4096 and m <= 512):
        return 0
    return 256 if m % 512 == 0 and n >= 4096 else 128


def _pipe_tile(m, n, k, group_size):
    # On sm_75 retain the shared-memory kernel for small projections,
    # long narrow split-K shapes and tall inputs that fill the 128x128 grid.
    supported_group = group_size in (128, k) or (m <= 128 and group_size in (32, 64, 256))
    if (not 32 < m <= 512 or k % 128 or n % 64 or not supported_group
            or n < 2048 or n * k < 8 * 1024**2):
        return 0
    if m <= 64:
        return 0 if k >= 8192 and n <= 4096 else 64
    if m <= 128:
        return 64 if n < 4096 else 128
    if m % 128 == 0 and n >= 8192 and group_size != k:
        return 128
    return 0


def _gemm_launch(x16, xs, qweight, lut16, wscale, b, y, M, N, K, group_size, has_bias, fmt_id,
                 out_dtype, dev=None):
    # Use the 128x128x32 specialized E4M3FN tile (GM=4 L2-resident swizzle) when M and N tiles
    # saturate SMs (~60-68 TF); Split-K 64x64 when M<=64, narrow N and long K under-saturate SMs; else 64x64.
    if fmt_id == 0 and xs is None and out_dtype is _F16:
        rows = _warp64_tile(M, N, K, group_size) if not has_bias else 0
        if rows and _is_turing(x16.get_device()):
            tag = "pc" if group_size == K else "g128" if group_size == 128 else "group"
            if group_size == 128 and rows == 256 and K == 4096 and M == 512:
                tag = "group"
            args = [x16, qweight, lut16, wscale, None, b, y, M, N, K, group_size, 0, 0]
            _launch(f"tfp8_warp64_{rows}_{tag}", (N // 128, M // rows, 1),
                    (rows, 1, 1), args, kinds=K_W8A16, dev=dev)
            return
        tile = _pipe_tile(M, N, K, group_size)
        if tile and _is_turing(x16.get_device()):
            name, blocks = _pipe_kernel(tile, N, K, group_size)
            args = [x16, qweight, lut16, wscale, None, b, y, M, N, K, group_size, int(has_bias), 0]
            _launch(name, (blocks, (M + tile - 1) // tile, 1),
                    (128, 1, 1), args, kinds=K_W8A16, dev=dev)
            return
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


@lru_cache(None)
def _transpose_launcher(dev, name, threads):
    """Reuse the typed launcher, never tensor addresses or a stream."""
    fast = getattr(torch._C, "_FastCudaLauncher", None)
    if fast is not None:
        fn = _get(dev)[name].func
        try:
            return fast(fn.value, threads // 32, 0, "OOOiiii", 0)
        except (AttributeError, TypeError, RuntimeError):
            pass
    return None


def dequant_into(out16, qweight, lut16, wscale, group_size, fmt="e4m3fn", *, transpose=False):
    """Decode + scale into a contiguous FP16 workspace, [K,n] for the transposed path."""
    dev = out16.get_device()
    if dev < 0 or qweight.get_device() != dev or lut16.get_device() != dev or wscale.get_device() != dev:
        _check_cuda_dev(out16, qweight, lut16, wscale)
    N, K = qweight.shape
    if N == 0 or K == 0:
        return out16
    if (K & 15) or group_size <= 0 or (group_size & 15) or (K % group_size):
        raise ValueError(f"dequant_into requires K%16==0, G%16==0, K%G==0; got K={K}, G={group_size}")
    shape = (K, N) if transpose else (N, K)
    if out16.dtype is not _F16 or out16.shape != shape or not out16.is_contiguous() or (out16.data_ptr() & 15):
        raise ValueError(f"dequant_into expected contiguous 16B-aligned float16{shape}, got {out16.dtype}{tuple(out16.shape)}")
    if qweight.dtype is not _U8 or wscale.dtype is not _F32:
        raise ValueError(f"dequant_into expected uint8 qweight & float32 wscale, got {qweight.dtype}/{wscale.dtype}")
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if qweight.data_ptr() & 15:
        qweight = qweight.clone()
    if not wscale.is_contiguous():
        wscale = wscale.contiguous()
    if transpose:
        if fmt != "e4m3fn" or N % 32 or K % 64 or K > 64 * 65535:
            raise ValueError("transposed decode needs E4M3FN, full 32x64 tiles and K <= 64*65535")
        _validate_w8a16(K, N, qweight, wscale, None, group_size)
        if K == 4096 and 1536 <= N <= 4096 and group_size == K and _is_turing(dev):
            name, threads, width = "tfp8_dequant_packed_t", 512, 256
        elif K % 128 == 0 and 1024 <= N <= 3072 and _is_turing(dev):
            name, threads, width = "tfp8_dequant_e4m3_ldmatrix", 256, 128
        else:
            name, threads, width = "tfp8_dequant_e4m3_t", 128, 64
        gx, gy = N // 32, K // width
        fast = _transpose_launcher(dev, name, threads) if dev == _CUR_DEV() else None
        if fast is not None:
            stream = (_DRV or _driver())["stream"](dev)
            fast(gx, gy, 1, stream, qweight, wscale, out16, N, K, K // group_size, group_size)
        else:
            _launch(name, (gx, gy, 1), (threads, 1, 1),
                    [qweight, wscale, out16, N, K, K // group_size, group_size],
                    kinds=("t", "t", "t", "i", "i", "i", "i"), dev=dev)
        return out16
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
