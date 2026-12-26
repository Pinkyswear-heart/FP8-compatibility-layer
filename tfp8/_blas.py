"""Optional FP32-accumulating cuBLAS GEMM with direct FP16 output.

Use a private handle so a process allowing reduced-precision reductions
does not have to change its global math settings for FP8 projections.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
import threading
import weakref

import torch


_tls = threading.local()
_PTR = ct.c_void_p
_INT = ct.c_int
_CUDA_R_32F = 0
_CUDA_R_16F = 2
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
_CUBLAS_GEMM_DEFAULT = -1
_CUBLAS_STATUS_NOT_SUPPORTED = 15
_ONE = ct.byref(ct.c_float(1.0))
_ZERO = ct.byref(ct.c_float(0.0))


@lru_cache(None)
def _library():
    major = torch.version.cuda.split(".")[0]
    if sys.platform == "win32":
        path = Path(torch.__file__).parent / "lib" / f"cublas64_{major}.dll"
    else:
        path = f"libcublas.so.{major}"
    try:
        lib = ct.CDLL(str(path))
        lib.cublasCreate_v2.argtypes = [ct.POINTER(_PTR)]
        lib.cublasDestroy_v2.argtypes = [_PTR]
        lib.cublasSetMathMode.argtypes = [_PTR, _INT]
        lib.cublasSetStream_v2.argtypes = [_PTR, _PTR]
        lib.cublasSetWorkspace_v2.argtypes = [_PTR, _PTR, ct.c_size_t]
        lib.cublasGemmEx.argtypes = [
            _PTR, _INT, _INT, _INT, _INT, _INT, _PTR,
            _PTR, _INT, _INT, _PTR, _INT, _INT, _PTR,
            _PTR, _INT, _INT, _INT, _INT,
        ]
    except (OSError, AttributeError):
        return None
    return lib


class _Handle:
    def __init__(self, lib):
        self.lib = lib
        self.ptr = _PTR()
        if lib.cublasCreate_v2(ct.byref(self.ptr)):
            raise RuntimeError("cuBLAS handle creation failed")
        weakref.finalize(self, lib.cublasDestroy_v2, self.ptr)
        if lib.cublasSetMathMode(self.ptr, _CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION):
            raise RuntimeError("cuBLAS strict reduction mode unavailable")
        self.stream = None
        self._decode_lane = None

    def decode_lane(self):
        """One auxiliary stream and fork/join events per thread and device."""
        if self._decode_lane is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._decode_lane = (torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event())
        return self._decode_lane if self._decode_lane[0].cuda_stream != self.stream else None

    def bind(self, stream):
        if stream != self.stream:
            # SetStream restores the default workspace. Disable it again so the
            # entire tile budget stays available to the decoded weights.
            self.stream = None
            if (self.lib.cublasSetStream_v2(self.ptr, stream)
                    or self.lib.cublasSetWorkspace_v2(self.ptr, None, 0)):
                return False
            self.stream = stream
        return True

    def try_mm(self, x, weight, dst, *, transposed=False, alpha=1.0):
        # Row-major dst = alpha * (x @ W.T) is column-major dst.T = alpha * (W @ x.T).
        # When the decoder already wrote [K,n], cuBLAS sees W directly.
        m, k = x.shape
        n = dst.shape[1]
        a_ptr = _ONE if alpha == 1.0 else ct.byref(ct.c_float(alpha))
        rc = self.lib.cublasGemmEx(
            self.ptr, int(not transposed), 0, n, m, k, a_ptr,
            weight.data_ptr(), _CUDA_R_16F, weight.stride(0), x.data_ptr(), _CUDA_R_16F, k, _ZERO,
            dst.data_ptr(), _CUDA_R_16F, dst.stride(0), _CUBLAS_COMPUTE_32F, _CUBLAS_GEMM_DEFAULT)
        if rc == _CUBLAS_STATUS_NOT_SUPPORTED:
            return False
        if rc:
            raise RuntimeError(f"cuBLAS FP8 projection failed (status {rc}, M={m}, N={n}, K={k})")
        return True

    def try_mm_dx(self, dy, weight, dst, *, alpha=1.0, beta=0.0):
        # Row-major dst = alpha * (dy @ W) + beta * dst
        # is column-major dst.T = alpha * (W.T @ dy.T) + beta * dst.T,
        # where W [n,k] is already column-major [k,n] (NN layout, no transpose).
        if dy.stride(1) != 1 or weight.stride(1) != 1 or dst.stride(1) != 1:
            return False
        if dst.dtype == torch.float16:
            dst_type = _CUDA_R_16F
        elif dst.dtype == torch.float32:
            dst_type = _CUDA_R_32F
        else:
            return False
        m, n = dy.shape
        k = weight.shape[1]
        a_ptr = _ONE if alpha == 1.0 else ct.byref(ct.c_float(alpha))
        b_ptr = _ZERO if beta == 0.0 else (_ONE if beta == 1.0 else ct.byref(ct.c_float(beta)))
        rc = self.lib.cublasGemmEx(
            self.ptr, 0, 0, k, m, n, a_ptr,
            weight.data_ptr(), _CUDA_R_16F, weight.stride(0),
            dy.data_ptr(), _CUDA_R_16F, dy.stride(0), b_ptr,
            dst.data_ptr(), dst_type, dst.stride(0),
            _CUBLAS_COMPUTE_32F, _CUBLAS_GEMM_DEFAULT)
        if rc == _CUBLAS_STATUS_NOT_SUPPORTED:
            return False
        if rc:
            raise RuntimeError(f"cuBLAS dX backward failed (status {rc}, M={m}, N={n}, K={k})")
        return True


def current_handle(dev):
    """Return a stream-bound handle on the current device or use the tiled fallback."""
    if dev != torch.cuda.current_device():
        return None
    if not hasattr(_tls, "handles"):
        _tls.handles = {}
    if dev not in _tls.handles:
        if torch.cuda.is_current_stream_capturing():
            return None
        lib = _library()
        try:
            _tls.handles[dev] = _Handle(lib) if lib else None
        except RuntimeError:
            _tls.handles[dev] = None
    handle = _tls.handles[dev]
    if handle is not None and handle.bind(torch.cuda.current_stream(dev).cuda_stream):
        return handle
    return None
