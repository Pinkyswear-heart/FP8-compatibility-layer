"""FP8Linear: W8A16 Linear whose weight stays resident as FP8 (uint8 codes + f32 scales).

Execution paths, chosen per call by M = number of activation rows:
  M <= 8           fused GEMV  (decode FP8 on read, FP32 FMA)
  8 < M < large_m  fused WMMA GEMM (decode in tile, FP16 tensor core, FP32 accumulate)
  M >= large_m     'auto' selects 'fused' or 'chunked'. The latter uses FP16 weight
                   slices and FP32 accumulation, writing directly to the output
                   where possible, with a bounded workspace (default 32 MiB).
  CPU / no NVRTC   PyTorch reference (dequantize + matmul)
"""
import math

import torch
import torch.nn as nn

from . import _ext
from ._chunked import (
    chunked_backward_dx,
    chunked_linear,
    frozen_linear_apply,
    portable_backward_dx,
    portable_linear,
)
from .formats import get_format, lut
from .quantize import activation_to_fp16, dequantize_weight, quantize_weight


def _all_finite(t):
    # The infinity norm propagates NaN and both infinities without allocating
    # a full-size abs tensor and boolean masks during the first three forwards.
    if t.is_cuda and t.is_floating_point() and t.numel():
        return math.isfinite(torch.linalg.vector_norm(t, ord=math.inf).item())
    return bool(torch.isfinite(t).all())


class FP8Linear(nn.Module):
    precision_owner = "tfp8"

    def __init__(self, in_features, out_features, bias=True, fmt="e4m3fn", group_size=None,
                 out_dtype=torch.bfloat16, large_m=256, large_m_backend="auto",
                 workspace_mb=32, nan_check=True, device=None, *, _quantized=None):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"in_features and out_features must be > 0, got ({in_features}, {out_features})")
        if large_m < 0 or workspace_mb < 0:
            raise ValueError(f"large_m and workspace_mb must be >= 0, got ({large_m}, {workspace_mb})")
        if large_m_backend not in ("auto", "fused", "chunked"):
            raise ValueError("large_m_backend must be 'auto', 'fused' or 'chunked'")
        self.in_features, self.out_features = in_features, out_features
        self.fmt = get_format(fmt).name
        self.group_size = in_features if group_size is None else group_size
        if (not isinstance(self.group_size, int) or isinstance(self.group_size, bool)
                or self.group_size <= 0 or in_features % self.group_size != 0):
            raise ValueError(f"in_features={in_features} must be divisible by positive group_size={self.group_size}")
        self.out_dtype = out_dtype
        self.large_m, self.large_m_backend = large_m, large_m_backend
        self.workspace_mb, self.nan_check = workspace_mb, nan_check
        ng = in_features // self.group_size
        if _quantized is None:
            q = torch.zeros(out_features, in_features, dtype=torch.uint8, device=device)
            s = torch.ones(out_features, ng, dtype=torch.float32, device=device)
        else:
            # from_linear owns these fresh outputs. Register them directly to avoid a
            # second full weight allocation and a device-to-device copy per layer.
            q, s = _quantized
            if (q.shape != (out_features, in_features) or q.dtype != torch.uint8
                    or s.shape != (out_features, ng) or s.dtype != torch.float32
                    or q.device != s.device or q.device != device):
                raise ValueError("invalid quantized weight buffers")
        self.register_buffer("qweight", q)
        self.register_buffer("weight_scale", s)
        self.register_buffer("bias_f32", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)
        self._nan_checks = 0
        self.fallback = None        # nn.Linear set by the planner when the module had to back off
        self.stats = {"gemv": 0, "gemm": 0, "chunked": 0, "torch": 0, "fallback": 0}
        # Only probe/compile CUDA kernels immediately when the layer lives on CUDA; CPU layers stay
        # lazy so pure-CPU models never initialize a CUDA context.
        self._kernels_ok = self._probe_kernels() if self.qweight.is_cuda else None
        self._lut = lut(self.fmt, device) if device is not None else None   # resolved once, not per call
        self._gemv = {}             # (x dtype, out dtype) -> _ext.GemvLaunch (prepared argument block)

    def _apply(self, fn, recurse=True):
        """Keep qweight (uint8) and weight_scale/bias_f32 (float32) immune to model.half() /
        .bfloat16() / .double() / .to(dtype=...) casts. Letting PyTorch cast FP32 scale buffers to
        2-byte floats would cause CUDA kernels reading const float* to produce garbage and read
        out of bounds. Device moves and non-dtype transforms still apply normally."""
        q = self._buffers.get("qweight")
        probe_dev = q.device if q is not None else torch.device("cpu")
        probe = fn(torch.empty(0, dtype=torch.float32, device=probe_dev))
        if probe.dtype != torch.float32:
            target_dev = probe.device

            def _move_only(t):
                return t.to(device=target_dev) if t.device != target_dev else t

            super()._apply(_move_only, recurse=recurse)
        else:
            super()._apply(fn, recurse=recurse)
        self._gemv.clear()
        self._lut = None
        if self.qweight.is_cuda:
            self._kernels_ok = self._probe_kernels()
        return self

    def _ensure_kernels_ok(self):
        if self._kernels_ok is None:
            self._kernels_ok = self._probe_kernels()
        return self._kernels_ok

    def _lut_for(self):
        """The decode table for this layer's device. Cached, but re-resolved if the layer was
        moved (a layer built on CPU and later `.cuda()`d must not keep a CPU table -- passing it
        to the kernel would read the wrong address space)."""
        l = self._lut
        if l is None or l.device != self.weight_scale.device:
            l = self._lut = lut(self.fmt, self.weight_scale.device)
        return l

    def _probe_kernels(self):
        """Resolved once per layer instead of per call. Same conditions as the old _kernel_ok,
        minus the activation: K % 32, G % 32, CUDA and the NVRTC module must all be present."""
        K, G = self.in_features, self.group_size
        return (K % 32 == 0 and G % 32 == 0 and _ext.available(self.qweight.get_device()))

    @classmethod
    def from_linear(cls, lin: nn.Linear, fmt="e4m3fn", group_size=None, pow2_scale=True, **kw):
        w = lin.weight.detach()
        q, s, G = quantize_weight(w, fmt, group_size, pow2_scale)
        kw.setdefault("out_dtype", w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.float16)
        m = cls(lin.in_features, lin.out_features, lin.bias is not None, fmt, G,
                device=w.device, _quantized=(q, s), **kw)
        if lin.bias is not None:
            m.bias_f32.copy_(lin.bias.detach())
        return m

    @classmethod
    def from_fp8_checkpoint(cls, qweight, weight_scale, bias=None, fmt="e4m3fn", **kw):
        """Compatibility mode: take an existing FP8 checkpoint's codes and scales verbatim."""
        if qweight.dim() != 2:
            raise ValueError(f"from_fp8_checkpoint expected 2D qweight [N, K], got shape {tuple(qweight.shape)}")
        _native_fp8_dtypes = tuple(
            dt for dt in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
                getattr(torch, "float8_e4m3fnuz", None),
                getattr(torch, "float8_e5m2fnuz", None),
            ) if dt is not None
        )
        if qweight.dtype in _native_fp8_dtypes:
            want = get_format(fmt).torch_dtype
            if qweight.dtype != want:
                raise ValueError(f"checkpoint dtype {qweight.dtype} does not match declared fmt {fmt}")
            qweight = qweight.view(torch.uint8)
        elif qweight.dtype != torch.uint8:
            raise ValueError(
                f"from_fp8_checkpoint expected uint8 or float8 qweight, got {qweight.dtype}"
            )
        N, K = qweight.shape
        if weight_scale.numel() == 1:
            ws = weight_scale.float().reshape(1, 1).expand(N, 1)
        elif weight_scale.dim() == 1 and weight_scale.shape[0] == N:
            ws = weight_scale.float().reshape(N, 1)
        elif weight_scale.dim() == 2 and weight_scale.shape[0] == N and weight_scale.shape[1] > 0:
            ws = weight_scale.float()
        else:
            raise ValueError(
                f"weight_scale shape {tuple(weight_scale.shape)} incompatible with qweight ({N}, {K})"
            )
        ng = ws.shape[1]
        if K % ng != 0:
            raise ValueError(f"K={K} is not divisible by number of scale groups ng={ng}")
        if bias is not None and (bias.dim() != 1 or bias.shape[0] != N):
            raise ValueError(f"bias shape {tuple(bias.shape)} incompatible with out_features={N}")
        G = K // ng
        m = cls(K, N, bias is not None, fmt, G, device=qweight.device, **kw)
        m.qweight.copy_(qweight)
        m.weight_scale.copy_(ws)
        if bias is not None:
            m.bias_f32.copy_(bias.float())
        return m

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, fmt={self.fmt}, "
                f"group={self.group_size}, out_dtype={self.out_dtype}")

    def dequantized_weight(self):
        return dequantize_weight(self.qweight, self.weight_scale, self.fmt, self.group_size)

    def _chunked(self, x16, xs):
        lut16 = self._lut_for()
        qw = _ext._aligned_contig(self.qweight, 16)
        wsc = _ext._aligned_contig(self.weight_scale, 0)

        def dequant_into(w16, n0, n1, *, transpose=False):
            if n0 == 0 and n1 == self.out_features:
                _ext.dequant_into(w16, qw, lut16, wsc, self.group_size, self.fmt, transpose=transpose)
            else:
                _ext.dequant_into(w16, qw[n0:n1], lut16, wsc[n0:n1],
                                  self.group_size, self.fmt, transpose=transpose)

        return chunked_linear(x16, xs, self.out_features, self.bias_f32,
                              self.out_dtype, self.workspace_mb, dequant_into,
                              direct_blas=True, can_transpose=self.fmt == "e4m3fn", fp8_panels=True)

    @torch.no_grad()
    def _backward_dx(self, grad_output, x_shape, x_dtype):
        """Compute input gradient dX = grad_output @ W for frozen-weight QLoRA / LoRA training."""
        if grad_output.device != self.qweight.device:
            raise RuntimeError(
                f"Expected grad_output on {self.qweight.device}, got {grad_output.device}"
            )
        if grad_output.is_cuda and grad_output.get_device() != _ext._CUR_DEV():
            with torch.cuda.device(grad_output.device):
                return self._backward_dx(grad_output, x_shape, x_dtype)
        dy2 = grad_output if grad_output.dim() == 2 else grad_output.reshape(-1, self.out_features)
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()
        if dy2.shape[0] == 0:
            return torch.empty(x_shape, dtype=x_dtype, device=grad_output.device)
        if self.fallback is not None:
            dx = torch.mm(dy2.float(), self.fallback.lin.weight).to(x_dtype)
            return dx if len(x_shape) == 2 else dx.reshape(x_shape)
        if not dy2.is_cuda or not self._ensure_kernels_ok():
            def decode(start, end):
                return dequantize_weight(self.qweight[start:end], self.weight_scale[start:end],
                                         self.fmt, self.group_size)
            dx = portable_backward_dx(dy2, self.in_features, x_dtype, self.workspace_mb, decode)
            return dx if len(x_shape) == 2 else dx.reshape(x_shape)
        if dy2.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dy2 = dy2.float()
        dy16, dys = _ext._prepare_for_gemm(dy2)
        lut16 = self._lut_for()
        qw = _ext._aligned_contig(self.qweight, 16)
        wsc = _ext._aligned_contig(self.weight_scale, 0)

        def dequant_into(w16, n0, n1):
            if n0 == 0 and n1 == self.out_features:
                _ext.dequant_into(w16, qw, lut16, wsc, self.group_size, self.fmt)
            else:
                _ext.dequant_into(w16, qw[n0:n1], lut16, wsc[n0:n1], self.group_size, self.fmt)

        dx = chunked_backward_dx(dy16, dys, self.in_features, x_dtype, self.workspace_mb,
                                 dequant_into, direct_blas=True)
        return dx if len(x_shape) == 2 else dx.reshape(x_shape)

    def _gemv_launch(self, x_dtype):
        """Prepared GEMV launch for this layer, or None when the fast path does not apply.

        Rebuilt whenever a buffer object or its underlying storage pointer changed (`.to()`,
        `.cuda()`, direct assignment, `.set_()` / `.resize_()`), or out_dtype/group_size/fmt
        changed; in-place updates (`load_state_dict`, `copy_`) keep the storage and cached pointers
        valid. Checked via `_buffers` dict lookups (module attribute access goes through
        nn.Module.__getattr__ and costs ~0.8 us each).
        """
        b = self._buffers
        q, ws, bias = b["qweight"], b["weight_scale"], b.get("bias_f32")
        key = (x_dtype, self.out_dtype)
        p = self._gemv.get(key)
        b_ptr = bias.data_ptr() if bias is not None else 0
        if (p is None or p.q is not q or p.ws is not ws or p.bias is not bias
                or p.lut is not self._lut
                or p.q_ptr != q.data_ptr() or p.ws_ptr != ws.data_ptr() or p.b_ptr != b_ptr
                or p.group_size != self.group_size or p.fmt != self.fmt):
            if (x_dtype not in _ext._TAG or self.out_dtype not in _ext._TAG or not q.is_cuda
                    or not q.is_contiguous() or not ws.is_contiguous()
                    or (bias is not None and not bias.is_contiguous())
                    or (q.numel() and (q.data_ptr() % 16) != 0)):
                return None
            p = self._gemv[key] = _ext.GemvLaunch(x_dtype, q, self._lut_for(), ws, bias,
                                                   self.out_dtype, self.group_size, self.fmt)
        return p

    def decode_into(self, x, out):
        """Decode 1 to 128 tokens into caller-owned output storage.

        Reuse a separate contiguous [M, N] tensor for repeated [M, K] inputs.
        The next call overwrites it. Like other out= operations this is for
        inference only. For hooks or autograd use the regular module call.
        """
        m = x.size(0) if x.ndim == 2 else 0
        if (not 1 <= m <= _ext.PREPARED_MAXM or x.size(1) != self.in_features
                or out.shape != (m, self.out_features)
                or out.dtype != self.out_dtype or out.device != x.device or not out.is_contiguous()
                or out.requires_grad or x.requires_grad):
            raise ValueError("decode_into requires [M,K] input and contiguous [M,N] output (1 <= M <= 128) "
                             "on the same device, matching out_dtype and without gradients")
        buffers = self._buffers
        overlaps = torch._C._overlaps
        if (overlaps(out, x) or overlaps(out, buffers["qweight"]) or overlaps(out, buffers["weight_scale"])
                or (buffers["bias_f32"] is not None and overlaps(out, buffers["bias_f32"]))):
            raise ValueError("decode_into output must not share storage with inputs or layer buffers")
        if ((self._nan_checks >= 3 or not self.nan_check) and self.fallback is None
                and self._kernels_ok and x.is_cuda and x.is_contiguous() and not (x.data_ptr() & 15)
                and (m <= _ext.GEMV_MAXM or m < self.large_m)):
            p = self._gemv_launch(x.dtype)
            if (p is not None and p._pc is not None and m < len(p.fn_by_m)
                    and x.get_device() == p.dev and _ext._CUR_DEV() == p.dev):
                self.stats["gemv" if m <= _ext.GEMV_MAXM else "gemm"] += 1
                # A raw driver launch bypasses PyTorch's normal in-place tracking.
                torch.autograd.graph.increment_version(out)
                return p.launch_pc(x, out) if m == 1 else p(x, m, out=out)
        return out.copy_(self(x))

    def _use_chunked(self, rows, x):
        if rows < self.large_m or self.large_m_backend == "fused":
            return False
        if self.large_m_backend == "chunked":
            return True
        # Measured crossover for Turing E4M3FN projections. Keep the original
        # policy for other devices, irregular tiles and FP32 direct output.
        if (self.fmt != "e4m3fn" or x.dtype != torch.float16
                or self.out_dtype != torch.float16 or self.bias_f32 is not None
                or self.in_features % 128 or self.out_features % 128
                or min(self.in_features, self.out_features) < 2048
                or torch.cuda.get_device_capability(x.device) != (7, 5)):
            return True
        elems = self.in_features * self.out_features
        if elems <= 12 * 1024**2:
            return rows > 1024
        # At medium M the 64x64 warp tile avoids a complete decoded weight
        # allocation. Larger batches benefit more from the cuBLAS pipeline.
        if (self.out_features == 4096 and (
                (self.group_size == self.in_features and rows in (512, 768, 1024))
                or (self.in_features == 4096 and rows == 512 and self.group_size in (32, 64, 128, 256)))
                and _ext._warp64_tile(rows, self.out_features, self.in_features, self.group_size)):
            return False
        # Other single-tile projections cross over at M=512
        # under direct FP16 cuBLAS; multi-tile FFN projections still favor fused at 512.
        if self.workspace_mb and 2 * elems <= (self.workspace_mb << 20):
            return rows >= 512
        return rows > 512

    def forward(self, x):
        if x.requires_grad and torch.is_grad_enabled():
            return frozen_linear_apply(x, self)
        # Prepared decode path (up to 128 rows, contiguous 16B-aligned CUDA input, past the first
        # NaN-checked calls): the GEMV kernel only needs x's data pointer and M, so an [B, T, K]
        # input is neither reshaped in nor out -- each torch reshape costs ~4-5 us on this path,
        # about as much as the rest of the Python around the launch.
        if ((self._nan_checks >= 3 or not self.nan_check) and self.fallback is None
                and self._kernels_ok and x.is_cuda and x.is_contiguous()
                and (x.data_ptr() & 15) == 0):
            shape = x.shape
            if shape and shape[-1] == self.in_features:
                M = x.numel() // shape[-1]
                if (0 < M <= _ext.GEMV_MAXM or
                        (_ext.GEMV_MAXM < M <= _ext.PREPARED_MAXM and M < self.large_m
                         and x.dtype is self.out_dtype is torch.float16 and self.fmt == "e4m3fn")):
                    p = self._gemv_launch(x.dtype)
                    if (p is not None and M < len(p.fn_by_m)
                            and x.get_device() == p.dev and _ext._CUR_DEV() == p.dev):
                        self.stats["gemv" if M <= _ext.GEMV_MAXM else "gemm"] += 1
                        if len(shape) == 2:
                            return p.launch_pc(x) if M == 1 and p._pc is not None else p(x, M)
                        return p(x, M, shape[:-1] + (self.out_features,))
        if self.fallback is not None:
            self.stats["fallback"] += 1
            return self.fallback(x)
        shape = x.shape
        if x.dim() == 0 or shape[-1] != self.in_features:
            raise ValueError(f"FP8Linear expected last dim {self.in_features}, got shape {tuple(shape)}")
        if x.device != self.qweight.device:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found {x.device} and {self.qweight.device}"
            )
        x2 = x if x.dim() == 2 else x.reshape(-1, shape[-1])   # reshape costs ~4 us even as a no-op
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]
        if M == 0:
            y = torch.empty(0, self.out_features, dtype=self.out_dtype, device=x.device)
            return y if x.dim() == 2 else y.reshape(*shape[:-1], self.out_features)
        # Everything below is on the per-call path, and at M=1 the layer's own work is only
        # ~17 us, so each Python check that can be hoisted is worth more than kernel tuning.
        if not x2.is_cuda or not self._ensure_kernels_ok():
            self.stats["torch"] += 1
            def decode(start, end):
                return dequantize_weight(self.qweight[start:end], self.weight_scale[start:end],
                                         self.fmt, self.group_size)
            y = portable_linear(x2, self.out_features, self.bias_f32, self.out_dtype,
                                self.workspace_mb, decode)
        else:
            if self._use_chunked(M, x2):
                self.stats["chunked"] += 1
                x16, xs = _ext._prepare_for_gemm(x2)
                y = self._chunked(x16, xs)
            else:
                y = None
                if 0 < M <= _ext.GEMV_MAXM:
                    self.stats["gemv"] += 1
                    if (x2.data_ptr() & 15) == 0:
                        p = self._gemv_launch(x2.dtype)
                        # The prepared launch is bound to the layer's device; anything else (input on
                        # another GPU, a different current device) takes the general path.
                        if p is not None and x2.get_device() == p.dev and _ext._CUR_DEV() == p.dev:
                            y = p(x2, M)
                else:
                    self.stats["gemv" if M == 0 else "gemm"] += 1
                if y is None:
                    y = _ext.w8a16(x2, self.qweight, self._lut_for(), self.weight_scale,
                                   self.bias_f32, self.out_dtype, self.group_size, self.fmt)
        # A per-call device sync costs ~0.3 ms and would dominate decode; check the first few
        # calls (failures are structural) rather than every token.
        if self.nan_check and self._nan_checks < 3:
            self._nan_checks += 1
            if not _all_finite(y) and _all_finite(x2):
                self._back_off(f"non-finite output for input shape {tuple(x2.shape)}")
                return self.forward(x)
        return y if x.dim() == 2 else y.reshape(*shape[:-1], self.out_features)

    def _back_off(self, reason):
        """Runtime fallback: rebuild an FP32 Linear from the FP8 codes (same numbers) and log it."""
        lin = nn.Linear(self.in_features, self.out_features, self.bias_f32 is not None,
                        device=self.qweight.device, dtype=torch.float32)
        lin.weight.data.copy_(self.dequantized_weight())
        if self.bias_f32 is not None:
            lin.bias.data.copy_(self.bias_f32)
        lin.requires_grad_(False)
        self._gemv.clear()
        self.fallback = _CastLinear(lin, self.out_dtype)
        self.fallback_reason = reason


class _CastLinear(nn.Module):
    def __init__(self, lin, out_dtype):
        super().__init__()
        self.lin, self.out_dtype = lin, out_dtype

    def _apply(self, fn, recurse=True):
        probe_dev = self.lin.weight.device
        probe = fn(torch.empty(0, dtype=torch.float32, device=probe_dev))
        if probe.dtype != torch.float32:
            target_dev = probe.device

            def _move_only(t):
                return t.to(device=target_dev) if t.device != target_dev else t

            return super()._apply(_move_only, recurse=recurse)
        return super()._apply(fn, recurse=recurse)

    def forward(self, x):
        return self.lin(x.float()).to(self.out_dtype)
