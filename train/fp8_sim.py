"""FP8 training emulation on GPUs without FP8 hardware (here: sm_75).

Each FP8Linear quantizes the operands of all three GEMMs of a Linear layer:
    forward : Y  = X  @ W^T      X, W  -> fwd format (E4M3FN)
    backward: dX = dY @ W        dY    -> bwd format (E5M2 or E4M3FN), W -> fwd format
              dW = dY^T @ X      dY    -> bwd format,                  X -> fwd format
Quantize = scale, saturate to +-max_finite, RNE cast to FP8 code (uint8).
Decode   = the same uint8 -> fp16 LUT the CUDA demo exports (lut_*.bin), times scale.
Products are accumulated in FP32. Master weights, optimizer state, LayerNorm, softmax,
residuals and the attention matmuls stay FP32 (plan step 4).

Block mode scales every 32 elements along the *contraction* dim of the GEMM the operand
feeds, so an operand used by two GEMMs (W, X, dY) is quantized twice, once per layout.
Per-tensor training can optionally use decoded half operands and FP32 GEMM output.
"""
import os
import numpy as np
import torch

try:
    from tfp8 import _ext
except ImportError:  # standalone use without the project package
    _ext = None

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = 32

FORMATS = {
    # name: (torch dtype for RNE cast, max finite, LUT file from the CUDA demo)
    "e4m3": (torch.float8_e4m3fn, 448.0, "lut_e4m3fn.bin"),
    "e5m2": (torch.float8_e5m2, 57344.0, "lut_e5m2.bin"),
}
_LUT = {}


def _dev_key(device):
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(d)


def lut(fmt, device):
    key = (fmt, _dev_key(device))
    if key not in _LUT:
        path = os.path.join(HERE, "..", FORMATS[fmt][2])
        bits = np.fromfile(path, dtype=np.uint16).view(np.float16)
        _LUT[key] = torch.from_numpy(bits.copy()).to(device)
    return _LUT[key]


def encode(x, fmt):
    """x already divided by its scale -> uint8 FP8 codes (saturating RNE)."""
    dtype, fmax, _ = FORMATS[fmt]
    return x.clamp(-fmax, fmax).to(dtype).view(torch.uint8)


def decode(q, fmt):
    return lut(fmt, q.device)[q.long()]


def _scale(amax, fmt, ue8m0):
    # Clamp below float32 min normal so tiny nonzero subnormals (e.g. 1e-42 / 57344 -> 0.0)
    # never produce a zero scale -> 0/0 NaN or log2(0) = -inf.
    s = (amax / FORMATS[fmt][1]).clamp_min(torch.finfo(torch.float32).tiny)
    s = torch.where(amax > 0, s, torch.ones_like(s))
    if ue8m0:  # power of two, rounded up so amax never overflows
        s = torch.exp2(torch.ceil(torch.log2(s)))
    return s


def fake_quant(x, fmt, granularity, dim, ue8m0=False):
    """Quantize x to FP8 and return (dequantized fp32 tensor, codes)."""
    x = x.float()
    if granularity == "none":
        q = encode(x, fmt)
        return decode(q, fmt).float(), q
    if granularity == "tensor":
        s = _scale(x.abs().amax(), fmt, ue8m0)
        q = encode(x / s, fmt)
        return decode(q, fmt).float() * s, q
    if granularity != "block":
        raise ValueError(f"unsupported granularity {granularity!r}; expected 'none', 'tensor', or 'block'")
    xt = x.movedim(dim, -1)
    shp = xt.shape
    if shp[-1] % BLOCK != 0:
        raise ValueError(f"contraction dim {shp[-1]} not a multiple of {BLOCK}")
    xb = xt.reshape(*shp[:-1], shp[-1] // BLOCK, BLOCK)
    s = _scale(xb.abs().amax(-1, keepdim=True), fmt, ue8m0)
    q = encode(xb / s, fmt)
    deq = (decode(q, fmt).float() * s).reshape(shp).movedim(-1, dim)
    return deq, q.reshape(shp).movedim(-1, dim)


def _cast(x, fmt, granularity, dim, ue8m0, compact=False, counts=None):
    """Internal operand only. Keep the public fake_quant function as an independent reference."""
    block = granularity == "block"
    if block and x.shape[dim] % BLOCK:
        raise ValueError(f"contraction dim {x.shape[dim]} not a multiple of {BLOCK}")
    if granularity not in ("tensor", "block", "none"):
        raise ValueError(f"unsupported granularity {granularity!r}")
    x = x.float()
    xt = x.movedim(dim, -1) if block else x
    xt = xt.contiguous().resolve_neg()
    scale = None
    if block:
        scale = _scale(xt.view(-1, BLOCK).abs().amax(-1), fmt, ue8m0)
    elif granularity == "tensor":
        scale = _scale(torch.linalg.vector_norm(xt, ord=float("inf")), fmt, ue8m0)
    out = torch.empty_like(xt, dtype=torch.float16 if compact else torch.float32)
    _ext._launch("tfp8_train_cast", ((xt.numel() + 255) // 256, 1, 1), (256, 1, 1),
                 [xt, scale, lut(fmt, xt.device), out, counts, xt.numel(), int(block),
                  int(fmt == "e5m2"), int(compact)], kinds=_ext.K_TRAIN_CAST, dev=xt.get_device())
    if compact:
        return out, scale
    # Restore the reference layout. A transposed weight can otherwise
    # select a different cuBLAS reduction order in blockwise backward.
    if block:
        out = out.movedim(-1, dim)
        if x.is_contiguous():
            out = out.contiguous()
    return out


def _accelerated(x):
    return (x.is_cuda and _ext is not None and 0 < x.numel() <= 2**31 - 1
            and _ext.available(x.get_device()))


class Recipe:
    def __init__(self, name, fwd="e4m3", bwd="e5m2", granularity="tensor", ue8m0=False,
                 *, tensor_core=False):
        self.name, self.fwd, self.bwd = name, fwd, bwd
        self.granularity, self.ue8m0 = granularity, ue8m0
        if tensor_core and granularity != "tensor":
            raise ValueError("tensor_core requires per-tensor scales")
        self.tensor_core = tensor_core
        self.stats = {"grad_nonzero": 0, "grad_flushed": 0}

    @property
    def stats(self):
        # Synchronize only when the caller requests a report.
        for counts in self._pending.values():
            nz, flushed = counts.tolist()
            self._stats["grad_nonzero"] += nz
            self._stats["grad_flushed"] += flushed
            counts.zero_()  # graph replays keep the address of this accumulator
        return self._stats

    @stats.setter
    def stats(self, value):
        self._stats = value
        if not hasattr(self, "_pending"):
            self._pending = {}
        else:
            for counts in self._pending.values():
                counts.zero_()

    def _gradient(self, gy, compact):
        dev = gy.device
        if dev not in self._pending:
            self._pending[dev] = torch.zeros(2, dtype=torch.int64, device=dev)
        counts = self._pending[dev]
        if compact or (not torch.is_grad_enabled() and _accelerated(gy)
                       and getattr(self.q, "__func__", None) is Recipe.q):
            return _cast(gy, self.bwd, self.granularity, -1, self.ue8m0, compact, counts)
        gq = self.q(gy, self.bwd, -1)
        nz = gy != 0
        counts.add_(torch.stack((nz.sum(), (nz & (gq == 0)).sum())))
        return gq

    def q(self, x, fmt, dim):
        if not torch.is_grad_enabled() and _accelerated(x):
            return _cast(x, fmt, self.granularity, dim, self.ue8m0)
        return fake_quant(x, fmt, self.granularity, dim, self.ue8m0)[0]


def _scaled_mm(a, b, sa, sb):
    # FP8 values are exactly representable in half. Moving tensor scales
    # outside the reduction changes FP32 rounding, hence explicit opt-in.
    acc = torch.mm(a, b, out_dtype=torch.float32)
    return acc.mul_(sa * sb)


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, recipe):
        ctx.recipe = recipe
        ctx.has_bias = b is not None
        ctx.compact = (recipe.tensor_core and _accelerated(x) and _accelerated(w)
                       and x.device == w.device and x.shape[0] * w.shape[0] <= 2**31 - 1)
        if ctx.compact:
            xq, sx = _cast(x, recipe.fwd, "tensor", -1, recipe.ue8m0, True)
            wq, sw = _cast(w, recipe.fwd, "tensor", -1, recipe.ue8m0, True)
            ctx.save_for_backward(xq, wq, sx, sw)
            y = _scaled_mm(xq, wq.t(), sx, sw)
        else:
            xq = recipe.q(x, recipe.fwd, -1)
            wq = recipe.q(w, recipe.fwd, -1)
            # Block scales depend on the contraction axis. Only tensor and
            # unscaled recipes can reuse both operands across the backward pass.
            if recipe.granularity == "block":
                ctx.save_for_backward(x, w)
            else:
                ctx.save_for_backward(xq, wq)
            y = xq @ wq.t()
        return y + b if b is not None else y

    @staticmethod
    def backward(ctx, gy):
        r = ctx.recipe
        need_x, need_w, need_b, _ = ctx.needs_input_grad
        gx = gw = None
        if ctx.compact:
            xq, wq, sx, sw = ctx.saved_tensors
            gq, sg = r._gradient(gy, True)
            if need_x:
                gx = _scaled_mm(gq, wq, sg, sw)
            if need_w:
                gw = _scaled_mm(gq.t(), xq, sg, sx)
        else:
            x, w = ctx.saved_tensors
            block = r.granularity == "block"
            gq = r._gradient(gy, False)
            if need_x:
                gx = gq @ (r.q(w, r.fwd, 0) if block else w)
            if need_w:
                gq_tok = r.q(gy, r.bwd, 0) if block else gq
                gw = gq_tok.t() @ (r.q(x, r.fwd, 0) if block else x)
        gb = gy.sum(0) if ctx.has_bias and need_b else None
        return gx, gw, gb, None


class FP8Linear(torch.nn.Linear):
    recipe = None  # set per model; None = plain FP32 Linear

    def forward(self, x):
        if self.recipe is None:
            return super().forward(x)
        shp = x.shape
        y = _FP8LinearFn.apply(x.reshape(-1, shp[-1]), self.weight, self.bias, self.recipe)
        return y.reshape(*shp[:-1], -1)
