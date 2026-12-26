"""Symmetric FP8 weight quantization (BF16 -> FP8 compression mode) and the activation row scale.

    scale = max|w| / FP8_MAX   (rounded up to a power of two by default)
    q     = RNE(clamp(w / scale, -FP8_MAX, FP8_MAX))
"""
import torch

from . import _ext
from .formats import FORMATS, get_format


def pow2_ceil(s: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.ceil(torch.log2(s)))


def quantize_weight(w: torch.Tensor, fmt="e4m3fn", group_size=None, pow2_scale=True):
    """w [N,K] -> (qweight uint8 [N,K], scale f32 [N, K/G], G).

    group_size None -> one scale per output channel (G = K).
    Runs on whatever device w lives on; on CUDA uses a single fused kernel (no full-weight FP32
    temporary copies) that is bit-identical to the PyTorch reference path below.
    """
    f = get_format(fmt)
    if w.dim() != 2:
        raise ValueError(f"quantize_weight expected 2D weight [N, K], got shape {tuple(w.shape)}")
    N, K = w.shape
    G = K if group_size is None else group_size
    if not isinstance(G, int) or isinstance(G, bool) or G <= 0 or (K > 0 and K % G):
        raise ValueError(f"K={K} not divisible by group_size={G}")
    if w.is_cuda and w.dtype in _ext._TAG and FORMATS.get(f.name) == f and _ext.available(w.get_device()):
        return _ext.quantize_weight_cuda(w, f.name, G, pow2_scale)
    # Limit conversion temporaries on small Pascal/GTX cards.
    rows = max(1, (1 << 20) // max(K, 1))
    if w.is_cuda and N > rows:
        q = w.new_empty((N, K), dtype=torch.uint8)
        s = w.new_empty((N, K // G), dtype=torch.float32)
        for i in range(0, N, rows):
            qi, si = _quantize_torch(w[i:i + rows], f, G, pow2_scale)
            q[i:i + rows].copy_(qi)
            s[i:i + rows].copy_(si)
        return q, s, G
    q, s = _quantize_torch(w, f, G, pow2_scale)
    return q, s, G


def _quantize_torch(w, f, G, pow2_scale):
    N, K = w.shape
    wg = w.float().reshape(N, K // G, G)
    amax = wg.abs().amax(-1)
    s = (amax / f.max_finite).clamp_min(torch.finfo(torch.float32).tiny)
    if pow2_scale:
        s = pow2_ceil(s)
    s = torch.where(amax == 0, torch.ones_like(s), s)
    q = (wg / s[..., None]).clamp(-f.max_finite, f.max_finite)
    if f.torch_dtype is not None:
        # torch's float8 cast is RNE; we clamp first so it never has to saturate.
        q = q.to(f.torch_dtype).view(torch.uint8).reshape(N, K)
    else:
        from .formats import encode
        q = encode(q, f).reshape(N, K)
    return q.contiguous(), s.contiguous()


def dequantize_weight(q: torch.Tensor, s: torch.Tensor, fmt, group_size) -> torch.Tensor:
    """Reconstruct FP32 weights, preserving the PyTorch path for scale gradients."""
    from .formats import lut
    N, K = q.shape
    table = lut(fmt, q.device)
    if (q.is_cuda and q.dtype == torch.uint8 and s.dtype == torch.float32
            and s.device == q.device and q.is_contiguous() and s.is_contiguous()
            and not s.requires_grad and not s.is_neg() and not q.is_neg()
            and 0 < q.numel() <= 4 * (2**31 - 1)
            and q.data_ptr() % 4 == 0 and isinstance(group_size, int)
            and group_size > 0 and group_size % 4 == 0 and K % group_size == 0
            and s.shape == (N, K // group_size) and _ext.available(q.get_device())):
        return _ext.dequantize_f32_cuda(q, table, s, group_size)
    v = table[q.long()].float().reshape(N, K // group_size, group_size)
    return (v * s[..., None]).reshape(N, K)


ACT_TARGET_EXP = 8  # row amax is mapped into [2^7, 2^8): far from fp16 overflow, ~30 binades of headroom


def activation_to_fp16(x: torch.Tensor):
    """BF16/FP32 activation rows -> (fp16 [M,K], power-of-two row scale f32 [M]).

    Dividing by an exact power of two is lossless, so BF16 -> FP16 only loses values that
    would land in fp16's subnormal range (the 'tbf16' trick). FP16 input passes through.
    """
    if x.dtype == torch.float16:
        return x.contiguous(), torch.ones(x.shape[0], dtype=torch.float32, device=x.device)
    amax = x.abs().amax(-1).float()
    e = torch.ceil(torch.log2(amax.clamp_min(2.0 ** -100))) - ACT_TARGET_EXP
    e = torch.where(amax > 0, e, torch.zeros_like(e))
    xs = torch.exp2(e)
    return (x.float() / xs[:, None]).half().contiguous(), xs.contiguous()
