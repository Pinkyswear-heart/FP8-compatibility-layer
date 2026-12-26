"""Bounded FP16 dequantization + FP32 cuBLAS accumulation for weight-only inference."""
from functools import lru_cache

import torch

from . import _ext


@lru_cache(None)
def codebook(table, device):
    """Cache the small device copy before CUDA Graph capture."""
    return table.to(device)


def _balanced_width(n, capacity):
    """Balance aligned projection tiles without increasing the GEMM count."""
    tiles = (n + capacity - 1) // capacity
    return ((n + 128 * tiles - 1) // (128 * tiles)) * 128


@lru_cache(128)
def _panel_widths(m, n, k, capacity, fp8, sms):
    """Choose two disjoint buffers for Turing's transposed GEMM path."""
    # A wide FFN cycles through the two panels multiple times. Estimate
    # waves for one full workspace, not for the entire output width.
    wide = (sms == 68 and 8192 <= n <= 16384 and (n % 1024 == 0 or n == 11008)
            and m < 4096)
    if fp8 and m == 1536 and k == capacity == 4096 and sms == 68 and (n == 4096 or wide):
        return 1280, 2816
    if fp8 and m >= 2048 and m % 512 == 0:
        if k == capacity == 4096 and (n == 4096 or wide):
            # Estimate partial waves with 128x256 output tiles. Prefer the
            # short first decode on ties, except for the smallest inputs.
            wave = 128 * 256 * sms
            def waves(width):
                return ((m * width + wave - 1) // wave
                        + (m * (capacity - width) + wave - 1) // wave)
            choices = (2048, 1536, 1024) if m <= 3072 else (1536, 1024, 2048)
            first = min(choices, key=waves)
            return first, capacity - first
        if m == 4096:
            if k == 4096 and n == capacity == 3072:
                return 1536, 1536
            if k == 4096 and n in (5120, 6144, 7168) and capacity >= 3584:
                return 1536, 2048
            if n == 4096:
                if k in (2048, 3072) and capacity >= 4096:
                    return 1536, 2560
                if k == 5120 and capacity >= 3072:
                    return 1536, 1536
                if k in (6144, 8192) and capacity >= 2048:
                    return 1024, 1024
    if (k == capacity == 4096 and m >= 2048 and m % 1024 == 0
            and (n == 4096 or (m >= 4096 and n >= 8192))):
        return (2048, 2048) if m < 4096 else (1536, 2560)
    return None


def _overlap_projection(handle, lane, x, weights, y, decode, alpha, cut):
    """Alternate two weight panels, decoding one while multiplying the other."""
    main = torch.cuda.current_stream(x.device)
    side, ready, done = lane
    n, k = y.size(1), x.size(1)
    blocks = (weights[:cut], weights[cut:])
    current = blocks[0].view(k, cut)
    decode(current, 0, cut, transpose=True)
    start, index = 0, 0
    while True:
        end = start + current.size(1)
        if end == n:
            return handle.try_mm(x, current, y[:, start:], transposed=True, alpha=alpha)
        index ^= 1
        block = blocks[index]
        remaining = n - end
        # Leave enough work for the last GEMM. A 128-column tail can
        # trigger a different reduction order and wastes most of a wave.
        if 0 < remaining - block.size(0) < 1024:
            remaining = max(1024, remaining - 1024)
        block = block[:remaining]
        following = block.view(k, block.size(0))
        # This event also waits for the last GEMM using the recycled panel.
        ready.record(main)
        side.wait_event(ready)
        try:
            with torch.cuda.stream(side):
                decode(following, end, end + following.size(1), transpose=True)
            if not handle.try_mm(x, current, y[:, start:end], transposed=True, alpha=alpha):
                return False
        finally:
            # Join even when cuBLAS rejects the panel or the decoder raises.
            done.record(side)
            main.wait_event(done)
        current, start = following, end


def _tile_shape(M, N, K, workspace_mb):
    """Fit both [n,K] FP16 weights and [m,n] FP32 results in the same budget."""
    if workspace_mb == 0:
        # Keep the original minimal-workspace mode (64 weight rows).
        return min(M, 256), min(N, 64)

    budget = workspace_mb << 20
    if budget < 2 * K + 4:
        raise ValueError(f"workspace_mb={workspace_mb} cannot fit one weight row and scalar for K={K}")

    # Prefer one GEMM per decoded slice. For tall inputs with short K, wider
    # N tiles reduce the number of dequantizations and repeated input reads.
    target_rows = min(M, 4096, max(128, 2 * K))
    cols = min(N, budget // (2 * K + 4 * target_rows))
    if cols < N:
        if cols < 128:
            # On small budgets shorten the M tile before taking very narrow slices.
            cols = min(N, 128, max(1, budget // (2 * K + 4 * min(M, 128))))
        else:
            # Power-of-two widths work well for common projection sizes on sm_75.
            cols = 1 << (cols.bit_length() - 1)
    rows = (budget // cols - 2 * K) // 4
    if 128 <= rows < M:
        rows = rows // 128 * 128
    return min(M, rows), cols


@torch.no_grad()
def chunked_linear(x16, xs, N, bias, out_dtype, workspace_mb, dequant_into, *,
                   direct_blas=False, can_transpose=False, alpha=1.0, fp8_panels=False):
    """Decode each weight slice once, then write the scaled, biased tiles directly to y."""
    M, K = x16.shape
    y = torch.empty(M, N, dtype=out_dtype, device=x16.device)
    if not M or not N:
        return y
    alpha = float(alpha)
    unit_alpha = (alpha == 1.0)
    # With no activation scale, bias or cast, y itself is the FP32 accumulator.
    # cuBLAS accepts a column slice with the original leading dimension.
    # For FP16 output, respect the process's precision policy. Never enable
    # reduced-precision split-K or change global cuBLAS flags inside a layer.
    direct_half = (unit_alpha and out_dtype == torch.float16 and M >= 512 and K <= 8192
                   and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
                   and not getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", True))
    # Large FP8 / 4-bit projections can write directly even under PyTorch's default
    # reduction policy. A private handle keeps the entire reduction in FP32 and
    # applies an optional FP32 scalar alpha before converting to FP16.
    handle = None
    transpose = False
    if (direct_blas and not direct_half and xs is None and bias is None
            and out_dtype == x16.dtype == torch.float16 and min(M, N, K) >= 512 and workspace_mb
            and x16.is_contiguous() and not x16.is_neg()
            and not torch.are_deterministic_algorithms_enabled()):
        from . import _blas
        handle = _blas.current_handle(x16.get_device())
    if xs is None and bias is None and (handle is not None or (unit_alpha and (out_dtype == torch.float32 or direct_half))):
        capacity = (workspace_mb << 20) // (2 * K) if workspace_mb else 64
        if capacity < 1:
            raise ValueError(f"workspace_mb={workspace_mb} cannot fit one weight row for K={K}")
        bn = min(N, capacity)
        if bn < N and bn >= 128:
            bn = bn // 128 * 128
        # Avoid a short final GEMM on wide Turing FFN reductions.
        if (handle is not None and M >= 1024 and K > 8192 and N % 1024 == 0
                and 1024 <= bn < N and _ext._is_turing(x16.get_device())):
            bn = bn // 1024 * 1024
        # Both strict FP16 output paths can consume the decoder's [K,n]
        # layout. Keep small matrices and other architectures in [n,K].
        eligible = (can_transpose and (handle is not None or direct_half)
                    and (M >= 2048 or (fp8_panels and M == 1536 and K == 4096 and N >= 4096))
                    and min(N, K) >= 2048 and bn >= 1024
                    and N % 128 == 0 and K % 64 == 0 and K <= 64 * 65535
                    and _ext._is_turing(x16.get_device()))
        panels = None
        if eligible and handle is not None:
            sms = torch.cuda.get_device_properties(x16.device).multi_processor_count
            panels = _panel_widths(M, N, K, bn, fp8_panels, sms)
        transpose = eligible and (M >= 4096 or panels is not None)
        lane = handle.decode_lane() if panels else None
        if lane is not None:
            bn = sum(panels)
        if transpose and lane is None and 2048 <= bn < N and K <= 8192:
            # E.g. a 11008-wide FFN uses 3712 + 3712 + 3584 columns.
            bn = _balanced_width(N, bn)
        weights = x16.new_empty((bn, K))
        scratch = None
        if lane is not None and _overlap_projection(
                handle, lane, x16, weights, y, dequant_into, alpha, panels[0]):
            return y
        # An unsupported panel can be retried using ordinary serial tiles.
    else:
        if not unit_alpha:
            xs = (torch.full((M,), alpha, device=x16.device, dtype=torch.float32)
                  if xs is None else xs * alpha)
        bm, bn = _tile_shape(M, N, K, workspace_mb)
        # Let the CUDA allocator reuse storage on the current stream, without a
        # process-global tensor that could be overwritten by another stream.
        buf = torch.empty(bn * (K + 2 * bm), dtype=torch.float16, device=x16.device)
        weights = buf[:bn * K].view(bn, K)
        scratch = buf[bn * K:].view(torch.float32)  # K is a multiple of 32
    for n0 in range(0, N, bn):
        n = min(N - n0, bn)
        w16 = weights if n == bn else weights[:n]
        if transpose:
            w16 = w16.view(K, n)
            dequant_into(w16, n0, n0 + n, transpose=True)
        else:
            dequant_into(w16, n0, n0 + n)
        if scratch is None:
            dst = y if n == N else y[:, n0:n0 + n]
            if handle is not None:
                if not handle.try_mm(x16, w16, dst, transposed=transpose, alpha=alpha):
                    # A zero-workspace algorithm need not exist for every
                    # strided tail. Free the tile before the ordinary retry.
                    del dst, y, w16, weights
                    return chunked_linear(x16, xs, N, bias, out_dtype, workspace_mb, dequant_into,
                                          alpha=alpha)
            elif direct_half:
                torch.mm(x16, w16 if transpose else w16.t(), out=dst)
            else:
                torch.mm(x16, w16.t(), out_dtype=torch.float32, out=dst)
            continue
        wt = w16.t()
        for m0 in range(0, M, bm):
            m = min(M - m0, bm)
            a = x16 if m == M else x16[m0:m0 + m]
            acc = scratch[:m * n].view(m, n)
            torch.mm(a, wt, out_dtype=torch.float32, out=acc)
            scales = xs if xs is None or m == M else xs[m0:m0 + m]
            _ext.epilogue_into(y if m == M else y[m0:m0 + m], acc, scales, bias, n0)
    return y


def portable_linear(x, n, bias, dtype, workspace_mb, decode):
    """FP32 PyTorch fallback. Tile both axes, leaving room for unpacking temporaries."""
    m, k = x.shape
    out = x.new_empty((m, n), dtype=dtype)
    if not m or not n:
        return out
    budget = (workspace_mb or 1) << 20
    cols = min(n, max(1, budget // max(1, 32 * k))) if workspace_mb else min(n, 64)
    rows = max(1, budget // (8 * (k + cols)))
    for j in range(0, n, cols):
        end = min(j + cols, n)
        weight = decode(j, end).float()
        b = None if bias is None else bias[j:end].float()
        for i in range(0, m, rows):
            out[i:i + rows, j:end] = torch.nn.functional.linear(
                x[i:i + rows].float(), weight, b)
        del weight
    return out


def _dx_tile_shape(M, N, K, workspace_mb, *, extra_acc=False):
    """Fit both [bn,K] FP16 decoded weights and [bm,K] FP32 dX accumulators in workspace_mb."""
    if workspace_mb == 0:
        return min(M, 256), min(N, 64)
    budget = workspace_mb << 20
    row_bytes = 8 * K if extra_acc else 4 * K
    if budget < 2 * K + row_bytes:
        raise ValueError(f"workspace_mb={workspace_mb} cannot fit one weight row and dX row for K={K}")
    # Keep all M rows of FP32 dX when possible while reserving room for wide N weight slices.
    max_acc = max(row_bytes, budget - min(2 * N * K, budget // 2))
    bm = min(M, max(1, max_acc // row_bytes))
    if 128 <= bm < M:
        bm = bm // 128 * 128
    bn = min(N, max(1, (budget - row_bytes * bm) // (2 * K)))
    if 128 <= bn < N:
        bn = bn // 128 * 128
    return bm, bn


@torch.no_grad()
def chunked_backward_dx(dy16, dys, K, out_dtype, workspace_mb, dequant_into, *,
                        direct_blas=False, alpha=1.0):
    """Compute dX = (dy16 * dys * alpha) @ W with bounded workspace and strict FP32 accumulation."""
    if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return chunked_backward_dx(dy16, dys, K, torch.float32, workspace_mb, dequant_into,
                                   direct_blas=direct_blas, alpha=alpha).to(out_dtype)
    if torch.is_autocast_enabled("cuda"):
        with torch.amp.autocast("cuda", enabled=False):
            return chunked_backward_dx(dy16, dys, K, out_dtype, workspace_mb, dequant_into,
                                       direct_blas=direct_blas, alpha=alpha)
    M, N = dy16.shape
    dx = torch.empty(M, K, dtype=out_dtype, device=dy16.device)
    if not M or not K:
        return dx
    if not N:
        return dx.zero_()
    alpha = float(alpha)
    unit_alpha = (alpha == 1.0)
    handle = None
    if (direct_blas and dy16.dtype == torch.float16
            and dy16.is_contiguous() and not dy16.is_neg()
            and not torch.are_deterministic_algorithms_enabled()):
        from . import _blas
        handle = _blas.current_handle(dy16.get_device())

    capacity = (workspace_mb << 20) // (2 * K) if workspace_mb else 64
    if capacity < 1:
        raise ValueError(f"workspace_mb={workspace_mb} cannot fit one weight row for K={K}")

    # Fast path 1: entire W [N, K] fits in one slice -> single NN GEMM directly to dx.
    if (N <= capacity and dys is None
            and ((out_dtype == torch.float16 and handle is not None)
                 or (out_dtype == torch.float32 and (unit_alpha or handle is not None)))):
        w16 = dy16.new_empty((N, K))
        dequant_into(w16, 0, N)
        if handle is not None:
            if handle.try_mm_dx(dy16, w16, dx, alpha=alpha, beta=0.0):
                return dx
            del w16
            return chunked_backward_dx(dy16, dys, K, out_dtype, workspace_mb, dequant_into,
                                       direct_blas=False, alpha=alpha)
        torch.mm(dy16, w16, out_dtype=torch.float32, out=dx)
        return dx

    # Fast path 2: FP32 dx itself is the accumulator across N slices (single pass over W).
    if out_dtype == torch.float32 and dys is None and handle is not None:
        bn = min(N, capacity)
        if bn < N and bn >= 128:
            bn = bn // 128 * 128
        weights = dy16.new_empty((bn, K))
        for n0 in range(0, N, bn):
            n = min(N - n0, bn)
            w16 = weights if n == bn else weights[:n]
            dequant_into(w16, n0, n0 + n)
            dy_slice = dy16 if n == N else dy16[:, n0:n0 + n]
            if not handle.try_mm_dx(dy_slice, w16, dx, alpha=alpha, beta=0.0 if n0 == 0 else 1.0):
                del weights, w16, dy_slice
                return chunked_backward_dx(dy16, dys, K, out_dtype, workspace_mb, dequant_into,
                                           direct_blas=False, alpha=alpha)
        return dx

    # General bounded path: [bn, K] FP16 weights + [bm, K] FP32 dX tile inside workspace_mb.
    bm, bn = _dx_tile_shape(M, N, K, workspace_mb, extra_acc=(handle is None))
    w_elems = (bn * K + 7) & ~7
    buf = torch.empty(w_elems + 2 * bm * K, dtype=torch.float16, device=dy16.device)
    weights = buf[:bn * K].view(bn, K)
    acc_buf = buf[w_elems:].view(torch.float32).view(bm, K)
    if dys is None:
        scales = None if unit_alpha else torch.full((M,), alpha, device=dy16.device, dtype=torch.float32)
    else:
        scales = dys if unit_alpha else dys * alpha

    for m0 in range(0, M, bm):
        m = min(M - m0, bm)
        acc = acc_buf if m == bm else acc_buf[:m]
        for n0 in range(0, N, bn):
            n = min(N - n0, bn)
            w16 = weights if n == bn else weights[:n]
            dequant_into(w16, n0, n0 + n)
            dy_tile = dy16[m0:m0 + m, n0:n0 + n]
            if handle is not None and handle.try_mm_dx(dy_tile, w16, acc, alpha=1.0,
                                                       beta=0.0 if n0 == 0 else 1.0):
                continue
            if n0 == 0:
                torch.mm(dy_tile, w16, out_dtype=torch.float32, out=acc)
            else:
                acc.add_(torch.mm(dy_tile, w16, out_dtype=torch.float32))
        row_s = scales if scales is None or m == M else scales[m0:m0 + m]
        _ext.epilogue_into(dx if m == M else dx[m0:m0 + m], acc, row_s, None, 0)
    return dx


@torch.no_grad()
def portable_backward_dx(dy, k, dtype, workspace_mb, decode):
    """FP32 PyTorch fallback for dX = dy @ W, tiling both M and N within workspace_mb."""
    if dy.is_cuda and torch.is_autocast_enabled("cuda"):
        with torch.amp.autocast("cuda", enabled=False):
            return portable_backward_dx(dy, k, dtype, workspace_mb, decode)
    m, n = dy.shape
    dx = dy.new_empty((m, k), dtype=dtype)
    if not m or not k:
        return dx
    if not n:
        return dx.zero_()
    budget = (workspace_mb or 1) << 20
    cols = min(n, max(1, budget // max(1, 32 * k))) if workspace_mb else min(n, 64)
    rows = max(1, budget // max(1, 8 * (k + cols)))
    for i in range(0, m, rows):
        i_end = min(i + rows, m)
        acc = torch.zeros((i_end - i, k), dtype=torch.float32, device=dy.device)
        for j in range(0, n, cols):
            j_end = min(j + cols, n)
            weight = decode(j, j_end).float()
            acc.addmm_(dy[i:i_end, j:j_end].float(), weight)
            del weight
        dx[i:i_end] = acc.to(dtype)
    return dx


class _FrozenLinearFn(torch.autograd.Function):
    """Autograd bridge for frozen quantized layers: computes dX = dY @ W with zero saved X."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                return layer.forward(x)
        with torch.no_grad():
            return layer.forward(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        with torch.no_grad():
            dx = ctx.layer._backward_dx(grad_output, ctx.x_shape, ctx.x_dtype)
        return dx, None


def frozen_linear_apply(x, layer):
    """Run layer forward under autograd so upstream gradients dX flow through frozen weights."""
    return _FrozenLinearFn.apply(x, layer)
