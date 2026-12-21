"""Bounded FP16 dequantization + FP32 cuBLAS accumulation for weight-only inference."""
import torch

from . import _ext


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
def chunked_linear(x16, xs, N, bias, out_dtype, workspace_mb, dequant_into):
    """Decode each weight slice once, then write the scaled, biased tiles directly to y."""
    M, K = x16.shape
    y = torch.empty(M, N, dtype=out_dtype, device=x16.device)
    if not M or not N:
        return y
    # With no activation scale, bias or cast, y itself is the FP32 accumulator.
    # cuBLAS accepts a column slice with the original leading dimension.
    if xs is None and bias is None and out_dtype == torch.float32:
        capacity = (workspace_mb << 20) // (2 * K) if workspace_mb else 64
        if capacity < 1:
            raise ValueError(f"workspace_mb={workspace_mb} cannot fit one weight row for K={K}")
        bn = min(N, capacity)
        if bn < N and bn >= 128:
            bn = bn // 128 * 128
        weights = x16.new_empty((bn, K))
        scratch = None
    else:
        bm, bn = _tile_shape(M, N, K, workspace_mb)
        # Let the CUDA allocator reuse storage on the current stream, without a
        # process-global tensor that could be overwritten by another stream.
        buf = torch.empty(bn * (K + 2 * bm), dtype=torch.float16, device=x16.device)
        weights = buf[:bn * K].view(bn, K)
        scratch = buf[bn * K:].view(torch.float32)  # K is a multiple of 32
    for n0 in range(0, N, bn):
        n = min(N - n0, bn)
        w16 = weights if n == bn else weights[:n]
        dequant_into(w16, n0, n0 + n)
        wt = w16.t()
        if scratch is None:
            torch.mm(x16, wt, out_dtype=torch.float32, out=y if n == N else y[:, n0:n0 + n])
            continue
        for m0 in range(0, M, bm):
            m = min(M - m0, bm)
            a = x16 if m == M else x16[m0:m0 + m]
            acc = scratch[:m * n].view(m, n)
            torch.mm(a, wt, out_dtype=torch.float32, out=acc)
            scales = xs if xs is None or m == M else xs[m0:m0 + m]
            _ext.epilogue_into(y if m == M else y[m0:m0 + m], acc, scales, bias, n0)
    return y
