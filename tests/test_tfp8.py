"""Numerical gates from the design doc (section 10.3 / 11). Run from the repo root: python -I tests/test_tfp8.py
(also pytest-compatible)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

import tfp8
from tfp8 import _ext
from tfp8.formats import E4M3FN, E5M2, decode, encode, lut
from tfp8.linear import FP8Linear
from tfp8.quantize import activation_to_fp16

CUDA = torch.cuda.is_available() and _ext.available()


def _same(a, b):
    """Bitwise-equal float tensors, treating NaN == NaN and keeping the sign of zero."""
    a, b = a.float(), b.float()
    both_nan = torch.isnan(a) & torch.isnan(b)
    eq = (a == b) & (torch.signbit(a) == torch.signbit(b))
    return bool((both_nan | eq).all())


def test_lut_all_256_codes_match_torch():
    for f in tfp8.FORMATS.values():
        if f.torch_dtype is None:
            continue
        codes = torch.arange(256, dtype=torch.uint8)
        ref = codes.view(f.torch_dtype).float()
        assert _same(decode(codes, f), ref), f.name
        assert _same(lut(f).float(), ref), f.name


def test_special_values():
    assert decode(torch.tensor([0x00, 0x80], dtype=torch.uint8), E4M3FN).tolist() == [0.0, -0.0]
    assert torch.signbit(decode(torch.tensor([0x80], dtype=torch.uint8), E4M3FN)).item()
    assert decode(torch.tensor([0x7E], dtype=torch.uint8), E4M3FN).item() == 448.0
    assert decode(torch.tensor([0x01], dtype=torch.uint8), E4M3FN).item() == 2.0 ** -9   # min subnormal
    assert math.isnan(decode(torch.tensor([0x7F], dtype=torch.uint8), E4M3FN).item())
    assert decode(torch.tensor([0x7B], dtype=torch.uint8), E5M2).item() == 57344.0
    assert decode(torch.tensor([0x7C], dtype=torch.uint8), E5M2).item() == math.inf
    assert decode(torch.tensor([0x01], dtype=torch.uint8), E5M2).item() == 2.0 ** -16


def test_encode_matches_torch_rne_and_saturates():
    torch.manual_seed(0)
    for f in (E4M3FN, E5M2):
        x = torch.cat([torch.randn(20000) * f.max_finite / 8, torch.randn(2000) * 2.0 ** -10])
        ref = x.to(f.torch_dtype).view(torch.uint8)
        assert torch.equal(encode(x, f), ref), f.name
        big = encode(torch.tensor([1e9, -1e9]), f)
        assert decode(big, f).tolist() == [f.max_finite, -f.max_finite]   # saturate, never inf


def test_all_format_rounding_boundaries():
    """Check both sides of every tie, including subnormals, carries and unsigned zero."""
    for f in tfp8.FORMATS.values():
        values = decode(torch.arange(128, dtype=torch.uint8), f)
        values = values[torch.isfinite(values)]
        assert values[-1] == f.max_finite
        lo = torch.arange(len(values) - 1, dtype=torch.uint8)
        pos = torch.cat((lo, lo + (lo & 1), lo + 1))
        neg = pos | 0x80
        if f.fnuz:
            neg[pos == 0] = 0
        expected = torch.cat((pos, neg))
        for dtype in (torch.float64, torch.float32):
            mid = ((values[1:] + values[:-1]) / 2).to(dtype)
            x = torch.cat((mid.nextafter(values[:-1].to(dtype)), mid, mid.nextafter(values[1:].to(dtype))))
            x = torch.cat((x, -x))
            assert torch.equal(encode(x, f), expected), (f.name, dtype)
            if CUDA:
                assert torch.equal(encode(x.cuda(), f).cpu(), expected), (f.name, dtype, "cuda")
        special = encode(torch.tensor([-0., math.inf, -math.inf, math.nan]), f)
        assert special[0] == (0 if f.fnuz else 128)
        assert decode(special[1:3], f).tolist() == [f.max_finite, -f.max_finite]
        assert f.is_nan(special[3])
        if CUDA:
            # Put max_finite at the end of each group to force unit scale.
            w = torch.full((x.numel() // 127 + 1, 128), f.max_finite, device="cuda")
            w[:, :127] = torch.nn.functional.pad(x.float(), (0, w.shape[0] * 127 - x.numel())).view(-1, 127)
            for g in (128, None):
                q, s, _ = tfp8.quantize_weight(w.reshape(1, -1), f, g)
                assert (s == 1).all()
                got = q.view(-1, 128)[:, :127].flatten()[:x.numel()]
                assert torch.equal(got.cpu(), expected), (f.name, g)


def test_activation_scaling_is_exact_power_of_two():
    x = (torch.randn(5, 256) * 1e3).bfloat16()
    x16, xs = activation_to_fp16(x)
    assert torch.all(torch.log2(xs) == torch.round(torch.log2(xs)))
    assert torch.equal((x16.float() * xs[:, None]), x.float())  # BF16 -> FP16 lossless here


def test_cpu_reference_path():
    lin = nn.Linear(256, 64)
    f = FP8Linear.from_linear(lin, group_size=128)
    x = torch.randn(3, 256)
    y = f(x)
    ref = x @ f.dequantized_weight().t() + lin.bias
    assert torch.allclose(y.float(), ref, atol=1e-2, rtol=1e-2)
    assert f.stats["torch"] == 1


def _check_kernel(M, N, K, G, out_dtype, backend, fmt="e4m3fn", bias=True):
    torch.manual_seed(M * 7 + N)
    lin = nn.Linear(K, N, bias=bias, device="cuda")
    f = FP8Linear.from_linear(lin, fmt=fmt, group_size=G, large_m_backend=backend)
    f.out_dtype = out_dtype
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    y = f(x).double()
    x16, xs = activation_to_fp16(x)
    ref = (x16.double() * xs.double()[:, None]) @ f.dequantized_weight().double().t()
    if bias:
        ref = ref + f.bias_f32.double()
    # Tolerance: FP32 accumulation error + one rounding of the output dtype.
    eps = 2.0 ** -11 if out_dtype == torch.float16 else 2.0 ** -8
    tol = eps * ref.abs() + 1e-4 * ref.abs().max() + 1e-6
    bad = ((y - ref).abs() > tol).sum().item()
    assert bad == 0, f"M={M} N={N} K={K} G={G} {out_dtype} {backend}: {bad} mismatches"


def test_kernel_switch_points_and_tails():
    if not CUDA:
        return
    for M in (1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 127, 128, 255, 256, 300):
        _check_kernel(M, 200, 512, None, torch.float16, "fused")   # N=200: tail tile
    for M in (256, 300):
        _check_kernel(M, 200, 512, None, torch.float16, "chunked")


def test_kernel_ragged_k_tail():
    """K only has to be a multiple of 32 for CUDA kernels (not of GEMV's 512 K-block).
    A tail block must not read past the end of a weight row."""
    if not CUDA:
        return
    for K in (528, 544, 1040, 1152, 1168, 1184):
        for M in (1, 2, 8, 16, 64):
            _check_kernel(M, 200, K, None, torch.float16, "fused")
    # Explicitly verify ragged K % 32 == 0 actually executes the CUDA GEMV/GEMM kernels (not torch).
    for K in (544, 1152):
        f = FP8Linear.from_linear(nn.Linear(K, 200, device="cuda"))
        f(torch.randn(1, K, device="cuda", dtype=torch.bfloat16))
        f(torch.randn(16, K, device="cuda", dtype=torch.bfloat16))
        assert f.stats["gemv"] == 1 and f.stats["gemm"] == 1, f.stats


def test_kernel_group_scales_formats_dtypes():
    if not CUDA:
        return
    for G in (None, 32, 128):
        for fmt in ("e4m3fn", "e5m2"):
            for od in (torch.float16, torch.bfloat16, torch.float32):
                for M in (1, 40):
                    _check_kernel(M, 128, 1024, G, od, "fused", fmt, bias=(G != 32))


def test_group_scale_applied_per_block():
    """Two K-groups with wildly different scales: a single global scale would be wrong."""
    if not CUDA:
        return
    K, N = 256, 64
    lin = nn.Linear(K, N, bias=False, device="cuda")
    with torch.no_grad():
        lin.weight[:, :128] *= 1000.0
    f = FP8Linear.from_linear(lin, group_size=128)
    f.out_dtype = torch.float16
    x = torch.randn(33, K, device="cuda") * 1e-3
    ref = x.double() @ f.dequantized_weight().double().t()
    y = f(x).double()
    assert ((y - ref).abs() / (ref.abs().max())).max() < 2e-3


def test_chunked_formats_dtypes_and_slices():
    """The chunked backend must honour the layer's fmt (it used to always decode e4m3fn), and its
    fused epilogue must handle multi-slice N (column windows), odd N (scalar path), every
    output dtype and with/without bias."""
    if not CUDA:
        return
    for fmt in ("e4m3fn", "e5m2"):
        for od in (torch.float16, torch.bfloat16, torch.float32):
            for G in (None, 128):
                _check_kernel(260, 192, 512, G, od, "chunked", fmt, bias=(G is None))
    for N, bias in ((200, True), (330, False), (77, True)):
        torch.manual_seed(N)
        lin = nn.Linear(1024, N, bias=bias, device="cuda")
        f = FP8Linear.from_linear(lin, large_m_backend="chunked")
        f.out_dtype = torch.float16
        f.workspace_mb = 0                  # 64-row slices -> several column windows + ragged last one
        x = torch.randn(300, 1024, device="cuda", dtype=torch.bfloat16)
        x16, xs = activation_to_fp16(x)
        ref = (x16.double() * xs.double()[:, None]) @ f.dequantized_weight().double().t()
        if bias:
            ref = ref + f.bias_f32.double()
        y = f(x).double()
        tol = 2.0 ** -11 * ref.abs() + 1e-4 * ref.abs().max() + 1e-6
        assert ((y - ref).abs() <= tol).all(), f"N={N} multi-slice chunked mismatch"
        assert f.stats["chunked"] == 1


def test_chunked_workspace_budget():
    from tfp8._chunked import _tile_shape

    for M in (1, 127, 4096, 16384, 1000000):
        for N in (1, 77, 128, 4096, 11008):
            for K in (32, 320, 4096, 32768):
                for mb in (1, 8, 32):
                    m, n = _tile_shape(M, N, K, mb)
                    assert 0 < m <= M and 0 < n <= N
                    assert 2 * n * K + 4 * m * n <= mb << 20, (M, N, K, mb)
    assert _tile_shape(1000000, 129, 512, 0) == (256, 64)


def test_chunked_direct_fp32_output():
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(82)
    x = torch.randn(327, 1024, device="cuda", dtype=torch.float16)
    lin = nn.Linear(1024, 537, bias=False, device="cuda", dtype=torch.float16)
    f = FP8Linear.from_linear(lin, group_size=64, out_dtype=torch.float32)
    ref = x.double() @ f.dequantized_weight().half().double().t()
    for mb, calls in ((0, 9), (1, 2), (32, 1)):
        f.workspace_mb = mb
        with patch.object(_ext, "epilogue_into", side_effect=AssertionError), \
                patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as deq:
            y = f(x)
        assert deq.call_count == calls and y.dtype == torch.float32
        torch.testing.assert_close(y.double(), ref, atol=2e-5, rtol=1e-5)


def test_chunked_reuses_scratch_across_both_tails():
    """The last row and column tiles both need their own activation scales and biases."""
    if not CUDA:
        return
    from unittest.mock import patch
    from tfp8._chunked import _tile_shape

    torch.manual_seed(79)
    M, N, K = 2049, 521, 256
    bm, bn = _tile_shape(M, N, K, 1)
    assert bm < M and bn < N and M % bm and N % bn
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    x[bm:] *= 16
    x16, xs = activation_to_fp16(x)
    lin = nn.Linear(K, N, device="cuda", dtype=torch.float16)
    f = FP8Linear.from_linear(lin, fmt="e4m3fnuz", group_size=32, workspace_mb=1)
    f.out_dtype = torch.float32
    mm = torch.mm
    seen = set()

    def trace(a, b, *, out_dtype, out):
        storage = out.untyped_storage()
        assert storage.data_ptr() == b.untyped_storage().data_ptr()
        assert storage.nbytes() <= 1 << 20
        assert out.dtype == out_dtype == torch.float32
        seen.add(storage.data_ptr())
        return mm(a, b, out_dtype=out_dtype, out=out)

    with patch("torch.mm", new=trace), patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as deq:
        y = f(x.reshape(3, -1, K)).reshape(M, N)
    assert len(seen) == 1 and deq.call_count == math.ceil(N / bn)
    ref = (x16.double() * xs.double()[:, None]) @ f.dequantized_weight().double().t()
    ref += f.bias_f32.double()
    torch.testing.assert_close(y.double(), ref, atol=2e-5, rtol=1e-5)


def test_gemm_pipeline_edges():
    """The double-buffered WMMA GEMM: single K step (no prefetch), two/three steps (stage
    ping-pong), a scale group ending on every step (G=32), M/N tails."""
    if not CUDA:
        return
    for K in (32, 64, 96, 160):
        for G in (None, 32):
            for M in (9, 64, 65, 130):
                _check_kernel(M, 72, K, G, torch.float16, "fused", bias=(G is None))


def test_gemm_folded_group_scales():
    """The fused GEMM folds ws[n,g] / max_g ws[n,:] into the decoded weight tile.
    Power-of-two scales (the quantizer's default): the fold is exact, so per-element error must
    stay at FP32-accumulation level even with groups 2^20 below the row max.
    Non-power-of-two scales (checkpoint mode): each folded weight is rounded once to fp16
    (rel 2^-12, the same weight precision the chunked dequant path has), so the bound is
    relative to the row's largest output."""
    if not CUDA:
        return
    from tfp8.formats import get_format
    torch.manual_seed(5)
    N, K, G = 96, 1024, 128
    for fmt in ("e4m3fn", "e5m2"):
        for pow2 in (True, False):
            codes = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda")
            v = codes.view(get_format(fmt).torch_dtype).float()
            codes[~torch.isfinite(v)] = 0x10            # no NaN/inf codes in this test
            ws = torch.exp2(torch.randint(-20, 1, (N, K // G), device="cuda").float()) * 1e-2
            if not pow2:
                ws = ws * (1 + torch.rand(N, K // G, device="cuda"))
            f = FP8Linear.from_fp8_checkpoint(codes, ws, bias=torch.randn(N, device="cuda"), fmt=fmt)
            f.out_dtype = torch.float32
            for M in (16, 100):
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                x16, xs = activation_to_fp16(x)
                ref = ((x16.double() * xs.double()[:, None]) @ f.dequantized_weight().double().t()
                       + f.bias_f32.double())
                d = (f(x).double() - ref).abs()
                err = (d / ref.abs().max()).max().item()
                # pow2: FP32 accumulation only (K=1024 -> ~1e-6); non-pow2: + fp16 weight rounding
                assert err < (1e-5 if pow2 else 5e-4), f"{fmt} pow2={pow2} M={M}: err/max {err}"
                assert f.stats["gemm"] >= 1


def test_prep_row_amax_is_block_wide():
    """The prep kernel's row scale must come from the max over the whole row, not one thread's
    slice: an outlier anywhere in the row must not overflow fp16."""
    if not CUDA:
        return
    x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
    x[0, 1] = 3e4       # thread 1's slice
    x[1, 4095] = -5e4   # last thread
    x[2, 300] = 1e5     # beyond fp16 range on its own
    x16, xs = _ext.prepare_activations(x)
    rx16, rxs = activation_to_fp16(x)
    assert torch.isfinite(x16).all()
    assert torch.equal(xs, rxs) and torch.equal(x16, rx16)


def test_gemv_pc_single_token():
    """Exact parity with the generic kernel, including ragged tiles and all E4M3FN codes."""
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(37)
    for n, k, bias in [(1, 32, False), (259, 544, True), (256, 4096, False), (1024, 1024, True)]:
        lin = nn.Linear(k, n, bias=bias, device="cuda", dtype=torch.float16)
        layer = FP8Linear.from_linear(lin, nan_check=False)
        generic = FP8Linear.from_linear(lin, nan_check=False)
        x = torch.randn(1, k, device="cuda", dtype=torch.float16)
        with patch.object(_ext, "_pc_gemv", return_value=False):
            generic(x)
        out = x.new_empty(1, n)
        expected = generic(x)
        assert layer.decode_into(x, out) is out
        assert torch.equal(out, expected)
        fresh = layer(x)
        assert fresh.shape == (1, n) and fresh.data_ptr() != layer(x).data_ptr()
        assert torch.equal(fresh, expected)
        assert torch.equal(layer(x.view(1, 1, k))[0], expected)
        assert torch.equal(layer(x.flatten()), expected[0])
        assert torch.equal(_ext.w8a16(x, layer.qweight, layer._lut_for(), layer.weight_scale,
                                      layer.bias_f32, x.dtype, k), expected)
        prep = layer._gemv_launch(x.dtype)
        assert prep._pc is not None
        with patch.object(prep, "_pc_fast", None), patch.object(_ext, "_empty_strided_cuda", None):
            assert torch.equal(layer(x), expected)
        # Stale prepared pointers after in-place storage changes must not survive.
        layer.qweight.set_(torch.zeros_like(layer.qweight))
        layer.weight_scale.set_(torch.ones_like(layer.weight_scale))
        if bias:
            layer.bias_f32.set_(torch.ones_like(layer.bias_f32))
        assert (layer.decode_into(x, out) == int(bias)).all()
        if n == 256:
            layer.qweight[:, -1] = torch.arange(256, dtype=torch.uint8, device=x.device)
            x.zero_()
            x[0, -1] = 1
            decoded = lut("e4m3fn", x.device)
            # The final addition of zero follows the generic kernel's signed-zero behavior.
            generic.load_state_dict(layer.state_dict())
            assert _same(layer(x), generic(x))
            assert _same(layer(x)[0], decoded + 0.)
            # NaN weights propagate even if the input is zero.
            x.zero_()
            assert torch.equal(torch.isnan(layer(x)[0]), torch.isnan(decoded))
            layer.qweight.fill_(1)
            x.fill_(2.**-24)
            assert (layer(x) == 2.**-21).all()


def test_decode_into_validation_and_fallback():
    for dev in (["cpu", "cuda"] if CUDA else ["cpu"]):
        lin = nn.Linear(128, 128, bias=False, device=dev, dtype=torch.float16)
        layer = FP8Linear.from_linear(lin, nan_check=True)
        x = torch.randn(1, 128, device=dev, dtype=torch.float16)
        out = torch.empty_like(x)
        for bad in (x, out.float(), out[:, :64], layer.qweight.view(torch.float16)[:2].view(1, 128),
                    torch.empty(1, 256, device=dev, dtype=x.dtype)[:, ::2]):
            try:
                layer.decode_into(x, bad)
            except ValueError:
                continue
            raise AssertionError("decode_into accepted invalid output")
        for _ in range(5):
            x.normal_()
            assert torch.equal(layer.decode_into(x, out), layer(x))
        for fmt, group in (("e5m2", None), ("e4m3fn", 32)):
            other = FP8Linear.from_linear(lin, fmt=fmt, group_size=group, nan_check=False)
            assert torch.equal(other.decode_into(x, out), other(x))
        misaligned = torch.randn(129, dtype=x.dtype, device=dev)[1:].view(1, 128)
        assert torch.equal(layer.decode_into(misaligned, out), layer(misaligned.contiguous()))


def test_gemv_prepared_launch_tracks_layer_state():
    """FP8Linear's cached GEMV launch (fixed argument block) must give the same bits as the
    general path, and must never keep stale pointers: replaced buffers, a CPU round trip,
    a changed out_dtype, load_state_dict and N-d inputs all have to stay correct."""
    if not CUDA:
        return
    torch.manual_seed(11)
    lin = nn.Linear(512, 200, device="cuda")
    f = FP8Linear.from_linear(lin, group_size=128)
    f.nan_check = False

    def general(x):
        return _ext.w8a16(x.reshape(-1, 512), f.qweight, f._lut_for(), f.weight_scale, f.bias_f32,
                          f.out_dtype, f.group_size, f.fmt)

    W = f.dequantized_weight().double()
    for xd in (torch.float16, torch.bfloat16, torch.float32):
        for M in (1, 3, 8):
            x = torch.randn(M, 512, device="cuda", dtype=xd)
            y = f(x)
            assert torch.equal(y, general(x)), (xd, M)
            # every GEMV input dtype against FP64 (fp32 input used to stage only half of x)
            ref = x.double() @ W.t() + f.bias_f32.double()
            assert ((y.double() - ref).abs() <= 2.0 ** -7 * ref.abs() + 1e-4 * ref.abs().max()).all(), (xd, M)
    assert len(f._gemv) == 3
    x = torch.randn(2, 3, 512, device="cuda", dtype=torch.bfloat16)        # N-d input, M=6
    assert torch.equal(f(x), general(x).reshape(2, 3, 200))
    x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    f.out_dtype = torch.float16                                           # new key
    assert f(x).dtype == torch.float16 and torch.equal(f(x), general(x))
    other = FP8Linear.from_linear(nn.Linear(512, 200, device="cuda"), group_size=128)
    f.qweight = other.qweight.clone()                                     # replaced buffer object
    f.weight_scale = other.weight_scale.clone()
    assert torch.equal(f(x), general(x))
    f.load_state_dict(other.state_dict())                                 # in-place copy_
    assert torch.equal(f(x), general(x))
    f.cpu()
    assert f(x.cpu()).device.type == "cpu"                                # torch path on CPU
    f.cuda()                                                              # all buffers replaced
    y = f(x)
    assert torch.equal(y, general(x)) and f.stats["gemv"] >= 12


def test_empty_and_noncontiguous():
    if not CUDA:
        return
    f = FP8Linear.from_linear(nn.Linear(512, 128, device="cuda"))
    assert f(torch.empty(0, 512, device="cuda")).shape == (0, 128)
    x = torch.randn(512, 20, device="cuda").t()       # non-contiguous view
    assert torch.allclose(f(x).float(), f(x.contiguous()).float())
    assert f(torch.randn(2, 3, 512, device="cuda")).shape == (2, 3, 128)


def test_planner_policy_and_tied_weights():
    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.q_proj, s.o_proj = nn.Linear(1024, 1024), nn.Linear(1024, 1024)
            s.gate_proj = nn.Linear(1024, 2048)
            s.input_layernorm = nn.LayerNorm(1024)
            s.lora_A = nn.Linear(1024, 8)
            s.router = nn.Linear(1024, 1024)

    class LM(nn.Module):
        def __init__(s):
            super().__init__()
            s.embed = nn.Embedding(100, 1024)
            s.layers = nn.ModuleList([Block()])
            s.lm_head = nn.Linear(1024, 100, bias=False)
            s.lm_head.weight = s.embed.weight

    m = tfp8.prepare_model(LM(), "llm", tfp8.FP8Config(profile="llm_safe"))
    owners = {d.name: d.owner for d in m._tfp8_plan}
    assert owners["layers.0.q_proj"] == "tfp8" and owners["layers.0.gate_proj"] == "tfp8"
    assert owners["layers.0.lora_A"] != "tfp8" and owners["layers.0.router"] != "tfp8"
    assert owners["lm_head"] != "tfp8"
    assert m.lm_head.weight is m.embed.weight            # tie preserved, no second copy
    assert isinstance(m.layers[0].q_proj, FP8Linear)
    # converting twice must not re-quantize (single precision_owner)
    again = tfp8.prepare_model(m, "llm", tfp8.FP8Config())
    assert {d.name: d.owner for d in again._tfp8_plan}["layers.0.q_proj"] == "tfp8"
    assert isinstance(again.layers[0].q_proj, FP8Linear)


def test_prepare_releases_source_layers_and_adopts_buffers():
    import weakref
    from unittest.mock import patch

    model = nn.ModuleDict({name: nn.Linear(128, 128) for name in ("q_proj", "k_proj", "v_proj")})
    refs = [weakref.ref(layer.weight) for layer in model.values()]
    outputs = []

    def trace(*args):
        if outputs:
            assert refs[len(outputs) - 1]() is None, "previous source weight still held"
        q, s, g = tfp8.quantize_weight(*args)
        outputs.append((q, s))
        return q, s, g

    with patch("tfp8.linear.quantize_weight", new=trace):
        tfp8.prepare_model(model, config=tfp8.FP8Config(min_features=128))
    assert len(outputs) == 3
    for layer, (q, s) in zip(model.values(), outputs):
        assert layer.qweight is q and layer.weight_scale is s
        assert not s.requires_grad and not layer.bias_f32.requires_grad


def test_checkpoint_compat_mode_keeps_codes():
    q = torch.randint(0, 256, (64, 128), dtype=torch.uint8)
    q[E4M3FN.is_nan(q.int())] = 0
    s = torch.rand(64) + 0.5
    f = FP8Linear.from_fp8_checkpoint(q.view(torch.float8_e4m3fn), s, fmt="e4m3fn")
    assert torch.equal(f.qweight, q) and torch.equal(f.weight_scale[:, 0], s)
    try:
        FP8Linear.from_fp8_checkpoint(q.view(torch.float8_e4m3fn), s, fmt="e5m2")
        raise AssertionError("format mismatch must be rejected")
    except ValueError:
        pass


def test_launch_slot_kinds_are_isolated():
    """Regression for the cached-argument-slot bug class (A1).

    The launcher caches its ctypes argument holders; the cache must be keyed by the full
    argument-kind signature, or a slot built for (tensor, int, float) gets reused for
    (tensor, float, int) and silently passes the wrong argument types to the kernel.
    Uses a fake cuLaunchKernel so it needs no real kernel binary.
    """
    if not CUDA:
        return
    import ctypes
    dev = torch.cuda.current_device()
    name = "__tfp8_slot_probe__"
    calls = []

    def fake_launch(*a):
        calls.append(a)
        return 0

    orig_drv = _ext._DRV
    fake = {"ctypes": ctypes, "launch": fake_launch, "stream": lambda d: 0, "slots": {}}
    _ext._DRV = fake
    _ext._LAUNCH[(dev, name)] = ctypes.c_void_p(0x1234)
    try:
        t = torch.empty(4, 4, dtype=torch.float16, device="cuda")
        _ext._launch(name, (1, 1, 1), (32, 1, 1), [t, 1, 2.5])
        _ext._launch(name, (1, 1, 1), (32, 1, 1), [t, 1.0, 2])     # different kinds, same count
        _ext._launch(name, (1, 1, 1), (32, 1, 1), [t, 7, 8.0])     # back to the first signature
        assert len(fake["slots"]) == 2, f"expected 2 distinct slots, got {len(fake['slots'])}"
        (k1, s1), (k2, s2) = list(fake["slots"].items())
        assert k1[2] == ("t", "i", "f") and k2[2] == ("t", "f", "i"), (k1, k2)
        assert [type(h) for h in s1[0]] == [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        assert [type(h) for h in s2[0]] == [ctypes.c_void_p, ctypes.c_float, ctypes.c_int]
        assert s1[0][0].value == t.data_ptr()
        assert s1[0][1].value == 7 and s1[0][2].value == 8.0   # slot reused and updated in place
        assert calls[0][9] is s1[1] and calls[1][9] is s2[1] and calls[2][9] is s1[1]
    finally:
        _ext._DRV = orig_drv
        _ext._LAUNCH.pop((dev, name), None)


def test_finite_check_extremes():
    from tfp8.linear import _all_finite

    for device in (("cpu", "cuda") if CUDA else ("cpu",)):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            t = torch.full((257, 513), torch.finfo(dtype).max, device=device, dtype=dtype)
            assert _all_finite(t) and _all_finite(t[:0])
            for v in (math.nan, -math.inf, math.inf):
                t[-1, -1] = v
                assert not _all_finite(t), (device, dtype, v)


def test_nan_fallback():
    if not CUDA:
        return
    f = FP8Linear.from_linear(nn.Linear(512, 128, device="cuda"))
    f.out_dtype = torch.float16
    f.weight_scale.fill_(1e30)                  # force fp16 overflow -> inf output
    f(torch.randn(4, 512, device="cuda"))
    assert f.fallback is not None and "non-finite" in f.fallback_reason


@torch.no_grad()
def test_e4m3_pair_decode_exhaustive():
    """All two-byte combinations, including neighboring NaNs, subnormals and signed zeros."""
    if not CUDA:
        return
    word = torch.arange(65536, device="cuda", dtype=torch.int32)
    pairs = torch.stack((word & 255, word >> 8), 1).byte().view(256, 512)
    scales = torch.ones(256, 4, dtype=torch.float32, device="cuda")
    out = torch.empty_like(pairs, dtype=torch.float16)
    _ext.dequant_into(out, pairs, lut(E4M3FN, "cuda"), scales, 128, "e4m3fn")
    assert _same(out, decode(pairs, E4M3FN))


@torch.no_grad()
def test_e4m3_chunked_scale_rounding():
    """Check FP32 scales and final FP16 rounding, including mixed groups in a warp."""
    if not CUDA:
        return
    s = torch.tensor([1., -1., 0., -0., 2.**-32, 2.**-20, 0.1, -0.333333,
                      255.875, 256., 1.e30, 1.e-30, math.inf, -math.inf, math.nan],
                     device="cuda", dtype=torch.float32)
    q = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(len(s), 3)
    decoded = q.view(torch.float8_e4m3fn).float()
    out = torch.empty_like(q, dtype=torch.float16)
    for group in (16, 96, 128, q.size(1)):
        scales = torch.stack([s.roll(i) for i in range(q.size(1) // group)], 1)
        _ext.dequant_into(out, q, lut(E4M3FN, "cuda"), scales, group)
        expected = (decoded * scales.repeat_interleave(group, 1)).half()
        assert _same(out, expected), group


@torch.no_grad()
def test_transposed_e4m3_decode():
    """Transpose while decoding without changing the half rounding or special values."""
    if not CUDA:
        return
    from unittest.mock import patch
    for n, k in ((384, 768), (1536, 768), (2560, 1152)):
        _check_transposed_decode(n, k)
        with patch.object(_ext, "_transpose_launcher", return_value=None):
            _check_transposed_decode(n, k)


def _check_transposed_decode(n, k):
    table = lut(E4M3FN, "cuda")
    q = torch.arange(n * k + 1, device="cuda", dtype=torch.int32).byte()[1:].view(n, k)
    q.add_(torch.arange(n, device="cuda", dtype=torch.int32).byte()[:, None])
    codes = q.view(torch.float8_e4m3fn).float()
    values = torch.tensor([1., -1., -0., 0., 0.1, -0.333333, 2.**-27, 1.e20,
                           2.**-32, -2.**-23, 1.5 * 2.**-15, 1. + 2.**-13, 255.875, 256.,
                           math.nan, math.inf, -math.inf], device="cuda")
    out = torch.empty(k, n, device="cuda", dtype=torch.float16)
    for group in (32, 96, 128, k):
        idx = torch.arange(n * (k // group), device="cuda").view(k // group, n)
        scale = values[idx % len(values)].t()
        _ext.dequant_into(out, q, table, scale, group, transpose=True)
        expected = (codes * scale.repeat_interleave(group, 1)).half()
        assert _same(out.t(), expected), group
    for width, group, fmt in ((n - 1, 32, "e4m3fn"), (n, 16, "e4m3fn"), (n, 128, "e5m2")):
        s = torch.ones(width, k // group, device="cuda")
        try:
            _ext.dequant_into(out.new_empty(k, width), q[:width], table, s, group, fmt, transpose=True)
        except ValueError:
            continue
        raise AssertionError((width, group, fmt))


@torch.no_grad()
def test_packed_transpose_scales_and_special_values():
    """Exercise the packed transpose on uniform, mixed-exact and arbitrary FP32 scales."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    table = lut(E4M3FN, "cuda")
    n, k = 1536, 4096
    codes = torch.arange(k, device="cuda", dtype=torch.int32).byte()
    offset = torch.arange(n, device="cuda", dtype=torch.int32).byte()
    q = codes[None] + offset[:, None]
    ref = q.view(torch.float8_e4m3fn).float()
    scales = torch.empty(n + 1, device="cuda")[1:].view(n, 1)
    storage = torch.full((n * k + 16,), 13., dtype=torch.half, device="cuda")
    out = storage[8:-8].view(k, n)
    values = [0., -0., 1., -2., 2.**-32, 2.**-26, 2.**-12, 255.875]
    for nums in ([1.], [-0.], [0.1], values, values + [1.e-22, -0.3, math.inf, -math.inf, math.nan]):
        scales[:, 0] = torch.tensor(nums, device="cuda")[offset.long() % len(nums)]
        expected = (ref * scales).half()
        _ext.dequant_into(out, q, table, scales, k, transpose=True)
        assert _same(out.t(), expected)
        with patch.object(_ext, "_transpose_launcher", return_value=None), patch.object(
                _ext, "_launch", wraps=_ext._launch) as launch:
            _ext.dequant_into(out, q, table, scales, k, transpose=True)
        assert launch.call_args.args[0] == "tfp8_dequant_packed_t"
        assert _same(out.t(), expected)
        assert (storage[:8] == 13).all() and (storage[-8:] == 13).all()


@torch.no_grad()
def test_balanced_projection_width():
    from tfp8._chunked import _balanced_width
    assert _balanced_width(11008, 4096) == 3712
    for cap in (2048, 2688, 4096):
        for n in range(cap + 128, 32769, 128):
            width = _balanced_width(n, cap)
            assert width % 128 == 0 and 1024 <= width <= cap
            assert math.ceil(n / width) == math.ceil(n / cap)


@torch.no_grad()
def test_transposed_projection_tiles_and_graph():
    """A 4 MiB workspace holds 1024 rows. The last tile has a different leading dimension."""
    if not CUDA:
        return
    from unittest.mock import patch
    from tfp8 import _blas
    torch.manual_seed(87)
    m, n, k = 4096, 2432, 2048
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    layer = FP8Linear.from_linear(nn.Linear(k, n, bias=False, device=x.device, dtype=x.dtype),
                                  group_size=128, large_m_backend="chunked", workspace_mb=4,
                                  nan_check=False)
    with patch.object(_ext, "_is_turing", return_value=False):
        ref = layer(x)
    handle = _blas.current_handle(x.get_device())
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as calls:
        got = layer(x)
    assert (got.float() - ref.float()).norm() < 0.0005 * ref.float().norm()
    if (handle is not None and _ext._is_turing(x.get_device())
            and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            and not torch.are_deterministic_algorithms_enabled()):
        assert [tuple(call.args[0].shape) for call in calls.call_args_list] == [
            (k, 1024), (k, 1024), (k, 384)]
        assert all(call.kwargs.get("transpose") for call in calls.call_args_list)
        with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as small_calls:
            layer(x[:2048])
        assert not any(call.kwargs.get("transpose") for call in small_calls.call_args_list)
        with patch.object(handle, "try_mm", return_value=False):
            retry = layer(x)
        assert (retry.float() - ref.float()).norm() < 0.0005 * ref.float().norm()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    layer.weight_scale[:, ::2].neg_()
    layer.qweight[::2].zero_()
    x.normal_()
    graph.replay()
    torch.testing.assert_close(out, layer(x), rtol=0, atol=0)
    assert not layer.stats["fallback"] and not layer.stats["torch"]


def test_fp8_panel_widths():
    from tfp8._chunked import _panel_widths
    for m, first in ((2048, 2048), (2560, 1536), (3072, 2048), (3584, 1024),
                     (4096, 1536), (6144, 1024)):
        assert _panel_widths(m, 4096, 4096, 4096, True, 68) == (first, 4096 - first)
    assert _panel_widths(1536, 4096, 4096, 4096, True, 68) == (1280, 2816)
    assert _panel_widths(1536, 4096, 4096, 4096, False, 68) is None
    for n in (8192, 11008, 12288, 14336, 16384):
        for m, first in ((1536, 1280), (2048, 2048), (2560, 1536), (3072, 2048), (3584, 1024)):
            assert _panel_widths(m, n, 4096, 4096, True, 68) == (first, 4096 - first)
            assert _panel_widths(m, n, 4096, 4096, True, 40) is None
        assert _panel_widths(2048, n, 4096, 3072, True, 68) is None
        assert _panel_widths(2048, n, 4096, 4096, False, 68) is None
    # The generic 4-bit policy, odd row counts and small workspaces are untouched.
    assert _panel_widths(3584, 4096, 4096, 4096, False, 68) is None
    assert _panel_widths(3585, 4096, 4096, 4096, True, 68) is None
    assert _panel_widths(4096, 4096, 8192, 1920, True, 68) is None
    for n, k in ((3072, 4096), (5120, 4096), (7168, 4096), (4096, 3072),
                 (4096, 5120), (4096, 6144), (4096, 8192)):
        capacity = min(n, (32 << 20) // (2 * k))
        widths = _panel_widths(4096, n, k, capacity, True, 68)
        assert sum(widths) <= capacity and all(w >= 1024 and w % 128 == 0 for w in widths)


@torch.no_grad()
def test_wide_fp8_panels_graph():
    """Reused buffers must not overwrite a panel whose GEMM is still running."""
    if (not CUDA or not _ext._is_turing(torch.cuda.current_device())
            or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 68):
        return
    from tfp8 import _blas
    from unittest.mock import patch
    h = _blas.current_handle(torch.cuda.current_device())
    if (h is None or torch.are_deterministic_algorithms_enabled()
            or not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
        return
    torch.manual_seed(176)
    x = torch.randn(2048, 4096, device="cuda", dtype=torch.half)
    layer = FP8Linear.from_linear(nn.Linear(4096, 11008, bias=False, device="cuda", dtype=x.dtype),
                                 group_size=128, nan_check=False, workspace_mb=32)
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as calls:
        layer(x)
    panels = [args.args[0] for args in calls.call_args_list]
    assert [w.size(1) for w in panels] == [2048, 2048, 2048, 2048, 1792, 1024]
    assert len({w.data_ptr() for w in panels}) == 2
    assert panels[0].untyped_storage().nbytes() == 32 << 20
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    x.normal_()
    layer.weight_scale[-1024:].neg_()
    layer.qweight[2048:3072].zero_()
    graph.replay()
    with patch.object(h, "decode_lane", return_value=None):
        reference = layer(x)
    torch.testing.assert_close(y, reference, rtol=0, atol=0)


@torch.no_grad()
def test_overlapped_projection_updates_and_retry():
    """Both panels see live inputs, share one allocation and rejoin the caller."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    from tfp8 import _blas
    handle = _blas.current_handle(torch.cuda.current_device())
    if (handle is None or torch.are_deterministic_algorithms_enabled()
            or not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
        return
    torch.manual_seed(96)
    n = 4096
    x = torch.randn(n, n, device="cuda", dtype=torch.float16)
    layer = FP8Linear.from_linear(nn.Linear(n, n, bias=False, device=x.device, dtype=x.dtype),
                                  group_size=128, nan_check=False, workspace_mb=32)
    with patch.object(handle, "decode_lane", return_value=None):
        ref = layer(x)
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as calls:
        actual = layer(x)
    left, right = [call.args[0] for call in calls.call_args_list]
    assert left.size(1) + right.size(1) == n
    assert left.data_ptr() + left.numel() * 2 == right.data_ptr()
    assert left.untyped_storage().nbytes() == 32 << 20
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for rows in (2048, 3072):
        with patch.object(handle, "decode_lane", return_value=None):
            serial = layer(x[:rows])
        with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as calls:
            split = layer(x[:rows])
        observed = [c.args[0].size(1) for c in calls.call_args_list]
        assert len(observed) == 2 and sum(observed) == n
        if torch.cuda.get_device_properties(x.device).multi_processor_count == 68:
            assert observed == [2048, 2048]
        torch.testing.assert_close(split, serial, rtol=0, atol=0)
    # A rejected panel must be re-decoded as a full matrix in the main stream.
    original = handle.try_mm
    def reject_panel(a, weight, dst, **kw):
        return dst.size(1) == n and original(a, weight, dst, **kw)
    with patch.object(handle, "try_mm", side_effect=reject_panel):
        torch.testing.assert_close(layer(x), ref, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    layer.weight_scale[::2].neg_()
    layer.qweight[-128:].zero_()
    x.normal_()
    graph.replay()
    with patch.object(handle, "decode_lane", return_value=None):
        expected = layer(x)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.no_grad()
def test_overlapped_projection_reuses_panels_and_tail():
    """Check buffer reuse and event ordering across a short final panel."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    from tfp8 import _blas
    handle = _blas.current_handle(torch.cuda.current_device())
    if (handle is None or torch.are_deterministic_algorithms_enabled()
            or not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
        return
    torch.manual_seed(97)
    m, n, k = 4096, 8320, 4096
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    layer = FP8Linear.from_linear(nn.Linear(k, n, bias=False, device=x.device, dtype=x.dtype),
                                  group_size=128, nan_check=False, workspace_mb=32)
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as calls:
        actual = layer(x)
    panels = [call.args[0] for call in calls.call_args_list]
    assert [p.size(1) for p in panels] == [1536, 2560, 1536, 1664, 1024]
    assert len({p.data_ptr() for p in panels}) == 2
    assert len({p.untyped_storage().data_ptr() for p in panels}) == 1
    with patch.object(handle, "decode_lane", return_value=None):
        expected = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    layer.qweight[-128:].zero_()
    layer.weight_scale[::3].neg_()
    x.normal_()
    graph.replay()
    with patch.object(handle, "decode_lane", return_value=None):
        expected = layer(x)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.no_grad()
def test_chunked_strict_half_projection():
    """A tail tile has a strided output. Partial reductions must not overflow FP16."""
    if not CUDA:
        return
    from unittest.mock import patch
    from tfp8 import _blas
    torch.manual_seed(66)
    m, n, k = 1024, 641, 1024
    lin = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
    layer = FP8Linear.from_linear(lin, group_size=128, nan_check=False,
                                  workspace_mb=1, large_m_backend="chunked")
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    policy = torch.backends.cuda.matmul
    flags = (policy.allow_fp16_reduced_precision_reduction, getattr(policy, "allow_fp16_accumulation", None))
    with patch.object(_blas, "current_handle", return_value=None):
        ref = layer(x)
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as deq:
        y = layer(x)
    assert (y.float() - ref.float()).norm() < 0.0005 * ref.float().norm()
    handle = _blas.current_handle(x.get_device())
    if handle is not None and not torch.are_deterministic_algorithms_enabled():
        assert [call.args[0].size(0) for call in deq.call_args_list] == [512, 129]
        if flags[0]:
            # Simulate a device with no zero-workspace algorithm for the tail.
            with patch.object(handle, "try_mm", side_effect=[True, False]) as attempt:
                retry = layer(x)
            assert attempt.call_count == 2
            torch.testing.assert_close(retry, ref, rtol=0, atol=0)
    assert (policy.allow_fp16_reduced_precision_reduction, getattr(policy, "allow_fp16_accumulation", None)) == flags
    layer.weight_scale.fill_(1)
    layer.qweight[:, :k//2].fill_(0x38)  # +1
    layer.qweight[:, k//2:].fill_(0xb8)  # -1
    x.fill_(256.)
    assert torch.equal(layer(x), torch.zeros_like(y))
    assert not (layer.stats["fallback"] or layer.stats["torch"])


@torch.no_grad()
def test_chunked_projection_stream_and_graph():
    if not CUDA:
        return
    torch.manual_seed(67)
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    lin = nn.Linear(1024, 1536, bias=False, device="cuda", dtype=x.dtype)
    layer = FP8Linear.from_linear(lin, workspace_mb=1, nan_check=False)
    layer(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    x.normal_()
    graph.replay()
    torch.testing.assert_close(out, layer(x), rtol=0, atol=0)


@torch.no_grad()
def test_gemv_two_token_reuse():
    """The pair kernel must match two independent dot products including NaNs."""
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(93)
    for k, n, g, bias in ((32, 1, 32, False), (544, 259, 544, True),
                          (640, 257, 128, False), (4096, 512, 128, True),
                          (544, 259, 32, True), (768, 129, 96, False),
                          (1152, 513, 64, True), (4096, 512, 256, False)):
        src = nn.Linear(k, n, bias=bias, device="cuda", dtype=torch.float16)
        layer = FP8Linear.from_linear(src, group_size=g, nan_check=False)
        layer.weight_scale[:, ::2].neg_()
        if n > 1:
            layer.qweight[0, -1] = 0x7f
            layer.qweight[1, 1] = 0xff
        x = torch.randn(2, k, device="cuda", dtype=torch.float16)
        args = (layer.qweight, layer._lut_for(), layer.weight_scale, layer.bias_f32, x.dtype, g)
        with patch.object(_ext, "_pc_gemv", return_value=False):
            ref = _ext.w8a16(x, *args)
        assert _same(layer(x), ref)
        assert _same(layer(x.view(1, 2, k))[0], ref)
        with patch.object(layer._gemv_launch(x.dtype), "_batch_fast", None):
            assert _same(layer(x), ref)
        assert _same(_ext.w8a16(x, *args), ref)
        assert _same(torch.cat([layer(x[:1]), layer(x[1:])]), ref)
        with patch.object(layer._gemv_launch(x.dtype), "_pc_fast", None):
            assert _same(layer.decode_into(x[:1], torch.empty_like(ref[:1])), ref[:1])
        if n > 1:
            assert torch.isnan(ref[:, :2]).all() and torch.isfinite(ref[:, 2:]).all()


@torch.no_grad()
def test_grouped_tensor_core_decode():
    """Compare both fixed G=128 variants to the generic TC16 path."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    torch.manual_seed(164)
    for n, k in ((1024, 1152), (1056, 2048), (4096, 4096), (1024, 8192)):
        layer = FP8Linear.from_linear(
            nn.Linear(k, n, bias=True, device="cuda", dtype=torch.float16),
            group_size=128, nan_check=False)
        x = torch.randn(16, k, device="cuda", dtype=torch.float16)
        layer.weight_scale[::3, 1::2].mul_(-2.)
        layer.weight_scale[::5, 0].mul_(2.**-21)
        layer.weight_scale[2].zero_()
        layer.qweight[0, -1] = 0xff
        args = (layer.qweight, layer._lut_for(), layer.weight_scale, layer.bias_f32, x.dtype, 128)
        for m in (4, 5, 8, 9, 16):
            with patch.object(_ext, "_grouped_tc", return_value=False):
                ref = _ext.w8a16(x[:m], *args)
            assert torch.isnan(ref[:, 0]).all() and torch.isfinite(ref[:, 1:]).all()
            assert _same(layer(x[:m]), ref), (m, n, k)
            assert _same(_ext.w8a16(x[:m], *args), ref), (m, n, k)
            prepared = layer._gemv_launch(x.dtype)
            if m <= 8 or k < 8192:
                assert m < len(prepared.fn_by_m)
                with patch.object(prepared, "_batch_fast", None), patch.object(
                        _ext, "w8a16", side_effect=AssertionError("prepared launch bypassed")):
                    assert _same(layer(x[:m]), ref)
            else:
                assert m >= len(prepared.fn_by_m)  # split K needs a partials buffer


@torch.no_grad()
def test_decode_into_batches():
    from unittest.mock import patch
    for dev in (["cpu", "cuda"] if CUDA else ["cpu"]):
        k = 1024 if dev == "cuda" else 128
        layer = FP8Linear.from_linear(nn.Linear(k, k, device=dev, dtype=torch.float16),
                                      group_size=64, nan_check=False)
        x = torch.randn(129, k, device=dev, dtype=torch.float16)
        storage = x.new_full((32*k+2,), 77)
        out = storage[1:-1].view(32, k)
        for m in (2, 3, 8, 9, 16, 17, 32):
            inp, dst = x[:m], out[:m]
            ref = layer(inp)
            version = dst._version
            assert layer.decode_into(inp, dst) is dst
            assert dst._version > version and torch.equal(ref, dst)
            assert storage[0] == 77 and storage[-1] == 77
            if dev == "cuda":
                launch = layer._gemv_launch(x.dtype)
                if launch is not None and m < len(launch.fn_by_m):
                    alternate = layer(-inp)
                    with patch.object(launch, "_batch_fast", None), patch.object(
                            layer, "forward", side_effect=AssertionError("unexpected fallback")):
                        assert torch.equal(layer.decode_into(-inp, dst), alternate)
        for inp, dst in ((x, x.clone()), (x[:2], out[:1]), (x[:2], x[:2]), (x[:0], out[:0]),
                         (x[0], out[:1]), (x[:2], out[:2].requires_grad_())):
            try:
                layer.decode_into(inp, dst)
            except ValueError:
                continue
            raise AssertionError("invalid batch or output accepted")
        layer.large_m, layer.large_m_backend = 9, "chunked"
        assert torch.equal(layer.decode_into(x[:17], out[:17]), layer(x[:17]))
        if dev == "cuda":
            assert layer.stats["chunked"] >= 2


@torch.no_grad()
def test_prepared_decode_pipeline_and_graph():
    """Keep split K, mixed groups, bias, alignment and explicit chunking intact."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    torch.manual_seed(167)
    for n, k, group, last in ((2048, 4096, 64, 64), (4096, 2048, 128, 128),
                              (4096, 2048, 2048, 128), (4096, 2048, 256, 128),
                              (2048, 4096, 512, 32), (2048, 8192, 128, 16)):
        layer = FP8Linear.from_linear(
            nn.Linear(k, n, bias=True, device="cuda", dtype=torch.half),
            group_size=group, nan_check=False)
        x = torch.randn(128, k, device="cuda", dtype=torch.half)
        launch = layer._gemv_launch(x.dtype)
        assert len(launch.fn_by_m) == last + 1
        args = (layer.qweight, layer._lut_for(), layer.weight_scale, layer.bias_f32, x.dtype, group)
        layer.weight_scale[::5, ::2].neg_()
        layer.qweight[3, -1] = 0xff
        dst = x.new_empty(128*n+1)[1:].view(128, n)
        for m in (17, 32, 33, 63, 64, 65, 97, 128):
            with patch.object(_ext, "_narrow_pc", return_value=False):
                expected = _ext.w8a16(x[:m], *args)
            assert _same(layer(x[:m].view(1, m, k))[0], expected)
            assert _same(layer.decode_into(x[:m], dst[:m]), expected)
            if m <= last:
                with patch.object(launch, "_batch_fast", None), patch.object(
                        _ext, "w8a16", side_effect=AssertionError("prepared launch bypassed")):
                    assert _same(layer.decode_into(x[:m], dst[:m]), expected)
        if last == 128:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    layer.decode_into(x, dst)
            torch.cuda.current_stream().wait_stream(stream)
            layer.qweight[3].zero_()
            layer.weight_scale[::2].neg_()
            x.normal_()
            graph.replay()
            assert _same(dst, _ext.w8a16(x, *args))
            layer.large_m, layer.large_m_backend = 64, "chunked"
            assert _same(layer.decode_into(x, dst), layer(x))
            assert layer.stats["chunked"] == 2


@torch.no_grad()
def test_prepared_decode_through_32_rows():
    """Check general groups, partial warps, split-K cutoffs and both launchers."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    torch.manual_seed(165)
    for n, k, group, last in ((1024, 1152, 32, 32), (1056, 1152, 96, 32),
                              (4096, 4096, 128, 128), (1056, 1152, 128, 32), (2048, 2048, 256, 32),
                              (1057, 2048, 2048, 32), (1024, 8192, 64, 8),
                              (2048, 8192, 128, 16), (4128, 8192, 64, 32)):
        layer = FP8Linear.from_linear(
            nn.Linear(k, n, bias=True, device="cuda", dtype=torch.float16),
            group_size=group, nan_check=False)
        layer.weight_scale[::3, ::2].neg_()
        layer.weight_scale[::7, 0].mul_(2.**-20)
        layer.weight_scale[2].zero_()
        layer.qweight[0, -1] = 0x7f
        layer.qweight[1, 1] = 0xff
        x = torch.randn(32, k, device="cuda", dtype=torch.float16)
        args = (layer.qweight, layer._lut_for(), layer.weight_scale, layer.bias_f32, x.dtype, group)
        prepared = layer._gemv_launch(x.dtype)
        assert len(prepared.fn_by_m) == last + 1
        for m in (3, 8, 9, 16, 17, 24, 31, 32):
            with patch.object(_ext, "_grouped_tc", return_value=False):
                ref = _ext.w8a16(x[:m], *args)
            assert torch.isnan(ref[:, :2]).all() and torch.isfinite(ref[:, 2:]).all()
            assert _same(_ext.w8a16(x[:m], *args), ref), (m, n, k, group)
            assert _same(layer(x[:m].view(1, m, k))[0], ref), (m, n, k, group)
            if m <= last:
                with patch.object(prepared, "_batch_fast", None), patch.object(
                        _ext, "w8a16", side_effect=AssertionError("prepared launch bypassed")):
                    assert _same(layer(x[:m]), ref)
        layer.large_m, layer.large_m_backend = 9, "chunked"
        layer(x[:17])
        assert layer.stats["chunked"] == 1


@torch.no_grad()
def test_gemv_short_batch_dispatch():
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(95)
    for n, g in ((123, 128), (259, 128), (512, 640)):
        src = nn.Linear(640, n, bias=True, device="cuda", dtype=torch.float16)
        layer = FP8Linear.from_linear(src, group_size=g, nan_check=False)
        x = torch.randn(8, 640, device="cuda", dtype=torch.float16)
        for m in range(2, 9):
            ref = _ext.w8a16(x[:m], layer.qweight, layer._lut_for(), layer.weight_scale,
                             layer.bias_f32, x.dtype, g)
            assert _same(layer(x[:m]), ref)
            with patch.object(layer._gemv_launch(x.dtype), "_batch_fast", None):
                assert _same(layer(x[:m]), ref)
            if m == 3 and g == 128 and n >= 256 and _ext._is_turing(x.get_device()):
                assert _same(ref, torch.cat([layer(row[None]) for row in x[:m]]))


@torch.no_grad()
def test_gemv_group128_single_token():
    """Keep the original dot order, apply each group scale, and handle a short final warp."""
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(51)
    for k, n in ((384, 5), (640, 257), (4096, 512)):
        src = nn.Linear(k, n, bias=True, device="cuda", dtype=torch.float16)
        layer = FP8Linear.from_linear(src, group_size=128, nan_check=False)
        ref = FP8Linear.from_linear(src, group_size=128, nan_check=False)
        x = torch.randn(1, k, device="cuda", dtype=torch.float16)
        layer.weight_scale[:, ::2].mul_(-2.)
        layer.qweight[0, -1] = 0x7f
        layer.qweight[1, 1] = 0xff
        ref.load_state_dict(layer.state_dict())
        with patch.object(_ext, "_pc_gemv", return_value=False):
            expected = ref(x)
        out = x.new_empty(1, n)
        assert layer.decode_into(x, out) is out and _same(out, expected)
        assert torch.isnan(out[0, :2]).all() and torch.isfinite(out[0, 2:]).all()
        prepared = layer._gemv_launch(x.dtype)
        assert prepared._pc_name == "tfp8_gemv_g128_f16"
        with patch.object(prepared, "_pc_fast", None):
            assert _same(layer(x), expected)
        assert _same(_ext.w8a16(x, layer.qweight, layer._lut_for(), layer.weight_scale,
                                layer.bias_f32, x.dtype, 128), expected)
        x.zero_()
        assert _same(layer(x), ref(x))


@torch.no_grad()
def test_warp64_full_tiles_and_graph():
    """Verify both warp layouts, group-scale broadcasting and unaligned input copies."""
    assert _ext._warp64_tile(256, 4096, 2048, 2048) == 128
    assert _ext._warp64_tile(512, 4096, 2048, 128) == 256
    assert not _ext._warp64_tile(513, 4096, 2048, 128)
    assert not _ext._warp64_tile(512, 4097, 2048, 128)
    assert not _ext._warp64_tile(512, 4096, 2080, 2080)
    assert not _ext._warp64_tile(512, 4096, 2048, 64)
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    torch.manual_seed(166)
    k = 2048
    for m, n in ((512, 2048), (512, 4096), (768, 4096)):
        x = torch.randn(m * k + 1, dtype=torch.float16, device="cuda")[1:].view(m, k)
        for g in (k, 128):
            layer = FP8Linear.from_linear(
                nn.Linear(k, n, bias=False, device=x.device, dtype=x.dtype),
                group_size=g, nan_check=False, large_m_backend="fused")
            layer.weight_scale[::3].neg_()
            layer.weight_scale[2].zero_()
            layer.weight_scale[3::8, ::2].mul_(2.**-18)
            layer.qweight[0, -1] = 0x7f
            layer.qweight[1, 0] = 0xff
            with patch.object(_ext, "_warp64_tile", return_value=0):
                ref = layer(x)
            assert torch.isnan(ref[:, :2]).all() and torch.isfinite(ref[:, 2:]).all()
            with patch.object(_ext, "_launch", wraps=_ext._launch) as launch:
                actual = layer(x)
            assert launch.call_args.args[0].startswith("tfp8_warp64_")
            assert _same(actual, ref), (m, n, g)
    x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    x.normal_()
    layer.qweight[:2].zero_()
    layer.weight_scale[:, 1::2].neg_()
    graph.replay()
    with patch.object(_ext, "_warp64_tile", return_value=0):
        assert _same(out, layer(x))


@torch.no_grad()
def test_grouped_warp64_register_tiles():
    """Variable scales use the same normalization and reduction as the general GEMM."""
    if not CUDA or not _ext._is_turing(torch.cuda.current_device()):
        return
    from unittest.mock import patch
    torch.manual_seed(168)
    n = k = 4096
    x = torch.randn(512, k, device="cuda", dtype=torch.half)
    src = nn.Linear(k, n, bias=False, device="cuda", dtype=x.dtype)
    for g in (32, 64, 128, 256):
        layer = FP8Linear.from_linear(src, group_size=g, nan_check=False, large_m_backend="fused")
        layer.weight_scale[::5, 1::2].mul_(-0.75)
        layer.weight_scale[1::7, ::3].mul_(2.**-24)
        layer.weight_scale[2].zero_()
        layer.qweight[0, -1] = 0xff
        for m in (256, 384, 512):
            with patch.object(_ext, "_warp64_tile", return_value=0):
                expected = layer(x[:m])
            with patch.object(_ext, "_launch", wraps=_ext._launch) as launch:
                actual = layer(x[:m])
            assert launch.call_args.args[0].startswith("tfp8_warp64_")
            assert _same(actual, expected), (m, g)
    assert not _ext._warp64_tile(512, n, k, 96)


@torch.no_grad()
def test_fp8_register_pipeline():
    """Check both tile sizes against decoded weights, including tails and signed scales."""
    assert not _ext._pipe_tile(128, 4097, 4096, 128)
    assert not _ext._pipe_tile(128, 4096, 4128, 4128)
    assert not _ext._pipe_tile(128, 4096, 4224, 96)
    assert not _ext._pipe_tile(256, 8192, 4096, 64)
    if not CUDA:
        return
    from unittest.mock import patch
    torch.manual_seed(52)
    n, k = 4096, 2048
    src = nn.Linear(k, n, bias=True, device="cuda", dtype=torch.float16)
    for g in (k, 128, 32, 64, 256):
        layer = FP8Linear.from_linear(src, group_size=g, nan_check=False, large_m_backend="fused")
        layer.weight_scale[::3].neg_()
        layer.weight_scale[1].zero_()
        if g != k:
            layer.weight_scale[:, 1::2].mul_(2.**-16)
            layer.weight_scale[2::4, -1].mul_(2.**18)
        decoded = layer.dequantized_weight().double()
        for m, tile in ((49, 64), (99, 128)):
            assert _ext._pipe_tile(m, n, k, g) == tile
            x = torch.randn(m * k + 1, dtype=torch.float16, device="cuda")[1:].view(m, k)
            with patch.object(_ext, "_is_turing", return_value=True):
                got = layer(x).double()
            expected = x.double() @ decoded.t() + layer.bias_f32.double()
            tol = 2.**-11 * expected.abs() + 1.e-4 * expected.abs().max() + 1.e-6
            assert ((got - expected).abs() <= tol).all(), (m, g)
        assert not layer.stats["fallback"] and not layer.stats["torch"]


def test_gpu_decode_all_256_codes():
    """GPU bit-arithmetic decode must match torch.float8_* on every single byte (0..255),
    including +-0, subnormals, +-inf and +-NaN (e4m3fn 0x7F/0xFF used to decode as +-480)."""
    if not CUDA:
        return
    for f in tfp8.FORMATS.values():
        codes = torch.arange(256, dtype=torch.uint8, device="cuda").reshape(16, 16)
        out = torch.empty(16, 16, dtype=torch.float16, device="cuda")
        s = torch.ones(16, 1, dtype=torch.float32, device="cuda")
        _ext.dequant_into(out, codes, lut(f, "cuda"), s, 16, f.name)
        ref = decode(codes, f).half() if f.torch_dtype is None else codes.view(f.torch_dtype).half()
        assert _same(out, ref), f"GPU 256-code decode mismatch for {f.name}"


def test_fused_quantize_weight_matches_reference():
    """Fused GPU quantize_weight must be bit-identical to the multi-pass PyTorch formula across
    formats, dtypes, group sizes, power-of-two/non-power-of-two scales, and all-zero groups."""
    if not CUDA:
        return
    from tfp8.quantize import pow2_ceil, quantize_weight

    def ref_quant(w, fmt, G, pow2):
        f = tfp8.get_format(fmt)
        N, K = w.shape
        Gg = K if G is None else G
        wg = w.float().reshape(N, K // Gg, Gg)
        amax = wg.abs().amax(-1)
        s = (amax / f.max_finite).clamp_min(torch.finfo(torch.float32).tiny)
        if pow2:
            s = pow2_ceil(s)
        s = torch.where(amax == 0, torch.ones_like(s), s)
        vals = (wg / s[..., None]).clamp(-f.max_finite, f.max_finite)
        q = vals.to(f.torch_dtype).view(torch.uint8) if f.torch_dtype is not None else encode(vals, f)
        return q.reshape(N, K).contiguous(), s.contiguous(), Gg

    torch.manual_seed(17)
    for fmt in tfp8.FORMATS:
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            for G in (None, 32, 64, 128, 256):
                for p2 in (True, False):
                    w = torch.randn(96, 512, device="cuda", dtype=dt)
                    w[0, :] = 0.0
                    q, s, gg = quantize_weight(w, fmt, G, p2)
                    qr, sr, ggr = ref_quant(w, fmt, G, p2)
                    assert gg == ggr and torch.equal(s, sr) and torch.equal(q, qr), (fmt, dt, G, p2)


def test_quantize_partial_warps_and_special_groups():
    if not CUDA:
        return
    torch.manual_seed(81)
    for g in (32, 64, 128, 256, 768):
        w = torch.randn(19, g, dtype=torch.float16, device="cuda")
        w[0, -1] = float("nan")
        w[2, 0] = float("inf")
        w[3].zero_()
        w[-1].mul_(32)
        # A one-element offset forces the scalar block implementation.
        unaligned = w.new_empty(w.numel() + 1)[1:].view_as(w).copy_(w)
        for p2 in (True, False):
            q, s, _ = tfp8.quantize_weight(w, group_size=g, pow2_scale=p2)
            qr, sr, _ = tfp8.quantize_weight(unaligned, group_size=g, pow2_scale=p2)
            assert _same(s, sr) and torch.equal(q, qr), (g, p2)


def test_dequantize_f32_codes_and_fallbacks():
    if not CUDA:
        return
    from unittest.mock import patch
    q = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(5, 3)
    for fmt in tfp8.FORMATS:
        values = lut(fmt, q.device)[q.long()].float()
        for g in (4, 12, 128, 768):
            s = torch.linspace(-1, 1, q.numel() // g, device="cuda").view(len(q), -1)
            with patch.object(_ext, "dequantize_f32_cuda", wraps=_ext.dequantize_f32_cuda) as fast:
                out = tfp8.dequantize_weight(q, s, fmt, g)
                assert fast.call_count == 1
            assert _same(out, values * s.repeat_interleave(g, dim=1)), (fmt, g)
    q = q[:, :12].contiguous().clamp_max(120)
    for codes in (q, q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q), q.t().contiguous().t()):
        for g in (3, 4):
            s = torch.ones(len(q), 12 // g, device="cuda")
            ref = lut("e4m3fn", q.device)[q.long()].float()
            assert _same(tfp8.dequantize_weight(codes, s, "e4m3fn", g), ref)
            tfp8.dequantize_weight(codes, s.requires_grad_(), "e4m3fn", g).sum().backward()
            assert torch.equal(s.grad, ref.view(len(q), -1, g).sum(-1))


def test_gemm_128_tile_and_fp16_passthrough():
    """Exercise the 128x128x32 PTX MMA tile (M > 128, grid >= 48) with ragged M/N tails,
    per-channel & grouped scales, all output dtypes, and native FP16 zero-copy activation
    passthrough on both fused and multi-slice chunked paths."""
    if not CUDA:
        return
    torch.manual_seed(23)
    M, N, K = 400, 1550, 512  # ((400+127)//128)*((1550+127)//128) = 4*13 = 52 >= 48 -> 128x128 tile
    for G in (None, 128):
        for od in (torch.float16, torch.bfloat16, torch.float32):
            lin = nn.Linear(K, N, bias=(G is None), device="cuda", dtype=torch.float16)
            f = FP8Linear.from_linear(lin, fmt="e4m3fn", group_size=G, large_m_backend="fused")
            f.out_dtype = od
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            y = f(x).double()
            ref = x.double() @ f.dequantized_weight().double().t()
            if f.bias_f32 is not None:
                ref = ref + f.bias_f32.double()
            eps = 2.0 ** -11 if od == torch.float16 else (2.0 ** -8 if od == torch.bfloat16 else 1e-4)
            tol = eps * ref.abs() + 1e-4 * ref.abs().max() + 1e-6
            assert ((y - ref).abs() <= tol).all(), f"128x128 mismatch G={G} od={od}"
            assert f.stats["gemm"] == 1
    # Multi-slice chunked direct_f16 (FP16 in, FP16 out, no bias)
    lin = nn.Linear(512, 330, bias=False, device="cuda", dtype=torch.float16)
    f = FP8Linear.from_linear(lin, large_m_backend="chunked")
    f.out_dtype = torch.float16
    f.workspace_mb = 0
    x = torch.randn(280, 512, device="cuda", dtype=torch.float16)
    y = f(x).double()
    ref = x.double() @ f.dequantized_weight().double().t()
    tol = 2.0 ** -11 * ref.abs() + 1e-4 * ref.abs().max() + 1e-6
    assert ((y - ref).abs() <= tol).all() and f.stats["chunked"] == 1


def test_prep_m0_and_shape_validation():
    """M=0 activation prep must not touch OOB memory, and mismatched last dim must raise."""
    if CUDA:
        x0 = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16)
        x16, xs = _ext.prepare_activations(x0)
        assert x16.shape == (0, 256) and xs.shape == (0,)
        # Verify vectorized fp32/bf16 prep matches activation_to_fp16 bit-for-bit
        for dt in (torch.bfloat16, torch.float32):
            x = torch.randn(7, 512, device="cuda", dtype=dt)
            a16, axs = _ext.prepare_activations(x)
            r16, rxs = activation_to_fp16(x)
            assert torch.equal(axs, rxs) and torch.equal(a16, r16), dt
    f = FP8Linear(64, 32)
    for bad in (torch.randn(4, 32), torch.tensor(1.0)):
        try:
            f(bad)
            raise AssertionError("expected ValueError on bad input shape")
        except ValueError:
            pass


def test_benchlab_id_and_store():
    """Deduplicated imported record IDs (-1, -2) must pass benchlab's route validation, and
    store/runner must reject path traversal and clean up temp files on failure."""
    import tempfile
    from benchlab import runner, server, store
    assert server._ID_RE.match("nvidia-geforce-rtx-2080-ti/20261108T182000")
    assert server._ID_RE.match("nvidia-geforce-rtx-2080-ti/20261108T182000-1")
    assert server._ID_RE.match("nvidia-geforce-rtx-2080-ti/20261108T182000-12")
    assert not server._ID_RE.match("../escape/20261108T182000")
    cmp = store.compare([
        {"id": "a/20261108T000000", "metrics": {"decode_gelem_s": 100.0}},
        {"id": "b/20261108T000000", "metrics": {"decode_gelem_s": 150.0}},
    ])
    assert cmp["baseline"] == "a/20261108T000000"
    assert abs(cmp["rows"][0]["cells"][1]["ratio"] - 1.5) < 1e-9
    with tempfile.TemporaryDirectory() as td:
        for bad_id in ("../escape/20261108T000000", "a/../../evil", "C:/Windows/win", "onlyone"):
            for fn in (lambda b=bad_id: store.save({"id": b, "metrics": {}}, td),
                       lambda b=bad_id: store.delete(b, td)):
                try:
                    fn()
                    raise AssertionError(f"expected ValueError for bad id {bad_id!r}")
                except ValueError:
                    pass
        # Verify runner cleans up benchlab_*.json temp file even when subprocess exits non-zero.
        before = set(f for f in os.listdir(tempfile.gettempdir()) if f.startswith("benchlab_"))
        fake_repo = os.path.join(td, "repo")
        os.makedirs(os.path.join(fake_repo, "tests"), exist_ok=True)
        with open(os.path.join(fake_repo, "tests", "bench_transcode.py"), "w", encoding="utf-8") as fh:
            fh.write("import sys; sys.exit(2)\n")
        job = runner.Job(root=td, repo=fake_repo)
        job._run()
        assert job.status == "failed"
        after = set(f for f in os.listdir(tempfile.gettempdir()) if f.startswith("benchlab_"))
        assert after <= before, f"leaked temp files: {after - before}"


def test_fp8linear_dtype_casts_preserve_fp32_scales():
    """model.half() / .bfloat16() / .double() / .to(dtype=...) must never cast weight_scale or
    bias_f32 away from float32 (or round tiny scales to 0 through fp16)."""
    f = FP8Linear(64, 32, bias=True, device="cpu")
    tiny_scale = 2.0 ** -40  # exact in fp32, underflows to 0.0 if cast through fp16
    f.weight_scale.fill_(tiny_scale)
    f.bias_f32.fill_(0.25)
    f.half()
    assert f.qweight.dtype == torch.uint8
    assert f.weight_scale.dtype == torch.float32 and f.weight_scale[0, 0].item() == tiny_scale
    assert f.bias_f32.dtype == torch.float32 and f.bias_f32[0].item() == 0.25
    f.bfloat16()
    assert f.weight_scale.dtype == torch.float32 and f.bias_f32.dtype == torch.float32
    f.double()
    assert f.weight_scale.dtype == torch.float32 and f.bias_f32.dtype == torch.float32
    if not CUDA:
        return
    lin = nn.Linear(256, 64, device="cuda", dtype=torch.bfloat16)
    g = FP8Linear.from_linear(lin, group_size=128)
    g.out_dtype = torch.float16
    s_orig = g.weight_scale.clone()
    g.half()
    assert g.weight_scale.dtype == torch.float32 and torch.equal(g.weight_scale, s_orig)
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    y = g(x).double()
    ref = x.double() @ g.dequantized_weight().double().t() + g.bias_f32.double()
    assert ((y - ref).abs() <= 2.0 ** -10 * ref.abs() + 1e-3).all()
    # Combined device+dtype move from CPU -> CUDA must move buffers without casting scales
    g_cpu = g.cpu()
    g_gpu = g_cpu.to(device="cuda", dtype=torch.float16)
    assert g_gpu.qweight.is_cuda and g_gpu.weight_scale.dtype == torch.float32
    assert torch.equal(g_gpu(x), y.half())
    # Fallback _CastLinear must also stay fp32 across model.half()
    g_gpu._back_off("test")
    g_gpu.half()
    assert g_gpu.fallback.lin.weight.dtype == torch.float32
    assert torch.isfinite(g_gpu(x)).all()


def test_device_mismatch_misaligned_and_storage_swap():
    """CPU FP8Linear + CUDA input must raise RuntimeError (never pass host pointers to GPU);
    misaligned contiguous slices, non-contiguous prep, and in-place storage swaps must stay safe."""
    if not CUDA:
        return
    f_cpu = FP8Linear(512, 128, device="cpu")
    try:
        f_cpu(torch.randn(16, 512, device="cuda"))
        raise AssertionError("CPU layer with CUDA input must raise RuntimeError")
    except RuntimeError:
        pass

    torch.manual_seed(31)
    f = FP8Linear.from_linear(nn.Linear(512, 128, device="cuda"))
    f.nan_check = False
    f.out_dtype = torch.float16
    # Contiguous yet 2-byte misaligned slice (non-zero storage_offset)
    buf = torch.randn(16 * 512 + 3, device="cuda", dtype=torch.float16)
    x_mis1 = buf[1:1 + 512].view(1, 512)
    x_mis16 = buf[1:1 + 16 * 512].view(16, 512)
    assert x_mis1.is_contiguous() and (x_mis1.data_ptr() % 16) != 0
    assert torch.equal(f(x_mis1), f(x_mis1.clone()))
    assert torch.equal(f(x_mis16), f(x_mis16.clone()))

    # Non-contiguous input to _ext.prepare_activations
    x_nc = torch.randn(512, 12, device="cuda", dtype=torch.bfloat16).t()
    assert not x_nc.is_contiguous()
    a16, axs = _ext.prepare_activations(x_nc)
    r16, rxs = activation_to_fp16(x_nc)
    assert torch.equal(axs, rxs) and torch.equal(a16, r16)

    # In-place storage swap (.set_()) must invalidate GemvLaunch cached data_ptr
    x1 = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    y_old = f(x1).clone()
    other = FP8Linear.from_linear(nn.Linear(512, 128, device="cuda"))
    f.qweight.set_(other.qweight)
    f.weight_scale.set_(other.weight_scale)
    f.bias_f32.set_(other.bias_f32)
    y_new = f(x1)
    y_exp = other(x1)
    assert not torch.equal(y_old, y_new)
    assert torch.equal(y_new, y_exp)


def test_checkpoint_config_and_ext_validation():
    """Reject bad dtypes/shapes in from_fp8_checkpoint, invalid FP8Config/FP8Linear args, and
    invalid K/G in direct _ext calls instead of silently truncating or corrupting memory."""
    for bad_q in (torch.randn(32, 64), torch.randint(-10, 10, (32, 64), dtype=torch.int8),
                  torch.zeros(64, dtype=torch.uint8)):
        try:
            FP8Linear.from_fp8_checkpoint(bad_q, torch.ones(32))
            raise AssertionError(f"expected ValueError for {bad_q.dtype} {bad_q.shape}")
        except ValueError:
            pass
    # Non-divisible scale groups and bad bias shape
    for ws, b in ((torch.ones(32, 3), None), (torch.ones(32, 1), torch.zeros(16))):
        try:
            FP8Linear.from_fp8_checkpoint(torch.zeros(32, 64, dtype=torch.uint8), ws, bias=b)
            raise AssertionError("expected ValueError for incompatible scale/bias")
        except ValueError:
            pass
    for kw in (dict(group_size=0), dict(group_size=-32), dict(group_size=48)):
        try:
            FP8Linear(64, 32, **kw)
            raise AssertionError(f"expected ValueError for {kw}")
        except ValueError:
            pass
    for kw in (dict(fmt="e4m3"), dict(fallback="fp8"), dict(weight_group=0),
               dict(large_m=-1), dict(workspace_mb=-1), dict(min_features=0)):
        try:
            tfp8.FP8Config(**kw)
            raise AssertionError(f"expected ValueError for FP8Config({kw})")
        except ValueError:
            pass
    if CUDA:
        q = torch.zeros(32, 64, dtype=torch.uint8, device="cuda")
        s = torch.ones(32, 4, dtype=torch.float32, device="cuda")
        x = torch.randn(16, 64, dtype=torch.float16, device="cuda")
        try:
            _ext.w8a16(x, q, lut("e4m3fn", "cuda"), s, None, torch.float16, 16)
            raise AssertionError("G=16 must be rejected by w8a16")
        except ValueError:
            pass


def test_planner_ancestor_never_and_validation():
    """Precision-sensitive ancestor names (time_embed.linear_1, norm1.linear, final_layer.linear,
    lora_A.proj, router.fc1) must never be quantized; bad domains must raise ValueError."""
    class MiniDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_embed = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 256))
            self.norm1 = nn.Module()
            self.norm1.linear = nn.Linear(256, 512)
            self.final_layer = nn.Module()
            self.final_layer.linear = nn.Linear(256, 512)
            self.lora_A = nn.Module()
            self.lora_A.proj = nn.Linear(256, 512)
            self.router = nn.Module()
            self.router.fc1 = nn.Linear(256, 512)
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(256, 768)
            self.attn.odd_proj = nn.Linear(288, 288)  # 288 % 32 == 0, 288 % 128 != 0

    m = MiniDiT()
    cfg = tfp8.FP8Config(profile="image_safe", weight_group=128)
    owners = {d.name: d.owner for d in tfp8.plan(m, "image", cfg)}
    for keep in ("time_embed.0", "time_embed.2", "norm1.linear", "final_layer.linear",
                 "lora_A.proj", "router.fc1", "attn.odd_proj"):
        assert owners[keep] != "tfp8", f"{keep} must not be quantized, got {owners[keep]}"
    assert owners["attn.qkv"] == "tfp8"
    # prepare_model must succeed cleanly without crashing on attn.odd_proj
    tfp8.prepare_model(m, "image", cfg)
    assert isinstance(m.attn.qkv, FP8Linear) and isinstance(m.attn.odd_proj, nn.Linear)
    try:
        tfp8.plan(m, "vision", cfg)
        raise AssertionError("invalid domain must raise ValueError")
    except ValueError:
        pass


def test_quantize_nan_and_negative_checkpoint_scales():
    """CUDA quantize_weight must propagate NaN to scale/codes just like CPU reference, and
    grouped GEMM must handle negative checkpoint scales accurately."""
    if not CUDA:
        return
    from tfp8.quantize import quantize_weight
    for G in (128, None):
        w = torch.randn(4, 256, dtype=torch.float32)
        w[1, 37] = float("nan")
        qc, sc, _ = quantize_weight(w, "e4m3fn", G, True)
        qg, sg, _ = quantize_weight(w.cuda(), "e4m3fn", G, True)
        assert torch.isnan(sc[1, 0]) and torch.isnan(sg[1, 0]), f"G={G}: NaN scale lost"
        assert torch.equal(sc[0], sg[0].cpu()) and torch.equal(qc[0], qg[0].cpu())
        assert bool(E4M3FN.is_nan(qg[1, :128].cpu().int()).all()), f"G={G}: group codes must be NaN"
    # Grouped GEMM with mixed-sign checkpoint scales
    torch.manual_seed(41)
    N, K, G = 64, 256, 128
    codes = torch.randint(0, 120, (N, K), dtype=torch.uint8, device="cuda")
    ws = torch.tensor([[-0.25, 0.5], [0.5, -0.125]], device="cuda").repeat(N // 2, 1)
    f = FP8Linear.from_fp8_checkpoint(codes, ws, fmt="e4m3fn")
    f.out_dtype = torch.float32
    x = torch.randn(32, K, device="cuda", dtype=torch.float16)
    ref = x.double() @ f.dequantized_weight().double().t()
    y = f(x).double()
    assert ((y - ref).abs() / ref.abs().max()).max() < 1e-4


def test_coalesced_tc_online_tbf16_extremes():
    """Coalesced compact-FP8 TC kernels (M = 3..32) must handle mixed extreme outlier (1e5),
    tiny (1e-18), zero, and normal rows in the same batch via inline Online-TBF16 without
    overflow or underflow, across ragged K, N tails, grouped scales, and GemvLaunch parity."""
    if not CUDA:
        return
    torch.manual_seed(51)
    N, K = 300, 1056  # N >= 256 exercises tc16 in GemvLaunch + N tail; K % 32 == 0, K % 128 != 0
    for fmt in ("e4m3fn", "e5m2"):
        for G in (None, 32):
            lin = nn.Linear(K, N, bias=True, device="cuda")
            with torch.no_grad():
                lin.weight.mul_(1e-4)  # keep y finite even when row 0 has 1e5 outliers
            f = FP8Linear.from_linear(lin, fmt=fmt, group_size=G, large_m_backend="fused")
            f.out_dtype = torch.float32
            f.nan_check = False
            W = f.dequantized_weight().double()
            b = f.bias_f32.double()
            for xd in (torch.bfloat16, torch.float32):
                for M in (4, 8, 12, 20, 32):
                    x = torch.randn(M, K, device="cuda", dtype=xd)
                    x[0] = x[0] * 1e5
                    x[1] = x[1] * 1e-18
                    x[2].zero_()
                    y = f(x).double()
                    assert torch.isfinite(y).all(), (fmt, G, xd, M)
                    ref = x.double() @ W.t() + b
                    # Check each row relative to its own scale (row 1 is ~1e-22, row 0 is ~1e2)
                    row_scale = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
                    err = ((y - ref).abs() / row_scale).max().item()
                    assert err < 2e-3, f"Online-TBF16 mismatch {fmt} G={G} {xd} M={M}: err={err}"
            # GemvLaunch (M=4, 8 with N>=256 -> tc16) must match w8a16 bit-for-bit
            for xd in (torch.float16, torch.bfloat16, torch.float32):
                for M in (4, 8):
                    x = torch.randn(M, K, device="cuda", dtype=xd)
                    y_fast = f(x)
                    y_gen = _ext.w8a16(x, f.qweight, f._lut_for(), f.weight_scale, f.bias_f32,
                                       f.out_dtype, f.group_size, f.fmt)
                    assert torch.equal(y_fast, y_gen), (fmt, G, xd, M)


def test_split_k_and_tc32_wide_k_paths():
    """Verify Split-K paths (tc16_sk, tc32_sk, gemm64_sk), multi-gy tc32 (M=33..64 FP16),
    ragged K with Split-K, and zero-fill safety when split_k exceeds the K tile count."""
    if not CUDA:
        return
    torch.manual_seed(61)
    # 1. Production Split-K and multi-gy tc32 dispatch paths (K >= 8192, narrow N)
    for K, G in ((8192, None), (8192, 128), (8224, 32)):
        N = 300  # gx_tc16 = 10 < 64, gx_tc32 = 5 <= 64, gx_gemm64 = 5 <= 64
        for fmt in ("e4m3fn", "e5m2"):
            lin = nn.Linear(K, N, bias=(G != 32), device="cuda")
            f = FP8Linear.from_linear(lin, fmt=fmt, group_size=G, large_m_backend="fused")
            W = f.dequantized_weight().double()
            b = f.bias_f32.double() if f.bias_f32 is not None else 0.0
            for M, xd, od in (
                (12, torch.bfloat16, torch.float16),   # tc16_bf16_sk
                (24, torch.float16, torch.bfloat16),   # tc32_f16_sk
                (32, torch.float32, torch.float32),    # tc32_f32_sk
                (48, torch.float16, torch.float16),    # tc32_f16 gy=2 (single launch)
                (64, torch.bfloat16, torch.float16),   # gemm64_sk
            ):
                f.out_dtype = od
                x = torch.randn(M, K, device="cuda", dtype=xd)
                y = f(x).double()
                ref = x.double() @ W.t() + b
                eps = 2.0 ** -10 if od == torch.float16 else (2.0 ** -7 if od == torch.bfloat16 else 2e-3)
                tol = eps * ref.abs() + 2e-4 * ref.abs().max() + 1e-5
                bad = ((y - ref).abs() > tol).sum().item()
                assert bad == 0, f"Split-K mismatch K={K} G={G} {fmt} M={M} {xd}->{od}: {bad}"
    # 2. Empty-split safety: split_k > k_chunks_total must zero-fill unused partials (no garbage)
    M, N, K = 16, 128, 256
    lin = nn.Linear(K, N, bias=False, device="cuda")
    f = FP8Linear.from_linear(lin, fmt="e4m3fn", group_size=None)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    ref = (x.double() @ f.dequantized_weight().double().t()).float()
    # Deliberately fill partials with NaN/garbage to prove empty splits overwrite with 0.0
    parts = torch.full((4, M, N), float("nan"), dtype=torch.float32, device="cuda")
    y = torch.empty(M, N, dtype=torch.float32, device="cuda")
    l16 = f._lut_for()
    # tc16 BK=256 -> only 1 K-chunk, splits 1..3 are empty
    _ext._launch("tfp8_tc16_f16_sk", ((N + 31) >> 5, 1, 4), (128, 1, 1),
                 [x, f.qweight, l16, f.weight_scale, parts, f.weight_scale, y, M, N, K, K, 0,
                  0 | (2 << 2) | (4 << 4)], kinds=_ext.K_W8A16, dev=0)
    _ext._launch("tfp8_sk_reduce", ((N + 255) >> 8, M, 1), (256, 1, 1),
                 [parts, f.weight_scale, None, None, y, M, N, 1, 4, 0, 2], kinds=_ext.K_SK_RED, dev=0)
    assert torch.isfinite(y).all() and (y - ref).abs().max() < 1e-2, "tc16_sk empty split leaked garbage"
    # gemm64_sk BK=32, K=64 -> 2 K-tiles, splits 2..3 are empty when split_k=4
    K2 = 64
    f2 = FP8Linear.from_linear(nn.Linear(K2, N, bias=False, device="cuda"), fmt="e4m3fn")
    x2 = torch.randn(M, K2, device="cuda", dtype=torch.float16)
    ref2 = (x2.double() @ f2.dequantized_weight().double().t()).float()
    parts2 = torch.full((4, M, N), float("nan"), dtype=torch.float32, device="cuda")
    y2 = torch.empty(M, N, dtype=torch.float32, device="cuda")
    _ext._launch("tfp8_gemm64_sk", ((N + 63) >> 6, (M + 63) >> 6, 4), (128, 1, 1),
                 [x2, f2.qweight, l16, f2.weight_scale, None, f2.weight_scale, parts2, M, N, K2, K2, 0,
                  0 | (4 << 2)], kinds=_ext.K_W8A16, dev=0)
    _ext._launch("tfp8_sk_reduce", ((N + 255) >> 8, M, 1), (256, 1, 1),
                 [parts2, f2.weight_scale, None, None, y2, M, N, 1, 4, 0, 2], kinds=_ext.K_SK_RED, dev=0)
    assert torch.isfinite(y2).all() and (y2 - ref2).abs().max() < 1e-2, "gemm64_sk empty split leaked garbage"


def test_gemm128_swizzle_and_medium_m():
    """Verify GM=4 L2-resident CTA swizzle in gemm128 (per-channel and grouped), including
    the M=96..128 wide-N (grid128 >= 68) dispatch path."""
    if not CUDA:
        return
    torch.manual_seed(71)
    for M, N, K, G in ((96, 8832, 512, None), (128, 8832, 512, 128), (300, 1024, 512, 128)):
        lin = nn.Linear(K, N, bias=True, device="cuda")
        f = FP8Linear.from_linear(lin, fmt="e4m3fn", group_size=G, large_m_backend="fused")
        W = f.dequantized_weight().double()
        b = f.bias_f32.double()
        for xd, od in ((torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)):
            f.out_dtype = od
            x = torch.randn(M, K, device="cuda", dtype=xd)
            y = f(x).double()
            x16, xs = activation_to_fp16(x)
            ref = (x16.double() * xs.double()[:, None]) @ W.t() + b
            eps = 2.0 ** -11 if od == torch.float16 else 2.0 ** -8
            tol = eps * ref.abs() + 1e-4 * ref.abs().max() + 1e-6
            assert ((y - ref).abs() <= tol).all(), f"gemm128 mismatch M={M} N={N} G={G} {xd}->{od}"


def test_frozen_backward_dx_and_qlora():
    """Verify frozen-weight dX = dY @ W autograd across CPU/CUDA, dtypes, tiling, fallback,
    gradient checkpointing, autocast, and multi-layer QLoRA training."""
    from unittest.mock import patch
    from torch.utils.checkpoint import checkpoint
    from tfp8 import _blas

    torch.manual_seed(81)
    # 1. CPU portable backward (3D input, non-contiguous grad_output, M=0)
    lin_cpu = nn.Linear(128, 97, bias=True, dtype=torch.float32)
    f_cpu = FP8Linear.from_linear(lin_cpu, fmt="e4m3fn", group_size=32, workspace_mb=0)
    w_cpu = f_cpu.dequantized_weight().double()
    x_cpu = torch.randn(2, 7, 128, dtype=torch.float32, requires_grad=True)
    y_cpu = f_cpu(x_cpu)
    dy_cpu = torch.randn(7, 2, 97, dtype=y_cpu.dtype).transpose(0, 1)  # non-contiguous
    y_cpu.backward(dy_cpu)
    ref_dx = (dy_cpu.double() @ w_cpu).float()
    torch.testing.assert_close(x_cpu.grad, ref_dx, rtol=1e-4, atol=1e-4)
    # Empty M=0 backward
    x0 = torch.empty(0, 128, dtype=torch.float32, requires_grad=True)
    y0 = f_cpu(x0)
    y0.backward(torch.empty_like(y0))
    assert x0.grad.shape == (0, 128) and x0.grad.dtype == torch.float32

    if not CUDA:
        return

    # 2. CUDA dX accuracy across formats, dtypes, shapes, workspace budgets, and fallback paths
    for fmt, G in (("e4m3fn", None), ("e4m3fn", 128), ("e5m2", 128)):
        K, N = 512, 640
        lin = nn.Linear(K, N, bias=True, device="cuda", dtype=torch.float16)
        f = FP8Linear.from_linear(lin, fmt=fmt, group_size=G, workspace_mb=32)
        W = f.dequantized_weight().double()
        for ws in (0, 1, 32):
            f.workspace_mb = ws
            for xd, od in (
                (torch.float16, torch.float16),
                (torch.bfloat16, torch.bfloat16),
                (torch.float32, torch.float16),
                (torch.float16, torch.float32),
                (torch.float32, torch.float32),
            ):
                f.out_dtype = od
                for shape in ((1, K), (2, 17, K), (513, K), (0, K)):
                    if ws == 1 and shape == (513, K) and (xd, od) not in ((torch.float16, torch.float16), (torch.float32, torch.float16)):
                        continue
                    x = torch.randn(*shape, device="cuda", dtype=xd, requires_grad=True)
                    y = f(x)
                    assert y.requires_grad and y.dtype == od
                    if len(shape) == 3:
                        dy = torch.randn(shape[1], shape[0], N, device="cuda", dtype=od).transpose(0, 1)
                    else:
                        dy = torch.randn(*shape[:-1], N, device="cuda", dtype=od)
                    y.backward(dy)
                    assert x.grad is not None and x.grad.shape == shape and x.grad.dtype == xd
                    if x.numel() == 0:
                        continue
                    ref = dy.double() @ W
                    err = (x.grad.double() - ref).abs()
                    eps = 2e-2 if torch.bfloat16 in (xd, od) else 5e-3
                    scale = ref.abs().max().clamp_min(1.0)
                    assert (err.max() / scale).item() < eps, (
                        f"dX mismatch {fmt} G={G} ws={ws} {xd}->{od} shape={shape}: {(err.max() / scale).item()}"
                    )
        # Exercise handle=None and try_mm_dx=False retry paths
        f.workspace_mb = 1
        f.out_dtype = torch.float16
        x_t = torch.randn(64, K, device="cuda", dtype=torch.float16, requires_grad=True)
        dy_t = torch.randn(64, N, device="cuda", dtype=torch.float16)
        ref_t = dy_t.double() @ W
        with patch.object(_blas, "current_handle", return_value=None):
            f(x_t).backward(dy_t)
        assert ((x_t.grad.double() - ref_t).abs().max() / ref_t.abs().max().clamp_min(1.0)).item() < 5e-3
        handle = _blas.current_handle(x_t.get_device())
        if handle is not None:
            for xd_r, ws_r in ((torch.float16, 32), (torch.float32, 1)):
                x_r = torch.randn(64, K, device="cuda", dtype=xd_r, requires_grad=True)
                with patch.object(handle, "try_mm_dx", return_value=False):
                    f.workspace_mb = ws_r
                    f(x_r).backward(dy_t)
                assert ((x_r.grad.double() - ref_t).abs().max() / ref_t.abs().max().clamp_min(1.0)).item() < 5e-3

    # 3. NaN fallback (_back_off) still propagates finite dX and keeps fallback weights frozen
    f_fb = FP8Linear.from_linear(nn.Linear(128, 128, bias=False, device="cuda"), fmt="e4m3fn")
    f_fb._back_off("test fallback")
    assert all(not p.requires_grad for p in f_fb.fallback.parameters())
    x_fb = torch.randn(8, 128, device="cuda", dtype=torch.float16, requires_grad=True)
    y_fb = f_fb(x_fb)
    dy_fb = torch.randn_like(y_fb)
    y_fb.backward(dy_fb)
    ref_fb = (dy_fb.float() @ f_fb.fallback.lin.weight).to(x_fb.dtype)
    torch.testing.assert_close(x_fb.grad, ref_fb, rtol=1e-3, atol=1e-3)

    # 4. End-to-end 2-layer QLoRA training with gradient checkpointing + autocast
    class LoRAWrapper(nn.Module):
        def __init__(self, base, in_f, out_f, r=8):
            super().__init__()
            self.base = base
            # Standard QLoRA: tiny trainable LoRA master weights stay in FP32
            self.lora_a = nn.Parameter(torch.randn(r, in_f, device="cuda", dtype=torch.float32) * 0.05)
            self.lora_b = nn.Parameter(torch.randn(out_f, r, device="cuda", dtype=torch.float32) * 0.05)

        def forward(self, x):
            return self.base(x) + ((x.float() @ self.lora_a.t()) @ self.lora_b.t()).to(x.dtype)

    torch.manual_seed(82)
    l0 = nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.float16)
    l1 = nn.Linear(512, 256, bias=False, device="cuda", dtype=torch.float16)
    q0 = FP8Linear.from_linear(l0, fmt="e4m3fn", group_size=128, nan_check=False)
    q1 = FP8Linear.from_linear(l1, fmt="e4m3fn", group_size=128, nan_check=False)
    q0.out_dtype = torch.float16
    q1.out_dtype = torch.float16
    q0_snap = q0.qweight.clone()
    q1_snap = q1.qweight.clone()

    m0 = LoRAWrapper(q0, 256, 512)
    m1 = LoRAWrapper(q1, 512, 256)

    # Reference model with frozen FP32-dequantized weights and identical LoRA adapters
    r0_base = nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.float32)
    r1_base = nn.Linear(512, 256, bias=False, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        r0_base.weight.copy_(q0.dequantized_weight())
        r1_base.weight.copy_(q1.dequantized_weight())
    r0_base.requires_grad_(False)
    r1_base.requires_grad_(False)
    r0_a = m0.lora_a.detach().float().clone().requires_grad_(True)
    r0_b = m0.lora_b.detach().float().clone().requires_grad_(True)
    r1_a = m1.lora_a.detach().float().clone().requires_grad_(True)
    r1_b = m1.lora_b.detach().float().clone().requires_grad_(True)

    x_in = torch.randn(32, 256, device="cuda", dtype=torch.float16, requires_grad=True)
    target = torch.randn(32, 256, device="cuda", dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        h = checkpoint(lambda t: torch.nn.functional.silu(m0(t)), x_in, use_reentrant=False)
        out = m1(h)
    loss = torch.nn.functional.mse_loss(out.float(), target)
    loss.backward()

    x_ref = x_in.detach().float().clone().requires_grad_(True)
    h_ref = torch.nn.functional.silu(r0_base(x_ref) + (x_ref @ r0_a.t()) @ r0_b.t())
    out_ref = r1_base(h_ref) + (h_ref @ r1_a.t()) @ r1_b.t()
    loss_ref = torch.nn.functional.mse_loss(out_ref, target)
    loss_ref.backward()

    for name, got, want in (
        ("x.grad", x_in.grad, x_ref.grad),
        ("m0.lora_a", m0.lora_a.grad, r0_a.grad),
        ("m0.lora_b", m0.lora_b.grad, r0_b.grad),
        ("m1.lora_a", m1.lora_a.grad, r1_a.grad),
        ("m1.lora_b", m1.lora_b.grad, r1_b.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), name
        rel = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6)
        assert rel.item() < 2e-2, f"QLoRA grad mismatch {name}: rel={rel.item():.4f}"

    # Run 15 AdamW optimization steps and verify loss decreases cleanly while base stays frozen
    opt = torch.optim.AdamW([m0.lora_a, m0.lora_b, m1.lora_a, m1.lora_b], lr=3e-2)
    x_fixed = x_in.detach()
    init_loss = None
    final_loss = None
    for step in range(15):
        opt.zero_grad(set_to_none=True)
        h = checkpoint(lambda t: torch.nn.functional.silu(m0(t)), x_fixed, use_reentrant=False)
        cur = torch.nn.functional.mse_loss(m1(h).float(), target)
        cur.backward()
        opt.step()
        val = cur.item()
        if step == 0:
            init_loss = val
        final_loss = val
    assert math.isfinite(final_loss) and final_loss < init_loss * 0.5, (init_loss, final_loss)
    assert torch.equal(q0.qweight, q0_snap) and torch.equal(q1.qweight, q1_snap)


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print("CUDA kernels tested" if CUDA else "CUDA unavailable: kernel tests skipped")
    sys.exit(1 if fails else 0)
