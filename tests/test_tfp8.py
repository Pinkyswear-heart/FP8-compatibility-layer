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
