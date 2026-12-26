"""FP4 regressions. Run python -I tests/test_fp4.py from the project root."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import w4a16_formats as w4
import nvfp4_demo as nv


class FP4Tests(unittest.TestCase):
    def test_packed_lut(self):
        packed = torch.arange(256, dtype=torch.long)
        exact = torch.stack((nv.E2M1_LUT[packed % 16], nv.E2M1_LUT[packed // 16]), dim=1)
        self.assertTrue(torch.equal(nv.E2M1_PAIRS, exact))
        self.assertTrue(torch.equal(nv.E2M1_PAIRS.signbit(), exact.signbit()))

    def test_buffer_ownership_and_cast(self):
        lin = torch.nn.Linear(96, 17)
        ref_bias = lin.bias.detach().clone()
        packed = nv.quantize_nvfp4_ref(lin.weight.detach().half())
        with patch.object(nv, "quantize_nvfp4_cuda", return_value=packed):
            layer = nv.NVFP4Linear.from_linear(lin)
        self.assertIs(layer.qweight, packed[0])
        self.assertIs(layer.block_scale, packed[1])
        for mod in [layer, w4.W4A16Linear.from_linear(lin, "mxfp4")]:
            mod.half()
            self.assertTrue(torch.equal(mod.bias_f32, ref_bias))
            self.assertEqual(mod.bias_f32.dtype, torch.float32)

    def setUp(self):
        torch.manual_seed(24)

    def require_cuda(self):
        if not torch.cuda.is_available() or not nv._load_kernels() or not w4.load_w4_kernels():
            self.skipTest("requires CUDA FP4 kernels")

    @torch.no_grad()
    def test_vector_decode_all_four_nibble_patterns(self):
        self.require_cuda()
        # Each uint16 selects four independent high bytes; cover every sign,
        # magnitude and neighbor combination, including negative zero.
        packed = torch.arange(65536, dtype=torch.int32, device="cuda")
        qw = torch.stack((packed & 255, packed >> 8), dim=1).byte().view(512, 256)
        bs = torch.full((512, 32), 0x38, device="cuda", dtype=torch.uint8)  # E4M3 1.0
        out = torch.empty(512, 512, device="cuda", dtype=torch.float16)
        nv._launch_fp4("nvfp4_dequant_f16", (1, 512, 1), (128, 1, 1),
                       [qw, bs, out, 512, 512], nv._K_DEQ)
        ref = nv.E2M1_PAIRS.cuda()[qw.long()].reshape_as(out).half()
        self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))

    @torch.no_grad()
    def test_register_pipeline(self):
        self.require_cuda()
        # Exercise a one-slice K, prefetched K slices, partial M tiles and
        # the original guarded kernel when N or K is not a whole tile.
        for m, n, k, name in [(128, 4096, 64, "pipe64"), (257, 2048, 192, "pipe64"),
                              (128, 8192, 128, "pipe128"), (211, 8256, 320, "pipe128"),
                              (128, 4097, 128, "tc64"), (256, 8192, 96, "tc64")]:
            self.assertEqual(nv.fp4_tc_tile(m, n, k)[0], name)
            src = torch.nn.Linear(k, n, bias=True, device="cuda", dtype=torch.float16)
            x = torch.randn(m*k+1, device="cuda", dtype=torch.float16)[1:].view(1, m, k)
            for fmt, module in (("nvfp4", nv), ("mxfp4", w4)):
                layer = w4.W4A16Linear.from_linear(src, fmt)
                got = layer(x)
                with patch.object(module, "fp4_tc_tile", return_value=("tc64", 64, 64)):
                    ref = layer(x)
                self.assertTrue(torch.equal(got, ref), (fmt, m, n, k))

    @torch.no_grad()
    def test_chunked_nv_global_scale(self):
        self.require_cuda()
        src = torch.nn.Linear(64, 67, bias=True, device="cuda", dtype=torch.float16)
        src.weight.fill_(2.0**-24)
        src.bias.fill_(2.0**-12)
        x = torch.full((513, 64), 128., device="cuda", dtype=torch.float16)
        layer = nv.NVFP4Linear.from_linear(src, workspace_mb=0)
        # A premature FP16 cast of the scale would erase the entire dot product.
        expected = torch.full((513, 67), 3 * 2.0**-12, device="cuda", dtype=torch.float16)
        self.assertTrue(torch.equal(layer(x[:512]), expected[:512]))
        self.assertTrue(torch.equal(layer(x), expected))

    @torch.no_grad()
    def test_quantizer_partial_warps_and_alignment(self):
        self.require_cuda()
        for n, k in [(1, 32), (5, 96), (17, 288), (33, 544)]:
            src = torch.randn(n*k+1, device="cuda", dtype=torch.float16)[1:].view(n, k)
            src[:, :16] = 0
            src[:, 16:24] = torch.tensor([0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5], device="cuda")
            src[0, -1] = 6
            lin = torch.nn.Linear(k, n, bias=False, device="cuda")
            lin.weight = torch.nn.Parameter(src)
            for fmt in ["nvfp4", "mxfp4"]:
                got = w4.W4A16Linear.from_linear(lin, fmt)
                cpu = torch.nn.Linear(k, n, bias=False, dtype=torch.float16)
                cpu.weight.copy_(src.cpu())
                ref = w4.W4A16Linear.from_linear(cpu, fmt)
                for name, t in got.named_buffers():
                    self.assertTrue(torch.equal(t.cpu(), getattr(ref, name)), (n, k, fmt, name))

    @torch.no_grad()
    def test_tile_boundaries(self):
        self.require_cuda()
        for k, n, bias in [(32, 3, False), (544, 137, True), (1024, 129, False)]:
            src = torch.nn.Linear(k, n, bias=bias, device="cuda", dtype=torch.float16)
            for fmt in ("nvfp4", "mxfp4"):
                layer = w4.W4A16Linear.from_linear(src, fmt).half()
                if fmt == "mxfp4":
                    w = layer.dequantize_ref()
                else:
                    w = nv.dequantize_nvfp4_ref(layer.qweight, layer.block_scale, layer.s_global)
                for m in (1, 2, 4, 5, 9, 16, 17, 31, 33, 127, 128, 129, 255, 257, 511, 512, 513):
                    x = torch.randn(m*k+1, device="cuda", dtype=torch.float16)[1:].view(m, k)
                    y = layer(x.view(1, m, k)).view(m, n)
                    ref = x.double() @ w.t()
                    if bias:
                        ref += src.bias.double()
                    tol = 2**-10 * ref.abs() + 5e-4 * ref.abs().max() + 1e-5
                    self.assertTrue(((y.double()-ref).abs() <= tol).all(), (fmt, k, n, m))

    @torch.no_grad()
    def test_mx_tiny_scale_and_fallback(self):
        self.require_cuda()
        layer = w4.W4A16Linear(32, 3, fmt="mxfp4", bias=False)
        layer.qweight.fill_(0x77)
        layer.scales[:, 0] = torch.tensor([101, 102, 103], dtype=torch.uint8, device="cuda")
        for m in (5, 33, 129):
            x = torch.full((m, 32), 128., dtype=torch.float16, device="cuda")
            w = layer.dequantize_ref()
            tc_ref = (x.double() @ w.half().double().t()).half()
            with patch.object(w4, "chunked_linear", side_effect=AssertionError):
                self.assertTrue(torch.equal(layer(x), tc_ref))
            # The fallback GEMV for <=8 rows multiplies in FP32, preserving
            # subnormals that round differently in the FP16 MMA operand.
            fallback_ref = (x.double() @ w.t()).half() if m <= 8 else tc_ref
            with patch.object(w4, "_fp4_kernels", return_value={}):
                self.assertTrue(torch.equal(layer(x), fallback_ref))

    @torch.no_grad()
    def test_transposed_dequant_bit_exact(self):
        self.require_cuda()
        n, k = 384, 768
        src = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
        out_nk = torch.empty(n, k, device="cuda", dtype=torch.float16)
        out_kn = torch.empty(k, n, device="cuda", dtype=torch.float16)

        nv_layer = nv.NVFP4Linear.from_linear(src)
        nv._launch_fp4("nvfp4_dequant_f16", (1, n, 1), (128, 1, 1),
                       [nv_layer.qweight, nv_layer.block_scale, out_nk, n, k], nv._K_DEQ)
        nv._launch_fp4("nvfp4_dequant_f16_t", (n // 32, k // 64, 1), (128, 1, 1),
                       [nv_layer.qweight, nv_layer.block_scale, out_kn, n, k], nv._K_DEQ)
        self.assertTrue(torch.equal(out_kn.view(torch.int16), out_nk.t().contiguous().view(torch.int16)))

        for fmt in ("mxfp4", "nf4", "int4_sym", "int4_asym"):
            layer = w4.W4A16Linear.from_linear(src, fmt)
            mn = layer.mins if layer.mins is not None else layer.scales
            out_nk.zero_()
            out_kn.zero_()
            w4._launch_w4(f"w4_dequant_{fmt}", (1, n, 1), (128, 1, 1),
                          [layer.qweight, layer.scales, mn, out_nk, n, k, layer.group_size], w4._K_DEQ)
            w4._launch_w4(f"w4_dequant_{fmt}_t", (n // 32, k // 64, 1), (128, 1, 1),
                          [layer.qweight, layer.scales, mn, out_kn, n, k, layer.group_size], w4._K_DEQ)
            self.assertTrue(torch.equal(out_kn.view(torch.int16), out_nk.t().contiguous().view(torch.int16)), fmt)

    @torch.no_grad()
    def test_direct_blas_alpha_and_transpose_tiles(self):
        self.require_cuda()
        from tfp8 import _blas
        # 1. Tiny s_global on bias-free direct cuBLAS must not underflow FP16.
        src_tiny = torch.nn.Linear(512, 512, bias=False, device="cuda", dtype=torch.float16)
        src_tiny.weight.fill_(2.0 ** -24)
        x_tiny = torch.full((513, 512), 128.0, device="cuda", dtype=torch.float16)
        nv_tiny = nv.NVFP4Linear.from_linear(src_tiny, workspace_mb=32)
        expected_tiny = torch.full((513, 512), 2.0 ** -8, device="cuda", dtype=torch.float16)
        self.assertTrue(torch.equal(nv_tiny(x_tiny), expected_tiny))
        handle = _blas.current_handle(x_tiny.get_device())
        if handle is not None:
            with patch.object(handle, "try_mm", return_value=False):
                self.assertTrue(torch.equal(nv_tiny(x_tiny), expected_tiny))

        # 2. Multi-tile transposed direct cuBLAS + CUDA Graph replay across all 4-bit formats.
        m, n, k = 4096, 2432, 2048
        src = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        for fmt in ("nvfp4", "mxfp4", "nf4", "int4_sym", "int4_asym"):
            layer = (nv.NVFP4Linear.from_linear(src, workspace_mb=4) if fmt == "nvfp4"
                     else w4.W4A16Linear.from_linear(src, fmt, workspace_mb=4))
            with patch.object(_blas, "current_handle", return_value=None):
                ref = layer(x)
            got = layer(x)
            self.assertLess(float((got.float() - ref.float()).norm() / ref.float().norm()), 0.0005, fmt)
            if fmt in ("nvfp4", "mxfp4"):
                # Exercise M=1 fast path (both 2D and 3D) and large-M graph replay.
                x1_2d = x[:1].contiguous()
                x1_3d = x[:1].view(1, 1, k).contiguous()
                y1_first = layer(x1_2d)
                self.assertTrue(torch.equal(layer(x1_2d), y1_first), fmt)
                self.assertTrue(torch.equal(layer(x1_3d).view(1, n), y1_first), fmt)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        layer(x)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        out_g = layer(x)
                torch.cuda.current_stream().wait_stream(stream)
                x.neg_()
                g.replay()
                torch.testing.assert_close(out_g, layer(x), rtol=0, atol=0)
                x.neg_()


if __name__ == "__main__":
    unittest.main()
