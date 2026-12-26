"""Run with python -I tests/test_gpu_compat.py on a target machine."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import precision_runtime as rt
import fp8_cuda
from tfp8 import _ext
from tfp8._chunked import portable_backward_dx, portable_linear


class CompatibilityTests(unittest.TestCase):
    def test_dispatch(self):
        for major, minor, name, expected in [
            (6, 1, "NVIDIA GeForce GTX 1080 Ti", False),
            (6, 1, "NVIDIA GeForce GTX 1050", False),
            (7, 5, "NVIDIA GeForce GTX 1650 SUPER", False),
            (7, 5, "GeForce GTX1660 Ti", False),
            (7, 5, "NVIDIA GeForce RTX 2060", True),
            (8, 6, "NVIDIA GeForce RTX 3060 Laptop GPU", True),
        ]:
            self.assertEqual(_ext.supports_fused(major, minor, name), expected, name)

    def test_tiles(self):
        x, w = torch.randn(520, 512), torch.randn(131, 512)
        slices = []
        def decode(start, end):
            slices.append((start, end))
            return w[start:end]
        y = portable_linear(x, 131, None, torch.float32, 1, decode)
        self.assertEqual(slices, [(0, 64), (64, 128), (128, 131)])
        torch.testing.assert_close(y, x @ w.t(), atol=1e-4, rtol=1e-4)
        dy = torch.randn(520, 131)
        dx = portable_backward_dx(dy, 512, torch.float32, 1, lambda s, e: w[s:e])
        torch.testing.assert_close(dx, dy @ w, atol=1e-4, rtol=1e-4)

    def test_cpu_portable(self):
        self.check_formats("cpu")

    @torch.no_grad()
    def check_formats(self, device):
        torch.manual_seed(67)
        lin = torch.nn.Linear(256, 137, device=device, dtype=torch.float16)
        lin.weight[0].zero_()
        lin.weight[1].fill_(-0.125)
        for fmt in rt.VALID_W4_FMTS:
            layer = rt.W4A16Linear.from_linear(lin, fmt=fmt, workspace_mb=0)
            ref = rt._dequant_ref_double(layer)
            for shape in [(1, 256), (3, 5, 256), (259, 256), (0, 256)]:
                x = torch.randn(shape, device=device, dtype=torch.float16)
                y = layer(x)
                expected = x.double() @ ref.t() + lin.bias.double()
                torch.testing.assert_close(y.double(), expected, rtol=1e-3, atol=1e-4)
            with torch.enable_grad():
                xg = torch.randn(3, 5, 256, device=device, dtype=torch.float16, requires_grad=True)
                yg = layer(xg)
                dyg = torch.randn_like(yg)
                yg.backward(dyg)
                torch.testing.assert_close(xg.grad.double(), dyg.double() @ ref, rtol=2e-3, atol=2e-4)
        with torch.enable_grad():
            nv_layer = rt.nvfp4_demo.NVFP4Linear.from_linear(lin, workspace_mb=0)
            nv_ref = nv_layer._decode(0, 137).double()
            xg = torch.randn(3, 5, 256, device=device, dtype=torch.float16, requires_grad=True)
            yg = nv_layer(xg)
            dyg = torch.randn_like(yg)
            yg.backward(dyg)
            torch.testing.assert_close(xg.grad.double(), dyg.double() @ nv_ref, rtol=2e-3, atol=2e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_portable_cuda(self):
        with patch.object(_ext, "fused_candidate", return_value=False), patch.object(
                _ext, "_get", side_effect=AssertionError("unexpected NVRTC call")):
            self.check_formats("cuda")
            from tfp8.quantize import quantize_weight
            weight = torch.randn(1041, 1024, device="cuda", dtype=torch.float16)
            q, scales, _ = quantize_weight(weight, group_size=32)
            q_ref, scales_ref, _ = quantize_weight(weight.cpu(), group_size=32)
            self.assertTrue(torch.equal(q.cpu(), q_ref))
            self.assertTrue(torch.equal(scales.cpu(), scales_ref))
            result = rt.run_kernel_audit()
            self.assertIsNone(result["all_zero_spill"])
            self.assertTrue(result["all_passed"], result["logs"])
            x = torch.randn(32, 128, device="cuda")
            for ue8 in [False, True]:
                w = fp8_cuda.Fp8Weight(torch.randn(128, 96, device="cuda"), ue8m0=ue8)
                q, s = fp8_cuda.quantize_k(x, "e5m2", ue8)
                a = fp8_cuda.dequant_ref(q, s, "e5m2", ue8, True)
                b = fp8_cuda.dequant_ref(w.q, w.s, w.fmt, ue8, False)
                y = fp8_cuda.fp8_linear(x, w, None, act_fmt="e5m2")
                torch.testing.assert_close(y.double(), a @ b, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_selected_backend(self):
        result = rt.run_kernel_audit()
        self.assertTrue(result["all_passed"], result["logs"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_packed_weights_match(self):
        if not _ext.available() or not rt.nvfp4_demo._load_kernels() or not rt.w4f.load_w4_kernels():
            self.skipTest("requires fused kernels")
        lin = torch.nn.Linear(256, 137, device="cuda", dtype=torch.float16)
        for fmt in rt.VALID_W4_FMTS:
            fused = rt.W4A16Linear.from_linear(lin, fmt=fmt)
            portable = rt.W4A16Linear.from_linear(lin.cpu(), fmt=fmt)
            lin.cuda()
            for name, buf in fused.named_buffers():
                self.assertTrue(torch.equal(buf.cpu(), getattr(portable, name)), (fmt, name))

    @unittest.skipUnless(torch.cuda.device_count() > 1, "requires two GPUs")
    def test_secondary_device(self):
        with torch.cuda.device(0):
            lin = torch.nn.Linear(256, 128, device="cuda:1", dtype=torch.float16)
            x = torch.randn(4, 256, device="cuda:1", dtype=torch.float16)
            for fmt in rt.VALID_W4_FMTS:
                layer = rt.W4A16Linear.from_linear(lin, fmt=fmt)
                y = layer(x)
                self.assertEqual(torch.cuda.current_device(), 0)
                torch.testing.assert_close(layer.to("cuda:0")(x.to("cuda:0")), y.to("cuda:0"),
                                           rtol=0.003, atol=0.002)


if __name__ == "__main__":
    unittest.main(verbosity=2)
