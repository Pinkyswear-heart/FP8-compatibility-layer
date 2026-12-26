"""CUDA regressions for accelerated training and fixed-shape generation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import tfp8
from tfp8.examples import demo_llm
from train import fp8_sim as sim
from train import train_compare


@unittest.skipUnless(tfp8._ext.available(), "requires CUDA kernels")
class ComputeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    @torch.no_grad()
    def test_cast_and_tail_counters(self):
        for granularity, shape in [("tensor", (3, 85)), ("none", (9, 31)), ("block", (32, 96))]:
            x = torch.randn(*shape, device="cuda").t()
            x[0, 0] = 0
            x[1, 0] = 1e-40
            for fmt in sim.FORMATS:
                r = sim.Recipe("test", bwd=fmt, granularity=granularity)
                for dim in (0, -1):
                    ref = sim.fake_quant(x, fmt, granularity, dim)[0]
                    self.assertTrue(torch.equal(r.q(x, fmt, dim), ref))
                for _ in range(2):
                    self.assertTrue(torch.equal(r._gradient(x, False), ref))
                expected = dict(grad_nonzero=2 * int((x != 0).sum()),
                                grad_flushed=2 * int(((x != 0) & (ref == 0)).sum()))
                self.assertEqual(r.stats, expected)
                self.assertEqual(r.stats, expected)
                r.stats = dict(grad_nonzero=0, grad_flushed=0)
                self.assertEqual(r.stats["grad_nonzero"], 0)

    def test_training_and_gradients(self):
        layer = sim.FP8Linear(128, 96, device="cuda")
        x = torch.randn(160, 128, device="cuda", requires_grad=True)
        dy = torch.randn(160, 96, device="cuda") * 0.001
        for granularity in ("tensor", "block", "none"):
            def quant(t, fmt, dim):
                return sim.fake_quant(t, fmt, granularity, dim)[0]
            ref = (quant(x, "e4m3", -1) @ quant(layer.weight, "e4m3", -1).t() + layer.bias,
                   quant(dy, "e5m2", -1) @ quant(layer.weight, "e4m3", 0),
                   quant(dy, "e5m2", 0).t() @ quant(x, "e4m3", 0), dy.sum(0))
            for compact in ([False, True] if granularity == "tensor" else [False]):
                layer.recipe = sim.Recipe("test", granularity=granularity, tensor_core=compact)
                x.grad = None
                layer.zero_grad(set_to_none=True)
                y = layer(x)
                y.backward(dy)
                for actual, expected in zip((y, x.grad, layer.weight.grad, layer.bias.grad), ref):
                    if compact:
                        self.assertLess(float((actual.detach()-expected.detach()).norm()/expected.detach().norm()), 1e-4)
                    else:
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_training_replay(self):
        cfg = dict(tensor_core=True)
        a = train_compare.run("eager", cfg, 4, bs=8, eval_every=2)
        b = train_compare.run("graph", cfg, 4, bs=8, eval_every=2, graph=True)
        for key in ("flush", "train_loss", "val_loss", "final_weights"):
            torch.testing.assert_close(a[key], b[key])

    @torch.no_grad()
    def test_graph_two_prompts(self):
        model, c = demo_llm.build("tiny", torch.float16)
        model = tfp8.prepare_model(model, "llm", tfp8.FP8Config(weight_group=128)).eval()
        decoder = demo_llm.GraphDecoder(model, 17, 5)
        for _ in range(2):
            ids = torch.randint(0, c["vocab"], (1, 17), device="cuda")
            logits, past = model(ids)
            first = logits[:, -1].argmax(-1, keepdim=True)
            expected = demo_llm.decode(model, first, 5, past)[1]
            self.assertEqual(decoder.generate(first, past).tolist(), expected)
        with self.assertRaises(ValueError):
            decoder.generate(first, past[:-1])

    @torch.no_grad()
    def test_auto_and_explicit_backend(self):
        f = tfp8.FP8Linear.from_linear(torch.nn.Linear(2048, 2048, bias=False, device="cuda",
                                                      dtype=torch.float16), group_size=128)
        x = torch.randn(256, 2048, device="cuda", dtype=torch.float16)
        y = f(x)
        self.assertEqual(f.stats["gemm"], int(torch.cuda.get_device_capability() == (7, 5)))
        f.large_m_backend = "chunked"
        z = f(x)
        self.assertGreaterEqual(f.stats["chunked"], 1)
        self.assertLess(float((y.float() - z.float()).norm()/z.float().norm()), 0.002)
        self.assertIsNone(f.fallback)


if __name__ == "__main__":
    unittest.main()
