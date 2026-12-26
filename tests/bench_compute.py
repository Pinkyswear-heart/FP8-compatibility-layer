"""Compare FP8 simulation modes with identical operands on each target GPU.

    python -I tests/bench_compute.py

Effective dense TFLOPS count the three GEMMs, including conversion/activation
costs in elapsed time. No optimizer update, token sampling or model loading.
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.nn.functional import silu

import tfp8
from train import fp8_sim
from tests.bench_transcode import gpu_time


def measure(label, operations, functions, iters):
    samples = {name: [] for name in functions}
    for r in range(8):
        order = list(functions) if r % 2 == 0 else reversed(functions)
        for name in order:
            t = gpu_time(functions[name], iters, rounds=1, warmup=3)["median_us"]
            samples[name].append(t)
    for name, times in samples.items():
        us = statistics.median(times)
        print(f"{label} {name:12s} {us:10.2f} us  {operations / us / 1e6:7.2f} TFLOPS", flush=True)


@torch.no_grad()
def inference():
    layers = []
    for n, k in [(11008, 4096), (11008, 4096), (4096, 11008)]:
        src = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
        layers.append(tfp8.FP8Linear.from_linear(src, group_size=128, nan_check=False))

    def forward():
        a, b, c = layers
        return c(silu(a(x)) * b(x))

    for m in (1, 256, 512, 1024, 4096):
        x = torch.randn(m, 4096, device="cuda", dtype=torch.float16)

        def run(mode):
            for layer in layers:
                layer.large_m_backend = mode
            return forward()

        ref = run("chunked").float()
        rel = (run("auto").float() - ref).norm() / ref.norm()
        assert rel < 0.005, (m, rel.item())
        measure(f"FFN M={m:4d}", 6 * m * 4096 * 11008,
                {"chunked": lambda: run("chunked"), "auto": lambda: run("auto")},
                max(3, min(40, 6000 // m)))
    assert all(not layer.stats["fallback"] and not layer.stats["torch"] for layer in layers)


def training():
    d = 4096
    layer = fp8_sim.FP8Linear(d, d, device="cuda")
    x = torch.randn(d, d, device="cuda", requires_grad=True)
    grad = torch.randn_like(x) * 0.001
    recipes = [fp8_sim.Recipe("default"), fp8_sim.Recipe("tensor_core", tensor_core=True)]

    def step(recipe):
        layer.recipe = recipe
        layer.zero_grad(set_to_none=True)
        x.grad = None
        out = layer(x)
        out.backward(grad)
        return out.detach(), x.grad, layer.weight.grad

    ref = step(recipes[0])
    for a, b in zip(ref, step(recipes[1])):
        assert (a - b).norm() / a.norm() < 1e-4
    del ref
    measure("train 4096", 6 * d**3, {r.name: lambda r=r: step(r) for r in recipes}, 4)


if __name__ == "__main__":
    torch.manual_seed(23)
    if not tfp8._ext.available():
        raise RuntimeError(f"CUDA kernels unavailable: {tfp8._ext.last_error()}")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    training()
    inference()
