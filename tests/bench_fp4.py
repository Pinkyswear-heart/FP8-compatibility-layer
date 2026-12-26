"""FP4 vs FP8 on matched FP16 inputs. Run python -I tests/bench_fp4.py [--llm]."""
import argparse
import copy
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.nn.functional import silu

import tfp8
from tfp8.examples.demo_llm import GraphDecoder, build
from w4a16_formats import W4A16Linear, load_w4_kernels
import nvfp4_demo as nv

FORMATS = ("fp8", "nvfp4", "mxfp4")


def convert(layer, fmt):
    if fmt == "fp8":
        return tfp8.FP8Linear.from_linear(layer, group_size=128, nan_check=False)
    return W4A16Linear.from_linear(layer, fmt=fmt)


def measure(calls, iters, rounds):
    """Rotate launch order and exclude compilation and warmup from CUDA event timings."""
    samples = {fmt: [] for fmt in calls}
    names = list(calls)
    for fn in calls.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    for r in range(rounds):
        for fmt in names:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                calls[fmt]()
            end.record()
            end.synchronize()
            samples[fmt].append(start.elapsed_time(end) * 1000 / iters)
        names = names[1:] + names[:1]
    return {fmt: statistics.median(times) for fmt, times in samples.items()}


def footprint(model):
    return (sum(tfp8.weight_bytes(model).values())
            + 4 * sum(isinstance(l, nv.NVFP4Linear) for l in model.modules())) / 2**20


def mlp(layers, x):
    gate, up, down = layers
    return down(silu(gate(x)) * up(x))


def compare_ffn(rounds):
    d, f = 4096, 11008
    source = nn.ModuleList(nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
                           for k, n in [(d, f), (d, f), (f, d)])
    groups = {fmt: nn.ModuleList(convert(l, fmt) for l in source) for fmt in FORMATS}
    print("FFN MiB", {fmt: round(footprint(ls), 2) for fmt, ls in groups.items()})
    print("M  format  us  effective_TFLOPS  speed_vs_fp8  relative_L2_vs_fp16")
    for m in [1, 8, 16, 32, 128, 256, 512, 1024, 2048, 4096]:
        x = torch.randn(m, d, device="cuda", dtype=torch.float16)
        ref = mlp(source, x).float()
        calls = {fmt: lambda ls=ls: mlp(ls, x) for fmt, ls in groups.items()}
        times = measure(calls, max(3, min(60, 6000 // m)), rounds)
        for fmt, us in times.items():
            y = calls[fmt]().float()
            assert torch.isfinite(y).all(), (fmt, m)
            error = float((y - ref).norm() / ref.norm())
            # Count the three dense projections. Timing includes SiLU, gating and decoding.
            print(m, fmt, round(us, 2), round(6*m*d*f / (us * 1e6), 3),
                  round(times["fp8"] / us, 3), round(error, 5), flush=True)
    assert all(not (l.stats["fallback"] or l.stats["torch"]) for l in groups["fp8"])


def compare_llm(rounds, size="1b", prompt=128, steps=24):
    base, c = build(size, torch.float16)
    base.eval()
    ids = torch.randint(0, c["vocab"], (1, prompt), device="cuda")
    ref = base(ids)[0].float()
    names = [d.name for d in tfp8.plan(base, "llm", tfp8.FP8Config(weight_group=128)) if d.owner == "tfp8"]
    print("random Llama", size, "layers converted", len(names), "prompt", prompt, "steps", steps)
    models = {}
    for fmt in FORMATS:
        model = copy.deepcopy(base)
        for name in names:
            model.set_submodule(name, convert(model.get_submodule(name), fmt))
        models[fmt] = model.eval()
    del base
    generators = {}
    for fmt, model in models.items():
        logits, past = model(ids)
        first = logits[:, -1].argmax(-1, keepdim=True)
        error = float((logits.float() - ref).norm() / ref.norm())
        decoder = GraphDecoder(model, prompt, steps)
        generators[fmt] = lambda d=decoder, x=first, kv=past: d.generate(x, kv)
        print(fmt, "state MiB", round(footprint(model), 2), "logits relative L2", round(error, 5))
        # Compare a full greedy sequence to the same quantized model without graph replay.
        expected = []
        token = first
        for _ in range(steps):
            out, past = model(token, past)
            token = out[:, -1].argmax(-1, keepdim=True)
            expected.append(token.view(1))
        print(fmt, "replay matches", int((generators[fmt]() == torch.cat(expected)).sum()), "/", steps)
    prefill = measure({fmt: lambda m=m: m(ids) for fmt, m in models.items()}, 1, rounds)
    decode = measure(generators, 1, rounds)
    for fmt in FORMATS:
        print(fmt, "prefill ms", round(prefill[fmt] / 1000, 2),
              "graph tok/s", round(steps * 1e6 / decode[fmt], 2))
    assert all(not (l.stats["fallback"] or l.stats["torch"]) for l in models["fp8"].modules()
               if isinstance(l, tfp8.FP8Linear))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="also benchmark the 16-layer decoder")
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    torch.manual_seed(24)
    if not (tfp8._ext.available() and nv._load_kernels() and load_w4_kernels()):
        raise RuntimeError("All three CUDA kernel groups are required for this comparison")
    print(torch.cuda.get_device_name(), torch.__version__, "rounds", args.rounds)
    with torch.no_grad():
        compare_ffn(args.rounds)
        if args.llm:
            torch.cuda.empty_cache()
            compare_llm(args.rounds)
