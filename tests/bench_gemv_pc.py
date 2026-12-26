"""Interleaved CUDA event timings for one or two E4M3FN tokens, FP16 input/output."""
import argparse
import json
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tfp8 import FP8Linear, _ext


def measure(calls, rounds, iters):
    samples = {name: [] for name in calls}
    for call in calls.values():
        for _ in range(10):
            call()
    torch.cuda.synchronize()
    names = list(calls)
    for i in range(rounds):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            call = calls[name]
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                call()
            b.record()
            b.synchronize()
            samples[name].append(round(a.elapsed_time(b) * 1000 / iters, 3))
    return {name: dict(median_us=statistics.median(t), samples_us=t) for name, t in samples.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=51)
    parser.add_argument("--iters", type=int, default=250)
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument("--group-size", type=int, choices=(32, 64, 128, 256, 512, 1024, 2048, 4096), default=4096)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not _ext.available():
        sys.exit("Requires the CUDA fused backend")
    torch.manual_seed(42)
    n = k = 4096
    linear = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float32).half()
    x = torch.randn(args.tokens, k, device="cuda").half()
    new = FP8Linear.from_linear(linear, group_size=args.group_size, nan_check=False)
    old = FP8Linear(k, n, False, out_dtype=x.dtype, nan_check=False, device=x.device,
                    group_size=args.group_size, _quantized=(new.qweight, new.weight_scale))
    # Bind the original generic kernel once. Both modules use the same buffers.
    with patch.object(_ext, "_pc_gemv", return_value=False):
        old(x)
    assert old._gemv_launch(x.dtype)._pc is None
    torch.testing.assert_close(new(x), old(x), rtol=0, atol=0)
    prepared = new._gemv_launch(x.dtype)
    assert prepared._pc is not None
    launcher = prepared._pc_fast if args.tokens == 1 else prepared._batch_fast
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  M=args.tokens, N=n, K=k, fmt="E4M3FN", dtype="FP16", group_size=args.group_size, bias=False,
                  rounds=args.rounds, iters=args.iters, native_launcher=launcher is not None,
                  native_allocation=_ext._empty_strided_cuda is not None)
    calls = {"generic": lambda: old(x), "optimized": lambda: new(x)}
    if args.tokens == 1:
        out_buffer = x.new_empty((1, n))
        torch.testing.assert_close(new.decode_into(x, out_buffer), old(x), rtol=0, atol=0)
        calls["decode_into"] = lambda: new.decode_into(x, out_buffer)
    result["eager"] = measure(calls, args.rounds, args.iters)
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, layer in (("generic", old), ("optimized", new)):
            for _ in range(5):
                layer(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = layer(x)
            graphs[name] = (g, out)
    torch.cuda.synchronize()
    result["graph"] = measure({name: g.replay for name, (g, _) in graphs.items()},
                              args.rounds, args.iters)
    x.normal_()
    for graph, out in graphs.values():
        graph.replay()
        torch.testing.assert_close(out, old(x), rtol=0, atol=0)
    for mode in ("eager", "graph"):
        print(mode, {k: v["median_us"] for k, v in result[mode].items()}, "us")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
