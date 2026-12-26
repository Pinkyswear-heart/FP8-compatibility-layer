"""CUDA-event benchmark of FP8Linear, including weight decode on every invocation."""
import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import tfp8


def load_baseline(directory):
    """Import a second local tfp8 source tree under a distinct package name."""
    spec = importlib.util.spec_from_file_location("_baseline_tfp8", directory / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


def measure(calls, rounds, iters, flops):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start, end = events
    samples = {name: dict(samples_us=[], wall_us=[]) for name in calls}
    for call in calls.values():
        for _ in range(10):
            call()
    for event in events:
        event.record()
    torch.cuda.synchronize()
    names = list(calls)
    for i in range(rounds):
        for name in (names if i % 2 == 0 else reversed(names)):
            call = calls[name]
            before = perf_counter_ns()
            start.record()
            for _ in range(iters):
                call()
            end.record()
            end.synchronize()
            elapsed = perf_counter_ns() - before
            samples[name]["samples_us"].append(round(start.elapsed_time(end) * 1000 / iters, 3))
            samples[name]["wall_us"].append(round(elapsed / (1000 * iters), 3))
    for t in samples.values():
        t["median_us"] = median(t["samples_us"])
        t["median_wall_us"] = median(t["wall_us"])
        t["effective_tflops"] = flops / (t["median_us"] * 1.e6)
        t["median_wall_tflops"] = flops / (t["median_wall_us"] * 1.e6)
        t["overall_wall_tflops"] = flops * rounds / (sum(t["wall_us"]) * 1.e6)
    return samples


def breakdown(layer, x, rounds, iters):
    """Time the two actual operations separately, outside the FP8 measurement."""
    from unittest.mock import patch
    from tfp8 import _blas, _ext

    handle = _blas.current_handle(x.get_device())
    if handle is None:
        raise RuntimeError("breakdown requires the private cuBLAS path")
    with patch.object(_ext, "dequant_into", wraps=_ext.dequant_into) as decode, \
            patch.object(handle, "try_mm", wraps=handle.try_mm) as gemm:
        expected = layer(x)
    if not decode.call_count or decode.call_count != gemm.call_count:
        raise RuntimeError("breakdown requires direct FP16 output panels")
    panels = list(zip(decode.call_args_list, gemm.call_args_list))
    widths = [mm.args[2].size(1) for _, mm in panels]
    if (sum(widths) != expected.size(1)
            or len({dq.args[0].data_ptr() for dq, _ in panels}) != len(panels)
            or any(dq.args[0].data_ptr() != mm.args[1].data_ptr() for dq, mm in panels)):
        raise RuntimeError("breakdown needs disjoint, matching weight panels")
    out = torch.empty_like(expected)

    def unpack():
        for dq, _ in panels:
            _ext.dequant_into(*dq.args, **dq.kwargs)

    def multiply():
        offset = 0
        for (_, mm), width in zip(panels, widths):
            if not handle.try_mm(x, mm.args[1], out[:, offset:offset+width], **mm.kwargs):
                raise RuntimeError("cuBLAS rejected the captured layout")
            offset += width

    unpack()
    multiply()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    m, k = x.shape
    n = out.shape[1]
    mm_only = measure({"gemm_only": multiply}, rounds, iters, 2 * m * n * k)["gemm_only"]
    # Dequantization has no GEMM FLOP count. Report its duration only.
    unpack_us = measure({"decode": unpack}, rounds, iters, 0)["decode"]["samples_us"]
    return dict(transposed=all(mm.kwargs.get("transposed", False) for _, mm in panels),
                panel_widths=widths, gemm_only=mm_only,
                decode_median_us=median(unpack_us), decode_samples_us=unpack_us)


def benchmark(args, baseline, m, n, k, group):
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    src = torch.nn.Linear(k, n, device=x.device, dtype=x.dtype, bias=False)
    current = tfp8.FP8Linear.from_linear(src, group_size=group, nan_check=False,
                                         workspace_mb=args.workspace_mb)
    del src
    layers = {"current": current}
    if baseline is not None:
        layers["baseline"] = baseline.FP8Linear.from_fp8_checkpoint(
            current.qweight, current.weight_scale, out_dtype=x.dtype, nan_check=False,
            workspace_mb=args.workspace_mb)
    calls = {name: lambda layer=layer: layer(x) for name, layer in layers.items()}
    if args.reuse_output:
        copied = x.new_empty((m, n))
        direct = torch.empty_like(copied)
        calls["copy"] = lambda: copied.copy_(current(x))
        calls["decode_into"] = lambda: current.decode_into(x, direct)
    # Compare to a full FP32-output GEMM on the same decoded FP16 operands.
    w = current.dequantized_weight().half()
    ref = torch.mm(x, w.t(), out_dtype=torch.float32).half().float()
    del w
    outputs = {name: call().float() for name, call in calls.items()}
    if args.reuse_output:
        torch.testing.assert_close(outputs["current"], outputs["decode_into"], rtol=0, atol=0)
    norm = ref.norm()
    errors = {name: float((y - ref).norm() / norm) for name, y in outputs.items()}
    if not all(err < 0.0005 for err in errors.values()):
        raise AssertionError(errors)
    result = dict(M=m, N=n, K=k, group_size=current.group_size, rel_l2_vs_reference=errors)
    if "baseline" in layers:
        diff = outputs["current"] - outputs["baseline"]
        result.update(rel_l2_vs_baseline=float(diff.norm() / norm), max_abs_diff=float(diff.abs().max()))
        del diff
    del outputs, ref
    if args.graph:
        graphs = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name, call in calls.items():
                for _ in range(4):
                    call()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = call()
                graphs[name] = graph, out
        torch.cuda.current_stream().wait_stream(stream)
        x.neg_()
        for name, (graph, out) in graphs.items():
            graph.replay()
            # Compare against a fresh result. A second call to decode_into would
            # overwrite the captured buffer before the comparison.
            reference = current(x) if name in ("copy", "decode_into") else calls[name]()
            torch.testing.assert_close(out, reference, rtol=0, atol=0)
        x.neg_()
        calls = {name: graph.replay for name, (graph, _) in graphs.items()}
    timing = measure(calls, args.rounds, args.iters, 2 * m * n * k)
    for name, sample in timing.items():
        stats = layers.get(name, current).stats
        if stats["fallback"] or stats["torch"]:
            raise RuntimeError(f"{name} did not use CUDA kernels: {stats}")
        sample["backend"] = max(stats, key=stats.get)
    if "baseline" in layers:
        result["speedup"] = timing["baseline"]["median_us"] / timing["current"]["median_us"]
    if args.breakdown:
        result["isolated"] = control = breakdown(current, x, args.rounds, args.iters)
        print(f"Isolated decode {control['decode_median_us']:.2f} us, "
              f"FP16 GEMM only {control['gemm_only']['effective_tflops']:.2f} TFLOPS", flush=True)
    label = f"{m}x{n}x{k} G={current.group_size}"
    if m <= 128:
        print(label, {name: round(t["median_us"], 2) for name, t in timing.items()},
              "us per batch [GPU median]", "rel_l2", errors, flush=True)
    else:
        print(label, {name: [round(t[key], 2) for key in ("effective_tflops", "median_wall_tflops",
                                                          "overall_wall_tflops")] for name, t in timing.items()},
              "TFLOPS [GPU median, wall median, aggregate wall]", "rel_l2", errors, flush=True)
    return dict(**result, timings=timing)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="trusted local copy of a previous tfp8 package")
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--workspace-mb", type=int, default=32)
    parser.add_argument("--graph", action="store_true", help="time a captured single forward")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--reuse-output", action="store_true",
                       help="compare forward, copying into a buffer and direct decode_into for G=128")
    suite.add_argument("--square-only", action="store_true", help="only run 4096 cubed, per channel")
    suite.add_argument("--small-batches", action="store_true",
                       help="decode 1..8 tokens and test G=128 at 9, 12 and 16 tokens")
    suite.add_argument("--shape", type=int, nargs=4, action="append", metavar=("M", "N", "K", "G"),
                       help="repeat for custom projections, set G=K for per-channel scaling")
    parser.add_argument("--breakdown", action="store_true",
                        help="also measure decode and FP16 GEMM separately for the square projection")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.iters < 1 or args.workspace_mb < 0:
        parser.error("rounds and iters must be positive, workspace-mb must be nonnegative")
    for m, n, k, group in args.shape or []:
        if min(m, n, k, group) <= 0 or group % 32 or k % group:
            parser.error("--shape requires positive dimensions and a multiple of 32 for G that divides K")
    if args.breakdown and (not args.square_only or args.workspace_mb < 32 or args.graph):
        parser.error("--breakdown requires --square-only, at least 32 MiB and eager execution")
    packages = {"current": tfp8}
    if args.baseline:
        packages["baseline"] = load_baseline(args.baseline.resolve())
    for name, package in packages.items():
        if not package._ext.available():
            sys.exit(f"{name} needs the CUDA backend: {package._ext.last_error()}")
    torch.manual_seed(42)
    result = dict(date=datetime.now().isoformat(), gpu=torch.cuda.get_device_name(),
                  capability=torch.cuda.get_device_capability(), torch=torch.__version__,
                  cuda=torch.version.cuda, seed=42, fmt="E4M3FN", dtype="FP16", bias=False,
                  reduced_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                  **vars(args))
    print(result, flush=True)
    shapes = [(m, 4096, 4096, None) for m in (1024, 2048, 4096, 8192)]
    shapes.extend([(4096, 4096, 4096, 128), (4096, 11008, 4096, 128), (4096, 4096, 11008, 128)])
    if args.shape:
        shapes = args.shape
    elif args.reuse_output:
        shapes = [(m, 4096, 4096, 128) for m in (1, 2, 8, 16, 32, 64, 128)]
    elif args.square_only:
        shapes = [(4096, 4096, 4096, None)]
    elif args.small_batches:
        shapes = [(m, 4096, 4096, group) for group in (None, 128) for m in range(1, 9)]
        shapes.extend((m, 4096, 4096, 128) for m in (9, 12, 16))
    result["results"] = [benchmark(args, packages.get("baseline"), *shape) for shape in shapes]
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
