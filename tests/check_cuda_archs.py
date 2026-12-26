"""Cross-compile the three CUDA sources without loading foreign cubins on this GPU."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.cuda._utils import _nvrtc_compile
from tfp8 import _ext
import w4a16_formats as w4
import nvfp4_demo as nv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", default=["75", "80", "86"])
    targets = parser.parse_args().targets
    sources = [
        ("FP8", Path(_ext._SRC).read_text(encoding="utf-8"), _ext._NAMES),
        ("NVFP4", nv.NVFP4_CUDA_SRC, nv._KERNEL_NAMES),
        ("W4", w4.W4_CUDA_SRC, w4._W4_KERNEL_NAMES),
    ]
    failed = False
    for arch in targets:
        for label, src, names in sources:
            try:
                cubin, _ = _nvrtc_compile(src, names[0], arch, None, ["--std=c++17"])
                if not cubin:
                    raise RuntimeError("no binary generated")
                print(f"sm_{arch} {label}: {len(cubin)} bytes", flush=True)
            except RuntimeError as exc:
                failed = True
                print(f"sm_{arch} {label}: {exc}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
