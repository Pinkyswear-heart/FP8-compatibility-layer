"""TFP8: NVIDIA FP8-compatible runtime (W8A16 demo).

FP8 weights are stored as uint8 codes + f32 scales. Fused kernels decode to FP16,
while the portable PyTorch backend decodes tiles to FP32. It saves memory and bandwidth; it does not fake
native FP8 throughput.
"""
__version__ = "0.2.0"

from .config import FP8Config
from .formats import (
    E2M5,
    E3M4,
    E4M3_IEEE,
    E4M3FN,
    E4M3FNUZ,
    E5M2,
    E5M2FNUZ,
    FORMATS,
    decode,
    encode,
    get_format,
    lut,
)
from .linear import FP8Linear
from .planner import plan, prepare_model, report, weight_bytes
from .quantize import dequantize_weight, quantize_weight

__all__ = ["FP8Config", "FP8Linear", "prepare_model", "plan", "report", "weight_bytes",
           "quantize_weight", "dequantize_weight", "decode", "encode", "lut", "get_format", "FORMATS",
           "E4M3FN", "E5M2", "E4M3FNUZ", "E5M2FNUZ", "E4M3_IEEE", "E3M4", "E2M5"]
