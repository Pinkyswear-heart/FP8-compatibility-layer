"""FP8 formats: bit-field decode, LUT construction, RNE + saturating encode.

Covers all standard machine learning FP8 formats:
  * e4m3fn   : OCP / NVIDIA Hopper·Ada·Blackwell (4e3m, bias=7, no inf, max=448, torch.float8_e4m3fn)
  * e5m2     : OCP / NVIDIA / IEEE-like          (5e2m, bias=15, inf+nan, max=57344, torch.float8_e5m2)
  * e4m3fnuz : PyTorch / AMD MI300 / Graphcore   (4e3m, bias=8, no inf, 0x80=NaN, max=240, torch.float8_e4m3fnuz)
  * e5m2fnuz : PyTorch / AMD MI300 / Graphcore   (5e2m, bias=16, no inf, 0x80=NaN, max=57344, torch.float8_e5m2fnuz)
  * e4m3_ieee: Classic IEEE-style E4M3           (4e3m, bias=7, inf+nan, max=240)
  * e3m4     : High-precision ML weight format   (3e4m, bias=3, no inf, max=30.0)
  * e2m5     : Ultra-high-precision weight fmt   (2e5m, bias=1, no inf, max=7.75)

Everything here is pure PyTorch and runs on CPU or CUDA; it is the numerical reference for
the CUDA kernels. Formats are never mixed: each has its own 256-entry FP16 LUT.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Fp8Format:
    name: str
    ebits: int
    mbits: int
    bias: int
    has_inf: bool                  # True for IEEE-like formats (e5m2, e4m3); False for FN / FNUZ
    max_finite: float
    torch_dtype: torch.dtype | None
    fnuz: bool = False             # True for FNUZ formats (no -0; 0x80 is the sole NaN, 0x7F/0xFF are finite)

    def is_nan(self, c: torch.Tensor) -> torch.Tensor:
        if self.fnuz:
            return c == 0x80
        e = (c >> self.mbits) & ((1 << self.ebits) - 1)
        m = c & ((1 << self.mbits) - 1)
        emax = (1 << self.ebits) - 1
        if self.has_inf:
            return (e == emax) & (m != 0)
        return (e == emax) & (m == (1 << self.mbits) - 1)


E4M3FN = Fp8Format("e4m3fn", 4, 3, 7, False, 448.0, torch.float8_e4m3fn, fnuz=False)
E5M2 = Fp8Format("e5m2", 5, 2, 15, True, 57344.0, torch.float8_e5m2, fnuz=False)
E4M3FNUZ = Fp8Format(
    "e4m3fnuz", 4, 3, 8, False, 240.0, getattr(torch, "float8_e4m3fnuz", None), fnuz=True
)
E5M2FNUZ = Fp8Format(
    "e5m2fnuz", 5, 2, 16, False, 57344.0, getattr(torch, "float8_e5m2fnuz", None), fnuz=True
)
E4M3_IEEE = Fp8Format("e4m3_ieee", 4, 3, 7, True, 240.0, None, fnuz=False)
E3M4 = Fp8Format("e3m4", 3, 4, 3, False, 30.0, None, fnuz=False)
E2M5 = Fp8Format("e2m5", 2, 5, 1, False, 7.75, None, fnuz=False)

FORMATS = {f.name: f for f in (E4M3FN, E5M2, E4M3FNUZ, E5M2FNUZ, E4M3_IEEE, E3M4, E2M5)}
FORMAT_ALIASES = {"e3m4fn": "e3m4", "e2m5fn": "e2m5"}


def get_format(fmt) -> Fp8Format:
    if isinstance(fmt, Fp8Format):
        return fmt
    if isinstance(fmt, str):
        key = FORMAT_ALIASES.get(fmt.lower(), fmt.lower())
        if key in FORMATS:
            return FORMATS[key]
    raise ValueError(f"unsupported FP8 format {fmt!r}; expected one of {sorted(FORMATS)}")


def decode(codes: torch.Tensor, fmt) -> torch.Tensor:
    """uint8 codes -> float32, from the bit fields (never an integer cast)."""
    f = get_format(fmt)
    c = codes.to(torch.int32)
    s = (c >> 7) & 1
    e = (c >> f.mbits) & ((1 << f.ebits) - 1)
    m = (c & ((1 << f.mbits) - 1)).float()
    sub = torch.ldexp(m, torch.full_like(e, 1 - f.bias - f.mbits))
    nrm = torch.ldexp(m + (1 << f.mbits), e - f.bias - f.mbits)
    v = torch.where(e == 0, sub, nrm)
    if f.has_inf:
        v = torch.where((e == (1 << f.ebits) - 1) & ((c & ((1 << f.mbits) - 1)) == 0),
                        torch.full_like(v, float("inf")), v)
    v = torch.where(f.is_nan(c), torch.full_like(v, float("nan")), v)
    return torch.where(s == 1, -v, v)


_LUT_CACHE = {}


def _dev_key(device) -> str:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(d)


def lut(fmt, device="cpu") -> torch.Tensor:
    """256-entry fp16 table. Every FP8 value (incl. subnormals, +-0, NaN, inf) is exact in fp16."""
    f = get_format(fmt)
    key = (f.name, _dev_key(device))
    if key not in _LUT_CACHE:
        _LUT_CACHE[key] = decode(torch.arange(256, dtype=torch.uint8), f).half().to(device)
    return _LUT_CACHE[key]


_THRESHOLD_CACHE = {}


def _rounding_thresholds(f: Fp8Format, device, dtype):
    """Last input rounding down at each boundary between adjacent positive codes."""
    key = (f, _dev_key(device), dtype)
    if key not in _THRESHOLD_CACHE:
        # Finite non-negative codes are consecutive from zero. Every midpoint is
        # exactly representable in FP32. searchsorted(left) gives ties to the
        # lower code, so shift the odd lower codes' thresholds down by one ULP.
        values = decode(torch.arange(128, dtype=torch.uint8, device="cpu"), f)
        values = values[torch.isfinite(values)].to(dtype)
        mid = (values[:-1] + values[1:]) * 0.5
        odd = mid[1::2]
        odd.copy_(torch.nextafter(odd, torch.zeros_like(odd)))
        _THRESHOLD_CACHE[key] = mid.to(device)
    return _THRESHOLD_CACHE[key]


def encode(x: torch.Tensor, fmt) -> torch.Tensor:
    """Round to nearest even, saturating infinities and overflow to the maximum finite code."""
    f = get_format(fmt)
    # Preserve FP64 values immediately adjacent to a tie. Lower precision
    # inputs are exact in FP32, so no full-sized FP64 intermediates are needed.
    xf = x if x.dtype == torch.float64 else x.float()
    thresholds = _rounding_thresholds(f, x.device, xf.dtype)
    q = torch.searchsorted(thresholds, xf.abs().contiguous(), out_int32=True).to(torch.uint8)
    negative = torch.signbit(xf)
    if f.fnuz:
        negative.logical_and_(q != 0)  # FNUZ reserves 0x80 for NaN.
    q.bitwise_or_(negative.to(torch.uint8) << 7)
    nan_code = 0x80 if f.fnuz else (0x7E if f.has_inf else 0x7F)
    return q.masked_fill_(torch.isnan(xf), nan_code)
