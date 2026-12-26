"""Unified 4-bit (W4A16) Machine Learning Formats with NVRTC and PyTorch backends.

Supported 4-bit ML formats:
  * nvfp4     : NVIDIA Blackwell NVFP4 — FP4 E2M1 + G=16 FP8 E4M3FN block scale + FP32 global scale (4.50 b/w)
                (delegates to demos/nvfp4_demo.NVFP4Linear with specialized GEMV and Tensor Core kernels)
  * mxfp4     : OCP Microscaling MXFP4 — FP4 E2M1 + G=32 E8M0 power-of-two block scale (4.25 b/w)
  * nf4       : QLoRA NormalFloat4 (bitsandbytes) — 16 Gaussian quantiles + G={32,64,128} FP16 scale
  * int4_sym  : GPTQ / llama.cpp Q4_0 style symmetric INT4 [-7..+7] + G={32,64,128} FP16 scale
  * int4_asym : AWQ / GPTQ-asym / MLX Q4_1 style asymmetric UINT4 [0..15] + G={32,64,128} FP16 (scale, min)

The accelerated kernels compile at runtime via NVRTC. GTX 10/16 use tiled PyTorch decoding.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEMOS_DIR = ROOT_DIR / "demos"
for p in (str(ROOT_DIR), str(DEMOS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn

from tfp8 import _ext
from tfp8._chunked import (
    chunked_backward_dx,
    chunked_linear,
    codebook,
    frozen_linear_apply,
    portable_backward_dx,
    portable_linear,
)
from nvfp4_demo import E2M1_CUDA_SRC, E2M1_LUT, E2M1_PAIRS, NVFP4Linear, fp4_tc_tile, pack_e2m1
from nvfp4_demo import _load_kernels as _fp4_kernels

# Exact bitsandbytes / QLoRA NF4 16-level codebook (information-theoretically optimal for N(0,1))
NF4_LEVELS = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]
NF4_LUT = torch.tensor(NF4_LEVELS, dtype=torch.float32)

W4_FORMATS = ("nvfp4", "mxfp4", "nf4", "int4_sym", "int4_asym")

W4_CUDA_SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;

// Exact QLoRA NF4 16-level codebook in FP32 and midpoint thresholds for RNE-style nearest quantization
__constant__ float c_nf4[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};

__constant__ float c_nf4_mid[15] = {
    -0.8480964004993439f,
    -0.6106329262256622f,
    -0.4599952697753906f,
    -0.33967943489551544f,
    -0.23460740596055984f,
    -0.13791173323988914f,
    -0.045525018125772476f,
     0.03979014977812767f,
     0.1202552504837513f,
     0.2035212516784668f,
     0.2920137718319893f,
     0.3893125355243683f,
     0.5016634166240692f,
     0.6427869200706482f,
     0.8614784181118011f
};

__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ u8 ld_cs_u8(const void* p) {
    unsigned v;
    asm volatile("ld.global.cs.u8 %0, [%1];\n" : "=r"(v) : "l"(p));
    return static_cast<u8>(v);
}

""" + E2M1_CUDA_SRC + r"""
__device__ __forceinline__ u8 enc1_e2m1_rne(float v) {
    unsigned s = signbit(v) ? 8u : 0u;
    float a = fabsf(v);
    unsigned m = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
               + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f);
    return static_cast<u8>(s | m);
}

__device__ __forceinline__ u8 enc1_nf4(float v) {
    // 15 comparisons -> exact index 0..15 in c_nf4 (branchless sum)
    unsigned idx = 0u;
#pragma unroll
    for (int i = 0; i < 15; ++i) idx += (v > c_nf4_mid[i]);
    return static_cast<u8>(idx);
}

__device__ __forceinline__ float dec_e8m0_f32(u8 e) {
    if (e == 255u) return __int_as_float(0x7FC00000);
    return __uint_as_float(((unsigned)e) << 23);
}

__device__ __forceinline__ u8 enc_e8m0_ceil(float s) {
    if (s <= 0.f) return 0u;
    // Exact power-of-two ceil exponent for positive normal float32
    float sc = fmaxf(s, __uint_as_float(0x00800000u));
    unsigned u = __float_as_uint(sc);
    unsigned exp = ((u + 0x007FFFFFu) >> 23) & 0xFFu;
    if (exp > 254u) exp = 254u;
    return static_cast<u8>(exp);
}

// ------------------------------------------------------------------ 1. Fused GPU Quantizers
// Eight lanes per scale. Each warp issues coalesced loads for four groups
// instead of 32 scalar loads per lane with a 64-byte stride.
extern "C" __global__ void w4_quant_mxfp4(const __half* __restrict__ w, u8* __restrict__ qw,
                                          u8* __restrict__ sc, int num_blocks) {
    const int b = blockIdx.x * 16 + threadIdx.x / 8;
    if (b >= num_blocks) return;
    const int lane = threadIdx.x & 7;
    const unsigned mask = 255u << (threadIdx.x & 24);
    const u64 i = (u64)b * 8 + lane;
    uint2 raw = reinterpret_cast<const uint2*>(w)[i];
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float peak = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(c.x), fabsf(c.y)));
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 8));
    u8 e = peak > 0.f ? enc_e8m0_ceil(peak / 6.f) : 0;
    if (!lane) sc[b] = e;
    unsigned packed = 0;
    if (e) {
        // The reciprocal of a power-of-two scale is exact for FP16 inputs.
        float inv = __uint_as_float((254u - e) << 23);
        packed = enc1_e2m1_rne(a.x * inv) | (enc1_e2m1_rne(a.y * inv) << 4)
               | (enc1_e2m1_rne(c.x * inv) << 8) | (enc1_e2m1_rne(c.y * inv) << 12);
    }
    reinterpret_cast<unsigned short*>(qw)[i] = (unsigned short)packed;
}

// NF4: 1 warp per group (supports G = 32, 64, 128)
extern "C" __global__ void w4_quant_nf4(const __half* __restrict__ w, u8* __restrict__ qw,
                                        __half* __restrict__ sc, int num_groups, int G) {
    const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gid >= num_groups) return;
    const int lane = threadIdx.x & 31;
    const __half* wp = w + (u64)gid * (u64)G;
    u8* qp = qw + (u64)gid * (u64)(G >> 1);
    const int pairs_per_lane = G >> 6; // G=32 -> 0 (special), G=64 -> 1, G=128 -> 2
    float amax = 0.f;
    for (int i = lane; i < G; i += 32) amax = fmaxf(amax, fabsf(__half2float(wp[i])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __half sc_h = __float2half_rn(amax);
    float sc_f = __half2float(sc_h);
    if (lane == 0) sc[gid] = sc_h;
    (void)pairs_per_lane;
    const int npairs = G >> 1;
    for (int p = lane; p < npairs; p += 32) {
        float v0 = __half2float(wp[2 * p]);
        float v1 = __half2float(wp[2 * p + 1]);
        u8 q0 = (sc_f > 0.f) ? enc1_nf4(v0 / sc_f) : 7u;
        u8 q1 = (sc_f > 0.f) ? enc1_nf4(v1 / sc_f) : 7u;
        qp[p] = static_cast<u8>(q0 | (q1 << 4));
    }
}

// INT4 Symmetric [-7..+7] stored as unsigned nibble q + 8 in [1..15] (0 -> 8)
extern "C" __global__ void w4_quant_int4_sym(const __half* __restrict__ w, u8* __restrict__ qw,
                                             __half* __restrict__ sc, int num_groups, int G) {
    const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gid >= num_groups) return;
    const int lane = threadIdx.x & 31;
    const __half* wp = w + (u64)gid * (u64)G;
    u8* qp = qw + (u64)gid * (u64)(G >> 1);
    float amax = 0.f;
    for (int i = lane; i < G; i += 32) amax = fmaxf(amax, fabsf(__half2float(wp[i])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __half sc_h = __float2half_rn(amax / 7.0f);
    float sc_f = __half2float(sc_h);
    if (lane == 0) sc[gid] = sc_h;
    const int npairs = G >> 1;
    for (int p = lane; p < npairs; p += 32) {
        float v0 = __half2float(wp[2 * p]);
        float v1 = __half2float(wp[2 * p + 1]);
        int i0 = (sc_f > 0.f) ? (int)rintf(fminf(fmaxf(v0 / sc_f, -7.0f), 7.0f)) : 0;
        int i1 = (sc_f > 0.f) ? (int)rintf(fminf(fmaxf(v1 / sc_f, -7.0f), 7.0f)) : 0;
        qp[p] = static_cast<u8>((i0 + 8) | ((i1 + 8) << 4));
    }
}

// INT4 Asymmetric uint4 [0..15]: w ≈ q * scale + min_val
extern "C" __global__ void w4_quant_int4_asym(const __half* __restrict__ w, u8* __restrict__ qw,
                                              __half* __restrict__ sc, __half* __restrict__ mn,
                                              int num_groups, int G) {
    const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gid >= num_groups) return;
    const int lane = threadIdx.x & 31;
    const __half* wp = w + (u64)gid * (u64)G;
    u8* qp = qw + (u64)gid * (u64)(G >> 1);
    float vmin = 1e30f, vmax = -1e30f;
    for (int i = lane; i < G; i += 32) {
        float v = __half2float(wp[i]);
        vmin = fminf(vmin, v);
        vmax = fmaxf(vmax, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xffffffff, vmin, o));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, o));
    }
    __half mn_h = __float2half_rn(vmin);
    float mn_f = __half2float(mn_h);
    float span = fmaxf(vmax - mn_f, 0.f);
    __half sc_h = __float2half_rn(span / 15.0f);
    float sc_f = __half2float(sc_h);
    if (lane == 0) {
        sc[gid] = sc_h;
        mn[gid] = mn_h;
    }
    const int npairs = G >> 1;
    for (int p = lane; p < npairs; p += 32) {
        float v0 = __half2float(wp[2 * p]);
        float v1 = __half2float(wp[2 * p + 1]);
        int q0 = (sc_f > 0.f) ? (int)rintf(fminf(fmaxf((v0 - mn_f) / sc_f, 0.0f), 15.0f)) : 0;
        int q1 = (sc_f > 0.f) ? (int)rintf(fminf(fmaxf((v1 - mn_f) / sc_f, 0.0f), 15.0f)) : 0;
        qp[p] = static_cast<u8>(q0 | (q1 << 4));
    }
}

// ------------------------------------------------------------------ 2. Unified 16-element Decode Helper
// FMT: 0 = MXFP4, 1 = NF4, 2 = INT4_SYM, 3 = INT4_ASYM
template <int FMT>
__device__ __forceinline__ void decode16_f32(uint2 raw, float sc, float mn, const float* __restrict__ s_nf4, float out[16]) {
    const u8 bytes[8] = {
        static_cast<u8>(raw.x & 0xFFu),         static_cast<u8>((raw.x >> 8) & 0xFFu),
        static_cast<u8>((raw.x >> 16) & 0xFFu), static_cast<u8>((raw.x >> 24) & 0xFFu),
        static_cast<u8>(raw.y & 0xFFu),         static_cast<u8>((raw.y >> 8) & 0xFFu),
        static_cast<u8>((raw.y >> 16) & 0xFFu), static_cast<u8>((raw.y >> 24) & 0xFFu),
    };
    if constexpr (FMT == 0) {
        unsigned halves[8];
        decode16_e2m1(raw, halves);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned h = halves[i];
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
            out[2 * i]     = f.x * sc;
            out[2 * i + 1] = f.y * sc;
        }
    } else if constexpr (FMT == 1) {
        // NF4: shared-memory 16-entry quantile LUT (avoids constant-cache warp serialization) * sc
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[2 * i]     = s_nf4[bytes[i] & 15u] * sc;
            out[2 * i + 1] = s_nf4[bytes[i] >> 4] * sc;
        }
    } else if constexpr (FMT == 2) {
        // INT4_SYM: (q - 8) * sc
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[2 * i]     = ((float)(int)(bytes[i] & 15u) - 8.0f) * sc;
            out[2 * i + 1] = ((float)(int)(bytes[i] >> 4) - 8.0f) * sc;
        }
    } else {
        // INT4_ASYM: fmaf(q, sc, mn)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[2 * i]     = fmaf((float)(int)(bytes[i] & 15u), sc, mn);
            out[2 * i + 1] = fmaf((float)(int)(bytes[i] >> 4), sc, mn);
        }
    }
}

template <int FMT>
__device__ __forceinline__ void load_group_params(const void* sc_ptr, const void* mn_ptr,
                                                  u64 idx, float& sc, float& mn) {
    if constexpr (FMT == 0) {
        sc = dec_e8m0_f32(ld_cs_u8(reinterpret_cast<const u8*>(sc_ptr) + idx));
        mn = 0.f;
    } else if constexpr (FMT == 3) {
        sc = __half2float(__ldg(reinterpret_cast<const __half*>(sc_ptr) + idx));
        mn = __half2float(__ldg(reinterpret_cast<const __half*>(mn_ptr) + idx));
    } else {
        sc = __half2float(__ldg(reinterpret_cast<const __half*>(sc_ptr) + idx));
        mn = 0.f;
    }
}

// ------------------------------------------------------------------ 3. Coalesced W4A16 GEMV (M = 1..8)
// 4 warps/block, 2 output rows/warp (8 rows/block), 512 elements per warp step (16 per lane).
template <int FMT, int MT>
__device__ void w4_gemv_impl(const __half* __restrict__ x, const u8* __restrict__ qw,
                             const void* __restrict__ sc_ptr, const void* __restrict__ mn_ptr,
                             const float* __restrict__ bias, __half* __restrict__ y,
                             int M, int N, int K, int G, int has_bias) {
    __shared__ float s_nf4[FMT == 1 ? 16 : 1];
    if constexpr (FMT == 1) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = c_nf4[threadIdx.x];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;

    float acc[2][MT];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    const int halfK = K >> 1;
    const int ng = K / G;
    const int g_shift = __ffs(G) - 1;

    for (int k0 = 0; k0 < K; k0 += 512) {
        const int col = k0 + (lane << 4);
        if (col >= K) break;
        const int g = col >> g_shift;
        uint2 raw[2];
        float sc[2], mn[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int n = n0 + r;
            if (n < N) {
                raw[r] = ld_cs_u2(qw + (u64)n * halfK + (col >> 1));
                load_group_params<FMT>(sc_ptr, mn_ptr, (u64)n * ng + g, sc[r], mn[r]);
            } else {
                raw[r] = make_uint2(0, 0);
                sc[r] = 0.f; mn[r] = 0.f;
            }
        }
        float wf[2][16];
        decode16_f32<FMT>(raw[0], sc[0], mn[0], s_nf4, wf[0]);
        decode16_f32<FMT>(raw[1], sc[1], mn[1], s_nf4, wf[1]);

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || m < M) {
                const __half* xp = x + (u64)m * K + col;
                uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
                uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                const unsigned xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float xf[16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xv[i]));
                    xf[2 * i] = f.x; xf[2 * i + 1] = f.y;
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float p = 0.f;
#pragma unroll
                    for (int t = 0; t < 16; ++t) p = fmaf(xf[t], wf[r][t], p);
                    acc[r][m] += p;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][m] += __shfl_xor_sync(0xffffffff, acc[r][m], o);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int n = n0 + r;
            if (n >= N) continue;
            const float bv = has_bias ? bias[n] : 0.f;
            for (int m = 0; m < M; ++m) y[(u64)m * N + n] = __float2half_rn(acc[r][m] + bv);
        }
    }
}

#define W4_GEMV_DEF(NAME, FMT, MT) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const __half* x, const u8* qw, const void* sc, const void* mn, \
    const float* bias, __half* y, int M, int N, int K, int G, int has_bias) { \
    w4_gemv_impl<FMT, MT>(x, qw, sc, mn, bias, y, M, N, K, G, has_bias); \
}

W4_GEMV_DEF(w4_gemv_mxfp4_m1,     0, 1)
W4_GEMV_DEF(w4_gemv_mxfp4_m4,     0, 4)
W4_GEMV_DEF(w4_gemv_mxfp4_m8,     0, 8)
W4_GEMV_DEF(w4_gemv_nf4_m1,       1, 1)
W4_GEMV_DEF(w4_gemv_nf4_m4,       1, 4)
W4_GEMV_DEF(w4_gemv_nf4_m8,       1, 8)
W4_GEMV_DEF(w4_gemv_int4_sym_m1,  2, 1)
W4_GEMV_DEF(w4_gemv_int4_sym_m4,  2, 4)
W4_GEMV_DEF(w4_gemv_int4_sym_m8,  2, 8)
W4_GEMV_DEF(w4_gemv_int4_asym_m1, 3, 1)
W4_GEMV_DEF(w4_gemv_int4_asym_m4, 3, 4)
W4_GEMV_DEF(w4_gemv_int4_asym_m8, 3, 8)

// ------------------------------------------------------------------ 4. Fast Chunked Dequant to FP16
template <int FMT>
__device__ void w4_dequant_impl(const u8* __restrict__ qw, const void* __restrict__ sc_ptr,
                                const void* __restrict__ mn_ptr, __half* __restrict__ out,
                                int N, int K, int G) {
    __shared__ float s_nf4[FMT == 1 ? 16 : 1];
    if constexpr (FMT == 1) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = c_nf4[threadIdx.x];
        __syncthreads();
    }
    const int nchunk = K >> 4;
    const int halfK = K >> 1;
    const int ng = K / G;
    const int g_shift = __ffs(G) - 1;
    for (int n = blockIdx.y; n < N; n += gridDim.y) {
        const u8* qrow = qw + (u64)n * halfK;
        __half* orow = out + (u64)n * K;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nchunk; c += gridDim.x * blockDim.x) {
            const int col = c << 4;
            uint2 raw = ld_cs_u2(qrow + (col >> 1));
            float sc, mn;
            load_group_params<FMT>(sc_ptr, mn_ptr, (u64)n * ng + (col >> g_shift), sc, mn);
            float wf[16];
            decode16_f32<FMT>(raw, sc, mn, s_nf4, wf);
            unsigned o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 v = __floats2half2_rn(wf[2 * i], wf[2 * i + 1]);
                o[i] = *reinterpret_cast<const unsigned*>(&v);
            }
            __half* dst = orow + col;
            *reinterpret_cast<uint4*>(dst)     = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    }
}

extern "C" __global__ void w4_dequant_mxfp4(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_impl<0>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void w4_dequant_nf4(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_impl<1>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void w4_dequant_int4_sym(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_impl<2>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void w4_dequant_int4_asym(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_impl<3>(qw, sc, mn, out, N, K, G); }

// Transposed 32x64 W4A16 decode directly into [K,N] for cuBLAS NN (zero transpose smem).
template <int FMT>
__device__ void w4_dequant_t_impl(const u8* __restrict__ qw, const void* __restrict__ sc_ptr,
                                  const void* __restrict__ mn_ptr, __half* __restrict__ out,
                                  int N, int K, int G) {
    __shared__ float s_nf4[FMT == 1 ? 16 : 1];
    if constexpr (FMT == 1) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = c_nf4[threadIdx.x];
        __syncthreads();
    }
    const int n = blockIdx.x * 32 + (threadIdx.x >> 2);
    const int k = blockIdx.y * 64 + (threadIdx.x & 3) * 16;
    const int ng = K / G;
    const int g_shift = __ffs(G) - 1;
    uint2 raw = ld_cs_u2(qw + (u64)n * (K >> 1) + (k >> 1));
    float sc, mn;
    load_group_params<FMT>(sc_ptr, mn_ptr, (u64)n * ng + (k >> g_shift), sc, mn);
    float wf[16];
    decode16_f32<FMT>(raw, sc, mn, s_nf4, wf);
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half2 v = __floats2half2_rn(wf[2 * i], wf[2 * i + 1]);
        h[i] = *reinterpret_cast<const unsigned*>(&v);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned peer = __shfl_xor_sync(0xffffffff, h[i], 4);
        const unsigned v = __byte_perm(h[i], peer, (n & 1) ? 0x3276 : 0x5410);
        __half* dst = out + (u64)(k + 2 * i + (n & 1)) * N + (n & ~1);
        *reinterpret_cast<unsigned*>(dst) = v;
    }
}

extern "C" __global__ void __launch_bounds__(128) w4_dequant_mxfp4_t(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_t_impl<0>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void __launch_bounds__(128) w4_dequant_nf4_t(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_t_impl<1>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void __launch_bounds__(128) w4_dequant_int4_sym_t(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_t_impl<2>(qw, sc, mn, out, N, K, G); }
extern "C" __global__ void __launch_bounds__(128) w4_dequant_int4_asym_t(const u8* qw, const void* sc, const void* mn, __half* out, int N, int K, int G)
    { w4_dequant_t_impl<3>(qw, sc, mn, out, N, K, G); }
"""

_W4_KERNEL_NAMES = [
    "w4_quant_mxfp4", "w4_quant_nf4", "w4_quant_int4_sym", "w4_quant_int4_asym",
    "w4_gemv_mxfp4_m1", "w4_gemv_mxfp4_m4", "w4_gemv_mxfp4_m8",
    "w4_gemv_nf4_m1", "w4_gemv_nf4_m4", "w4_gemv_nf4_m8",
    "w4_gemv_int4_sym_m1", "w4_gemv_int4_sym_m4", "w4_gemv_int4_sym_m8",
    "w4_gemv_int4_asym_m1", "w4_gemv_int4_asym_m4", "w4_gemv_int4_asym_m8",
    "w4_dequant_mxfp4", "w4_dequant_nf4", "w4_dequant_int4_sym", "w4_dequant_int4_asym",
    "w4_dequant_mxfp4_t", "w4_dequant_nf4_t", "w4_dequant_int4_sym_t", "w4_dequant_int4_asym_t",
]

_K_Q_MX = ("t", "t", "t", "i")
_K_Q_G = ("t", "t", "t", "i", "i")
_K_Q_ASYM = ("t", "t", "t", "t", "i", "i")
_K_GEMV = ("t", "t", "t", "t", "t", "t", "i", "i", "i", "i", "i")
_K_DEQ = ("t", "t", "t", "t", "i", "i", "i")


load_w4_kernels = _ext.KernelGroup(W4_CUDA_SRC, _W4_KERNEL_NAMES)
_launch_w4 = load_w4_kernels.launch


def audit_w4_kernels() -> list[dict]:
    """Return register / local-spill / smem stats for every W4A16 kernel."""
    funcs = load_w4_kernels()
    if not funcs:
        return []
    from torch.cuda._utils import _get_gpu_runtime_library
    lib = _get_gpu_runtime_library()
    cuFuncGetAttribute = lib.cuFuncGetAttribute
    cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    cuFuncGetAttribute.restype = ctypes.c_int
    out = []
    for name in _W4_KERNEL_NAMES:
        fn = funcs[name]
        vs = []
        for attr in (4, 3, 1):
            v = ctypes.c_int()
            assert cuFuncGetAttribute(ctypes.byref(v), attr, fn) == 0
            vs.append(v.value)
        out.append({"name": name, "regs": vs[0], "local_b": vs[1], "smem_b": vs[2]})
    return out


class W4A16Linear(nn.Module):
    """Drop-in 4-bit Linear supporting MXFP4, NF4 (QLoRA), INT4-Sym, and INT4-Asym."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        fmt: str = "nf4",
        group_size: int | None = None,
        bias: bool = True,
        workspace_mb: int = 32,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        if fmt not in ("mxfp4", "nf4", "int4_sym", "int4_asym"):
            raise ValueError(f"W4A16Linear supports mxfp4/nf4/int4_sym/int4_asym (use NVFP4Linear for nvfp4), got {fmt!r}")
        if fmt == "mxfp4":
            G = 32
        elif group_size is None:
            G = 64 if fmt == "nf4" else 128
        else:
            G = int(group_size)
        if G not in (32, 64, 128):
            raise ValueError(f"group_size must be 32, 64, or 128; got {G}")
        if in_features % G != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={G}")

        self.in_features = in_features
        self.out_features = out_features
        self.fmt = fmt
        self.group_size = G
        self.workspace_mb = workspace_mb
        ng = in_features // G

        self.register_buffer("qweight", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device))
        sc_dtype = torch.uint8 if fmt == "mxfp4" else torch.float16
        self.register_buffer("scales", torch.empty(out_features, ng, dtype=sc_dtype, device=device))
        if fmt == "int4_asym":
            self.register_buffer("mins", torch.empty(out_features, ng, dtype=torch.float16, device=device))
        else:
            self.register_buffer("mins", None)
        if bias:
            self.register_buffer("bias_f32", torch.zeros(out_features, dtype=torch.float32, device=device))
        else:
            self.register_buffer("bias_f32", None)
        self._prepared = None

    @classmethod
    def from_linear(
        cls,
        lin: nn.Linear,
        fmt: str = "nf4",
        group_size: int | None = None,
        workspace_mb: int = 32,
    ) -> nn.Module:
        if fmt == "nvfp4":
            return NVFP4Linear.from_linear(lin, workspace_mb=workspace_mb)
        N, K = lin.weight.shape
        dev = lin.weight.device
        m = cls(K, N, fmt=fmt, group_size=group_size, bias=lin.bias is not None, workspace_mb=workspace_mb, device=dev)
        w16 = lin.weight.data.half().contiguous()
        ng = K // m.group_size
        num_groups = N * ng
        if not w16.is_cuda or not load_w4_kernels(w16.get_device()):
            m._quantize_torch(w16)
        elif fmt == "mxfp4":
            w16 = _ext._aligned_contig(w16, 8)
            _launch_w4("w4_quant_mxfp4", ((num_groups + 15) // 16, 1, 1), (128, 1, 1),
                       [w16, m.qweight, m.scales, num_groups], _K_Q_MX)
        elif fmt == "nf4":
            _launch_w4("w4_quant_nf4", ((num_groups + 3) // 4, 1, 1), (128, 1, 1),
                       [w16, m.qweight, m.scales, num_groups, m.group_size], _K_Q_G)
        elif fmt == "int4_sym":
            _launch_w4("w4_quant_int4_sym", ((num_groups + 3) // 4, 1, 1), (128, 1, 1),
                       [w16, m.qweight, m.scales, num_groups, m.group_size], _K_Q_G)
        elif fmt == "int4_asym":
            _launch_w4("w4_quant_int4_asym", ((num_groups + 3) // 4, 1, 1), (128, 1, 1),
                       [w16, m.qweight, m.scales, m.mins, num_groups, m.group_size], _K_Q_ASYM)
        if lin.bias is not None:
            m.bias_f32.copy_(lin.bias.data.float())
        return m

    def _quantize_torch(self, w):
        rows = max(1, (1 << 20) // self.in_features)
        if self.fmt == "nf4":
            levels = NF4_LUT.to(w.device)
            mid = (levels[:-1] + levels[1:]) * 0.5
        for i in range(0, self.out_features, rows):
            sl = slice(i, i + rows)
            v = w[sl].float().reshape(-1, self.in_features // self.group_size, self.group_size)
            peak = v.abs().amax(-1)
            if self.fmt == "mxfp4":
                exp = torch.ceil(torch.log2(peak / 6)).clamp(-127, 127)
                self.scales[sl].copy_(exp + 127)
                denom = torch.where(peak > 0, torch.exp2(exp), 1.0)
                self.qweight[sl].copy_(pack_e2m1(v / denom.unsqueeze(-1)))
                continue
            if self.fmt == "int4_asym":
                low = v.amin(-1)
                self.mins[sl].copy_(low)
                v = v - low.unsqueeze(-1)
                peak = v.amax(-1) / 15
            elif self.fmt == "int4_sym":
                peak = peak / 7
            self.scales[sl].copy_(peak)
            scale = self.scales[sl].float().unsqueeze(-1)
            norm = torch.where(scale > 0, v / scale, 0.0)
            if self.fmt == "nf4":
                codes = torch.bucketize(norm, mid)
            elif self.fmt == "int4_sym":
                codes = norm.round().clamp(-7, 7) + 8
            else:
                codes = norm.round().clamp(0, 15)
            pairs = codes.byte().reshape(v.shape[0], -1, 2)
            self.qweight[sl].copy_(pairs[..., 0] | (pairs[..., 1] << 4))

    def _decode(self, start, end):
        qw = self.qweight[start:end]
        scale = self.scales[start:end].float().unsqueeze(-1)
        if self.fmt == "mxfp4":
            pairs = codebook(E2M1_PAIRS, qw.device)[qw.long()]
            return (pairs.reshape(end - start, -1, 32) * torch.exp2(scale - 127)).flatten(1)
        codes = torch.stack((qw & 15, qw >> 4), -1).reshape(end - start, -1, self.group_size)
        if self.fmt == "nf4":
            values = codebook(NF4_LUT, qw.device)[codes.long()]
        elif self.fmt == "int4_sym":
            values = codes.float() - 8
        else:
            return (codes.float() * scale + self.mins[start:end, :, None]).flatten(1)
        return (values * scale).flatten(1)

    def weight_bytes(self) -> int:
        b = self.qweight.numel() + self.scales.numel() * self.scales.element_size()
        if self.mins is not None:
            b += self.mins.numel() * self.mins.element_size()
        if self.bias_f32 is not None:
            b += self.bias_f32.numel() * 4
        return b

    def bits_per_weight(self) -> float:
        meta = self.scales.numel() * self.scales.element_size()
        if self.mins is not None:
            meta += self.mins.numel() * self.mins.element_size()
        return 4.0 + 8.0 * meta / (self.out_features * self.in_features)

    def dequantize_ref(self) -> torch.Tensor:
        """Exact FP64 reference dequantization for verification and SNR calculation."""
        N, K, G = self.out_features, self.in_features, self.group_size
        qw = self.qweight.to(torch.int64)
        lo = qw & 0xF
        hi = (qw >> 4) & 0xF
        nibs = torch.stack([lo, hi], dim=-1).reshape(N, K // G, G)
        if self.fmt == "mxfp4":
            lut = E2M1_LUT.to(self.qweight.device, dtype=torch.float64)
            e = self.scales.to(torch.int32)
            sc = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e - 127)
            sc = torch.where(e == 255, torch.full_like(sc, float("nan")), sc)
            return (lut[nibs] * sc.unsqueeze(-1)).reshape(N, K)
        if self.fmt == "nf4":
            lut = NF4_LUT.to(self.qweight.device, dtype=torch.float64)
            sc = self.scales.double().unsqueeze(-1)
            return (lut[nibs] * sc).reshape(N, K)
        if self.fmt == "int4_sym":
            sc = self.scales.double().unsqueeze(-1)
            return ((nibs.double() - 8.0) * sc).reshape(N, K)
        # int4_asym
        sc = self.scales.double().unsqueeze(-1)
        mn = self.mins.double().unsqueeze(-1)
        return (nibs.double() * sc + mn).reshape(N, K)

    def _apply(self, fn, recurse=True):
        self._prepared = None
        # The kernels read bias as float*, even after an enclosing model.half().
        # Keep all packed buffer types and preserve the original FP32 values.
        def apply_buffer(t):
            result = fn(t)
            if result.dtype != t.dtype:
                return t.to(device=result.device)
            return result

        return super()._apply(apply_buffer, recurse=recurse)

    def _ensure_prepared(self):
        if self._prepared is None:
            drv = _ext._driver()
            dev = self.qweight.get_device()
            funcs = load_w4_kernels(dev)
            holders, arr = _ext._holders(drv["ctypes"], _K_GEMV)
            mn = self.mins if self.mins is not None else self.scales
            b = self.bias_f32 if self.bias_f32 is not None else self.scales
            for h, a in zip(
                holders,
                [None, self.qweight, self.scales, mn, b, None, 0, self.out_features,
                 self.in_features, self.group_size, int(self.bias_f32 is not None)],
            ):
                h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
            fn_m1 = funcs[f"w4_gemv_{self.fmt}_m1"]
            m1_fast = None
            fast = getattr(torch._C, "_FastCudaLauncher", None)
            if fast is not None:
                try:
                    m1_fast = fast(fn_m1.value, 4, 0, "OOOOOOiiiii", 0)
                except (AttributeError, TypeError, RuntimeError):
                    pass
            m1_info = (dev, (self.out_features + 7) // 8, (1, self.out_features),
                       (self.out_features, 1), fn_m1, m1_fast,
                       self.qweight, self.scales, mn, b, int(self.bias_f32 is not None))
            self._prepared = (drv["launch"], drv["stream"], funcs, holders, arr,
                              holders[0], holders[5], holders[6], m1_info)
        return self._prepared

    @torch.no_grad()
    def _backward_dx(self, grad_output: torch.Tensor, x_shape, x_dtype) -> torch.Tensor:
        """Compute input gradient dX = grad_output @ W for frozen-weight W4A16 QLoRA training."""
        if grad_output.device != self.qweight.device:
            raise ValueError(f"grad_output on {grad_output.device}, weights on {self.qweight.device}")
        if grad_output.is_cuda and grad_output.get_device() != _ext._CUR_DEV():
            with torch.cuda.device(grad_output.device):
                return self._backward_dx(grad_output, x_shape, x_dtype)
        dy2 = grad_output if (grad_output.dim() == 2 and grad_output.is_contiguous()) else grad_output.reshape(-1, self.out_features).contiguous()
        if dy2.shape[0] == 0:
            return torch.empty(x_shape, dtype=x_dtype, device=grad_output.device)
        if not dy2.is_cuda or not load_w4_kernels(dy2.get_device()):
            dx = portable_backward_dx(dy2, self.in_features, x_dtype, self.workspace_mb, self._decode)
            return dx if len(x_shape) == 2 else dx.reshape(x_shape)
        if dy2.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dy2 = dy2.float()
        dy16, dys = _ext._prepare_for_gemm(dy2)
        K = self.in_features
        nchunk = K >> 4
        gx = max(1, min((nchunk + 127) // 128, 65535))
        mn = self.mins if self.mins is not None else self.scales

        def dequant_into(w16, n0, n1):
            nr = n1 - n0
            mn_s = self.mins[n0:n1] if self.mins is not None else mn
            _launch_w4(
                f"w4_dequant_{self.fmt}",
                (gx, min(nr, 65535), 1),
                (128, 1, 1),
                [self.qweight[n0:n1], self.scales[n0:n1], mn_s, w16, nr, K, self.group_size],
                _K_DEQ,
            )

        dx = chunked_backward_dx(dy16, dys, K, x_dtype, self.workspace_mb,
                                 dequant_into, direct_blas=True)
        return dx if len(x_shape) == 2 else dx.reshape(x_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad and torch.is_grad_enabled():
            return frozen_linear_apply(x, self)
        p = self._prepared
        if (p is not None and x.is_cuda and x.dtype is _ext._F16 and x.is_contiguous()
                and not (x.data_ptr() & 15) and x.numel() == self.in_features
                and x.shape and x.shape[-1] == self.in_features):
            dev, gx, y_size, y_stride, fn_m1, m1_fast, qw, sc, mn_buf, b_buf, has_b = p[8]
            if x.get_device() == dev and _ext._CUR_DEV() == dev:
                if x.dim() == 2 and _ext._empty_strided_cuda is not None:
                    y = _ext._empty_strided_cuda(y_size, y_stride, _ext._F16)
                else:
                    y = x.new_empty(x.shape[:-1] + (self.out_features,))
                if m1_fast is not None:
                    m1_fast(gx, 1, 1, p[1](dev), x, qw, sc, mn_buf, b_buf, y,
                            1, self.out_features, self.in_features, self.group_size, has_b)
                    return y
                p[5].value = x.data_ptr()
                p[6].value = y.data_ptr()
                p[7].value = 1
                rc = p[0](fn_m1, gx, 1, 1, 128, 1, 1, 0, p[1](dev), p[4], None)
                if rc != 0:
                    raise RuntimeError(f"cuLaunchKernel(w4_gemv_{self.fmt}) failed: {rc}")
                return y
        shape = x.shape
        if not shape or shape[-1] != self.in_features:
            raise ValueError(f"W4A16Linear expected last dim {self.in_features}, got shape {tuple(shape)}")
        if x.device != self.qweight.device:
            raise ValueError(f"Input on {x.device}, weights on {self.qweight.device}")
        if x.is_cuda and x.get_device() != _ext._CUR_DEV():
            with torch.cuda.device(x.device):
                return self.forward(x)
        x2 = x if (x.dim() == 2 and x.is_contiguous()) else x.reshape(-1, shape[-1]).contiguous()
        if x2.dtype != torch.float16:
            x2 = x2.half()
        M, K = x2.shape
        N = self.out_features
        if M == 0:
            return torch.empty(*shape[:-1], N, dtype=torch.float16, device=x.device)

        if not x.is_cuda or not load_w4_kernels(x.get_device()):
            y = portable_linear(x2, N, self.bias_f32, torch.float16, self.workspace_mb, self._decode)
            return y.reshape(*shape[:-1], N)

        # Use the shared E2M1 Tensor Core tiles for medium MXFP4 projections.
        # The small GEMV and chunked paths also work if that module is unavailable.
        tc = _fp4_kernels(x.get_device()) if self.fmt == "mxfp4" and 5 <= M <= 512 else None
        if M <= 8 or tc:
            x2 = _ext._aligned_contig(x2, 16)
            launch, stream_fn, funcs, _holders, arr, h_x, h_y, h_m, _m1 = self._ensure_prepared()
            y = torch.empty(shape[:-1] + (N,), dtype=torch.float16, device=x.device)
            h_x.value = x2.data_ptr()
            h_y.value = y.data_ptr()
            h_m.value = M
            if tc:
                suffix, tile, width = fp4_tc_tile(M, N, K)
                fn = tc["mxfp4_" + suffix]
                gx = (N + width - 1) // width
                gy = (M + tile - 1) // tile
            else:
                mt = 1 if M == 1 else (4 if M <= 4 else 8)
                fn = funcs[f"w4_gemv_{self.fmt}_m{mt}"]
                gx, gy = (N + 7) // 8, 1
            rc = launch(fn, gx, gy, 1, 128, 1, 1, 0, stream_fn(x.get_device()), arr, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(w4_gemv_{self.fmt}) failed: {rc}")
            return y

        nchunk = K >> 4
        gx = max(1, min((nchunk + 127) // 128, 65535))
        mn = self.mins if self.mins is not None else self.scales

        def dequant_into(w16, n0, n1, *, transpose=False):
            nr = n1 - n0
            mn_s = self.mins[n0:n1] if self.mins is not None else mn
            if transpose:
                _launch_w4(
                    f"w4_dequant_{self.fmt}_t",
                    (nr // 32, K // 64, 1),
                    (128, 1, 1),
                    [self.qweight[n0:n1], self.scales[n0:n1], mn_s, w16, nr, K, self.group_size],
                    _K_DEQ,
                )
            else:
                _launch_w4(
                    f"w4_dequant_{self.fmt}",
                    (gx, min(nr, 65535), 1),
                    (128, 1, 1),
                    [self.qweight[n0:n1], self.scales[n0:n1], mn_s, w16, nr, K, self.group_size],
                    _K_DEQ,
                )

        y = chunked_linear(x2, None, N, self.bias_f32, torch.float16, self.workspace_mb,
                           dequant_into, direct_blas=True, can_transpose=True)
        return y if x.dim() == 2 else y.reshape(*shape[:-1], N)
