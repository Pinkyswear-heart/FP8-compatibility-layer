"""NVFP4 (Blackwell 4-bit Microscaling Floating Point) W4A16 Transcoding Demo for NVIDIA GPUs.

Implements exact NVIDIA NVFP4 storage and Turing-optimized online W4A16 transcoding kernels
compiled at runtime via NVRTC (no nvcc required):
  * Elements:     FP4 E2M1 (1 sign, 2 exp, 1 mantissa) -> {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
                  packed 2 weights per uint8 (low nibble = even k, high nibble = odd k)
  * Block scales: 1x FP8 E4M3FN byte per 16-element micro-block (non-power-of-two fractional scales)
  * Tensor scale: 1x FP32 global scalar per weight matrix (s_global = amax / (6 * 448))
  * Footprint:    4 + 8/16 = 4.5 bits/weight (~3.56x smaller than FP16, ~1.78x smaller than FP8)

Key sm_75 microarchitecture trick:
  Every FP4 E2M1 magnitude's FP16 bit pattern has a 0x00 low byte:
    {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600}
  Decode four consecutive nibbles at a time with register-only byte permutations.
  And because max(E2M1) * max(E4M3FN) = 6 * 448 = 2688 << 65504, folding the block E4M3 scale
  in FP16 (HMUL2) before mma.sync.m16n8k8 can never overflow FP16.

Usage (from repo root):
  python -I demos/nvfp4_demo.py                   # self-check + quant quality + layer bench + 13.4B LLM demo
  python -I demos/nvfp4_demo.py --skip-llm        # skip the 13.4B LLM end-to-end demo
  python -I demos/nvfp4_demo.py --check-only      # run numerical exactness gates only
"""
import argparse
import ctypes
import gc
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

import tfp8
from tfp8 import _ext
from tfp8._chunked import (
    chunked_backward_dx,
    chunked_linear,
    codebook,
    frozen_linear_apply,
    portable_backward_dx,
    portable_linear,
)
from tfp8.formats import E4M3FN, decode as decode_fp8, encode as encode_fp8
from tfp8.linear import FP8Linear

# --------------------------------------------------------------------------- CUDA NVRTC kernels
E2M1_CUDA_SRC = r"""
// E2M1 half bits always end in a zero byte. Four nibbles are already
// four PRMT selectors: bits 0..2 index magnitudes, and after shifting,
// bit 3 selects the sign byte. Interleave zeros only at the end.
__device__ __forceinline__ void decode4_e2m1(unsigned p, unsigned* out) {
    unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, p);
    unsigned sign = __byte_perm(0, 0x80808080u, p >> 1);
    unsigned hi = mag | sign;
    out[0] = __byte_perm(hi, 0, 0x1404);
    out[1] = __byte_perm(hi, 0, 0x3424);
}

__device__ __forceinline__ void decode16_e2m1(uint2 raw, unsigned out[8]) {
    decode4_e2m1(raw.x, out);
    decode4_e2m1(raw.x >> 16, out + 2);
    decode4_e2m1(raw.y, out + 4);
    decode4_e2m1(raw.y >> 16, out + 6);
}

"""

NVFP4_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ u8 ld_cs_u8(const void* p) {
    unsigned v;
    asm volatile("ld.global.cs.u8 %0, [%1];\n" : "=r"(v) : "l"(p));
    return static_cast<u8>(v);
}

__device__ __forceinline__ u16 ld_cs_u16(const void* p) {
    u16 v;
    asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_m16n8k8(float& c0, float& c1, float& c2, float& c3,
                                            unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}

""" + E2M1_CUDA_SRC + r"""
// Exact E4M3FN byte -> FP16 bits (stackless subnormal PRMT).
__device__ __forceinline__ unsigned dec1_e4m3_f16bits(u8 b) {
    unsigned ab = b & 0x7Fu;
    unsigned s = ((unsigned)b & 0x80u) << 8;
    if (ab == 0x7Fu) return 0x7E00u | s;
    if ((ab & 0x78u) != 0u) return ((ab << 7) + 0x2000u) | s;
    return __byte_perm(0x1E1C1800u, 0x23222120u, ab << 4) | s;
}

__device__ __forceinline__ float dec1_e4m3_f32(u8 b) {
    u16 h = static_cast<u16>(dec1_e4m3_f16bits(b));
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// Exact saturating RNE float -> E4M3FN byte (for block scale encoding).
__device__ __forceinline__ u8 enc1_e4m3_rne(float x) {
    unsigned u = __float_as_uint(x);
    unsigned sign = (u >> 24) & 0x80u;
    unsigned ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return static_cast<u8>(sign | 0x7Fu);  // NaN
    float fa = fabsf(x);
    if (fa >= 448.0f) return static_cast<u8>(sign | 0x7Eu);       // saturate max finite 448
    if (fa == 0.0f) return static_cast<u8>(sign);
    int exp = ((int)(ax >> 23)) - 127;
    unsigned mant = ax & 0x7FFFFFu;
    if (exp >= -6) {
        // Normal E4M3FN: keep top 3 mantissa bits with RNE on bottom 20 bits
        unsigned rem = mant & 0xFFFFFu;
        unsigned m3 = mant >> 20;
        unsigned half_bit = 0x80000u;
        if (rem > half_bit || (rem == half_bit && (m3 & 1u))) {
            m3 += 1u;
            if (m3 == 8u) { m3 = 0u; exp += 1; }
        }
        int eb = exp + 7;
        if (eb >= 15 && m3 >= 7u) return static_cast<u8>(sign | 0x7Eu);
        if (eb > 15) return static_cast<u8>(sign | 0x7Eu);
        return static_cast<u8>(sign | ((unsigned)eb << 3) | m3);
    }
    // Subnormal E4M3FN: steps of 2^-9
    float scaled = fa * 512.0f;
    unsigned q = static_cast<unsigned>(__float2int_rn(scaled));
    if (q >= 8u) return static_cast<u8>(sign | 0x08u);  // rounds up to min normal 2^-6
    return static_cast<u8>(sign | q);
}

// Exact RNE float -> 4-bit FP4 E2M1 nibble (ties to even: codes 0, 2, 4, 6 are even).
__device__ __forceinline__ u8 enc1_e2m1_rne(float x) {
    unsigned sign = (__float_as_uint(x) >> 28) & 8u;
    float a = fabsf(x);
    unsigned m;
    if (a <= 0.25f)      m = 0u;  // 0.0 (even)
    else if (a < 0.75f)  m = 1u;  // 0.5 (odd)
    else if (a <= 1.25f) m = 2u;  // 1.0 (even)
    else if (a < 1.75f)  m = 3u;  // 1.5 (odd)
    else if (a <= 2.50f) m = 4u;  // 2.0 (even)
    else if (a < 3.50f)  m = 5u;  // 3.0 (odd)
    else if (a <= 5.00f) m = 6u;  // 4.0 (even)
    else                 m = 7u;  // 6.0 (odd, saturating)
    return static_cast<u8>(sign | m);
}

// ------------------------------------------------------------------ 1. Fused GPU NVFP4 quantizer
// Four lanes share one 16-value block. Each lane packs four adjacent values.
extern "C" __global__ void nvfp4_quantize_f16(const __half* __restrict__ w,
                                              u8* __restrict__ qw,
                                              u8* __restrict__ bs,
                                              float s_global,
                                              int num_blocks) {
    const int b = blockIdx.x * 32 + threadIdx.x / 4;
    if (b >= num_blocks) return;
    const int lane = threadIdx.x & 3;
    const unsigned mask = 15u << (threadIdx.x & 28);
    const u64 i = (u64)b * 4 + lane;
    uint2 raw = reinterpret_cast<const uint2*>(w)[i];
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float peak = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(c.x), fabsf(c.y)));
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
    u8 sb = enc1_e4m3_rne(peak / (6.f * s_global));
    if (!lane) bs[b] = sb;
    float denom = dec1_e4m3_f32(sb) * s_global;
    unsigned packed = 0;
    if (denom > 0.f) {
        packed = enc1_e2m1_rne(a.x / denom) | (enc1_e2m1_rne(a.y / denom) << 4)
               | (enc1_e2m1_rne(c.x / denom) << 8) | (enc1_e2m1_rne(c.y / denom) << 12);
    }
    reinterpret_cast<u16*>(qw)[i] = (u16)packed;
}

// ------------------------------------------------------------------ 2. Test utility: decode all 16 E2M1 codes
extern "C" __global__ void nvfp4_test_dec16(__half* __restrict__ out) {
    int i = threadIdx.x;
    if (i == 0) {
        unsigned h[8];
        decode16_e2m1(make_uint2(0x76543210u, 0xfedcba98u), h);
#pragma unroll
        for (int j = 0; j < 8; ++j) reinterpret_cast<unsigned*>(out)[j] = h[j];
    }
}

// ------------------------------------------------------------------ 3. Bandwidth-optimal GEMV (M = 1..2)
// 4 warps/CTA, 2 output channels/warp (8 channels/CTA).
// Each lane loads uint4 = 16 packed bytes = 32 FP4 weights (2 blocks of 16) + 2B E4M3 block scales!
// 32 lanes * 16B = 512B coalesced burst = 1024 FP4 weights per warp step!
template <int MT>
__device__ void nvfp4_gemv_impl(const __half* __restrict__ x,
                                const u8* __restrict__ qw,
                                const u8* __restrict__ bs,
                                const float* __restrict__ bias,
                                __half* __restrict__ y,
                                float s_global, int M, int N, int K, int has_bias) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    const int n1 = n0 + 1;
    const bool v0 = (n0 < N), v1 = (n1 < N);
    const int halfK = K >> 1;
    const int nblkK = K >> 4;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + lane * 32;
        if (gk < K) {
            const int g_byte = gk >> 1;
            const int g_blk = gk >> 4;
            uint4 rw0 = v0 ? ld_cs_u4(qw + (u64)n0 * halfK + g_byte) : make_uint4(0, 0, 0, 0);
            uint4 rw1 = v1 ? ld_cs_u4(qw + (u64)n1 * halfK + g_byte) : make_uint4(0, 0, 0, 0);
            u16 sc0 = v0 ? ld_cs_u16(bs + (u64)n0 * nblkK + g_blk) : 0;
            u16 sc1 = v1 ? ld_cs_u16(bs + (u64)n1 * nblkK + g_blk) : 0;
            const uint2 b0[2] = {make_uint2(rw0.x, rw0.y), make_uint2(rw0.z, rw0.w)};
            const uint2 b1[2] = {make_uint2(rw1.x, rw1.y), make_uint2(rw1.z, rw1.w)};

            // Process 16 elements at a time so live x registers stay half as large (higher occupancy).
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                float2 xv[MT][8];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int gm = (m < M) ? m : 0;
                    const __half* xp = x + (u64)gm * K + gk + half_idx * 16;
                    uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp));
                    uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                    const unsigned u[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        xv[m][i] = __half22float2(*reinterpret_cast<const __half2*>(&u[i]));
                }
                if (v0) {
                    const float s = dec1_e4m3_f32(static_cast<u8>(half_idx ? (sc0 >> 8) : (sc0 & 0xFFu)));
                    unsigned h[8];
                    decode16_e2m1(b0[half_idx], h);
                    float dot[MT] = {};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            dot[m] = fmaf(wf.x, xv[m][i].x, dot[m]);
                            dot[m] = fmaf(wf.y, xv[m][i].y, dot[m]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) acc0[m] = fmaf(dot[m], s, acc0[m]);
                }
                if (v1) {
                    const float s = dec1_e4m3_f32(static_cast<u8>(half_idx ? (sc1 >> 8) : (sc1 & 0xFFu)));
                    unsigned h[8];
                    decode16_e2m1(b1[half_idx], h);
                    float dot[MT] = {};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            dot[m] = fmaf(wf.x, xv[m][i].x, dot[m]);
                            dot[m] = fmaf(wf.y, xv[m][i].y, dot[m]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) acc1[m] = fmaf(dot[m], s, acc1[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s0 = acc0[m], s1 = acc1[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffff, s0, off);
            s1 += __shfl_down_sync(0xffffffff, s1, off);
        }
        if (lane == 0 && m < M) {
            if (v0) y[(u64)m * N + n0] = __float2half_rn(fmaf(s0, s_global, has_bias ? bias[n0] : 0.f));
            if (v1) y[(u64)m * N + n1] = __float2half_rn(fmaf(s1, s_global, has_bias ? bias[n1] : 0.f));
        }
    }
}

extern "C" __global__ void nvfp4_gemv_m1(const __half* x, const u8* qw, const u8* bs, const float* bias,
                                         __half* y, float s_global, int M, int N, int K, int has_bias) {
    nvfp4_gemv_impl<1>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}
extern "C" __global__ void nvfp4_gemv_m2(const __half* x, const u8* qw, const u8* bs, const float* bias,
                                         __half* y, float s_global, int M, int N, int K, int has_bias) {
    nvfp4_gemv_impl<2>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

// Expand a lane's 16 weights for the MMA operand. NVFP4 applies the
// global scale only after accumulation. MXFP4 scales are shared by two lanes.
template <bool MX>
__device__ __forceinline__ void fp4_fragment(uint2 raw, u8 sb_code, unsigned out[8]) {
    const float mx_scale = sb_code == 255 ? __int_as_float(0x7fc00000)
                                          : __uint_as_float((unsigned)sb_code << 23);
    unsigned sh = MX ? __half_as_ushort(__float2half_rn(mx_scale))
                     : dec1_e4m3_f16bits(sb_code);
    unsigned sh2_u = sh | (sh << 16);
    __half2 sc_h2 = *reinterpret_cast<const __half2*>(&sh2_u);

    unsigned hb[8];
    decode16_e2m1(raw, hb);

#pragma unroll
    for (int p = 0; p < 8; ++p) {
        __half2 b_scaled = __hmul2(*reinterpret_cast<const __half2*>(&hb[p]), sc_h2);
        if constexpr (MX) {
            // Do not round very small E8M0 scales to zero before multiplication.
            if (sb_code < 103 || sb_code > 142) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hb[p]));
                b_scaled = __floats2half2_rn(f.x * mx_scale, f.y * mx_scale);
            }
        }
        out[p] = *reinterpret_cast<const unsigned*>(&b_scaled);
    }
}

template <int MI, int NJ>
__device__ __forceinline__ void fp4_store(const float (&acc)[MI][NJ][4], __half* y,
        const float* bias, float s_global, int row0, int wn0, int gid, int tid_g,
        int M, int N, int has_bias) {
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
        int gc0 = wn0 + nj * 8 + 2 * tid_g, gc1 = gc0 + 1;
        float b0 = (gc0 < N && has_bias) ? bias[gc0] : 0.f;
        float b1 = (gc1 < N && has_bias) ? bias[gc1] : 0.f;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            int r0 = row0 + mi * 16 + gid, r1 = r0 + 8;
            if (r0 < M) {
                if (gc0 < N) y[(u64)r0 * N + gc0] = __float2half_rn(fmaf(acc[mi][nj][0], s_global, b0));
                if (gc1 < N) y[(u64)r0 * N + gc1] = __float2half_rn(fmaf(acc[mi][nj][1], s_global, b1));
            }
            if (r1 < M) {
                if (gc0 < N) y[(u64)r1 * N + gc0] = __float2half_rn(fmaf(acc[mi][nj][2], s_global, b0));
                if (gc1 < N) y[(u64)r1 * N + gc1] = __float2half_rn(fmaf(acc[mi][nj][3], s_global, b1));
            }
        }
    }
}

// Aligned projections: stream each packed 16-weight fragment straight into
// the lane that consumes it. Only A needs shared memory. Load the next K
// slice while this one computes, and reuse B across all MI rows of tiles.
template <int BM, int BN, bool MX>
__device__ void fp4_pipe(const __half* __restrict__ x, const u8* __restrict__ qw,
                         const u8* __restrict__ bs, const float* __restrict__ bias,
                         __half* __restrict__ y, float s_global, int M, int N, int K, int has_bias) {
    constexpr int BK = 64, MI = BM / 16, NJ = BN / 32;
    constexpr int shift = MX ? 5 : 4;
    __shared__ __align__(128) unsigned sA[BM][BK / 2 + 4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int row0 = blockIdx.y * BM;
    const int wn0 = blockIdx.x * BN + (tid >> 5) * (8 * NJ);
    float acc[MI][NJ][4] = {};
    uint4 activations[MI];
    uint2 packed[NJ];
    u8 codes[NJ];

    // N and K tiles are complete by dispatch. Four lanes read one contiguous
    // 32-byte sector of a weight row. Mask only the final M tile.
    auto prefetch = [&](int k0) {
        const int k = k0 + tid_g * 16;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int n = wn0 + j * 8 + gid;
            packed[j] = ld_cs_u2(qw + (u64)n * (K >> 1) + (k >> 1));
            codes[j] = __ldg(bs + (u64)n * (K >> shift) + (k >> shift));
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            int m = row0 + i * 16 + (tid >> 3);
            int col = k0 + (tid & 7) * 8;
            activations[i] = m < M ? __ldg(reinterpret_cast<const uint4*>(x + (u64)m * K + col))
                                   : make_uint4(0, 0, 0, 0);
        }
    };
    prefetch(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i)
            *reinterpret_cast<uint4*>(&sA[i * 16 + (tid >> 3)][(tid & 7) * 4]) = activations[i];
        uint2 raw[NJ];
        u8 scale[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            raw[j] = packed[j];
            scale[j] = codes[j];
        }
        if (k0 + BK < K) prefetch(k0 + BK);
        __syncthreads();

        unsigned operands[NJ][8];
#pragma unroll
        for (int j = 0; j < NJ; ++j) fp4_fragment<MX>(raw[j], scale[j], operands[j]);
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                unsigned a0 = sA[i * 16 + gid][tid_g * 8 + p];
                unsigned a1 = sA[i * 16 + gid + 8][tid_g * 8 + p];
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    mma_m16n8k8(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                a0, a1, operands[j][p]);
            }
        }
    }
    fp4_store(acc, y, bias, s_global, row0, wn0, gid, tid_g, M, N, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) nvfp4_pipe128(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    fp4_pipe<128, 64, false>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) mxfp4_pipe128(
    const __half* x, const u8* qw, const u8* sc, const void*, const float* bias,
    __half* y, int M, int N, int K, int, int has_bias) {
    fp4_pipe<128, 64, true>(x, qw, sc, bias, y, 1.f, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) nvfp4_pipe64(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    fp4_pipe<64, 128, false>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) mxfp4_pipe64(
    const __half* x, const u8* qw, const u8* sc, const void*, const float* bias,
    __half* y, int M, int N, int K, int, int has_bias) {
    fp4_pipe<64, 128, true>(x, qw, sc, bias, y, 1.f, M, N, K, has_bias);
}

// Small or ragged projections: stage packed weights and scales in shared
// memory. Zero-fill incomplete weight and activation tiles.
template <int BM, int BN, bool MX = false>
__device__ void fp4_tc_impl(const __half* __restrict__ x,
                              const u8* __restrict__ qw,
                              const u8* __restrict__ bs,
                              const float* __restrict__ bias,
                              __half* __restrict__ y,
                              float s_global, int M, int N, int K, int has_bias) {
    constexpr int BK = BM == 64 ? 128 : 256;
    constexpr int MI = BM / 16;
    constexpr int NJ = BN / 32;
    constexpr int BK_BYTES = BK / 2;
    constexpr int A_STEPS = BK / 64;

    __shared__ __align__(128) unsigned sA[BM][BK / 2 + 4];
    __shared__ __align__(128) u8 sB[BN][BK_BYTES + 16];
    __shared__ __align__(16)  u8 sS[BN][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col0 = blockIdx.x * BN;
    const int row0 = blockIdx.y * BM;
    const int wn0 = col0 + warp * (8 * NJ);
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r0 = tid >> 3, a_t = tid & 7;
    const int halfK = K >> 1;
    constexpr int shift = MX ? 5 : 4;
    const int nblkK = K >> shift;

    constexpr int b_lanes = BK_BYTES / 16;
    constexpr int rows_per_load = 32 / b_lanes;
    constexpr int B_ITERS = (8 * NJ) / rows_per_load;
    const int br_in = lane / b_lanes;
    const int bc_in = (lane % b_lanes) * 16;

    float acc[MI][NJ][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kb0 = k0 >> 1;
        const int ks0 = k0 >> shift;

        // 1. Prefetch packed FP4 weights FIRST (hides GDDR6 latency behind A loads)
        uint4 braw[B_ITERS];
#pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            int r_loc = bi * rows_per_load + br_in;
            int gn = wn0 + r_loc;
            int gb = kb0 + bc_in;
            braw[bi] = (gn < N && gb < halfK)
                ? ld_cs_u4(qw + (u64)gn * halfK + gb)
                : make_uint4(0, 0, 0, 0);
        }

        // One vector per row, with bounded scalar loads for ragged K.
        constexpr int bytes = BK >> shift;
        uint4 sraw = make_uint4(0, 0, 0, 0);
        const bool has_sr = lane < 8 * NJ;
        if (has_sr && wn0 + lane < N) {
            const u8* sp = bs + (u64)(wn0 + lane) * nblkK + ks0;
            if (ks0 + bytes <= nblkK && !(reinterpret_cast<u64>(sp) & (bytes - 1))) {
                if constexpr (bytes == 16) sraw = ld_cs_u4(sp);
                else if constexpr (bytes == 8) {
                    uint2 v = ld_cs_u2(sp);
                    sraw.x = v.x;
                    sraw.y = v.y;
                } else sraw.x = *reinterpret_cast<const unsigned*>(sp);
            } else {
#pragma unroll
                for (int i = 0; i < bytes; ++i)
                    if (ks0 + i < nblkK) reinterpret_cast<u8*>(&sraw)[i] = ld_cs_u8(sp + i);
            }
            if constexpr (MX) {
                // One E8M0 scale covers two consecutive 16-element fragments.
                sraw = make_uint4(__byte_perm(sraw.x, 0, 0x1100), __byte_perm(sraw.x, 0, 0x3322),
                                  __byte_perm(sraw.y, 0, 0x1100), __byte_perm(sraw.y, 0, 0x3322));
            }
        }

        // 2. Load FP16 activations into sA
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            int rm = a_r0 + mi * 16, gm = row0 + rm;
#pragma unroll
            for (int s = 0; s < A_STEPS; ++s) {
                int ac = a_t + s * 8, gk = k0 + ac * 8;
                uint4 v = (gm < M && gk < K)
                    ? __ldg(reinterpret_cast<const uint4*>(x + (u64)gm * K + gk))
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[rm][ac * 4]) = v;
            }
        }

        // 3. Stage B & scales to smem
#pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            int r_loc = bi * rows_per_load + br_in;
            *reinterpret_cast<uint4*>(&sB[warp * (8 * NJ) + r_loc][bc_in]) = braw[bi];
        }
        if (has_sr) {
            *reinterpret_cast<uint4*>(&sS[warp * (8 * NJ) + lane][0]) = sraw;
        }
        __syncthreads();

        // 4. Decode 16 FP4 weights + multiply E4M3 block scale in FP16 + fire Tensor Core MMA!
#pragma unroll
        for (int s64 = 0; s64 < BK / 64; ++s64) {
            const int a_base = s64 * 32 + tid_g * 8;
            const int b_byte = s64 * 32 + tid_g * 8;
            const int s_col = s64 * 4 + tid_g;
#pragma unroll
            for (int nj = 0; nj < NJ; ++nj) {
                const int b_row = warp * (8 * NJ) + nj * 8 + gid;
                uint2 raw = *reinterpret_cast<const uint2*>(&sB[b_row][b_byte]);
                u8 sb_code = sS[b_row][s_col];
                unsigned operands[8];
                fp4_fragment<MX>(raw, sb_code, operands);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    unsigned bp = operands[p];
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        unsigned a0 = sA[mi * 16 + gid][a_base + p];
                        unsigned a1 = sA[mi * 16 + gid + 8][a_base + p];
                        mma_m16n8k8(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3], a0, a1, bp);
                    }
                }
            }
        }
        __syncthreads();
    }

    fp4_store(acc, y, bias, s_global, row0, wn0, gid, tid_g, M, N, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 4) nvfp4_tc16(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    fp4_tc_impl<16, 32>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) nvfp4_tc32(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    fp4_tc_impl<32, 64>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) nvfp4_tc64(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    fp4_tc_impl<64, 64>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

// Same launch signature as W4A16Linear's prepared GEMV calls.
extern "C" __global__ void __launch_bounds__(128, 4) mxfp4_tc16(
    const __half* x, const u8* qw, const u8* sc, const void*, const float* bias,
    __half* y, int M, int N, int K, int, int has_bias) {
    fp4_tc_impl<16, 32, true>(x, qw, sc, bias, y, 1.f, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) mxfp4_tc32(
    const __half* x, const u8* qw, const u8* sc, const void*, const float* bias,
    __half* y, int M, int N, int K, int, int has_bias) {
    fp4_tc_impl<32, 64, true>(x, qw, sc, bias, y, 1.f, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) mxfp4_tc64(
    const __half* x, const u8* qw, const u8* sc, const void*, const float* bias,
    __half* y, int M, int N, int K, int, int has_bias) {
    fp4_tc_impl<64, 64, true>(x, qw, sc, bias, y, 1.f, M, N, K, has_bias);
}

// ------------------------------------------------------------------ 5. Fast dequant to FP16 (for large-M chunked cuBLAS)
// Each thread decodes 16 NVFP4 weights (8 packed bytes + 1 E4M3 scale) -> 32B FP16 output.
extern "C" __global__ void nvfp4_dequant_f16(const u8* __restrict__ qw,
                                             const u8* __restrict__ bs,
                                             __half* __restrict__ out,
                                             int N, int K) {
    const int nblk = K >> 4;
    const int halfK = K >> 1;
    for (int n = blockIdx.y; n < N; n += gridDim.y) {
        const u8* qrow = qw + (u64)n * halfK;
        const u8* srow = bs + (u64)n * nblk;
        __half* orow = out + (u64)n * K;
        for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nblk; b += gridDim.x * blockDim.x) {
            uint2 raw = ld_cs_u2(qrow + (b << 3));
            unsigned o[8];
            fp4_fragment<false>(raw, ld_cs_u8(srow + b), o);
            __half* dst = orow + (b << 4);
            *reinterpret_cast<uint4*>(dst)     = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    }
}
// Transposed 32x64 NVFP4 decode directly into [K,N] for cuBLAS NN (zero shared memory).
extern "C" __global__ void __launch_bounds__(128) nvfp4_dequant_f16_t(const u8* __restrict__ qw,
                                                                      const u8* __restrict__ bs,
                                                                      __half* __restrict__ out,
                                                                      int N, int K) {
    const int n = blockIdx.x * 32 + (threadIdx.x >> 2);
    const int k = blockIdx.y * 64 + (threadIdx.x & 3) * 16;
    const uint2 raw = ld_cs_u2(qw + (u64)n * (K >> 1) + (k >> 1));
    const u8 sb = ld_cs_u8(bs + (u64)n * (K >> 4) + (k >> 4));
    unsigned h[8];
    fp4_fragment<false>(raw, sb, h);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned peer = __shfl_xor_sync(0xffffffff, h[i], 4);
        const unsigned v = __byte_perm(h[i], peer, (n & 1) ? 0x3276 : 0x5410);
        __half* dst = out + (u64)(k + 2 * i + (n & 1)) * N + (n & ~1);
        *reinterpret_cast<unsigned*>(dst) = v;
    }
}
"""

_KERNEL_NAMES = [
    "nvfp4_quantize_f16", "nvfp4_test_dec16",
    "nvfp4_gemv_m1", "nvfp4_gemv_m2",
    "nvfp4_pipe128", "mxfp4_pipe128", "nvfp4_pipe64", "mxfp4_pipe64",
    "nvfp4_tc64", "mxfp4_tc64", "nvfp4_tc16", "nvfp4_tc32", "mxfp4_tc16", "mxfp4_tc32",
    "nvfp4_dequant_f16", "nvfp4_dequant_f16_t",
]
_K_QUANT = ("t", "t", "t", "f", "i")
_K_W4A16 = ("t", "t", "t", "t", "t", "f", "i", "i", "i", "i")
_K_DEQ = ("t", "t", "t", "i", "i")


_load_kernels = _ext.KernelGroup(NVFP4_CUDA_SRC, _KERNEL_NAMES)
_launch_fp4 = _load_kernels.launch


# --------------------------------------------------------------------------- Python reference & NVFP4Linear
E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


# A packed byte contains two E2M1 values, low nibble first.
E2M1_PAIRS = torch.stack((E2M1_LUT.repeat(16), E2M1_LUT.repeat_interleave(16)), dim=1)


def quantize_nvfp4_ref(w: torch.Tensor, s_global=None):
    """Exact Python reference NVFP4 quantizer (G=16 E4M3FN block scales + FP32 global scale)."""
    N, K = w.shape
    assert K % 16 == 0
    wf = w.float()
    if s_global is None:
        amax_t = wf.abs().max().item()
        s_global = max(amax_t / (6.0 * 448.0), 1e-30) if amax_t > 0.0 else 1.0
    blks = wf.reshape(N, K // 16, 16)
    amax_b = blks.abs().amax(dim=-1)
    raw_sb = amax_b / (6.0 * s_global)
    bs = encode_fp8(raw_sb, E4M3FN)
    sb = decode_fp8(bs, E4M3FN).float()
    denom = (sb * s_global).unsqueeze(-1)
    x = torch.where(denom > 0, blks / denom.clamp_min(1e-38), torch.zeros_like(blks))
    return pack_e2m1(x), bs.contiguous(), float(s_global)


def pack_e2m1(x):
    N = x.shape[0]
    sgn = (torch.signbit(x).to(torch.uint8) << 3)
    a = x.abs()
    m = torch.zeros_like(sgn)
    m = torch.where(a > 0.25, torch.ones_like(m), m)
    m = torch.where(a >= 0.75, torch.full_like(m, 2), m)
    m = torch.where(a > 1.25, torch.full_like(m, 3), m)
    m = torch.where(a >= 1.75, torch.full_like(m, 4), m)
    m = torch.where(a > 2.50, torch.full_like(m, 5), m)
    m = torch.where(a >= 3.50, torch.full_like(m, 6), m)
    m = torch.where(a > 5.00, torch.full_like(m, 7), m)
    nibs = (sgn | m).reshape(N, -1, 2)
    qw = (nibs[..., 0] | (nibs[..., 1] << 4)).contiguous()
    return qw


def quantize_nvfp4_cuda(w16: torch.Tensor):
    """Fused GPU NVFP4 weight quantizer."""
    N, K = w16.shape
    assert w16.dtype == torch.float16 and K % 16 == 0
    wc = w16.contiguous()
    if wc.is_cuda and wc.data_ptr() & 7:
        wc = wc.clone()
    amax_t = (torch.linalg.vector_norm(wc, ord=float("inf")).item()
              if wc.is_cuda else wc.abs().max().item())
    s_global = max(amax_t / (6.0 * 448.0), 1e-30) if amax_t > 0.0 else 1.0
    num_blocks = N * (K // 16)
    qw = torch.empty(N, K // 2, dtype=torch.uint8, device=w16.device)
    bs = torch.empty(N, K // 16, dtype=torch.uint8, device=w16.device)
    if not wc.is_cuda or not _load_kernels(wc.get_device()):
        rows = max(1, (1 << 20) // K)
        for i in range(0, N, rows):
            q, scale, _ = quantize_nvfp4_ref(wc[i:i + rows], s_global)
            qw[i:i + rows].copy_(q)
            bs[i:i + rows].copy_(scale)
        return qw, bs, float(s_global)
    _launch_fp4("nvfp4_quantize_f16", ((num_blocks + 31) // 32, 1, 1), (128, 1, 1),
                [wc, qw, bs, float(s_global), num_blocks], _K_QUANT)
    return qw, bs, float(s_global)


def dequantize_nvfp4_ref(qw: torch.Tensor, bs: torch.Tensor, s_global: float) -> torch.Tensor:
    """Exact FP64 reference dequantization of NVFP4 weights."""
    N, halfK = qw.shape
    K = halfK * 2
    lut = E2M1_LUT.to(qw.device, dtype=torch.float64)
    lo = lut[(qw & 0x0F).long()]
    hi = lut[(qw >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(N, K // 16, 16)
    sb = decode_fp8(bs, E4M3FN).double().unsqueeze(-1)
    return (vals * sb * float(s_global)).reshape(N, K)


def fp4_tc_tile(m, n, k):
    """Return the shared NVFP4/MXFP4 kernel suffix and its output tile size."""
    if m <= 16:
        return "tc16", 16, 32
    if m < 128:
        return "tc32", 32, 64
    # The register pipeline needs complete N/K tiles and enough independent
    # blocks to cover the GPU. Prefer more row reuse on wide projections.
    if k >= 64 and k % 64 == 0 and n >= 2048 and m * n >= 512 * 1024:
        if n >= 8192 and n % 64 == 0 and (m + 63) // 64 % 2 == 0:
            return "pipe128", 128, 64
        if n % 128 == 0:
            return "pipe64", 64, 128
    return "tc64", 64, 64


class NVFP4Linear(nn.Module):
    """Drop-in W4A16 Linear layer storing weights in exact NVFP4 (4.5 bits/weight)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 large_m: int = 513, workspace_mb: int = 32, device=None, *, _packed=None):
        super().__init__()
        assert in_features % 32 == 0, f"NVFP4Linear requires in_features % 32 == 0, got {in_features}"
        self.in_features = in_features
        self.out_features = out_features
        self.large_m = large_m
        self.workspace_mb = workspace_mb
        if _packed is None:
            qw = torch.zeros(out_features, in_features // 2, dtype=torch.uint8, device=device)
            bs = torch.zeros(out_features, in_features // 16, dtype=torch.uint8, device=device)
            sg = 1.0
        else:
            # from_linear owns the newly packed buffers; no second copy is needed.
            qw, bs, sg = _packed
            if (qw.shape != (out_features, in_features // 2) or bs.shape != (out_features, in_features // 16)
                    or qw.dtype != torch.uint8 or bs.dtype != torch.uint8
                    or not qw.is_contiguous() or not bs.is_contiguous()
                    or qw.device != device or bs.device != device):
                raise ValueError("invalid packed NVFP4 buffers")
        self.register_buffer("qweight", qw)
        self.register_buffer("block_scale", bs)
        self.register_buffer("bias_f32", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)
        self.s_global = float(sg)
        self._prepared = None

    @classmethod
    def from_linear(cls, lin: nn.Linear, large_m: int = 513, workspace_mb: int = 32):
        w16 = lin.weight.detach().to(dtype=torch.float16)
        m = cls(lin.in_features, lin.out_features, lin.bias is not None,
                large_m=large_m, workspace_mb=workspace_mb, device=w16.device,
                _packed=quantize_nvfp4_cuda(w16))
        if lin.bias is not None:
            m.bias_f32.copy_(lin.bias.detach())
        return m

    def weight_bytes(self) -> int:
        b = self.qweight.numel() + self.block_scale.numel() + 4
        if self.bias_f32 is not None:
            b += self.bias_f32.numel() * 4
        return b

    def _decode(self, start, end):
        qw = self.qweight[start:end]
        values = codebook(E2M1_PAIRS, qw.device)[qw.long()].reshape(end - start, -1, 16)
        scale = tfp8.formats.lut(E4M3FN, qw.device)[self.block_scale[start:end].long()].float()
        return (values * (scale * self.s_global).unsqueeze(-1)).flatten(1)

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
            funcs = _load_kernels(dev)
            holders, arr = _ext._holders(drv["ctypes"], _K_W4A16)
            b = self.bias_f32 if self.bias_f32 is not None else self.block_scale
            for h, a in zip(holders, [None, self.qweight, self.block_scale, b, None,
                                      float(self.s_global), 0, self.out_features, self.in_features,
                                      int(self.bias_f32 is not None)]):
                h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
            m1_fast = None
            fast = getattr(torch._C, "_FastCudaLauncher", None)
            if fast is not None:
                try:
                    m1_fast = fast(funcs["nvfp4_gemv_m1"].value, 4, 0, "OOOOOfiiii", 0)
                except (AttributeError, TypeError, RuntimeError):
                    pass
            m1_info = (dev, (self.out_features + 7) // 8, (1, self.out_features),
                       (self.out_features, 1), funcs["nvfp4_gemv_m1"], m1_fast,
                       self.qweight, self.block_scale, b, int(self.bias_f32 is not None))
            self._prepared = (drv["launch"], drv["stream"], funcs, holders, arr,
                              holders[0], holders[4], holders[6], m1_info)
        return self._prepared

    @torch.no_grad()
    def _backward_dx(self, grad_output: torch.Tensor, x_shape, x_dtype) -> torch.Tensor:
        """Compute input gradient dX = grad_output @ W for frozen-weight NVFP4 QLoRA training."""
        if grad_output.device != self.qweight.device:
            raise ValueError(f"grad_output on {grad_output.device}, weights on {self.qweight.device}")
        if grad_output.is_cuda and grad_output.get_device() != _ext._CUR_DEV():
            with torch.cuda.device(grad_output.device):
                return self._backward_dx(grad_output, x_shape, x_dtype)
        dy2 = grad_output if (grad_output.dim() == 2 and grad_output.is_contiguous()) else grad_output.reshape(-1, self.out_features).contiguous()
        if dy2.shape[0] == 0:
            return torch.empty(x_shape, dtype=x_dtype, device=grad_output.device)
        if not dy2.is_cuda or not _load_kernels(dy2.get_device()):
            dx = portable_backward_dx(dy2, self.in_features, x_dtype, self.workspace_mb, self._decode)
            return dx if len(x_shape) == 2 else dx.reshape(x_shape)
        if dy2.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dy2 = dy2.float()
        dy16, dys = _ext._prepare_for_gemm(dy2)
        K = self.in_features
        nblk = K >> 4
        gx = max(1, min((nblk + 127) // 128, 65535))

        def dequant_into(w16, n0, n1):
            nr = n1 - n0
            _launch_fp4("nvfp4_dequant_f16", (gx, min(nr, 65535), 1), (128, 1, 1),
                        [self.qweight[n0:n1], self.block_scale[n0:n1], w16, nr, K], _K_DEQ)

        dx = chunked_backward_dx(dy16, dys, K, x_dtype, self.workspace_mb,
                                 dequant_into, direct_blas=True, alpha=self.s_global)
        return dx if len(x_shape) == 2 else dx.reshape(x_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad and torch.is_grad_enabled():
            return frozen_linear_apply(x, self)
        p = self._prepared
        if (p is not None and x.is_cuda and x.dtype is _ext._F16 and x.is_contiguous()
                and not (x.data_ptr() & 15) and x.numel() == self.in_features
                and x.shape and x.shape[-1] == self.in_features):
            dev, gx, y_size, y_stride, fn_m1, m1_fast, qw, bs, b_buf, has_b = p[8]
            if x.get_device() == dev and _ext._CUR_DEV() == dev:
                if x.dim() == 2 and _ext._empty_strided_cuda is not None:
                    y = _ext._empty_strided_cuda(y_size, y_stride, _ext._F16)
                else:
                    y = x.new_empty(x.shape[:-1] + (self.out_features,))
                if m1_fast is not None:
                    m1_fast(gx, 1, 1, p[1](dev), x, qw, bs, b_buf, y,
                            float(self.s_global), 1, self.out_features, self.in_features, has_b)
                    return y
                p[3][5].value = float(self.s_global)
                p[5].value = x.data_ptr()
                p[6].value = y.data_ptr()
                p[7].value = 1
                rc = p[0](fn_m1, gx, 1, 1, 128, 1, 1, 0, p[1](dev), p[4], None)
                if rc != 0:
                    raise RuntimeError(f"cuLaunchKernel(nvfp4) failed: {rc}")
                return y
        shape = x.shape
        if not shape or shape[-1] != self.in_features:
            raise ValueError(f"NVFP4Linear expected last dim {self.in_features}, got shape {tuple(shape)}")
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

        if not x.is_cuda or not _load_kernels(x.get_device()):
            y = portable_linear(x2, N, self.bias_f32, torch.float16, self.workspace_mb, self._decode)
            return y.reshape(*shape[:-1], N)

        if M < self.large_m:
            x2 = _ext._aligned_contig(x2, 16)
            launch, stream_fn, funcs, _holders, arr, h_x, h_y, h_m, _m1 = self._ensure_prepared()
            y = torch.empty(shape[:-1] + (N,), dtype=torch.float16, device=x.device)
            h_x.value = x2.data_ptr()
            h_y.value = y.data_ptr()
            h_m.value = M
            if M <= 2:
                fn = funcs["nvfp4_gemv_m1" if M == 1 else "nvfp4_gemv_m2"]
                gx, gy = (N + 7) // 8, 1
            else:
                suffix, tile, width = fp4_tc_tile(M, N, K)
                fn = funcs["nvfp4_" + suffix]
                gx, gy = (N + width - 1) // width, (M + tile - 1) // tile
            rc = launch(fn, gx, gy, 1, 128, 1, 1, 0, stream_fn(x.get_device()), arr, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(nvfp4) failed: {rc}")
            return y

        nblk = K >> 4
        gx = max(1, min((nblk + 127) // 128, 65535))

        def dequant_into(w16, n0, n1, *, transpose=False):
            nr = n1 - n0
            if transpose:
                _launch_fp4("nvfp4_dequant_f16_t", (nr // 32, K // 64, 1), (128, 1, 1),
                            [self.qweight[n0:n1], self.block_scale[n0:n1], w16, nr, K], _K_DEQ)
            else:
                _launch_fp4("nvfp4_dequant_f16", (gx, min(nr, 65535), 1), (128, 1, 1),
                            [self.qweight[n0:n1], self.block_scale[n0:n1], w16, nr, K], _K_DEQ)

        # E2M1 * E4M3 is exactly representable in FP16. Pass s_global as the FP32
        # GEMM scalar alpha so direct cuBLAS applies it in FP32 without underflow
        # or an FP32 scratch buffer; fallbacks synthesize row scales for the epilogue.
        y = chunked_linear(x2, None, N, self.bias_f32, torch.float16, self.workspace_mb,
                           dequant_into, direct_blas=True, can_transpose=True,
                           alpha=self.s_global)
        return y if x.dim() == 2 else y.reshape(*shape[:-1], N)


# --------------------------------------------------------------------------- 1. Self-checks & register audit
def run_self_checks():
    print("\n== [1/4] NVFP4 Exactness Gates & Register/Spill Audit ==")
    funcs = _load_kernels()

    if not funcs:
        print("  PyTorch backend: skipping CUDA register and instruction checks")
    else:
        # Check register counts & 0 spills via cuFuncGetAttribute
        from torch.cuda._utils import _get_gpu_runtime_library
        lib = _get_gpu_runtime_library()
        cuFuncGetAttribute = lib.cuFuncGetAttribute
        cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        cuFuncGetAttribute.restype = ctypes.c_int
        print(f"  {'Kernel':22s} {'Regs':>5s} {'LocalB':>7s} {'SmemB':>7s}")
        for name in _KERNEL_NAMES:
            fn = funcs[name]
            vs = []
            for attr in (4, 3, 1):
                v = ctypes.c_int()
                assert cuFuncGetAttribute(ctypes.byref(v), attr, fn) == 0
                vs.append(v.value)
            print(f"  {name:22s} {vs[0]:5d} {vs[1]:7d} {vs[2]:7d}")
            assert vs[1] == 0, f"{name} spilled {vs[1]} bytes of local memory!"

        # Gate 1: All 16 E2M1 codes decode bit-exactly on GPU
        out16 = torch.empty(16, dtype=torch.float16, device="cuda")
        _launch_fp4("nvfp4_test_dec16", (1, 1, 1), (32, 1, 1), [out16], ("t",))
        got = out16.float().cpu()
        assert torch.equal(got, E2M1_LUT) and torch.equal(torch.signbit(got), torch.signbit(E2M1_LUT)), (got, E2M1_LUT)
        print("  PASS all 16 FP4 E2M1 codes decode bit-exactly on GPU (including +-0)")

    # Gate 2: GPU fused quantizer matches Python reference
    torch.manual_seed(0)
    w = torch.randn(128, 512, device="cuda", dtype=torch.float16) * 1.7
    w[0, 5] = 42.0   # outlier
    w[3, 16:32] = 0.0  # all-zero block
    qw_g, bs_g, sg_g = quantize_nvfp4_cuda(w)
    qw_r, bs_r, sg_r = quantize_nvfp4_ref(w.cpu())
    assert abs(sg_g - sg_r) < 1e-12
    assert torch.equal(bs_g.cpu(), bs_r), "block_scale mismatch GPU vs ref"
    assert torch.equal(qw_g.cpu(), qw_r), "qweight mismatch GPU vs ref"
    print("  PASS NVFP4 quantization matches Python reference bit-for-bit")

    # Gate 3: End-to-end kernel accuracy across M=1,2,4,8,16,32,64,256, ragged K, tail N, with/without bias
    for N, K, bias in ((200, 544, True), (300, 1056, False), (512, 2048, True)):
        torch.manual_seed(N + K)
        lin = nn.Linear(K, N, bias=bias, device="cuda", dtype=torch.float16)
        m = NVFP4Linear.from_linear(lin)
        W_ref = dequantize_nvfp4_ref(m.qweight, m.block_scale, m.s_global)
        b_ref = m.bias_f32.double() if bias else 0.0
        for M in (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 300, 513):
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            y = m(x).double()
            ref = x.double() @ W_ref.t() + b_ref
            tol = 2.0 ** -10 * ref.abs() + 5e-4 * ref.abs().max() + 1e-5
            bad = ((y - ref).abs() > tol).sum().item()
            assert bad == 0, f"Mismatch M={M} N={N} K={K} bias={bias}: {bad} bad elements"
    print("  PASS NVFP4 outputs match FP64 ref")


# --------------------------------------------------------------------------- 2. Quantization quality vs FP8 / MXFP4 / INT4
def run_quality_comparison():
    print("\n== [2/4] Weight Quantization Quality (LLM-like Gaussian + 0.5% Outliers, 4096x4096) ==")
    torch.manual_seed(42)
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * 0.02
    # Inject realistic 0.5% heavy-tail outliers (8x std)
    mask = torch.rand_like(w, dtype=torch.float32) < 0.005
    w = torch.where(mask, w * 8.0, w)
    x = torch.randn(32, 4096, device="cuda", dtype=torch.float16)
    y_fp16 = (x.double() @ w.double().t())

    def report(label, w_dq, bits_per_w):
        w_err = ((w_dq - w.double()).norm() / w.double().norm()).item()
        y_dq = x.double() @ w_dq.t()
        y_rel = ((y_dq - y_fp16).norm() / y_fp16.norm()).item()
        cos = F.cosine_similarity(y_fp16.reshape(-1), y_dq.reshape(-1), dim=0).item()
        snr = 20.0 * math.log10(1.0 / max(y_rel, 1e-12))
        print(f"  {label:28s} {bits_per_w:5.2f} b/w | W_relL2={w_err*100:5.2f}% | Y_relL2={y_rel*100:5.2f}% | cos={cos:.6f} | SNR={snr:5.1f} dB")

    # 1. FP8 E4M3FN (per-channel & G=128)
    f8_pc = FP8Linear.from_linear(nn.Linear(4096, 4096, bias=False, device="cuda", dtype=torch.float16))
    f8_pc.qweight.copy_(tfp8.quantize_weight(w, "e4m3fn", None, True)[0])
    q8, s8, _ = tfp8.quantize_weight(w, "e4m3fn", None, True)
    report("FP8 E4M3FN (per-channel)", tfp8.dequantize_weight(q8, s8, "e4m3fn", 4096).double(), 8.01)
    q8g, s8g, _ = tfp8.quantize_weight(w, "e4m3fn", 128, True)
    report("FP8 E4M3FN (G=128)", tfp8.dequantize_weight(q8g, s8g, "e4m3fn", 128).double(), 8.25)

    # 2. NVFP4 (G=16, FP8 E4M3 block scale + FP32 global scale)
    qw4, bs4, sg4 = quantize_nvfp4_cuda(w)
    report("NVFP4 (G=16, E4M3 scale)", dequantize_nvfp4_ref(qw4, bs4, sg4), 4.50)

    # 3. MXFP4 (OCP: G=32, E8M0 power-of-two block scale)
    wf = w.float().reshape(4096, 4096 // 32, 32)
    amax32 = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    # E8M0 power-of-two scale >= amax/6
    sb_mx = torch.exp2(torch.ceil(torch.log2(amax32 / 6.0)))
    xm = wf / sb_mx
    lut = E2M1_LUT.to(w.device)
    # Nearest E2M1
    idx = (xm.unsqueeze(-1) - lut[:8]).abs().argmin(dim=-1)
    # Signed nearest
    a = xm.abs()
    m_code = (a > 0.25).long() + (a >= 0.75).long() + (a > 1.25).long() + (a >= 1.75).long() \
             + (a > 2.50).long() + (a >= 3.50).long() + (a > 5.00).long()
    w_mx = (torch.where(xm < 0, -lut[m_code], lut[m_code]) * sb_mx).reshape(4096, 4096).double()
    report("MXFP4 (G=32, E8M0 pow2)", w_mx, 4.25)

    # 4. INT4 symmetric (G=128, FP16 scale)
    wf128 = w.float().reshape(4096, 4096 // 128, 128)
    s_i4 = (wf128.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-30)
    q_i4 = torch.round(wf128 / s_i4).clamp(-7, 7)
    w_i4 = (q_i4 * s_i4).reshape(4096, 4096).double()
    report("INT4 sym (G=128, FP16 scale)", w_i4, 4.13)


# --------------------------------------------------------------------------- 3. Layer-level speed benchmark
def _interleaved_us(fns, warmup=10, iters=40, rounds=7):
    for _ in range(warmup):
        for f in fns: f()
    torch.cuda.synchronize()
    ss = [[] for _ in fns]
    for _ in range(rounds):
        for i, f in enumerate(fns):
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters): f()
            b.record(); b.synchronize()
            ss[i].append(a.elapsed_time(b) / iters * 1e3)
    return [statistics.median(s) for s in ss]


def run_layer_benchmarks():
    print("\n== [3/4] Layer Speed Benchmark (Interleaved A/B: FP16 cuBLAS vs TFP8 FP8 vs NVFP4 W4A16) ==")
    # Warmup GPU clocks
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    for _ in range(25): _ = torch.mm(a, a)
    del a; torch.cuda.synchronize()

    for N, K in ((12288, 4096), (11008, 4096), (4096, 11008), (4096, 4096)):
        torch.manual_seed(0)
        lin = nn.Linear(K, N, bias=False, device="cuda", dtype=torch.float16)
        w16 = lin.weight.data.contiguous()
        m_fp8 = FP8Linear.from_linear(lin, fmt="e4m3fn", group_size=None, nan_check=False,
                                      large_m=1024, large_m_backend="chunked")
        m_fp8.out_dtype = torch.float16
        m_fp4 = NVFP4Linear.from_linear(lin)

        b16 = w16.numel() * 2 / 2**20
        b8 = m_fp8.qweight.numel() / 2**20
        b4 = m_fp4.weight_bytes() / 2**20
        print(f"\n--- Layer {N}x{K} (VRAM: FP16={b16:.1f} MB | FP8={b8:.1f} MB | NVFP4={b4:.1f} MB) ---")
        print(f"  {'M':>4s} | {'FP16 us':>8s} | {'FP8 us':>8s} | {'NVFP4 us':>9s} {'BW GB/s':>8s} {'TFLOPS':>7s} | {'vs FP16':>8s} {'vs FP8':>7s}")
        for M in (1, 2, 4, 8, 16, 32, 256, 2048):
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            iters = 50 if M <= 32 else (20 if M <= 256 else 10)
            t16, t8, t4 = _interleaved_us([lambda x=x: F.linear(x, w16),
                                           lambda x=x: m_fp8(x),
                                           lambda x=x: m_fp4(x)], iters=iters)
            bw4 = (m_fp4.weight_bytes() + M * K * 2 + M * N * 2) / (t4 * 1e-6) / 1e9
            tf4 = (2.0 * M * N * K) / (t4 * 1e-6) / 1e12
            print(f"  {M:4d} | {t16:8.1f} | {t8:8.1f} | {t4:9.1f} {bw4:8.1f} {tf4:7.2f} | {t16/t4:7.2f}x {t8/t4:6.2f}x")
        del lin, w16, m_fp8, m_fp4
        gc.collect(); torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 4. End-to-end 13.4B LLM demo on 10.8 GB GPU!
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.w.float()).to(x.dtype)


def apply_rope(x, cos, sin):
    hd = x.shape[-1]
    xv = x.view(*x.shape[:-1], hd // 2, 2)
    a, b = xv[..., 0], xv[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class NVFP4Block(nn.Module):
    def __init__(self, dim, n_heads, n_kv, ffn, quantize_fn):
        super().__init__()
        self.nh, self.nkv, self.hd = n_heads, n_kv, dim // n_heads
        self.norm1 = RMSNorm(dim).to(device="cuda", dtype=torch.float16)
        self.norm2 = RMSNorm(dim).to(device="cuda", dtype=torch.float16)
        self.q_proj = quantize_fn(dim, dim)
        self.k_proj = quantize_fn(dim, n_kv * self.hd)
        self.v_proj = quantize_fn(dim, n_kv * self.hd)
        self.o_proj = quantize_fn(dim, dim)
        self.gate_proj = quantize_fn(dim, ffn)
        self.up_proj = quantize_fn(dim, ffn)
        self.down_proj = quantize_fn(ffn, dim)

    def forward(self, x, cos, sin, past=None, pos_idx=0):
        B, T, D = x.shape
        h = self.norm1(x)
        q = apply_rope(self.q_proj(h).view(B, T, self.nh, self.hd), cos, sin).transpose(1, 2)
        k = apply_rope(self.k_proj(h).view(B, T, self.nkv, self.hd), cos, sin).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        if past is not None:
            kb, vb = past
            kb[:, :, pos_idx:pos_idx + T, :] = k
            vb[:, :, pos_idx:pos_idx + T, :] = v
            ku, vu = kb[:, :, :pos_idx + T, :], vb[:, :, :pos_idx + T, :]
        else:
            ku, vu = k, v
        rep = self.nh // self.nkv
        if rep > 1:
            ku = ku.repeat_interleave(rep, 1)
            vu = vu.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q, ku, vu, is_causal=(past is None and T > 1))
        x = x + self.o_proj(o.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class DemoLLM(nn.Module):
    def __init__(self, dim, n_layers, n_heads, n_kv, ffn, vocab, mode="nvfp4"):
        super().__init__()
        self.cfg = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv=n_kv, ffn=ffn, vocab=vocab)
        self.embed = nn.Embedding(vocab, dim).to(device="cuda", dtype=torch.float16)
        self.norm = RMSNorm(dim).to(device="cuda", dtype=torch.float16)
        self.lm_head = nn.Linear(dim, vocab, bias=False).to(device="cuda", dtype=torch.float16)
        self.lm_head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)

        hd = dim // n_heads
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
        pos = torch.arange(0, 1024, device="cuda").float()
        ang = torch.outer(pos, inv)
        self.register_buffer("cos_cache", ang.cos()[None, :, None, :].half())
        self.register_buffer("sin_cache", ang.sin()[None, :, None, :].half())

        def make_lin(in_f, out_f):
            lin = nn.Linear(in_f, out_f, bias=False, device="cuda", dtype=torch.float16)
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2.0 * n_layers))
            if mode == "nvfp4":
                return NVFP4Linear.from_linear(lin)
            if mode == "fp8":
                f = FP8Linear.from_linear(lin, fmt="e4m3fn", group_size=None, nan_check=False,
                                          large_m=1024, large_m_backend="chunked")
                f.out_dtype = torch.float16
                return f
            return lin

        self.layers = nn.ModuleList([NVFP4Block(dim, n_heads, n_kv, ffn, make_lin) for _ in range(n_layers)])

    def make_kv(self, B, max_seq):
        c = self.cfg
        hd = c["dim"] // c["n_heads"]
        return [(torch.zeros(B, c["n_kv"], max_seq, hd, device="cuda", dtype=torch.float16),
                 torch.zeros(B, c["n_kv"], max_seq, hd, device="cuda", dtype=torch.float16))
                for _ in range(c["n_layers"])]

    @torch.no_grad()
    def forward(self, idx, kv=None, pos_idx=0):
        T = idx.shape[1]
        cos = self.cos_cache[:, pos_idx:pos_idx + T, :, :]
        sin = self.sin_cache[:, pos_idx:pos_idx + T, :, :]
        x = self.embed(idx)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, None if kv is None else kv[i], pos_idx)
        return F.linear(self.norm(x[:, -1:, :]), self.lm_head.weight)


def bench_cg_decode(model, B, ctx=512, repeats=25):
    kv = model.make_kv(B, ctx + 16)
    tok = torch.randint(0, model.cfg["vocab"], (B, 1), device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(4):
            _ = model(tok, kv, pos_idx=ctx)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = model(tok, kv, pos_idx=ctx)

    for _ in range(4): g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(repeats): g.replay()
        b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) / repeats)
    ms = statistics.median(ts)
    del g, kv, tok, out
    torch.cuda.empty_cache()
    return ms, B * 1000.0 / ms


def run_llm_demo():
    print("\n== [4/4] End-to-End LLM Productivity Demo (CUDA Graph Decode @ctx=512) ==")
    # Part A: 7.1B (Llama-3-8B class) FP8 vs NVFP4 direct head-to-head on 10.8 GB card!
    print("\n--- Part A: Llama-3-8B class (7.11B params, 32L, d=4096, ffn=14336) — FP8 vs NVFP4 ---")
    for mode in ("fp8", "nvfp4"):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        t0 = time.perf_counter()
        m = DemoLLM(4096, 32, 32, 8, 14336, 32000, mode=mode).eval()
        torch.cuda.synchronize()
        bt = time.perf_counter() - t0
        ids512 = torch.randint(0, 32000, (1, 512), device="cuda")
        # Prefill 512
        for _ in range(2): _ = m(ids512)
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(5): _ = m(ids512)
        b.record(); b.synchronize()
        p512 = a.elapsed_time(b) / 5.0
        d1 = bench_cg_decode(m, 1, 512)
        d4 = bench_cg_decode(m, 4, 512)
        d8 = bench_cg_decode(m, 8, 512)
        peak = torch.cuda.max_memory_allocated() / 2**20
        cur_w = torch.cuda.memory_allocated() / 2**20
        print(f"  [{mode:5s}] weights={cur_w:6.0f} MB  peak={peak:6.0f} MB (build={bt:.1f}s) | "
              f"prefill512={p512:5.1f}ms ({512000/p512:5.0f} t/s)")
        print(f"          decode: B=1 {d1[0]:5.2f}ms ({d1[1]:5.1f} tok/s) | "
              f"B=4 {d4[0]:5.2f}ms ({d4[1]:6.1f} tok/s) | B=8 {d8[0]:5.2f}ms ({d8[1]:6.1f} tok/s)")
        del m, ids512; gc.collect(); torch.cuda.empty_cache()

    # Part B: 13.4B (Qwen2.5-14B / Llama-13B class) — BOTH FP16 (25 GiB) AND FP8 (12.5 GiB) OOM on 10.8 GB!
    print("\n--- Part B: Qwen2.5-14B / 13.4B class (48L, d=5120, ffn=13824) — FP16 25 GiB & FP8 12.5 GiB BOTH OOM! ---")
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    t0 = time.perf_counter()
    m14 = DemoLLM(5120, 48, 40, 8, 13824, 32000, mode="nvfp4").eval()
    torch.cuda.synchronize()
    bt = time.perf_counter() - t0
    ids512 = torch.randint(0, 32000, (1, 512), device="cuda")
    for _ in range(2): _ = m14(ids512)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(5): _ = m14(ids512)
    b.record(); b.synchronize()
    p512 = a.elapsed_time(b) / 5.0
    d1 = bench_cg_decode(m14, 1, 512, repeats=15)
    d4 = bench_cg_decode(m14, 4, 512, repeats=15)
    d8 = bench_cg_decode(m14, 8, 512, repeats=15)
    peak = torch.cuda.max_memory_allocated() / 2**20
    cur_w = torch.cuda.memory_allocated() / 2**20
    print(f"  [nvfp4] weights={cur_w:6.0f} MB  peak={peak:6.0f} MB (build={bt:.1f}s) | "
          f"prefill512={p512:5.1f}ms ({512000/p512:5.0f} t/s)")
    print(f"          decode: B=1 {d1[0]:5.2f}ms ({d1[1]:5.1f} tok/s) | "
          f"B=4 {d4[0]:5.2f}ms ({d4[1]:6.1f} tok/s) | B=8 {d8[0]:5.2f}ms ({d8[1]:6.1f} tok/s)")
    del m14, ids512; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    print(f"GPU: {torch.cuda.get_device_name()}  sm_{''.join(map(str, torch.cuda.get_device_capability()))}  "
          f"VRAM: {torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30:.1f} GiB")
    run_self_checks()
    if args.check_only:
        return
    run_quality_comparison()
    run_layer_benchmarks()
    if not args.skip_llm:
        run_llm_demo()


if __name__ == "__main__":
    main()
