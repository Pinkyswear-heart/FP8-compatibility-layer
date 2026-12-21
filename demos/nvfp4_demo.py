"""NVFP4 (Blackwell 4-bit Microscaling Floating Point) W4A16 Transcoding Demo for Turing (sm_75).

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
  So ONE register-only __byte_perm(0x3E3C3800u, 0x46444240u, (m0<<4)|(m1<<12)) decodes TWO FP4
  weights directly into a packed half2 with zero branches and zero memory/LUT access!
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
from torch.cuda._utils import _cuda_load_module, _get_gpu_runtime_library, _nvrtc_compile

import tfp8
from tfp8 import _ext
from tfp8._chunked import chunked_linear
from tfp8.formats import E4M3FN, decode as decode_fp8, encode as encode_fp8
from tfp8.linear import FP8Linear

# --------------------------------------------------------------------------- CUDA NVRTC kernels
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

// ------------------------------------------------------------------ bit-exact FP4 E2M1 -> FP16x2
// FP16 high bytes of {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} are
//   {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46} (all low bytes are 0x00).
// One PRMT selects byte[m0] into byte 1, byte[m1] into byte 3, and byte[0]=0x00 into bytes 0 & 2.
__device__ __forceinline__ unsigned dec2_e2m1_h2(u8 packed) {
    unsigned p = packed;
    unsigned sel = ((p & 7u) << 4) | ((p & 0x70u) << 8);
    unsigned sgn = ((p & 0x08u) << 12) | ((p & 0x80u) << 24);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | sgn;
}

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
// One half-warp (16 threads) per 16-element micro-block (8 blocks per 128-thread CTA).
extern "C" __global__ void nvfp4_quantize_f16(const __half* __restrict__ w,
                                              u8* __restrict__ qw,
                                              u8* __restrict__ bs,
                                              float s_global,
                                              int num_blocks) {
    const int tid = threadIdx.x;
    const int blk_in_cta = tid >> 4;
    const int lane16 = tid & 15;
    const int bidx = blockIdx.x * 8 + blk_in_cta;
    if (bidx >= num_blocks) return;

    const float v = __half2float(w[(u64)bidx * 16 + lane16]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

    const float raw_scale = (s_global > 0.f) ? (amax / (6.0f * s_global)) : 0.f;
    const u8 sb_code = enc1_e4m3_rne(raw_scale);
    if (lane16 == 0) bs[bidx] = sb_code;

    const float sb = dec1_e4m3_f32(sb_code);
    const float denom = sb * s_global;
    const u8 nib = enc1_e2m1_rne((denom > 0.f) ? (v / denom) : 0.f);
    // Pair even lane16 with lane16+1 into 1 packed byte
    const unsigned partner = __shfl_down_sync(0xffffffff, (unsigned)nib, 1);
    if ((lane16 & 1) == 0) {
        qw[(u64)bidx * 8 + (lane16 >> 1)] = static_cast<u8>(nib | (partner << 4));
    }
}

// ------------------------------------------------------------------ 2. Test utility: decode all 16 E2M1 codes
extern "C" __global__ void nvfp4_test_dec16(__half* __restrict__ out) {
    int i = threadIdx.x;
    if (i < 8) {
        u8 packed = static_cast<u8>((2 * i) | ((2 * i + 1) << 4));
        unsigned h2 = dec2_e2m1_h2(packed);
        *reinterpret_cast<unsigned*>(&out[2 * i]) = h2;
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

    auto accum_32 = [&](uint4 raw, u16 sc2, const float2 x_lo[MT][8], const float2 x_hi[MT][8],
                        float a[MT]) {
        const float s0 = dec1_e4m3_f32(static_cast<u8>(sc2 & 0xFFu));
        const float s1 = dec1_e4m3_f32(static_cast<u8>(sc2 >> 8));
        const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
        float d0[MT], d1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { d0[m] = 0.f; d1[m] = 0.f; }
        // First 16 weights (w[0], w[1]) -> block scale s0
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            unsigned word = w[wi];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                unsigned h2 = dec2_e2m1_h2(static_cast<u8>((word >> (bi * 8)) & 0xFFu));
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                int idx = wi * 4 + bi;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    d0[m] = fmaf(wf.x, x_lo[m][idx].x, d0[m]);
                    d0[m] = fmaf(wf.y, x_lo[m][idx].y, d0[m]);
                }
            }
        }
        // Second 16 weights (w[2], w[3]) -> block scale s1
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            unsigned word = w[wi + 2];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                unsigned h2 = dec2_e2m1_h2(static_cast<u8>((word >> (bi * 8)) & 0xFFu));
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                int idx = wi * 4 + bi;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    d1[m] = fmaf(wf.x, x_hi[m][idx].x, d1[m]);
                    d1[m] = fmaf(wf.y, x_hi[m][idx].y, d1[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            a[m] = fmaf(d0[m], s0, a[m]);
            a[m] = fmaf(d1[m], s1, a[m]);
        }
    };

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int gk = k0 + lane * 32;
        if (gk < K) {
            const int g_byte = gk >> 1;
            const int g_blk = gk >> 4;
            uint4 rw0 = v0 ? ld_cs_u4(qw + (u64)n0 * halfK + g_byte) : make_uint4(0, 0, 0, 0);
            uint4 rw1 = v1 ? ld_cs_u4(qw + (u64)n1 * halfK + g_byte) : make_uint4(0, 0, 0, 0);
            u16 sc0 = v0 ? ld_cs_u16(bs + (u64)n0 * nblkK + g_blk) : 0;
            u16 sc1 = v1 ? ld_cs_u16(bs + (u64)n1 * nblkK + g_blk) : 0;

            float2 x_lo[MT][8], x_hi[MT][8];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                int gm = (m < M) ? m : 0;
                const __half* xp = x + (u64)gm * K + gk;
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xp));
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                uint4 xv2 = __ldg(reinterpret_cast<const uint4*>(xp + 16));
                uint4 xv3 = __ldg(reinterpret_cast<const uint4*>(xp + 24));
                const unsigned u_lo[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                const unsigned u_hi[8] = {xv2.x, xv2.y, xv2.z, xv2.w, xv3.x, xv3.y, xv3.z, xv3.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x_lo[m][i] = __half22float2(*reinterpret_cast<const __half2*>(&u_lo[i]));
                    x_hi[m][i] = __half22float2(*reinterpret_cast<const __half2*>(&u_hi[i]));
                }
            }
            if (v0) accum_32(rw0, sc0, x_lo, x_hi, acc0);
            if (v1) accum_32(rw1, sc1, x_lo, x_hi, acc1);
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

// ------------------------------------------------------------------ 4. Coalesced Compact-FP4 Tensor Core (M = 3..64)
// 4 warps (128 threads), BK = 256 weights = 128 packed bytes + 16 scale bytes per row!
//   tc16: BM=16, BN=32, BK=256 -> sA=8.5 KB, sB=4.6 KB, sS=1.0 KB = 14.1 KB smem -> 4 blocks/SM!!
//   tc32: BM=32, BN=64, BK=256 -> sA=16.9 KB, sB=9.2 KB, sS=2.0 KB = 28.1 KB smem -> 2 blocks/SM!
// Every (gid, tid_g) lane owns exactly ONE 16-element NVFP4 block per s64 sub-step:
//   dec2_e2m1_h2 (1 PRMT per pair) -> __hmul2 by E4M3 block scale (max 6*448=2688, zero FP16 overflow!)
//   -> mma.sync.m16n8k8.f32.f16.f16.f32 -> multiply s_global once at epilogue!
template <int BM, int BN>
__device__ void nvfp4_tc_impl(const __half* __restrict__ x,
                              const u8* __restrict__ qw,
                              const u8* __restrict__ bs,
                              const float* __restrict__ bias,
                              __half* __restrict__ y,
                              float s_global, int M, int N, int K, int has_bias) {
    constexpr int BK = 256;
    constexpr int MI = BM / 16;
    constexpr int NJ = BN / 32;
    constexpr int BK_BYTES = BK / 2;     // 128 bytes packed FP4 per row
    constexpr int BK_BLKS = BK / 16;     // 16 E4M3 scale bytes per row
    constexpr int A_STEPS = (BK / 8) / 8; // 4 uint4 loads per row per thread (8 threads/row)

    __shared__ __align__(128) unsigned sA[BM][BK / 2 + 4];
    __shared__ __align__(128) u8 sB[BN][BK_BYTES + 16];
    __shared__ __align__(16)  u8 sS[BN][BK_BLKS + 16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col0 = blockIdx.x * BN;
    const int row0 = blockIdx.y * BM;
    const int wn0 = col0 + warp * (8 * NJ);
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r0 = tid >> 3, a_t = tid & 7;
    const int halfK = K >> 1;
    const int nblkK = K >> 4;

    // Coalesced B load: 8 lanes per row * 16B = 128B/row -> 4 rows per warp load!
    // NJ=1 (8 rows/warp) -> 2 iters; NJ=2 (16 rows/warp) -> 4 iters.
    constexpr int B_ITERS = (8 * NJ) / 4;
    const int br_in = lane >> 3;        // 0..3
    const int bc_in = (lane & 7) * 16;  // 0, 16, ..., 112 (bytes)

    float acc[MI][NJ][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kb0 = k0 >> 1;
        const int ks0 = k0 >> 4;

        // 1. Prefetch packed FP4 weights FIRST (hides GDDR6 latency behind A loads)
        uint4 braw[B_ITERS];
#pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            int r_loc = bi * 4 + br_in;
            int gn = wn0 + r_loc;
            int gb = kb0 + bc_in;
            braw[bi] = (gn < N && gb < halfK)
                ? ld_cs_u4(qw + (u64)gn * halfK + gb)
                : make_uint4(0, 0, 0, 0);
        }

        // Prefetch 16-byte E4M3 block scale vectors (1 thread per row of warp!)
        uint4 sraw;
        bool has_sr = (lane < 8 * NJ);
        if (has_sr) {
            int gn = wn0 + lane;
            const u8* sp = bs + (u64)gn * nblkK + ks0;
            if (gn < N && ks0 + 16 <= nblkK && ((reinterpret_cast<u64>(sp) & 15ull) == 0ull)) {
                sraw = ld_cs_u4(sp);
            } else if (gn < N) {
                u8 tmp[16];
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (ks0 + i < nblkK) ? ld_cs_u8(sp + i) : 0;
                sraw = *reinterpret_cast<const uint4*>(tmp);
            } else {
                sraw = make_uint4(0, 0, 0, 0);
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
            int r_loc = bi * 4 + br_in;
            *reinterpret_cast<uint4*>(&sB[warp * (8 * NJ) + r_loc][bc_in]) = braw[bi];
        }
        if (has_sr) {
            *reinterpret_cast<uint4*>(&sS[warp * (8 * NJ) + lane][0]) = sraw;
        }
        __syncthreads();

        // 4. Decode 16 FP4 weights + multiply E4M3 block scale in FP16 + fire Tensor Core MMA!
#pragma unroll
        for (int s64 = 0; s64 < 4; ++s64) {
            const int a_base = s64 * 32 + tid_g * 8;
            const int b_byte = s64 * 32 + tid_g * 8;
            const int s_col = s64 * 4 + tid_g;
#pragma unroll
            for (int nj = 0; nj < NJ; ++nj) {
                const int b_row = warp * (8 * NJ) + nj * 8 + gid;
                uint2 raw = *reinterpret_cast<const uint2*>(&sB[b_row][b_byte]);
                u8 sb_code = sS[b_row][s_col];
                unsigned sh = dec1_e4m3_f16bits(sb_code);
                unsigned sh2_u = sh | (sh << 16);
                __half2 sc_h2 = *reinterpret_cast<const __half2*>(&sh2_u);

                unsigned hb[8];
                hb[0] = dec2_e2m1_h2(static_cast<u8>(raw.x & 0xFFu));
                hb[1] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 8) & 0xFFu));
                hb[2] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 16) & 0xFFu));
                hb[3] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 24) & 0xFFu));
                hb[4] = dec2_e2m1_h2(static_cast<u8>(raw.y & 0xFFu));
                hb[5] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 8) & 0xFFu));
                hb[6] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 16) & 0xFFu));
                hb[7] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 24) & 0xFFu));

#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    __half2 b_scaled = __hmul2(*reinterpret_cast<const __half2*>(&hb[p]), sc_h2);
                    unsigned bp = *reinterpret_cast<const unsigned*>(&b_scaled);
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

    // 5. Epilogue: apply single global FP32 tensor scale + bias -> FP16 output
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

extern "C" __global__ void __launch_bounds__(128, 4) nvfp4_tc16(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    nvfp4_tc_impl<16, 32>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) nvfp4_tc32(
    const __half* x, const u8* qw, const u8* bs, const float* bias,
    __half* y, float s_global, int M, int N, int K, int has_bias) {
    nvfp4_tc_impl<32, 64>(x, qw, bs, bias, y, s_global, M, N, K, has_bias);
}

// ------------------------------------------------------------------ 5. Fast dequant to FP16 (for large-M chunked cuBLAS)
// Each thread decodes 16 NVFP4 weights (8 packed bytes + 1 E4M3 scale) -> 32B FP16 output.
extern "C" __global__ void nvfp4_dequant_f16(const u8* __restrict__ qw,
                                             const u8* __restrict__ bs,
                                             __half* __restrict__ out,
                                             float s_global, int N, int K) {
    const int nblk = K >> 4;
    const int halfK = K >> 1;
    for (int n = blockIdx.y; n < N; n += gridDim.y) {
        const u8* qrow = qw + (u64)n * halfK;
        const u8* srow = bs + (u64)n * nblk;
        __half* orow = out + (u64)n * K;
        for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nblk; b += gridDim.x * blockDim.x) {
            uint2 raw = ld_cs_u2(qrow + (b << 3));
            float sc = dec1_e4m3_f32(ld_cs_u8(srow + b)) * s_global;
            __half sc_h = __float2half_rn(sc);
            unsigned sh = *reinterpret_cast<const u16*>(&sc_h);
            unsigned sh2_u = sh | (sh << 16);
            __half2 sc_h2 = *reinterpret_cast<const __half2*>(&sh2_u);

            unsigned h[8];
            h[0] = dec2_e2m1_h2(static_cast<u8>(raw.x & 0xFFu));
            h[1] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 8) & 0xFFu));
            h[2] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 16) & 0xFFu));
            h[3] = dec2_e2m1_h2(static_cast<u8>((raw.x >> 24) & 0xFFu));
            h[4] = dec2_e2m1_h2(static_cast<u8>(raw.y & 0xFFu));
            h[5] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 8) & 0xFFu));
            h[6] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 16) & 0xFFu));
            h[7] = dec2_e2m1_h2(static_cast<u8>((raw.y >> 24) & 0xFFu));
            unsigned o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc_h2);
                o[i] = *reinterpret_cast<const unsigned*>(&v);
            }
            __half* dst = orow + (b << 4);
            *reinterpret_cast<uint4*>(dst)     = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    }
}
"""

_KERNEL_NAMES = [
    "nvfp4_quantize_f16", "nvfp4_test_dec16",
    "nvfp4_gemv_m1", "nvfp4_gemv_m2",
    "nvfp4_tc16", "nvfp4_tc32",
    "nvfp4_dequant_f16",
]
_MOD = None
_FUNCS = {}
_K_QUANT = ("t", "t", "t", "f", "i")
_K_W4A16 = ("t", "t", "t", "t", "t", "f", "i", "i", "i", "i")
_K_DEQ = ("t", "t", "t", "f", "i", "i")


def _load_kernels():
    global _MOD
    if _MOD is None:
        major, minor = torch.cuda.get_device_capability(0)
        t0 = time.perf_counter()
        cubin, _ = _nvrtc_compile(NVFP4_CUDA_SRC, _KERNEL_NAMES[0], f"{major}{minor}", None, ["--std=c++17"])
        _MOD = _cuda_load_module(cubin, _KERNEL_NAMES)
        for name in _KERNEL_NAMES:
            _FUNCS[name] = _MOD[name].func
        dt = time.perf_counter() - t0
        print(f"[nvfp4] NVRTC compiled {len(_KERNEL_NAMES)} kernels for sm_{major}{minor} in {dt:.2f}s")
    return _FUNCS


def _launch_fp4(name, grid, block, args, kinds):
    drv = _ext._driver()
    fn = _load_kernels()[name]
    key = ("nvfp4", name, kinds)
    slot = drv["slots"].get(key)
    if slot is None:
        slot = drv["slots"][key] = _ext._holders(drv["ctypes"], kinds)
    holders, arr = slot
    for h, a in zip(holders, args):
        h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
    rc = drv["launch"](fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0,
                       drv["stream"](0), arr, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel({name}) failed: {rc}")


# --------------------------------------------------------------------------- Python reference & NVFP4Linear
E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def quantize_nvfp4_ref(w: torch.Tensor):
    """Exact Python reference NVFP4 quantizer (G=16 E4M3FN block scales + FP32 global scale)."""
    N, K = w.shape
    assert K % 16 == 0
    wf = w.float()
    amax_t = wf.abs().max().item()
    s_global = max(amax_t / (6.0 * 448.0), 1e-30) if amax_t > 0.0 else 1.0
    blks = wf.reshape(N, K // 16, 16)
    amax_b = blks.abs().amax(dim=-1)
    raw_sb = amax_b / (6.0 * s_global)
    bs = encode_fp8(raw_sb, E4M3FN)
    sb = decode_fp8(bs, E4M3FN).float()
    denom = (sb * s_global).unsqueeze(-1)
    x = torch.where(denom > 0, blks / denom.clamp_min(1e-38), torch.zeros_like(blks))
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
    nibs = (sgn | m).reshape(N, K // 2, 2)
    qw = (nibs[..., 0] | (nibs[..., 1] << 4)).contiguous()
    return qw, bs.contiguous(), float(s_global)


def quantize_nvfp4_cuda(w16: torch.Tensor):
    """Fused GPU NVFP4 weight quantizer."""
    N, K = w16.shape
    assert w16.is_cuda and w16.dtype == torch.float16 and K % 16 == 0
    wc = w16.contiguous()
    amax_t = wc.abs().max().float().item()
    s_global = max(amax_t / (6.0 * 448.0), 1e-30) if amax_t > 0.0 else 1.0
    num_blocks = N * (K // 16)
    qw = torch.empty(N, K // 2, dtype=torch.uint8, device=w16.device)
    bs = torch.empty(N, K // 16, dtype=torch.uint8, device=w16.device)
    _launch_fp4("nvfp4_quantize_f16", ((num_blocks + 7) // 8, 1, 1), (128, 1, 1),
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


class NVFP4Linear(nn.Module):
    """Drop-in W4A16 Linear layer storing weights in exact NVFP4 (4.5 bits/weight)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 large_m: int = 257, workspace_mb: int = 32, device=None):
        super().__init__()
        assert in_features % 32 == 0, f"NVFP4Linear requires in_features % 32 == 0, got {in_features}"
        self.in_features = in_features
        self.out_features = out_features
        self.large_m = large_m
        self.workspace_mb = workspace_mb
        self.register_buffer("qweight", torch.zeros(out_features, in_features // 2, dtype=torch.uint8, device=device))
        self.register_buffer("block_scale", torch.zeros(out_features, in_features // 16, dtype=torch.uint8, device=device))
        self.register_buffer("bias_f32", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)
        self.s_global = 1.0
        self._prepared = None

    @classmethod
    def from_linear(cls, lin: nn.Linear, large_m: int = 257, workspace_mb: int = 32):
        w16 = lin.weight.data.to(dtype=torch.float16)
        m = cls(lin.in_features, lin.out_features, lin.bias is not None,
                large_m=large_m, workspace_mb=workspace_mb, device=w16.device)
        qw, bs, sg = quantize_nvfp4_cuda(w16)
        m.qweight.copy_(qw)
        m.block_scale.copy_(bs)
        m.s_global = sg
        if lin.bias is not None:
            m.bias_f32.copy_(lin.bias.data.float())
        return m

    def weight_bytes(self) -> int:
        b = self.qweight.numel() + self.block_scale.numel() + 4
        if self.bias_f32 is not None:
            b += self.bias_f32.numel() * 4
        return b

    def _ensure_prepared(self):
        if self._prepared is None:
            drv = _ext._driver()
            funcs = _load_kernels()
            holders, arr = _ext._holders(drv["ctypes"], _K_W4A16)
            b = self.bias_f32 if self.bias_f32 is not None else self.block_scale
            for h, a in zip(holders, [None, self.qweight, self.block_scale, b, None,
                                      float(self.s_global), 0, self.out_features, self.in_features,
                                      int(self.bias_f32 is not None)]):
                h.value = a.data_ptr() if isinstance(a, torch.Tensor) else (0 if a is None else a)
            self._prepared = (drv["launch"], drv["stream"], funcs, holders, arr,
                              holders[0], holders[4], holders[6])
        return self._prepared

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        if not shape or shape[-1] != self.in_features:
            raise ValueError(f"NVFP4Linear expected last dim {self.in_features}, got shape {tuple(shape)}")
        x2 = x if (x.dim() == 2 and x.is_contiguous()) else x.reshape(-1, shape[-1]).contiguous()
        if x2.dtype != torch.float16:
            x2 = x2.half()
        M, K = x2.shape
        N = self.out_features
        if M == 0:
            return torch.empty(*shape[:-1], N, dtype=torch.float16, device=x.device)

        if M < self.large_m:
            launch, stream_fn, funcs, _holders, arr, h_x, h_y, h_m = self._ensure_prepared()
            y = torch.empty(shape[:-1] + (N,), dtype=torch.float16, device=x.device)
            h_x.value = x2.data_ptr()
            h_y.value = y.data_ptr()
            h_m.value = M
            if M <= 2:
                fn = funcs["nvfp4_gemv_m1" if M == 1 else "nvfp4_gemv_m2"]
                gx, gy = (N + 7) // 8, 1
            elif M <= 16:
                fn = funcs["nvfp4_tc16"]
                gx, gy = (N + 31) // 32, 1
            else:
                fn = funcs["nvfp4_tc32"]
                gx, gy = (N + 63) // 64, (M + 31) // 32
            rc = launch(fn, gx, gy, 1, 128, 1, 1, 0, stream_fn(0), arr, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(nvfp4) failed: {rc}")
            return y

        nblk = K >> 4
        gx = max(1, min((nblk + 127) // 128, 65535))

        def dequant_into(w16, n0, n1):
            nr = n1 - n0
            _launch_fp4("nvfp4_dequant_f16", (gx, min(nr, 65535), 1), (128, 1, 1),
                        [self.qweight[n0:n1], self.block_scale[n0:n1], w16,
                         float(self.s_global), nr, K], _K_DEQ)

        y = chunked_linear(x2, None, N, self.bias_f32, torch.float16, self.workspace_mb, dequant_into)
        return y if x.dim() == 2 else y.reshape(*shape[:-1], N)


# --------------------------------------------------------------------------- 1. Self-checks & register audit
def run_self_checks():
    print("\n== [1/4] NVFP4 Exactness Gates & Register/Spill Audit ==")
    funcs = _load_kernels()

    # Check register counts & 0 spills via cuFuncGetAttribute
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
    print("  PASS GPU fused nvfp4_quantize_f16 matches Python reference bit-for-bit")

    # Gate 3: End-to-end kernel accuracy across M=1,2,4,8,16,32,64,256, ragged K, tail N, with/without bias
    for N, K, bias in ((200, 544, True), (300, 1056, False), (512, 2048, True)):
        torch.manual_seed(N + K)
        lin = nn.Linear(K, N, bias=bias, device="cuda", dtype=torch.float16)
        m = NVFP4Linear.from_linear(lin)
        W_ref = dequantize_nvfp4_ref(m.qweight, m.block_scale, m.s_global)
        b_ref = m.bias_f32.double() if bias else 0.0
        for M in (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 300):
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            y = m(x).double()
            ref = x.double() @ W_ref.t() + b_ref
            tol = 2.0 ** -10 * ref.abs() + 5e-4 * ref.abs().max() + 1e-5
            bad = ((y - ref).abs() > tol).sum().item()
            assert bad == 0, f"Mismatch M={M} N={N} K={K} bias={bias}: {bad} bad elements"
    print("  PASS all NVFP4 kernels (gemv M=1..2, tc16 M=3..16, tc32 M=17..256, chunked M>=257) match FP64 ref")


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
        m_fp4 = NVFP4Linear.from_linear(lin, large_m=257)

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
    print(f"GPU: {torch.cuda.get_device_name(0)}  sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}  "
          f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    run_self_checks()
    if args.check_only:
        return
    run_quality_comparison()
    run_layer_benchmarks()
    if not args.skip_llm:
        run_llm_demo()


if __name__ == "__main__":
    main()
