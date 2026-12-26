// TFP8 W8A16 kernels for Turing (sm_75): FP8 weights stay resident as uint8, are decoded
// inside the tile, multiplied on FP16 tensor cores (or FP32 FMA for GEMV) with FP32
// accumulation. No full FP16 weight is ever written to global memory.
//
//   y[m,n] = xs[m] * sum_g ws[n,g] * sum_{k in g} x16[m,k] * dec(wq[n,k])  + bias[n]
//
//   x16  : fp16 [M,K] row-major       (activation, already divided by a power-of-2 row scale xs)
//   wq   : uint8 [N,K] row-major      (FP8 codes, E4M3FN or E5M2 selected by fmt)
//   ws   : f32 [N, K/G]               (per-output-channel when G == K, per-K-group otherwise)
//   xs   : f32 [M] or nullptr         (activation row scale, exact power of two; nullptr => 1.0)
//   bias : f32 [N] (ignored when has_bias == 0)
//   y    : fp16 / bf16 / fp32 [M,N], written straight from the FP32 accumulator.
//
// Decode: bit arithmetic, not a shared-memory LUT.
//   e5m2  -> fp16 is __byte_perm(w, 0, 0x1404 / 0x3424) (same bias 15, exact for all 256 codes).
//   e4m3fn -> packed half2 at 1/256 scale, then one exact power-of-two
//             multiply for both normal and subnormal values. Repair NaNs separately.
// The LUT is kept as the fallback for unknown formats and only loaded into smem when fmt == FMT_LUT.
// Compiled at runtime with NVRTC (no host compiler needed on Windows).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef unsigned char u8;
typedef unsigned long long u64;

constexpr int FMT_E4M3FN = 0, FMT_E5M2 = 1, FMT_LUT = 2;

__device__ __forceinline__ void store_out(__half* y, u64 i, float v) { y[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_out(__nv_bfloat16* y, u64 i, float v) { y[i] = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store_out(float* y, u64 i, float v) { y[i] = v; }

// Non-allocating cache-streaming 128-bit load for one-shot FP8 weights (evict-first hint so
// streamed weights do not evict reused activation vectors from Turing's L1/L2 cache).
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ---------------------------------------------------------------- bit-exact FP8 decode
// E4M3FN has exponent bias 7, versus 15 for half. Aligning the exponent
// and mantissa (including subnormals) gives value / 256 exactly. The
// smallest nonzero intermediate is 2^-17, representable in half.
__device__ __forceinline__ unsigned e4m3_pair_div256(unsigned bytes) {
    return ((bytes >> 1) & 0x3f803f80u) | (bytes & 0x80008000u);
}

// Set bit 7 only for +/-NaN. Adding 1 to a 7-bit magnitude never carries
// into the next byte, so all four tests are independent.
__device__ __forceinline__ unsigned e4m3_nan_flags(unsigned w) {
    return (w & 0x7f7f7f7fu) + 0x01010101u;
}

template<bool ExactScale = false>
__device__ __forceinline__ void dec4x4_e4m3(uint4 raw, unsigned out[8], float ratio = 1.f) {
    // The exponent rebase can absorb the existing half2 scale multiply.
    // Keep the original FP32 rounding for ratios below half's normal range.
    // For materialized weights the scale can be an arbitrary checkpoint
    // float. Fold it only if the rebased multiplier is exactly representable.
    // Both half operands then multiply exactly in FP32 before half rounding.
    const float rebased = ratio * 256.f;
    const bool separate_scale = ExactScale
        ? !(fabsf(rebased) <= 65504.f && __half2float(__float2half_rn(rebased)) == rebased)
        : !(fabsf(ratio) >= 6.103515625e-5f);
    const __half2 scale = __float2half2_rn(separate_scale ? 256.f : rebased);
    const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
    unsigned invalid = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        invalid |= e4m3_nan_flags(w[i]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned b = __byte_perm(w[i], 0u, j ? 0x3424u : 0x1404u);
            unsigned h = e4m3_pair_div256(b);
            __half2 pair = __hmul2(*reinterpret_cast<const __half2*>(&h), scale);
            out[2*i+j] = *reinterpret_cast<unsigned*>(&pair);
        }
    }
    if (__builtin_expect(separate_scale, 0)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&out[i]));
            __half2 pair = __floats2half2_rn(f.x * ratio, f.y * ratio);
            out[i] = *reinterpret_cast<unsigned*>(&pair);
        }
    }
    if (__builtin_expect((invalid & 0x80808080u) != 0, 0)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned b = w[i/2] >> (16 * (i & 1));
            if ((b & 0x7fu) == 0x7fu) out[i] = (out[i] & 0xffff8000u) | 0x7e00u;
            if ((b & 0x7f00u) == 0x7f00u) out[i] = (out[i] & 0x8000ffffu) | 0x7e000000u;
        }
    }
}

// General 16-byte decode (E4M3FN / E5M2 / LUT fallback). Always inlined: __noinline__ forces an
// ABI stack frame and hurts GEMV/GEMM throughput by ~1.5x.
__device__ __forceinline__ void dec4x4(uint4 raw, int fmt, const __half* lut, unsigned out[8]) {
    if (__builtin_expect(fmt == FMT_E4M3FN, 1)) {
        dec4x4_e4m3(raw, out);
        return;
    }
    if (fmt == FMT_E5M2) {
        out[0] = __byte_perm(raw.x, 0u, 0x1404u); out[1] = __byte_perm(raw.x, 0u, 0x3424u);
        out[2] = __byte_perm(raw.y, 0u, 0x1404u); out[3] = __byte_perm(raw.y, 0u, 0x3424u);
        out[4] = __byte_perm(raw.z, 0u, 0x1404u); out[5] = __byte_perm(raw.z, 0u, 0x3424u);
        out[6] = __byte_perm(raw.w, 0u, 0x1404u); out[7] = __byte_perm(raw.w, 0u, 0x3424u);
        return;
    }
    const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u8* b = reinterpret_cast<const u8*>(&w[i]);
        out[2 * i]     = __half_as_ushort(lut[b[0]]) | ((unsigned)__half_as_ushort(lut[b[1]]) << 16);
        out[2 * i + 1] = __half_as_ushort(lut[b[2]]) | ((unsigned)__half_as_ushort(lut[b[3]]) << 16);
    }
}

// End of standalone FP8 decoder

// ---------------------------------------------------------------- GEMV / small M (M <= 8)
// 4 warps/block, 2 output channels/warp (8 output channels/block).
// Activations are read directly through L1/L2 (__ldg): no sX shared-memory staging and zero
// __syncthreads() in the K loop, letting Turing allocate 64 KB L1 cache and keeping 2 independent
// 128-bit weight loads in flight per lane while amortizing each activation load/conversion across
// two output rows. Requires K % 16 == 0 and G % 16 == 0.
constexpr int GEMV_MAXM = 8;
constexpr int GEMV_BK = 512;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_ROWS = 2;

constexpr int DT_F16 = 0, DT_BF16 = 1, DT_F32 = 2;

template <int DT>
__device__ __forceinline__ void load16_ldg(const void* __restrict__ row, int off, float out[16]) {
    if constexpr (DT == DT_F16) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row) + off));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row) + off + 8));
        const unsigned xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xv[i]));
            out[2 * i] = f.x; out[2 * i + 1] = f.y;
        }
    } else if constexpr (DT == DT_BF16) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(row) + off));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(row) + off + 8));
        const unsigned xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
            out[2 * i] = f.x; out[2 * i + 1] = f.y;
        }
    } else {
        const float* p = reinterpret_cast<const float*>(row) + off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v = __ldg(reinterpret_cast<const float4*>(p + 4 * i));
            out[4 * i] = v.x; out[4 * i + 1] = v.y; out[4 * i + 2] = v.z; out[4 * i + 3] = v.w;
        }
    }
}

// M=1..2 for aligned E4M3FN groups, plus M=3 for G=128. One output
// channel per warp. Token rows reuse the same decoded weight pair.
// Placing the 7 magnitude bits at half bits 7..13 gives exactly w / 256,
// including subnormals and signed zero. Restore that power of two after
// accumulation. Even the smallest nonzero FP16 product here is 2^-41,
// so this preserves the FP32 FMA sequence of gemv_w8a16.
template <bool GROUPED, int MT = 1>
__device__ __forceinline__ void gemv_e4m3_f16(
        const __half* __restrict__ x, const u8* __restrict__ w,
        const float* __restrict__ ws, const float* __restrict__ bias,
        __half* __restrict__ y, int N, int K, int has_bias, int G = 128) {
    const int n = blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (n >= N) return;

    // K and G are multiples of 32. A 16-byte vector never crosses a group.
    const bool pow2 = (G & (G - 1)) == 0;
    const int shift = __ffs(G) - 1;
    const int groups = pow2 ? (K >> shift) : K / G;
    float total[MT] = {};
    unsigned invalid = 0;
#pragma unroll 1
    for (int col = lane * 16; col < K; col += GEMV_BK) {
        const uint4 raw = ld_cs_u4(w + (u64)n * K + col);
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
        float xv[MT][16], dot[MT] = {};
#pragma unroll
        for (int m = 0; m < MT; ++m)
            load16_ldg<DT_F16>(x + (u64)m * K, col, xv[m]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned v = words[i];
            // Only +/-NaN produces bit 7 in a byte. No inter-byte carries.
            invalid |= e4m3_nan_flags(v);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned b = __byte_perm(v, 0u, j ? 0x3424u : 0x1404u);
                const unsigned h = e4m3_pair_div256(b);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    dot[m] = fmaf(xv[m][4 * i + 2 * j], f.x, dot[m]);
                    dot[m] = fmaf(xv[m][4 * i + 2 * j + 1], f.y, dot[m]);
                }
            }
        }
        const float sc = GROUPED ? ws[(u64)n * groups + (pow2 ? (col >> shift) : col / G)] : 1.f;
#pragma unroll
        for (int m = 0; m < MT; ++m)
            total[m] = GROUPED ? fmaf(dot[m] * 256.f, sc, total[m]) : total[m] + dot[m];
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = GROUPED ? total[m] : (total[m] * 256.f) * ws[n];
        if (invalid & 0x80808080u) a = __int_as_float(0x7fc00000);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (!lane) store_out(y, (u64)m * N + n, a + (has_bias ? bias[n] : 0.f));
    }
}


extern "C" __global__ void tfp8_gemv_pc_f16(const __half* x, const u8* w, const float* ws,
        const float* bias, __half* y, int N, int K, int has_bias, int G) {
    gemv_e4m3_f16<false>(x, w, ws, bias, y, N, K, has_bias);
}
extern "C" __global__ void tfp8_gemv_g128_f16(const __half* x, const u8* w, const float* ws,
        const float* bias, __half* y, int N, int K, int has_bias, int G) {
    gemv_e4m3_f16<true>(x, w, ws, bias, y, N, K, has_bias);
}
extern "C" __global__ void tfp8_gemv_group_f16(const __half* x, const u8* w, const float* ws,
        const float* bias, __half* y, int N, int K, int has_bias, int G) {
    gemv_e4m3_f16<true>(x, w, ws, bias, y, N, K, has_bias, G);
}

template <typename XT, int DT, int MT, typename OutT>
__device__ void gemv_w8a16(const void* __restrict__ x, const u8* __restrict__ w,
                           const __half* __restrict__ lut, const float* __restrict__ ws,
                           const float* __restrict__ xs, const float* __restrict__ bias,
                           OutT* __restrict__ y, int M, int N, int K, int G, int has_bias,
                           int fmt) {
    (void)xs;
    __shared__ __half sl[256];
    if (__builtin_expect(fmt == FMT_LUT, 0)) {
        for (int i = threadIdx.x; i < 256; i += GEMV_WARPS * 32) sl[i] = lut[i];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5)) * GEMV_ROWS;
    if (n0 >= N) return;

    float acc[GEMV_ROWS][MT];
#pragma unroll
    for (int r = 0; r < GEMV_ROWS; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    const int ng = K / G;
    const bool per_chan = (G == K);
    const bool g_pow2 = (G & (G - 1)) == 0;
    const int g_shift = __ffs(G) - 1;
    const int j = lane * 16;
    const XT* xp = reinterpret_cast<const XT*>(x);

    for (int k0 = 0; k0 < K; k0 += GEMV_BK) {
        const int col = k0 + j;
        if (col >= K) break;
        uint4 raw[GEMV_ROWS];
#pragma unroll
        for (int r = 0; r < GEMV_ROWS; ++r) {
            int n = n0 + r;
            raw[r] = (n < N) ? ld_cs_u4(w + (u64)n * K + col)
                             : make_uint4(0, 0, 0, 0);
        }
        float s[GEMV_ROWS];
        if (!per_chan) {
            const int g = g_pow2 ? (col >> g_shift) : (col / G);
#pragma unroll
            for (int r = 0; r < GEMV_ROWS; ++r)
                s[r] = (n0 + r < N) ? ws[(u64)(n0 + r) * ng + g] : 0.f;
        }
        float wf[GEMV_ROWS][16];
#pragma unroll
        for (int r = 0; r < GEMV_ROWS; ++r) {
            unsigned h2[8];
            dec4x4(raw[r], fmt, sl, h2);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2[i]));
                wf[r][2 * i] = f.x;
                wf[r][2 * i + 1] = f.y;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || m < M) {
                float xv[16];
                load16_ldg<DT>(xp + (u64)m * K, col, xv);
#pragma unroll
                for (int r = 0; r < GEMV_ROWS; ++r) {
                    float p = 0.f;
#pragma unroll
                    for (int t = 0; t < 16; ++t) p = fmaf(xv[t], wf[r][t], p);
                    acc[r][m] = per_chan ? (acc[r][m] + p) : fmaf(p, s[r], acc[r][m]);
                }
            }
        }
    }

    if (per_chan) {
#pragma unroll
        for (int r = 0; r < GEMV_ROWS; ++r) {
            const float sc = (n0 + r < N) ? ws[(u64)(n0 + r) * ng] : 0.f;
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] *= sc;
        }
    }

#pragma unroll
    for (int r = 0; r < GEMV_ROWS; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][m] += __shfl_xor_sync(0xffffffff, acc[r][m], o);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < GEMV_ROWS; ++r) {
            int n = n0 + r;
            if (n >= N) continue;
            const float bv = has_bias ? bias[n] : 0.f;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (MT == 1 || m < M) store_out(y, (u64)m * N + n, acc[r][m] + bv);
            }
        }
    }
}

// ---------------------------------------------------------------- fused GEMM (sm_75 PTX MMA)
// Native Turing ldmatrix.sync.aligned.m8n8.x4 + mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
// with XOR-swizzled shared memory (zero bank conflicts, zero padding) and direct register epilogue
// (zero sT shared memory). Two geometries:
//   * 64x64x32  (4 warps, 16 KB smem, all formats): high occupancy for M <= 128 or small N.
//   * 128x128x32 (8 warps, 32 KB smem, 2 blocks/SM, 128 regs, 0 spills, L2 CTA swizzle, E4M3FN):
//     ~60 TFLOPS per-channel / ~52 TFLOPS g128 on RTX 2080 Ti (2.6x faster than WMMA 64x64).
// Requires K % 32 == 0, G % 32 == 0. M and N tails are zero-padded.

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swiz32(int r, int c) { return c ^ ((r >> 1) & 3); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8(float& c0, float& c1, float& c2, float& c3,
                                            unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ float row_scale_max(const float* __restrict__ wsr, int ng) {
    float m = 0.f;
    for (int g = 0; g < ng; ++g) m = fmaxf(m, fabsf(wsr[g]));
    return m;
}

// The lanes that decode adjacent K fragments of one output channel
// also share its maximum. Every lane in the warp participates, including
// padded channels (their caller supplies a valid row pointer).
template <int Width>
__device__ __forceinline__ float group_max(const float* wsr, int ng) {
    float m = 0.f;
    for (int g = threadIdx.x % Width; g < ng; g += Width)
        m = fmaxf(m, fabsf(wsr[g]));
#pragma unroll
    for (int d = Width / 2; d; d >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d, Width));
    return m;
}

// Fold group ratio r = ws[n,g] / smax[n] (|r| <= 1) into 16 decoded fp16 weights.
// Uses __hmul2 when |r| is in fp16 normal range (>= 2^-14, exact for power-of-two scales) and falls
// back to fp32 multiply for extreme tiny ratios (< 2^-14) so extreme scale spans stay accurate.
__device__ __forceinline__ void fold_scale_h2(unsigned h2[8], float r) {
    if (r == 1.f) return;
    if (__builtin_expect(fabsf(r) >= 6.103515625e-5f, 1)) {
        __half2 rh = __float2half2_rn(r);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 o = __hmul2(*reinterpret_cast<const __half2*>(&h2[i]), rh);
            h2[i] = *reinterpret_cast<unsigned*>(&o);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2[i]));
            __half2 o = __floats2half2_rn(f.x * r, f.y * r);
            h2[i] = *reinterpret_cast<unsigned*>(&o);
        }
    }
}

// E4M3FN can apply the group ratio while restoring its exponent bias.
// Other formats have no exponent correction to combine with the multiply.
__device__ __forceinline__ void decode_folded(uint4 raw, int fmt, const __half* lut,
                                               unsigned out[8], float ratio) {
    if (fmt == FMT_E4M3FN) {
        dec4x4_e4m3(raw, out, ratio);
    } else {
        dec4x4(raw, fmt, lut, out);
        fold_scale_h2(out, ratio);
    }
}

__device__ __forceinline__ void store_pair(__half* row_y, int gc, int N, float v0, float v1) {
    if (gc + 1 < N && ((gc & 1) == 0) && ((reinterpret_cast<u64>(row_y) & 3ull) == 0ull)) {
        *reinterpret_cast<__half2*>(row_y + gc) = __floats2half2_rn(v0, v1);
    } else {
        if (gc < N) row_y[gc] = __float2half_rn(v0);
        if (gc + 1 < N) row_y[gc + 1] = __float2half_rn(v1);
    }
}
__device__ __forceinline__ void store_pair(__nv_bfloat16* row_y, int gc, int N, float v0, float v1) {
    if (gc + 1 < N && ((gc & 1) == 0) && ((reinterpret_cast<u64>(row_y) & 3ull) == 0ull)) {
        *reinterpret_cast<__nv_bfloat162*>(row_y + gc) = __floats2bfloat162_rn(v0, v1);
    } else {
        if (gc < N) row_y[gc] = __float2bfloat16_rn(v0);
        if (gc + 1 < N) row_y[gc + 1] = __float2bfloat16_rn(v1);
    }
}
__device__ __forceinline__ void store_pair(float* row_y, int gc, int N, float v0, float v1) {
    if (gc + 1 < N && ((gc & 1) == 0) && ((reinterpret_cast<u64>(row_y) & 7ull) == 0ull)) {
        *reinterpret_cast<float2*>(row_y + gc) = make_float2(v0, v1);
    } else {
        if (gc < N) row_y[gc] = v0;
        if (gc + 1 < N) row_y[gc + 1] = v1;
    }
}

template <int GM>
__device__ __forceinline__ void swizzle_cta(int& bx, int& by) {
    int bid = blockIdx.y * gridDim.x + blockIdx.x;
    int group_size = GM * gridDim.x;
    int gid = bid / group_size;
    int first_m = gid * GM;
    int rem_m = min(gridDim.y - first_m, GM);
    int in_g = bid - gid * group_size;
    by = first_m + (in_g % rem_m);
    bx = in_g / rem_m;
}

// ---------------------------------------------------------------- coalesced compact-FP8 TC (M <= 32)
// Bandwidth-optimal Tensor Core path for M = 3..32 (batched decode, speculative decode, small M):
//   * Stages raw 1-byte FP8 weights into compact sB[BN][BK+16] using 256B/128B contiguous row
//     bursts (ld.global.cs) -> 450-530 GB/s effective weight bandwidth (vs 150-220 GB/s before).
//   * Loads activations directly in native FP16 / BF16 / FP32 (ZERO prep kernel, ZERO x16 DRAM
//     round-trip!) with exact inline integer-exponent Online-TBF16 protection for outliers/tiny rows.
//   * Decodes FP8 directly from sB into mma.sync.m16n8k8 registers (supports E4M3FN, E5M2, LUT,
//     both per-channel and grouped G % 32 == 0, and optional Split-K via blockIdx.z).
__device__ __forceinline__ unsigned bf16x2_to_fp16x2_fast(unsigned u) {
    unsigned a0 = u & 0x7FFFu, a1 = (u >> 16) & 0x7FFFu;
    if (__builtin_expect((a0 >= 0x3880u && a0 < 0x4700u) && (a1 >= 0x3880u && a1 < 0x4700u), 1)) {
        return (((a0 - 0x3800u) << 3) | (u & 0x8000u))
             | ((((a1 - 0x3800u) << 19)) | (u & 0x80000000u));
    }
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned bf16x2_max_abs(unsigned u) {
    return max(u & 0x7FFFu, (u >> 16) & 0x7FFFu);
}

__device__ __forceinline__ void store_pair_dt(void* y, int out_dt, u64 row_off, int gc0, int N,
                                              float v0, float v1) {
    if (out_dt == DT_F16)       store_pair((__half*)y + row_off, gc0, N, v0, v1);
    else if (out_dt == DT_BF16) store_pair((__nv_bfloat16*)y + row_off, gc0, N, v0, v1);
    else                        store_pair((float*)y + row_off, gc0, N, v0, v1);
}

template <int BM, int BN, int BK, int IN_DT, bool HAS_SK, bool FAST_E4M3_PC = false,
          bool FOLDED_E4M3 = false, int FIXED_GROUP = 0, bool STAGE_B = false>
__device__ void tc_cb_w8a16(const void* __restrict__ x, const u8* __restrict__ w,
                            const __half* __restrict__ lut, const float* __restrict__ ws,
                            float* __restrict__ partials, const float* __restrict__ bias,
                            void* __restrict__ y, int M, int N, int K, int G, int has_bias,
                            int flags) {
    constexpr int MI = BM / 16;
    constexpr int NJ = BN / 32;
    constexpr int BK_H2 = BK / 2;
    constexpr int A_PAD = 4;
    constexpr int B_STRIDE = BK + 16;
    // Each warp consumes eight output channels in the narrow FP16 tiles.
    // The four adjacent lanes reading one channel already hold the 64-byte
    // span in MMA order. Only X needs to pass through shared memory.
    constexpr bool DIRECT_B = !STAGE_B && BN == 32 && IN_DT == DT_F16 && !HAS_SK &&
                              (FOLDED_E4M3 || (FAST_E4M3_PC && BM == 32));
    constexpr int SUB64 = BK / 64;
    constexpr int A_STEPS = (BK / 8) / 8;

    if constexpr (FOLDED_E4M3) {
        if constexpr (FIXED_GROUP) G = FIXED_GROUP;
        flags = 0;  // E4M3FN, FP16 output, no split K
    }
    const int fmt = FAST_E4M3_PC ? FMT_E4M3FN : (flags & 3);
    const int out_dt = (flags >> 2) & 3;
    const int split_k = HAS_SK ? (flags >> 4) : 1;

    __shared__ __align__(128) unsigned sA[BM][BK_H2 + A_PAD];
    __shared__ __align__(128) u8 sB[DIRECT_B ? 1 : BN][B_STRIDE];
    __shared__ float sRowScale[BM];
    __shared__ __half sl[FAST_E4M3_PC ? 1 : 256];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (!FAST_E4M3_PC) {
        if (__builtin_expect(fmt == FMT_LUT, 0)) {
            sl[tid] = lut[tid];
            sl[tid + 128] = lut[tid + 128];
            __syncthreads();
        }
    }

    const int col0 = blockIdx.x * BN;
    const int row0 = blockIdx.y * BM;
    const int bz = HAS_SK ? blockIdx.z : 0;

    const int k_chunks_total = (K + BK - 1) / BK;
    const int k_per_split = HAS_SK ? ((k_chunks_total + split_k - 1) / split_k) : k_chunks_total;
    const int kc_start = bz * k_per_split;
    const int kc_end = min(k_chunks_total, kc_start + k_per_split);
    if constexpr (!HAS_SK) {
        if (kc_start >= kc_end) return;
    }

    const int wn0 = col0 + warp * (8 * NJ);
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r0 = tid >> 3, a_t = tid & 7;

    constexpr int LANES_PER_ROW = BK / 16;
    constexpr int ROWS_PER_LD = 32 / LANES_PER_ROW;
    constexpr int B_ITERS = (8 * NJ) / ROWS_PER_LD;
    const int br_in = lane / LANES_PER_ROW;
    const int bc_in = (lane % LANES_PER_ROW) * 16;

    const int ng = FAST_E4M3_PC ? 1 : (K / G);
    const bool fold = FOLDED_E4M3 || (!FAST_E4M3_PC && ng > 1);
    const bool g_pow2 = FAST_E4M3_PC ? true : ((G & (G - 1)) == 0);
    const int g_shift = FAST_E4M3_PC ? 0 : (__ffs(G) - 1);
    float binv[NJ], row_max[NJ] = {};
    if constexpr (!FAST_E4M3_PC) {
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
            int gn = wn0 + nj * 8 + gid;
            row_max[nj] = fold ? group_max<4>(ws + (u64)(gn < N ? gn : 0) * ng, ng) : 1.f;
            binv[nj] = row_max[nj] > 0.f ? 1.f / row_max[nj] : 0.f;
        }
    }

    float acc[MI][NJ][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.f;

    for (int kc = kc_start; kc < kc_end; ++kc) {
        const int k0 = kc * BK;
        bool need_scale = false;
        unsigned rmax_arr[MI];

        // Issue coalesced B global loads FIRST so GDDR6 latency overlaps with A load + BF16/FP32 ALU.
        uint4 braw[B_ITERS];
#pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            int r_loc = bi * ROWS_PER_LD + br_in;
            int gn = wn0 + (DIRECT_B ? gid : r_loc);
            int gk = k0 + (DIRECT_B ? bi * 64 + tid_g * 16 : bc_in);
            braw[bi] = (gn < N && gk < K) ? ld_cs_u4(w + (u64)gn * K + gk) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            int rm = a_r0 + mi * 16, gm = row0 + rm;
            unsigned rmax = 0u;
#pragma unroll
            for (int s = 0; s < A_STEPS; ++s) {
                int ac = a_t + s * 8, gk = k0 + ac * 8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gm < M && gk < K) {
                    if constexpr (IN_DT == DT_F16) {
                        v = __ldg(reinterpret_cast<const uint4*>(
                            reinterpret_cast<const __half*>(x) + (u64)gm * K + gk));
                    } else if constexpr (IN_DT == DT_BF16) {
                        v = __ldg(reinterpret_cast<const uint4*>(
                            reinterpret_cast<const __nv_bfloat16*>(x) + (u64)gm * K + gk));
                        rmax = max(rmax, max(max(bf16x2_max_abs(v.x), bf16x2_max_abs(v.y)),
                                             max(bf16x2_max_abs(v.z), bf16x2_max_abs(v.w))));
                        v.x = bf16x2_to_fp16x2_fast(v.x);
                        v.y = bf16x2_to_fp16x2_fast(v.y);
                        v.z = bf16x2_to_fp16x2_fast(v.z);
                        v.w = bf16x2_to_fp16x2_fast(v.w);
                    } else {
                        const float* xp = reinterpret_cast<const float*>(x) + (u64)gm * K + gk;
                        float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
                        float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                        unsigned b0 = max((__float_as_uint(f0.x) & 0x7FFFFFFFu) >> 16,
                                          (__float_as_uint(f0.y) & 0x7FFFFFFFu) >> 16);
                        unsigned b1 = max((__float_as_uint(f0.z) & 0x7FFFFFFFu) >> 16,
                                          (__float_as_uint(f0.w) & 0x7FFFFFFFu) >> 16);
                        unsigned b2 = max((__float_as_uint(f1.x) & 0x7FFFFFFFu) >> 16,
                                          (__float_as_uint(f1.y) & 0x7FFFFFFFu) >> 16);
                        unsigned b3 = max((__float_as_uint(f1.z) & 0x7FFFFFFFu) >> 16,
                                          (__float_as_uint(f1.w) & 0x7FFFFFFFu) >> 16);
                        rmax = max(rmax, max(max(b0, b1), max(b2, b3)));
                        __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                        __half2 h1 = __floats2half2_rn(f0.z, f0.w);
                        __half2 h2 = __floats2half2_rn(f1.x, f1.y);
                        __half2 h3 = __floats2half2_rn(f1.z, f1.w);
                        v = make_uint4(*reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1),
                                       *reinterpret_cast<unsigned*>(&h2), *reinterpret_cast<unsigned*>(&h3));
                    }
                }
                *reinterpret_cast<uint4*>(&sA[rm][ac * 4]) = v;
            }
            if constexpr (IN_DT != DT_F16) {
                rmax = max(rmax, __shfl_xor_sync(0xffffffff, rmax, 1));
                rmax = max(rmax, __shfl_xor_sync(0xffffffff, rmax, 2));
                rmax = max(rmax, __shfl_xor_sync(0xffffffff, rmax, 4));
                rmax_arr[mi] = rmax;
                if (rmax >= 0x4700u || (rmax != 0u && rmax < 0x3B00u)) need_scale = true;
            }
        }

        if constexpr (!DIRECT_B) {
#pragma unroll
            for (int bi = 0; bi < B_ITERS; ++bi) {
                int r_loc = bi * ROWS_PER_LD + br_in;
                *reinterpret_cast<uint4*>(&sB[warp * (8 * NJ) + r_loc][bc_in]) = braw[bi];
            }
        }

        const bool tile_scaled = (IN_DT != DT_F16) ? (__syncthreads_or(need_scale) != 0) : (__syncthreads(), false);

        if (__builtin_expect(!tile_scaled, 1)) {
#pragma unroll
            for (int s64 = 0; s64 < SUB64; ++s64) {
                const int a_base = s64 * 32 + tid_g * 8;
                const int k_sub = FAST_E4M3_PC ? 0 : (k0 + s64 * 64 + tid_g * 16);
                const int g_idx = (!FAST_E4M3_PC && fold && k_sub < K)
                    ? (g_pow2 ? (k_sub >> g_shift) : (k_sub / G)) : 0;
#pragma unroll
                for (int nj = 0; nj < NJ; ++nj) {
                    uint4 raw;
                    if constexpr (DIRECT_B) {
                        static_assert(B_ITERS == SUB64 && NJ == 1 && IN_DT == DT_F16);
                        raw = braw[s64];
                    } else {
                        raw = *reinterpret_cast<const uint4*>(&sB[warp * (8 * NJ) + nj * 8 + gid][s64 * 64 + tid_g * 16]);
                    }
                    unsigned hb[8];
                    if constexpr (FAST_E4M3_PC) {
                        dec4x4_e4m3(raw, hb);
                    } else {
                        int gn = wn0 + nj * 8 + gid;
                        const float ratio = (fold && gn < N && k_sub < K)
                            ? ws[(u64)gn * ng + g_idx] * binv[nj] : 1.f;
                        decode_folded(raw, fmt, sl, hb, ratio);
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
#pragma unroll
                        for (int mi = 0; mi < MI; ++mi) {
                            unsigned a0 = sA[mi * 16 + gid][a_base + p];
                            unsigned a1 = sA[mi * 16 + gid + 8][a_base + p];
                            mma_m16n8k8(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3], a0, a1, hb[p]);
                        }
                    }
                }
            }
        } else if constexpr (IN_DT != DT_F16) {
            // Exact integer-exponent power-of-two Online-TBF16 rescale (zero log2f/exp2f/stack frame).
            // Unroll array-indexed loops (mi, nj, i, p) so acc/binv/rmax_arr stay strictly in registers (0 spills).
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int rm = a_r0 + mi * 16, gm = row0 + rm;
                unsigned rmax = rmax_arr[mi];
                int exp_b = (rmax > 0u) ? ((int)((rmax >> 7) & 0xFFu) - 127) : 0;
                int e = (rmax > 0u && exp_b < 128) ? max(-108, min(120, exp_b - 7)) : 0;
                float scale = __uint_as_float((unsigned)(e + 127) << 23);
                float inv_s = __uint_as_float((unsigned)(127 - e) << 23);
                if (a_t == 0) sRowScale[rm] = scale;
                for (int s = 0; s < A_STEPS; ++s) {
                    int ac = a_t + s * 8, gk = k0 + ac * 8;
                    unsigned out[4] = {0, 0, 0, 0};
                    if (gm < M && gk < K) {
                        if constexpr (IN_DT == DT_BF16) {
                            uint4 v = __ldg(reinterpret_cast<const uint4*>(
                                reinterpret_cast<const __nv_bfloat16*>(x) + (u64)gm * K + gk));
                            const unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
                                __half2 h = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                                out[i] = *reinterpret_cast<unsigned*>(&h);
                            }
                        } else {
                            const float* xp = reinterpret_cast<const float*>(x) + (u64)gm * K + gk;
                            float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
                            float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                            __half2 h0 = __floats2half2_rn(f0.x * inv_s, f0.y * inv_s);
                            __half2 h1 = __floats2half2_rn(f0.z * inv_s, f0.w * inv_s);
                            __half2 h2 = __floats2half2_rn(f1.x * inv_s, f1.y * inv_s);
                            __half2 h3 = __floats2half2_rn(f1.z * inv_s, f1.w * inv_s);
                            out[0] = *reinterpret_cast<unsigned*>(&h0);
                            out[1] = *reinterpret_cast<unsigned*>(&h1);
                            out[2] = *reinterpret_cast<unsigned*>(&h2);
                            out[3] = *reinterpret_cast<unsigned*>(&h3);
                        }
                    }
                    *reinterpret_cast<uint4*>(&sA[rm][ac * 4]) = make_uint4(out[0], out[1], out[2], out[3]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int nj = 0; nj < NJ; ++nj) {
                int gn = wn0 + nj * 8 + gid;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                    for (int s64 = 0; s64 < SUB64; ++s64) {
                        uint4 raw = *reinterpret_cast<const uint4*>(&sB[warp * (8 * NJ) + nj * 8 + gid][s64 * 64 + tid_g * 16]);
                        unsigned hb[8];
                        if constexpr (FAST_E4M3_PC) {
                            dec4x4_e4m3(raw, hb);
                        } else {
                            const int k_sub = k0 + s64 * 64 + tid_g * 16;
                            const int g_idx = (fold && k_sub < K) ? (g_pow2 ? (k_sub >> g_shift) : (k_sub / G)) : 0;
                            const float ratio = (fold && gn < N && k_sub < K)
                                ? ws[(u64)gn * ng + g_idx] * binv[nj] : 1.f;
                            decode_folded(raw, fmt, sl, hb, ratio);
                        }
                        const int a_base = s64 * 32 + tid_g * 8;
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            unsigned a0 = sA[mi * 16 + gid][a_base + p];
                            unsigned a1 = sA[mi * 16 + gid + 8][a_base + p];
                            mma_m16n8k8(t0, t1, t2, t3, a0, a1, hb[p]);
                        }
                    }
                    float sc0 = sRowScale[mi * 16 + gid], sc1 = sRowScale[mi * 16 + gid + 8];
                    acc[mi][nj][0] = fmaf(t0, sc0, acc[mi][nj][0]);
                    acc[mi][nj][1] = fmaf(t1, sc0, acc[mi][nj][1]);
                    acc[mi][nj][2] = fmaf(t2, sc1, acc[mi][nj][2]);
                    acc[mi][nj][3] = fmaf(t3, sc1, acc[mi][nj][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
        int gc0 = wn0 + nj * 8 + 2 * tid_g, gc1 = gc0 + 1;
        if constexpr (!HAS_SK) {
            float s0 = fold ? __shfl_sync(0xffffffff, row_max[nj], tid_g * 8)
                            : (gc0 < N ? ws[gc0] : 0.f);
            float s1 = fold ? __shfl_sync(0xffffffff, row_max[nj], tid_g * 8 + 4)
                            : (gc1 < N ? ws[gc1] : 0.f);
            float b0 = (gc0 < N && has_bias) ? bias[gc0] : 0.f;
            float b1 = (gc1 < N && has_bias) ? bias[gc1] : 0.f;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int r0 = row0 + mi * 16 + gid, r1 = r0 + 8;
                if (r0 < M) store_pair_dt(y, out_dt, (u64)r0 * N, gc0, N,
                                          fmaf(acc[mi][nj][0], s0, b0), fmaf(acc[mi][nj][1], s1, b1));
                if (r1 < M) store_pair_dt(y, out_dt, (u64)r1 * N, gc0, N,
                                          fmaf(acc[mi][nj][2], s0, b0), fmaf(acc[mi][nj][3], s1, b1));
            }
        } else {
            float* pout = partials + (u64)bz * M * N;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int r0 = row0 + mi * 16 + gid, r1 = r0 + 8;
                if (r0 < M) {
                    if (gc0 < N) pout[(u64)r0 * N + gc0] = acc[mi][nj][0];
                    if (gc1 < N) pout[(u64)r0 * N + gc1] = acc[mi][nj][1];
                }
                if (r1 < M) {
                    if (gc0 < N) pout[(u64)r1 * N + gc0] = acc[mi][nj][2];
                    if (gc1 < N) pout[(u64)r1 * N + gc1] = acc[mi][nj][3];
                }
            }
        }
    }
}

// Deterministic Split-K reduction + weight scale + optional activation scale + bias + cast.
extern "C" __global__ void tfp8_sk_reduce(const float* __restrict__ partials,
                                          const float* __restrict__ ws,
                                          const float* __restrict__ xs,
                                          const float* __restrict__ bias,
                                          void* __restrict__ y,
                                          int M, int N, int ng, int split_k, int has_bias,
                                          int out_dt) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;
    float sum = 0.f;
    const u64 stride = (u64)M * N;
    const u64 idx = (u64)m * N + n;
    for (int s = 0; s < split_k; ++s) sum += partials[idx + (u64)s * stride];
    const float sc = (ng > 1) ? row_scale_max(ws + (u64)n * ng, ng) : ws[n];
    const float xsc = (xs != nullptr) ? xs[m] : 1.f;
    const float v = fmaf(sum * sc, xsc, has_bias ? bias[n] : 0.f);
    if (out_dt == DT_F16)       store_out((__half*)y, idx, v);
    else if (out_dt == DT_BF16) store_out((__nv_bfloat16*)y, idx, v);
    else                        store_out((float*)y, idx, v);
}

// 64x64x32 general fused GEMM (all formats, per-channel and grouped, 4 warps, 16 KB smem).
// Supports optional Split-K (HAS_SK) for medium M (33..64) when N-tiles alone under-utilize SMs.
template <typename OutT, bool HAS_SK = false>
__device__ void gemm_w8a16_64(const __half* __restrict__ x, const u8* __restrict__ w,
                              const __half* __restrict__ lut, const float* __restrict__ ws,
                              const float* __restrict__ xs, const float* __restrict__ bias,
                              OutT* __restrict__ y, int M, int N, int K, int G, int has_bias,
                              int fmt) {
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ __align__(128) __half sA[2][BM][BK];
    __shared__ __align__(128) __half sB[2][BN][BK];
    __shared__ __half sl[256];

    const int fmt_id = HAS_SK ? (fmt & 3) : fmt;
    const int split_k = HAS_SK ? (fmt >> 2) : 1;
    const int bz = HAS_SK ? blockIdx.z : 0;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (__builtin_expect(fmt_id == FMT_LUT, 0)) {
        sl[tid] = lut[tid];
        sl[tid + 128] = lut[tid + 128];
    }

    int bx, by;
    if constexpr (HAS_SK) {
        bx = blockIdx.x;
        by = blockIdx.y;
    } else {
        swizzle_cta<8>(bx, by);
    }
    const int row0 = by * BM, col0 = bx * BN;
    const int wr = (warp >> 1) * 32, wc = (warp & 1) * 32;
    const int ng = K / G;

    const int k_tiles_total = K >> 5;
    const int k_per_split = HAS_SK ? ((k_tiles_total + split_k - 1) / split_k) : k_tiles_total;
    const int kt_start = bz * k_per_split;
    const int kt_end = min(k_tiles_total, kt_start + k_per_split);
    if constexpr (!HAS_SK) {
        if (kt_start >= kt_end) return;
    }

    const int ar = tid >> 2, ac_c = tid & 3, ac = ac_c * 8;
    const int br = tid >> 1, bc_h = tid & 1, bc = bc_h * 16, gn = col0 + br;
    const bool a0 = row0 + ar < M, a1 = row0 + ar + 32 < M, bl = gn < N;
    const __half* xa0 = x + (u64)(row0 + ar) * K + ac;
    const __half* xa1 = x + (u64)(row0 + ar + 32) * K + ac;
    const u8* wb = w + (u64)gn * K + bc;
    const float* wsb = ws + (u64)(bl ? gn : 0) * ng;
    const bool fold = bl && ng > 1;
    const float bmax = ng > 1 ? group_max<2>(wsb, ng) : 1.f;
    const float binv = bmax > 0.f ? 1.f / bmax : 0.f;

    const int a_swiz = swiz32(ar, ac_c) * 8;
    const int b_swiz0 = swiz32(br, bc_h * 2) * 8;
    const int b_swiz1 = swiz32(br, bc_h * 2 + 1) * 8;

    uint4 pa0, pa1, pb;
    float pr = 1.f;
    const int g_blocks = G >> 5;
    int g_idx = fold ? (kt_start / g_blocks) : 0;
    int g_step = fold ? (kt_start % g_blocks) : 0;
    auto fetch = [&](int k0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        pa0 = a0 ? *reinterpret_cast<const uint4*>(xa0 + k0) : z;
        pa1 = a1 ? *reinterpret_cast<const uint4*>(xa1 + k0) : z;
        pb  = bl ? (HAS_SK ? ld_cs_u4(wb + k0) : *reinterpret_cast<const uint4*>(wb + k0)) : z;
        if (fold) pr = wsb[g_idx];
    };
    auto stash = [&](int st) {
        *reinterpret_cast<uint4*>(&sA[st][ar][a_swiz]) = pa0;
        *reinterpret_cast<uint4*>(&sA[st][ar + 32][a_swiz]) = pa1;
        unsigned h2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (bl) {
            decode_folded(pb, fmt_id, sl, h2, fold ? pr * binv : 1.f);
        }
        *reinterpret_cast<uint4*>(&sB[st][br][b_swiz0]) = *reinterpret_cast<uint4*>(&h2[0]);
        *reinterpret_cast<uint4*>(&sB[st][br][b_swiz1]) = *reinterpret_cast<uint4*>(&h2[4]);
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    const int l_row = lane & 15;
    const int a_r = wr + l_row, b_r = wc + l_row;
    const int a_c0 = swiz32(a_r, lane >> 4) * 8, a_c1 = swiz32(a_r, 2 + (lane >> 4)) * 8;
    const int b_c0 = swiz32(b_r, lane >> 4) * 8, b_c1 = swiz32(b_r, 2 + (lane >> 4)) * 8;

    if (kt_start < kt_end) {
        fetch(kt_start << 5);
        if (__builtin_expect(fmt_id == FMT_LUT, 0)) __syncthreads();
        stash(0);
        __syncthreads();

        for (int kt = kt_start, st = 0; kt < kt_end; ++kt, st ^= 1) {
            const bool more = (kt + 1) < kt_end;
            if (more) {
                if (fold && ++g_step == g_blocks) { g_step = 0; ++g_idx; }
                fetch((kt + 1) << 5);
            }
            unsigned fa[2][4], fb[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32(&sA[st][a_r + 16 * mi][a_c0]));
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                ldmatrix_x4(fb[nj][0], fb[nj][1], fb[nj][2], fb[nj][3], smem_u32(&sB[st][b_r + 16 * nj][b_c0]));
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][0], fa[mi][1], fb[nj][0]);
                    mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][0], fa[mi][1], fb[nj][1]);
                }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][2], fa[mi][3], fb[nj][2]);
                    mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][2], fa[mi][3], fb[nj][3]);
                }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32(&sA[st][a_r + 16 * mi][a_c1]));
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                ldmatrix_x4(fb[nj][0], fb[nj][1], fb[nj][2], fb[nj][3], smem_u32(&sB[st][b_r + 16 * nj][b_c1]));
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][0], fa[mi][1], fb[nj][0]);
                    mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][0], fa[mi][1], fb[nj][1]);
                }
            if (more) stash(st ^ 1);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][2], fa[mi][3], fb[nj][2]);
                    mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][2], fa[mi][3], fb[nj][3]);
                }
            __syncthreads();
        }
    }

    const int gid = lane >> 2, tid_g = lane & 3;
    if constexpr (HAS_SK) {
        float* pout = reinterpret_cast<float*>(y) + (u64)bz * M * N;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int gc0 = col0 + wc + 8 * nj + 2 * tid_g, gc1 = gc0 + 1;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = row0 + wr + 16 * mi + gid, r1 = r0 + 8;
                if (r0 < M) {
                    if (gc0 < N) pout[(u64)r0 * N + gc0] = acc[mi][nj][0];
                    if (gc1 < N) pout[(u64)r0 * N + gc1] = acc[mi][nj][1];
                }
                if (r1 < M) {
                    if (gc0 < N) pout[(u64)r1 * N + gc0] = acc[mi][nj][2];
                    if (gc1 < N) pout[(u64)r1 * N + gc1] = acc[mi][nj][3];
                }
            }
        }
        return;
    }
    const bool has_xs = (xs != nullptr);
    // The last MMA barrier released sA. Reuse it to route the decoded
    // row maxima to the lanes storing output pairs without growing smem.
    float* row_max = reinterpret_cast<float*>(sA);
    if (ng > 1) {
        if (!bc_h) row_max[br] = bmax;
        __syncthreads();
    }
    float xs0[2], xs1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = row0 + wr + 16 * mi + gid, r1 = r0 + 8;
        xs0[mi] = r0 < M ? (has_xs ? xs[r0] : 1.f) : 0.f;
        xs1[mi] = r1 < M ? (has_xs ? xs[r1] : 1.f) : 0.f;
    }
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int gc0 = col0 + wc + 8 * nj + 2 * tid_g, gc1 = gc0 + 1;
        float s0 = gc0 < N ? (ng > 1 ? row_max[gc0 - col0] : ws[gc0]) : 0.f;
        float s1 = gc1 < N ? (ng > 1 ? row_max[gc1 - col0] : ws[gc1]) : 0.f;
        float b0 = (gc0 < N && has_bias) ? bias[gc0] : 0.f;
        float b1 = (gc1 < N && has_bias) ? bias[gc1] : 0.f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = row0 + wr + 16 * mi + gid, r1 = r0 + 8;
            if (r0 < M) store_pair(y + (u64)r0 * N, gc0, N,
                                   fmaf(acc[mi][nj][0] * s0, xs0[mi], b0),
                                   fmaf(acc[mi][nj][1] * s1, xs0[mi], b1));
            if (r1 < M) store_pair(y + (u64)r1 * N, gc0, N,
                                   fmaf(acc[mi][nj][2] * s0, xs1[mi], b0),
                                   fmaf(acc[mi][nj][3] * s1, xs1[mi], b1));
        }
    }
}

// 128x128x32 high-throughput fused GEMM (8 warps, 32 KB smem, 2 blocks/SM, 128 regs, 0 spills).
// Specialized for E4M3FN and compile-time FOLD (per-channel vs grouped).
template <bool FOLD>
__device__ void gemm_w8a16_128_e4m3(const __half* __restrict__ x, const u8* __restrict__ w,
                                    const float* __restrict__ ws, const float* __restrict__ xs,
                                    const float* __restrict__ bias, void* __restrict__ y,
                                    int M, int N, int K, int G, int has_bias, int out_dt) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ __align__(128) __half sA[2][BM][BK];
    __shared__ __align__(128) __half sB[2][BN][BK];

    int bx, by;
    // GM=4 keeps 4*128*4096*2B = 4 MB of A resident inside Turing's 6 MB L2 cache (GM=8 thrashes L2).
    swizzle_cta<4>(bx, by);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = by * BM, col0 = bx * BN;
    const int wr = (warp >> 2) * 64, wc = (warp & 3) * 32;
    const int ng = FOLD ? (K / G) : 1;

    const int ar = tid >> 2, ac_c = tid & 3, ac = ac_c * 8;
    const int br = tid >> 1, bc_h = tid & 1, bc = bc_h * 16, gn = col0 + br;
    const bool a0 = row0 + ar < M, a1 = row0 + ar + 64 < M, bl = gn < N;
    const __half* xa0 = x + (u64)(row0 + ar) * K + ac;
    const __half* xa1 = x + (u64)(row0 + ar + 64) * K + ac;
    const u8* wb = w + (u64)gn * K + bc;
    const float* wsb = ws + (u64)(bl ? gn : 0) * ng;
    const float bmax = FOLD ? group_max<2>(wsb, ng) : 1.f;
    const float binv = bmax > 0.f ? 1.f / bmax : 0.f;

    const int a_swiz = swiz32(ar, ac_c) * 8;
    const int b_swiz0 = swiz32(br, bc_h * 2) * 8;
    const int b_swiz1 = swiz32(br, bc_h * 2 + 1) * 8;

    uint4 pa0, pa1, pb;
    float pr = 1.f;
    int g_idx = 0, g_step = 0;
    const int g_blocks = G >> 5;
    auto fetch = [&](int k0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        pa0 = a0 ? *reinterpret_cast<const uint4*>(xa0 + k0) : z;
        pa1 = a1 ? *reinterpret_cast<const uint4*>(xa1 + k0) : z;
        pb  = bl ? *reinterpret_cast<const uint4*>(wb + k0) : z;
        if constexpr (FOLD) { if (bl) pr = wsb[g_idx]; }
    };
    auto stash = [&](int st) {
        *reinterpret_cast<uint4*>(&sA[st][ar][a_swiz]) = pa0;
        *reinterpret_cast<uint4*>(&sA[st][ar + 64][a_swiz]) = pa1;
        unsigned h2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (bl) {
            dec4x4_e4m3(pb, h2, FOLD ? pr * binv : 1.f);
        }
        *reinterpret_cast<uint4*>(&sB[st][br][b_swiz0]) = *reinterpret_cast<uint4*>(&h2[0]);
        *reinterpret_cast<uint4*>(&sB[st][br][b_swiz1]) = *reinterpret_cast<uint4*>(&h2[4]);
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    const int l_row = lane & 15;
    const int a_r = wr + l_row, b_r = wc + l_row;
    const int a_c0 = swiz32(a_r, lane >> 4) * 8, a_c1 = swiz32(a_r, 2 + (lane >> 4)) * 8;
    const int b_c0 = swiz32(b_r, lane >> 4) * 8, b_c1 = swiz32(b_r, 2 + (lane >> 4)) * 8;

    fetch(0);
    stash(0);
    __syncthreads();

    for (int k0 = 0, st = 0; k0 < K; k0 += BK, st ^= 1) {
        const bool more = k0 + BK < K;
        if (more) {
            if constexpr (FOLD) { if (++g_step == g_blocks) { g_step = 0; ++g_idx; } }
            fetch(k0 + BK);
        }
        unsigned fa[4][4], fb[2][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32(&sA[st][a_r + 16 * mi][a_c0]));
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            ldmatrix_x4(fb[nj][0], fb[nj][1], fb[nj][2], fb[nj][3], smem_u32(&sB[st][b_r + 16 * nj][b_c0]));
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][0], fa[mi][1], fb[nj][0]);
                mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][0], fa[mi][1], fb[nj][1]);
            }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][2], fa[mi][3], fb[nj][2]);
                mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][2], fa[mi][3], fb[nj][3]);
            }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32(&sA[st][a_r + 16 * mi][a_c1]));
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            ldmatrix_x4(fb[nj][0], fb[nj][1], fb[nj][2], fb[nj][3], smem_u32(&sB[st][b_r + 16 * nj][b_c1]));
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][0], fa[mi][1], fb[nj][0]);
                mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][0], fa[mi][1], fb[nj][1]);
            }
        if (more) stash(st ^ 1);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                mma_m16n8k8(acc[mi][2*nj][0], acc[mi][2*nj][1], acc[mi][2*nj][2], acc[mi][2*nj][3], fa[mi][2], fa[mi][3], fb[nj][2]);
                mma_m16n8k8(acc[mi][2*nj+1][0], acc[mi][2*nj+1][1], acc[mi][2*nj+1][2], acc[mi][2*nj+1][3], fa[mi][2], fa[mi][3], fb[nj][3]);
            }
        __syncthreads();
    }

    const int gid = lane >> 2, tid_g = lane & 3;
    const bool has_xs = (xs != nullptr);
    // The last MMA barrier released sA. Reuse it to route the decoded
    // row maxima to the lanes storing output pairs without growing smem.
    float* row_max = reinterpret_cast<float*>(sA);
    if (FOLD) {
        if (!bc_h) row_max[br] = bmax;
        __syncthreads();
    }
    float xs0[4], xs1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r0 = row0 + wr + 16 * mi + gid, r1 = r0 + 8;
        xs0[mi] = r0 < M ? (has_xs ? xs[r0] : 1.f) : 0.f;
        xs1[mi] = r1 < M ? (has_xs ? xs[r1] : 1.f) : 0.f;
    }
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int gc0 = col0 + wc + 8 * nj + 2 * tid_g, gc1 = gc0 + 1;
        float s0 = gc0 < N ? (FOLD ? row_max[gc0 - col0] : ws[gc0]) : 0.f;
        float s1 = gc1 < N ? (FOLD ? row_max[gc1 - col0] : ws[gc1]) : 0.f;
        float b0 = (gc0 < N && has_bias) ? bias[gc0] : 0.f;
        float b1 = (gc1 < N && has_bias) ? bias[gc1] : 0.f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = row0 + wr + 16 * mi + gid, r1 = r0 + 8;
            if (r0 < M) {
                float v0 = fmaf(acc[mi][nj][0] * s0, xs0[mi], b0);
                float v1 = fmaf(acc[mi][nj][1] * s1, xs0[mi], b1);
                if (out_dt == DT_F16)       store_pair((__half*)y + (u64)r0 * N, gc0, N, v0, v1);
                else if (out_dt == DT_BF16) store_pair((__nv_bfloat16*)y + (u64)r0 * N, gc0, N, v0, v1);
                else                        store_pair((float*)y + (u64)r0 * N, gc0, N, v0, v1);
            }
            if (r1 < M) {
                float v2 = fmaf(acc[mi][nj][2] * s0, xs1[mi], b0);
                float v3 = fmaf(acc[mi][nj][3] * s1, xs1[mi], b1);
                if (out_dt == DT_F16)       store_pair((__half*)y + (u64)r1 * N, gc0, N, v2, v3);
                else if (out_dt == DT_BF16) store_pair((__nv_bfloat16*)y + (u64)r1 * N, gc0, N, v2, v3);
                else                        store_pair((float*)y + (u64)r1 * N, gc0, N, v2, v3);
            }
        }
    }
}

// Dense Turing projection with complete tiles. A warp retains a 64x64
// output tile in FP32 registers across the entire K reduction. Two shared
// buffers hold 32 or 48 KiB in total for BM=128 or BM=256 respectively.
template <int BM, bool GROUPED, bool VARIABLE_GROUP = false>
__device__ void gemm_warp64(const __half* __restrict__ x, const u8* __restrict__ w,
                            const float* __restrict__ ws, __half* __restrict__ y,
                            int N, int K, int G = 128) {
    constexpr int BN = 128, BK = 32, THREADS = BM;
    constexpr int B_LOADS = 256 / THREADS;
    __shared__ __align__(128) __half sA[2][BM][BK];
    __shared__ __align__(128) __half sB[2][BN][BK];
    int bx, by;
    // Group adjacent M tiles so they reuse the same quantized weight slab.
    constexpr bool reuse_weights = BM == 256 ? !VARIABLE_GROUP : GROUPED;
    swizzle_cta<reuse_weights ? 4 : 1>(bx, by);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = by * BM, col0 = bx * BN;
    const int wr = (warp >> 1) * 64, wc = (warp & 1) * 64;
    const int ar = tid >> 2, ac = tid & 3, br = tid >> 1, bc = tid & 1;
    const __half* xa = x + (u64)(row0 + ar) * K + ac * 8;
    const u8* wb = w + (u64)(col0 + br) * K + bc * 16;
    uint4 pa[4], pb[B_LOADS];
    float scale[B_LOADS], row_max[B_LOADS], inv[B_LOADS];
    // Dispatch admits only powers of two >= BK. Each 32-wide fetch
    // therefore consumes a single scale, even with variable G.
    const int shift = VARIABLE_GROUP ? __ffs(G) - 1 : 7;
    const int ng = K >> shift;
    if constexpr (GROUPED) {
#pragma unroll
        for (int i = 0; i < B_LOADS; ++i) {
            const int n = col0 + br + i * (THREADS / 2);
            row_max[i] = group_max<2>(ws + (u64)n * ng, ng);
            inv[i] = row_max[i] > 0.f ? 1.f / row_max[i] : 0.f;
        }
    }
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < B_LOADS; ++i) {
            const u64 offset = (u64)i * (THREADS / 2) * K;
            pb[i] = __ldg(reinterpret_cast<const uint4*>(wb + offset + k));
            if constexpr (GROUPED) {
                const int n = col0 + br + i * (THREADS / 2);
                scale[i] = __ldg(ws + (u64)n * ng + (k >> shift));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u64 offset = (u64)i * (THREADS / 4) * K;
            pa[i] = __ldg(reinterpret_cast<const uint4*>(xa + offset + k));
        }
    };
    auto stash = [&](int st) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = ar + i * (THREADS / 4);
            *reinterpret_cast<uint4*>(&sA[st][row][swiz32(ar, ac) * 8]) = pa[i];
        }
#pragma unroll
        for (int i = 0; i < B_LOADS; ++i) {
            const int row = br + i * (THREADS / 2);
            unsigned h[8];
            dec4x4_e4m3(pb[i], h, GROUPED ? scale[i] * inv[i] : 1.f);
            *reinterpret_cast<uint4*>(&sB[st][row][swiz32(br, bc * 2) * 8]) =
                make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(&sB[st][row][swiz32(br, bc * 2 + 1) * 8]) =
                make_uint4(h[4], h[5], h[6], h[7]);
        }
    };

    float acc[4][8][4] = {};
    fetch(0);
    stash(0);
    __syncthreads();
    const int ra = wr + (lane & 15), rb = wc + (lane & 15);
#pragma unroll 2
    for (int k = 0, st = 0; k < K; k += BK, st ^= 1) {
        if (k + BK < K) fetch(k + BK);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            unsigned a[4][4], b[4][4];
            const int col = 2 * t + (lane >> 4);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                            smem_u32(&sA[st][ra + 16 * i][swiz32(ra, col) * 8]));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ldmatrix_x4(b[j][0], b[j][1], b[j][2], b[j][3],
                            smem_u32(&sB[st][rb + 16 * j][swiz32(rb, col) * 8]));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Decode the next tile after both halves have been loaded.
                if (2 * t + h == (reuse_weights ? 2 : 3) && k + BK < K) stash(st ^ 1);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        mma_m16n8k8(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a[i][2*h], a[i][2*h+1], b[j/2][2*h+j%2]);
            }
        }
        __syncthreads();
    }

    // Reuse the retired activation buffer to broadcast the group maxima.
    float* maxima = reinterpret_cast<float*>(sA);
    if constexpr (GROUPED) {
#pragma unroll
        for (int i = 0; i < B_LOADS; ++i)
            if (!bc) maxima[br + i * (THREADS / 2)] = row_max[i];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = row0 + wr + 16 * i + (lane >> 2);
            const int col = wc + 8 * j + 2 * (lane & 3);
            const float* s = GROUPED ? maxima + col : ws + col0 + col;
            __half* dst = y + (u64)r * N + col0 + col;
            // Match the original bias-free epilogue's +0 for a zero scale.
            *reinterpret_cast<__half2*>(dst) =
                __floats2half2_rn(__fmaf_rn(acc[i][j][0], s[0], 0.f),
                                  __fmaf_rn(acc[i][j][1], s[1], 0.f));
            *reinterpret_cast<__half2*>(dst + (u64)8 * N) =
                __floats2half2_rn(__fmaf_rn(acc[i][j][2], s[0], 0.f),
                                  __fmaf_rn(acc[i][j][3], s[1], 0.f));
        }
    }
}

// FP16 activations, E4M3FN weights. K is a multiple of 128 and N of 64.
// Each warp streams its own 16 output channels. Interleave prefetches of
// packed weights and activations with MMA, staging only activations in smem.
// As in tc_cb_w8a16, lane t consumes K positions 16*t + {0..15}.
template <int BM, bool PC, bool VARIABLE_GROUP = false>
__device__ void fp8_pipe(const __half* __restrict__ x, const u8* __restrict__ qw,
                         const float* __restrict__ ws, const float* __restrict__ bias,
                         __half* __restrict__ y, int M, int N, int K, int has_bias, int G = 128) {
    constexpr int BN = 64, BK = 64, MI = BM / 16, NJ = BN / 32;
    // The variable path is restricted to power-of-two groups >= 32.
    // Each lane decodes 16 adjacent values with the same group scale.
    const int shift = VARIABLE_GROUP ? __ffs(G) - 1 : 7;
    const int ng = PC ? 1 : K >> shift;
    __shared__ __align__(128) unsigned sA[BM][BK / 2 + 4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int row0 = blockIdx.y * BM;
    const int wn0 = blockIdx.x * BN + (tid >> 5) * (8 * NJ);
    float acc[MI][NJ][4] = {};
    uint4 activations[MI];
    uint4 packed[NJ];
    float group_scale[NJ], bmax[NJ], binv[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int n = wn0 + j * 8 + gid;
        bmax[j] = PC ? ws[n] : group_max<4>(ws + (u64)n * ng, ng);
        binv[j] = bmax[j] > 0.f ? 1.f / bmax[j] : 0.f;
    }

    // N and K tiles are complete by dispatch. Four lanes read one contiguous
    // 64-byte slice of a weight row. Mask only the final M tile.
    auto prefetch = [&](int k0) {
        const int k = k0 + tid_g * 16;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int n = wn0 + j * 8 + gid;
            packed[j] = ld_cs_u4(qw + (u64)n * K + k);
            group_scale[j] = PC ? 1.f : __ldg(ws + (u64)n * ng + (k >> shift));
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
        uint4 raw[NJ];
        float scale[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            raw[j] = packed[j];
            scale[j] = group_scale[j];
        }
        if (k0 + BK < K) prefetch(k0 + BK);
        __syncthreads();

        unsigned operands[NJ][8];
#pragma unroll
        for (int j = 0; j < NJ; ++j) dec4x4_e4m3(raw[j], operands[j], PC ? 1.f : scale[j] * binv[j]);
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
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int n = wn0 + j * 8 + 2 * tid_g;
        float s0 = __shfl_sync(0xffffffff, bmax[j], tid_g * 8);
        float s1 = __shfl_sync(0xffffffff, bmax[j], tid_g * 8 + 4);
        float b0 = has_bias ? bias[n] : 0.f, b1 = has_bias ? bias[n + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            int m = row0 + i * 16 + gid;
            if (m < M) store_pair(y + (u64)m * N, n, N, fmaf(acc[i][j][0], s0, b0), fmaf(acc[i][j][1], s1, b1));
            if (m + 8 < M) store_pair(y + (u64)(m + 8) * N, n, N, fmaf(acc[i][j][2], s0, b0), fmaf(acc[i][j][3], s1, b1));
        }
    }
}

// ---------------------------------------------------------------- C entry points
#define ARGS void* x, const u8* w, const __half* lut, const float* ws, const float* xs, \
             const float* bias, void* y, int M, int N, int K, int G, int has_bias, int fmt
#define FWD (const __half*)x, w, lut, ws, xs, bias

// Use the regular prepared-launch ABI for short batches.
extern "C" __global__ void tfp8_gemv2_pc_f16(ARGS) {
    gemv_e4m3_f16<false, 2>((const __half*)x, w, ws, bias, (__half*)y, N, K, has_bias);
}
extern "C" __global__ void tfp8_gemv2_g128_f16(ARGS) {
    gemv_e4m3_f16<true, 2>((const __half*)x, w, ws, bias, (__half*)y, N, K, has_bias);
}
extern "C" __global__ void tfp8_gemv2_group_f16(ARGS) {
    gemv_e4m3_f16<true, 2>((const __half*)x, w, ws, bias, (__half*)y, N, K, has_bias, G);
}
extern "C" __global__ void tfp8_gemv3_g128_f16(ARGS) {
    gemv_e4m3_f16<true, 3>((const __half*)x, w, ws, bias, (__half*)y, N, K, has_bias);
}

#define GEMV_ENTRY(IN_T, IN_DT, OUT_T, NAME, MT_) \
    extern "C" __global__ void NAME(const IN_T* x, const u8* w, const __half* lut, const float* ws, \
                                    const float* xs, const float* bias, OUT_T* y, \
                                    int M, int N, int K, int G, int has_bias, int fmt) \
    { gemv_w8a16<IN_T, IN_DT, MT_>(x, w, lut, ws, xs, bias, y, M, N, K, G, has_bias, fmt); }
#define GEMV_OUT(IN_T, IN_DT, TAG, MT_) \
    GEMV_ENTRY(IN_T, IN_DT, __half, tfp8_gemv_##TAG##_m##MT_##_f16, MT_) \
    GEMV_ENTRY(IN_T, IN_DT, __nv_bfloat16, tfp8_gemv_##TAG##_m##MT_##_bf16, MT_) \
    GEMV_ENTRY(IN_T, IN_DT, float, tfp8_gemv_##TAG##_m##MT_##_f32, MT_)
#define GEMV_TAG(IN_T, IN_DT, TAG) \
    GEMV_OUT(IN_T, IN_DT, TAG, 1) \
    GEMV_OUT(IN_T, IN_DT, TAG, 2) \
    GEMV_OUT(IN_T, IN_DT, TAG, 4) \
    GEMV_OUT(IN_T, IN_DT, TAG, 8)
GEMV_TAG(__half, DT_F16, in_f16)
GEMV_TAG(__nv_bfloat16, DT_BF16, in_bf16)
GEMV_TAG(float, DT_F32, in_f32)

// One warp computes 8 output channels for up to eight input rows. The
// four lanes per row load matching 16-element fragments of X and W. Keep
// the same K order and group normalization as tc_cb_w8a16 without staging
// either operand in shared memory. Requires N % 32 == 0 and K % 128 == 0.
extern "C" __global__ void tfp8_tc8_g128_f16(ARGS) {
    const int row = (threadIdx.x >> 2) & 7, sub = threadIdx.x & 3;
    const int first = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 8;
    const int n = first + row, ng = K / 128;
    const float* scales = ws + (u64)n * ng;
    const float scale = group_max<4>(scales, ng);
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const __half* xr = (const __half*)x + (u64)(row < M ? row : 0) * K;
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
#pragma unroll 2
    for (int col = sub * 16; col < K; col += 64) {
        const uint4 raw = ld_cs_u4(w + (u64)n * K + col);
        const uint4 lo = __ldg(reinterpret_cast<const uint4*>(xr + col));
        const uint4 hi = __ldg(reinterpret_cast<const uint4*>(xr + col + 8));
        const unsigned act[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        unsigned h[8];
        dec4x4_e4m3(raw, h, scales[col / 128] * inv);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_m16n8k8(a, b, c, d, act[j], 0, h[j]);
    }
    const float s0 = __shfl_sync(0xffffffff, scale, sub * 8);
    const float s1 = __shfl_sync(0xffffffff, scale, sub * 8 + 4);
    const int dst = first + 2 * sub;
    if (row < M)
        store_pair((__half*)y + (u64)row * N, dst, N,
                   fmaf(a, s0, has_bias ? bias[dst] : 0.f),
                   fmaf(b, s1, has_bias ? bias[dst + 1] : 0.f));
}

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_g128_f16(ARGS) {
    tc_cb_w8a16<16, 32, 256, DT_F16, false, false, true, 128>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, 128, has_bias, 0);
}

// Grouped E4M3FN, FP16 activation/output, no split-K. Keep the original
// K order and group normalization. The narrower 32-column tile doubles
// the grid at M=17..32 without duplicating any weight reads.
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_group_f16(ARGS) {
    tc_cb_w8a16<16, 32, 256, DT_F16, false, false, true>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, 0);
}

// Long reductions benefit from coalescing a full row chunk before
// redistributing weights among lanes. Keep that path for K >= 8192.
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_long_g128_f16(ARGS) {
    tc_cb_w8a16<16, 32, 256, DT_F16, false, false, true, 128, true>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, 128, has_bias, 0);
}

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_long_group_f16(ARGS) {
    tc_cb_w8a16<16, 32, 256, DT_F16, false, false, true, 0, true>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, 0);
}

// Full-width K tiles are optional for 32-row per-channel decode. The
// scalar tail checks in tc_cb_w8a16 also handle incomplete output blocks.
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_narrow_pc(ARGS) {
    tc_cb_w8a16<32, 32, 256, DT_F16, false, true>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, 0);
}

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_g128_f16(ARGS) {
    tc_cb_w8a16<32, 32, 256, DT_F16, false, false, true, 128>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, 128, has_bias, 0);
}

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_group_f16(ARGS) {
    tc_cb_w8a16<32, 32, 128, DT_F16, false, false, true>(
        x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, 0);
}

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f16(ARGS)        { tc_cb_w8a16<16, 32, 256, DT_F16,  false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_bf16(ARGS)       { tc_cb_w8a16<16, 32, 256, DT_BF16, false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f32(ARGS)        { tc_cb_w8a16<16, 32, 256, DT_F32,  false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f16_sk(ARGS)     { tc_cb_w8a16<16, 32, 256, DT_F16,  true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_bf16_sk(ARGS)    { tc_cb_w8a16<16, 32, 256, DT_BF16, true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f32_sk(ARGS)     { tc_cb_w8a16<16, 32, 256, DT_F32,  true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f16_pc(ARGS)     { tc_cb_w8a16<16, 32, 256, DT_F16,  false, true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_bf16_pc(ARGS)    { tc_cb_w8a16<16, 32, 256, DT_BF16, false, true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_f16_pc_sk(ARGS)  { tc_cb_w8a16<16, 32, 256, DT_F16,  true,  true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc16_bf16_pc_sk(ARGS) { tc_cb_w8a16<16, 32, 256, DT_BF16, true,  true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }

extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f16(ARGS)        { tc_cb_w8a16<32, 64, 128, DT_F16,  false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_bf16(ARGS)       { tc_cb_w8a16<32, 64, 128, DT_BF16, false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f32(ARGS)        { tc_cb_w8a16<32, 64, 128, DT_F32,  false, false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f16_sk(ARGS)     { tc_cb_w8a16<32, 64, 128, DT_F16,  true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_bf16_sk(ARGS)    { tc_cb_w8a16<32, 64, 128, DT_BF16, true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f32_sk(ARGS)     { tc_cb_w8a16<32, 64, 128, DT_F32,  true,  false>(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f16_pc(ARGS)     { tc_cb_w8a16<32, 64, 128, DT_F16,  false, true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_bf16_pc(ARGS)    { tc_cb_w8a16<32, 64, 128, DT_BF16, false, true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_f16_pc_sk(ARGS)  { tc_cb_w8a16<32, 64, 128, DT_F16,  true,  true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 3) tfp8_tc32_bf16_pc_sk(ARGS) { tc_cb_w8a16<32, 64, 128, DT_BF16, true,  true >(x, w, lut, ws, (float*)xs, bias, y, M, N, K, G, has_bias, fmt); }

extern "C" __global__ void __launch_bounds__(128, 4) tfp8_gemm_f16(ARGS)   { gemm_w8a16_64<__half, false>(FWD, (__half*)y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 4) tfp8_gemm_bf16(ARGS)  { gemm_w8a16_64<__nv_bfloat16, false>(FWD, (__nv_bfloat16*)y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 4) tfp8_gemm_f32(ARGS)   { gemm_w8a16_64<float, false>(FWD, (float*)y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(128, 4) tfp8_gemm64_sk(ARGS)  { gemm_w8a16_64<float, true>(FWD, (float*)y, M, N, K, G, has_bias, fmt); }

extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe64_pc(ARGS) {
    fp8_pipe<64, true>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe64_g(ARGS) {
    fp8_pipe<64, false>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe128_pc(ARGS) {
    fp8_pipe<128, true>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias);
}
extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe128_g(ARGS) {
    fp8_pipe<128, false>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias);
}

extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe64_group(ARGS) {
    fp8_pipe<64, false, true>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias, G);
}
extern "C" __global__ void __launch_bounds__(128, 2) tfp8_pipe128_group(ARGS) {
    fp8_pipe<128, false, true>((const __half*)x, w, ws, bias, (__half*)y, M, N, K, has_bias, G);
}

extern "C" __global__ void __launch_bounds__(128, 1) tfp8_warp64_128_pc(ARGS) {
    gemm_warp64<128, false>((const __half*)x, w, ws, (__half*)y, N, K);
}
extern "C" __global__ void __launch_bounds__(128, 1) tfp8_warp64_128_g128(ARGS) {
    gemm_warp64<128, true>((const __half*)x, w, ws, (__half*)y, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 1) tfp8_warp64_256_pc(ARGS) {
    gemm_warp64<256, false>((const __half*)x, w, ws, (__half*)y, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 1) tfp8_warp64_256_g128(ARGS) {
    gemm_warp64<256, true>((const __half*)x, w, ws, (__half*)y, N, K);
}

extern "C" __global__ void __launch_bounds__(128, 1) tfp8_warp64_128_group(ARGS) {
    gemm_warp64<128, true, true>((const __half*)x, w, ws, (__half*)y, N, K, G);
}
extern "C" __global__ void __launch_bounds__(256, 1) tfp8_warp64_256_group(ARGS) {
    gemm_warp64<256, true, true>((const __half*)x, w, ws, (__half*)y, N, K, G);
}

extern "C" __global__ void __launch_bounds__(256, 2) tfp8_gemm128_pc(ARGS) { (void)lut; gemm_w8a16_128_e4m3<false>((const __half*)x, w, ws, xs, bias, y, M, N, K, G, has_bias, fmt); }
extern "C" __global__ void __launch_bounds__(256, 2) tfp8_gemm128_g(ARGS)  { (void)lut; gemm_w8a16_128_e4m3<true>((const __half*)x, w, ws, xs, bias, y, M, N, K, G, has_bias, fmt); }

// ---------------------------------------------------------------- dequant (chunked backend)
// Transpose a 32x128 tile in shared memory. XOR the vector index with
// three row bits so each group of eight ldmatrix source rows spans the
// shared-memory banks. The permutation is local to a single channel.
__device__ __forceinline__ int dequant_vec(int r, int v) {
    return r * 16 + (v ^ (r & 1) ^ ((r >> 2) & 6) ^ ((r & 2) << 1));
}

// Transpose a 32 x 256 tile while it is still FP8. One 16-bit ldmatrix
// element holds adjacent K bytes. Each lane obtains 8 output channels
// at two K offsets, so the conversion writes two aligned 128-bit vectors.
// The packed shared tile holds 8192 bytes instead of 16384 decoded bytes.
extern "C" __global__ void tfp8_dequant_packed_t(
        const u8* __restrict__ w, const float* __restrict__ ws, __half* __restrict__ out,
        int N, int K, int groups, int G) {
    __shared__ __align__(128) uint4 tile[512];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * 32, k0 = blockIdx.y * 256;
    const int r = tid >> 4, v = tid & 15;
    const uint4 raw = ld_cs_u4(w + (u64)(n0 + r) * K + k0 + 16 * v);
    const int first_k = k0 + warp * 16;
    // G is a multiple of 16. All K positions covered by a warp share
    // one group. Lane j broadcasts the scale for output channel n0 + j.
    const float sc = ws[groups == 1 ? (u64)(n0 + lane) :
                       (u64)(n0 + lane) * groups + first_k / G];
    tile[dequant_vec(r, v)] = raw;
    __syncthreads();
    const int src = ((lane & 6) << 2) + (lane & 1) + 2 * (lane >> 3);
    const unsigned addr = smem_u32(&tile[dequant_vec(src, warp)]);
    uint4 data;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w) : "r"(addr));

    const unsigned pairs[4] = {data.x, data.y, data.z, data.w};
    const int col = (lane & 3) * 8;
    unsigned h[8];
    const float common = __shfl_sync(0xffffffff, sc, 0);
    // Compare the bits to distinguish +0 and -0 scales.
    if (__all_sync(0xffffffff, __float_as_uint(sc) == __float_as_uint(common))) {
        unsigned reordered[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            reordered[i] = __byte_perm(pairs[i], 0u, 0x3120);
        dec4x4_e4m3<true>(make_uint4(reordered[0], reordered[1], reordered[2], reordered[3]), h, common);
    } else {
        const float rb = sc * 256.f;
        const bool exact = __all_sync(0xffffffff, fabsf(rb) <= 65504.f &&
                                      __half2float(__float2half_rn(rb)) == rb);
        unsigned invalid = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned word = pairs[i];
            invalid |= e4m3_nan_flags(word);
            const float s0 = __shfl_sync(0xffffffff, sc, col + 2*i);
            const float s1 = __shfl_sync(0xffffffff, sc, col + 2*i + 1);
            const __half2 factor = __floats2half2_rn(s0 * 256.f, s1 * 256.f);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                // For one K position select the same byte from both channels.
                const unsigned b = __byte_perm(word, 0u, j ? 0x3414 : 0x2404);
                const unsigned bits = e4m3_pair_div256(b);
                const __half2 decoded = *reinterpret_cast<const __half2*>(&bits);
                __half2 result;
                if (__builtin_expect(exact, 1)) {
                    result = __hmul2(decoded, factor);
                } else {
                    float2 t = __half22float2(decoded);
                    result = __floats2half2_rn((t.x * 256.f) * s0, (t.y * 256.f) * s1);
                }
                h[2*i+j] = *reinterpret_cast<unsigned*>(&result);
            }
        }
        if (__builtin_expect((invalid & 0x80808080u) != 0, 0)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned b = pairs[i] >> (8*j);
                    if ((b & 0x7fu) == 0x7fu) h[2*i+j] = (h[2*i+j] & 0xffff8000u) | 0x7e00u;
                    if ((b & 0x7f0000u) == 0x7f0000u) h[2*i+j] = (h[2*i+j] & 0x8000ffffu) | 0x7e000000u;
                }
            }
        }
    }
    __half* dst = out + (u64)(first_k + 2 * (lane >> 2)) * N + n0 + col;
    *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[2], h[4], h[6]);
    *reinterpret_cast<uint4*>(dst + N) = make_uint4(h[1], h[3], h[5], h[7]);
}

extern "C" __global__ void tfp8_dequant_e4m3_ldmatrix(
        const u8* __restrict__ w, const float* __restrict__ ws, __half* __restrict__ out,
        int N, int K, int groups, int G) {
    __shared__ __align__(128) uint4 tile[512];
    const int tid = threadIdx.x, lane = tid & 31;
    const int r = tid >> 3, v = (tid & 7) * 2;
    const int n0 = blockIdx.x * 32, k0 = blockIdx.y * 128;
    const int n = n0 + r, k = k0 + v * 8;
    const uint4 raw = ld_cs_u4(w + (u64)n * K + k);
    const float s = ws[groups == 1 ? (u64)n : (u64)n * groups + k / G];
    unsigned h[8];
    dec4x4_e4m3<true>(raw, h, s);
    tile[dequant_vec(r, v)] = make_uint4(h[0], h[1], h[2], h[3]);
    tile[dequant_vec(r, v + 1)] = make_uint4(h[4], h[5], h[6], h[7]);
    __syncthreads();

    // Each 8x8 matrix contributes one adjacent channel pair per lane.
    // Interleave the four row sets to assemble a single contiguous store.
    const int src = ((lane & 6) << 2) + (lane & 1) + 2 * (lane >> 3);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = (tid >> 5) + j * 8;
        const unsigned a = smem_u32(&tile[dequant_vec(src, col)]);
        uint4 data;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w) : "r"(a));
        __half* dst = out + (u64)(k0 + col * 8 + (lane >> 2)) * N + n0 + (lane & 3) * 8;
        *reinterpret_cast<uint4*>(dst) = data;
    }
}

// Decode a 32 x 64 E4M3FN tile directly into [K,N] for cuBLAS NN.
// Four lanes read one 64-byte row. XOR 4 pairs adjacent rows at the
// same K offset, transposing 2x2 half blocks entirely in registers.
extern "C" __global__ void __launch_bounds__(128) tfp8_dequant_e4m3_t(
        const u8* __restrict__ w, const float* __restrict__ ws, __half* __restrict__ out,
        int N, int K, int groups, int G) {
    const int n = blockIdx.x * 32 + (threadIdx.x >> 2);
    const int k = blockIdx.y * 64 + (threadIdx.x & 3) * 16;
    const uint4 raw = ld_cs_u4(w + (u64)n * K + k);
    const float s = ws[groups == 1 ? (u64)n : (u64)n * groups + k / G];
    unsigned h[8];
    dec4x4_e4m3<true>(raw, h, s);
    // First pair adjacent channels, then exchange the other column
    // with the next pair. Four adjacent outputs share a 64-bit store.
    unsigned pairs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned peer = __shfl_xor_sync(0xffffffff, h[i], 4);
        pairs[i] = __byte_perm(h[i], peer, (n & 1) ? 0x3276 : 0x5410);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned lo = pairs[2*i], hi = pairs[2*i+1];
        const unsigned peer = __shfl_xor_sync(0xffffffff, (n & 2) ? lo : hi, 8);
        __half* dst = out + (u64)(k + 4*i + (n & 3)) * N + (n & ~3);
        *reinterpret_cast<uint2*>(dst) = make_uint2((n & 2) ? peer : lo, (n & 2) ? hi : peer);
    }
}

// Fused decode+scale into a caller-provided FP16 buffer: out[n,k] = dec(wq[n,k]) * ws[n, k/G].
// One 16-byte weight chunk per thread, one row per block-y. K % 16 == 0, G % 16 == 0 so all 16
// elements in a chunk belong to the same scale group (1 scale load instead of 16 divisions).
extern "C" __global__ void tfp8_dequant_f16(const u8* __restrict__ w, const __half* __restrict__ lut,
                                            const float* __restrict__ ws, __half* __restrict__ out,
                                            int N, int K, int G, int fmt) {
    __shared__ __half sl[256];
    if (__builtin_expect(fmt == FMT_LUT, 0)) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) sl[i] = lut[i];
        __syncthreads();
    }
    const __half* lut_ptr = (fmt == FMT_LUT) ? sl : lut;
    const int nchunk = K >> 4;
    const int ng = K / G;
    const bool per_chan = (G == K);
    const bool g_pow2 = (G & (G - 1)) == 0;
    const int g_shift = __ffs(G) - 1;
    for (int n = blockIdx.y; n < N; n += gridDim.y) {
        const float* wsr = ws + (u64)n * ng;
        const float s_pc = per_chan ? wsr[0] : 0.f;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nchunk; c += gridDim.x * blockDim.x) {
            const int col = c << 4;
            uint4 raw = ld_cs_u4(w + (u64)n * K + col);
            const float s = per_chan ? s_pc : wsr[g_pow2 ? (col >> g_shift) : (col / G)];
            unsigned ho[8];
            if (fmt == FMT_E4M3FN) {
                dec4x4_e4m3<true>(raw, ho, s);
            } else {
                unsigned h2[8];
                dec4x4(raw, fmt, lut_ptr, h2);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2[i]));
                    __half2 o = __floats2half2_rn(f.x * s, f.y * s);
                    ho[i] = *reinterpret_cast<unsigned*>(&o);
                }
            }
            __half* o = out + (u64)n * K + col;
            *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(&ho[0]);
            *reinterpret_cast<uint4*>(o + 8) = *reinterpret_cast<const uint4*>(&ho[4]);
        }
    }
}

// Public FP32 reconstruction. One aligned word per lane, one scale per
// four codes. Use the same LUT as the reference, including custom formats.
extern "C" __global__ void tfp8_dequant_f32(const unsigned* q, const __half* lut,
                                            const float* scales, float4* out,
                                            int packs, int packs_per_group) {
    for (u64 i = blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += gridDim.x * blockDim.x) {
        const unsigned v = q[i];
        const float s = scales[(unsigned)i / (unsigned)packs_per_group];
        out[i] = make_float4(__half2float(lut[v & 255]) * s,
                             __half2float(lut[(v >> 8) & 255]) * s,
                             __half2float(lut[(v >> 16) & 255]) * s,
                             __half2float(lut[v >> 24]) * s);
    }
}

// ---------------------------------------------------------------- chunked epilogue
// y[m, n] = acc[m, n] * xs[m] + bias[n], cast to the output dtype, in one pass.
// xs may be nullptr (meaning 1.0, used for native FP16 activations).
template <typename OutT>
__device__ __forceinline__ void store4(OutT* y, float a, float b, float c, float d) {
    store_out(y, 0, a); store_out(y, 1, b); store_out(y, 2, c); store_out(y, 3, d);
}
__device__ __forceinline__ void store4(__half* y, float a, float b, float c, float d) {
    __half2 lo = __floats2half2_rn(a, b), hi = __floats2half2_rn(c, d);
    *reinterpret_cast<uint2*>(y) = make_uint2(*reinterpret_cast<unsigned*>(&lo), *reinterpret_cast<unsigned*>(&hi));
}
__device__ __forceinline__ void store4(__nv_bfloat16* y, float a, float b, float c, float d) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(a, b), hi = __floats2bfloat162_rn(c, d);
    *reinterpret_cast<uint2*>(y) = make_uint2(*reinterpret_cast<unsigned*>(&lo), *reinterpret_cast<unsigned*>(&hi));
}
__device__ __forceinline__ void store4(float* y, float a, float b, float c, float d) {
    *reinterpret_cast<float4*>(y) = make_float4(a, b, c, d);
}

template <typename OutT>
__device__ void epilogue_rows(const float* __restrict__ acc, const float* __restrict__ xs,
                              const float* __restrict__ bias, OutT* __restrict__ y,
                              int M, int n, int ldy, int has_bias, int vec) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool has_xs = (xs != nullptr);
    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const float s = has_xs ? xs[m] : 1.f;
        const float* a = acc + (u64)m * n;
        OutT* o = y + (u64)m * ldy;
        if (vec) {
            for (int c = t * 4; c < n; c += stride * 4) {
                float4 v = *reinterpret_cast<const float4*>(a + c);
                float4 b = has_bias ? *reinterpret_cast<const float4*>(bias + c) : make_float4(0.f, 0.f, 0.f, 0.f);
                store4(o + c, fmaf(v.x, s, b.x), fmaf(v.y, s, b.y), fmaf(v.z, s, b.z), fmaf(v.w, s, b.w));
            }
        } else {
            for (int c = t; c < n; c += stride)
                store_out(o, c, fmaf(a[c], s, has_bias ? bias[c] : 0.f));
        }
    }
}

#define EPI_ARGS const float* acc, const float* xs, const float* bias, void* y, int M, int n, int ldy, int has_bias, int vec
extern "C" __global__ void tfp8_epilogue_f16(EPI_ARGS)  { epilogue_rows(acc, xs, bias, (__half*)y, M, n, ldy, has_bias, vec); }
extern "C" __global__ void tfp8_epilogue_bf16(EPI_ARGS) { epilogue_rows(acc, xs, bias, (__nv_bfloat16*)y, M, n, ldy, has_bias, vec); }
extern "C" __global__ void tfp8_epilogue_f32(EPI_ARGS)  { epilogue_rows(acc, xs, bias, (float*)y, M, n, ldy, has_bias, vec); }

// ---------------------------------------------------------------- activation row prep
// One block per row: x16 = x * 2^(-e), xs = 2^e, mapping row amax into [2^(target-1), 2^target).
// Vectorized 128-bit loads/stores when K % 8 == 0; exact power-of-two multiply (bit-identical to / scale).
template <typename XT>
__device__ __forceinline__ float as_f32(XT v) { return static_cast<float>(v); }
__device__ __forceinline__ float as_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float as_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ constexpr bool is_bf16() { return false; }
template <> __device__ __forceinline__ constexpr bool is_bf16<__nv_bfloat16>() { return true; }

template <typename XT>
__device__ void prep_rows_kernel(const XT* __restrict__ x, __half* __restrict__ x16,
                                 float* __restrict__ xs, int M, int K, float target) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const XT* xr = x + (u64)m * K;
    __half* yr = x16 + (u64)m * K;
    const bool vec8 = ((K & 7) == 0) && (((reinterpret_cast<u64>(xr) | reinterpret_cast<u64>(yr)) & 15ull) == 0ull);
    float amax = 0.f;
    if constexpr (sizeof(XT) == 2) {
        if (vec8) {
            const int nvec = K >> 3;
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                uint4 v = *reinterpret_cast<const uint4*>(xr + (i << 3));
                const unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float2 f = is_bf16<XT>()
                        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[t]))
                        : __half22float2(*reinterpret_cast<const __half2*>(&u[t]));
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        } else {
            for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(as_f32(xr[k])));
        }
    } else {
        if (vec8) {
            const int nvec = K >> 2;
            const float* xrf = reinterpret_cast<const float*>(xr);
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                float4 f = *reinterpret_cast<const float4*>(xrf + (i << 2));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        } else {
            for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(as_f32(xr[k])));
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __shared__ float sW[32];
    if ((threadIdx.x & 31) == 0) sW[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) amax = fmaxf(amax, sW[i]);

    const float clamped = fmaxf(amax, 7.888609052210118e-31f);  // 2^-100, matches activation_to_fp16
    const float e = amax > 0.f ? (ceilf(log2f(clamped)) - target) : 0.f;
    const float scale = exp2f(e);
    const float inv_s = exp2f(-e);  // exact power of 2 -> mul is bit-identical to / scale

    if constexpr (sizeof(XT) == 2) {
        if (vec8) {
            const int nvec = K >> 3;
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                uint4 v = *reinterpret_cast<const uint4*>(xr + (i << 3));
                const unsigned u[4] = {v.x, v.y, v.z, v.w};
                unsigned out[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float2 f = is_bf16<XT>()
                        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[t]))
                        : __half22float2(*reinterpret_cast<const __half2*>(&u[t]));
                    __half2 h = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                    out[t] = *reinterpret_cast<unsigned*>(&h);
                }
                *reinterpret_cast<uint4*>(yr + (i << 3)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
        } else {
            for (int k = threadIdx.x; k < K; k += blockDim.x)
                yr[k] = __float2half_rn(as_f32(xr[k]) * inv_s);
        }
    } else {
        if (vec8) {
            const int nvec = K >> 3;
            const float* xrf = reinterpret_cast<const float*>(xr);
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                float4 f0 = *reinterpret_cast<const float4*>(xrf + (i << 3));
                float4 f1 = *reinterpret_cast<const float4*>(xrf + (i << 3) + 4);
                __half2 h0 = __floats2half2_rn(f0.x * inv_s, f0.y * inv_s);
                __half2 h1 = __floats2half2_rn(f0.z * inv_s, f0.w * inv_s);
                __half2 h2 = __floats2half2_rn(f1.x * inv_s, f1.y * inv_s);
                __half2 h3 = __floats2half2_rn(f1.z * inv_s, f1.w * inv_s);
                *reinterpret_cast<uint4*>(yr + (i << 3)) = make_uint4(
                    *reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1),
                    *reinterpret_cast<unsigned*>(&h2), *reinterpret_cast<unsigned*>(&h3));
            }
        } else {
            for (int k = threadIdx.x; k < K; k += blockDim.x)
                yr[k] = __float2half_rn(as_f32(xr[k]) * inv_s);
        }
    }
    if (threadIdx.x == 0) xs[m] = scale;
}

extern "C" __global__ void tfp8_prep_bf16(const __nv_bfloat16* x, __half* x16, float* xs, int M, int K, float t)
    { prep_rows_kernel<__nv_bfloat16>(x, x16, xs, M, K, t); }
extern "C" __global__ void tfp8_prep_f32(const float* x, __half* x16, float* xs, int M, int K, float t)
    { prep_rows_kernel<float>(x, x16, xs, M, K, t); }
extern "C" __global__ void tfp8_prep_f16(const __half* x, __half* x16, float* xs, int M, int K, float t)
    { prep_rows_kernel<__half>(x, x16, xs, M, K, t); }

// ---------------------------------------------------------------- fused GPU weight quantization
// Fused amax + scale (optional exact power-of-two ceil) + saturating RNE FP8 encode in one kernel:
// Encoding uses the format fields directly. The two-bit decode flags stay independent.
struct QuantFormat {
    int mbits, bias, nan_code;
    float max_finite;
};

__device__ __forceinline__ u8 enc_fp8_rne(float x, QuantFormat fmt) {
    if (isnan(x)) return (u8)fmt.nan_code;
    const unsigned sign = (__float_as_uint(x) >> 24) & 0x80u;
    const float ax = fminf(fabsf(x), fmt.max_finite);
    const unsigned exp_offset = (127 - fmt.bias) << 23;
    unsigned code;
    if (__float_as_uint(ax) < exp_offset + (1u << 23)) {
        // Subnormal spacing is 2^(1-bias-mbits). The product is exact, including
        // the tie at the transition to the smallest normal.
        const float inv_step = __uint_as_float((126 + fmt.bias + fmt.mbits) << 23);
        code = __float2uint_rn(ax * inv_step);
    } else {
        // Rebase the exponent, then round the combined exponent and mantissa.
        // Adding half an ulp minus one plus the retained low bit implements RNE
        // and carries a rounded-up mantissa into the next exponent automatically.
        const unsigned bits = __float_as_uint(ax) - exp_offset;
        const int shift = 23 - fmt.mbits;
        const unsigned round = (1u << (shift - 1)) - 1u + ((bits >> shift) & 1u);
        code = (bits + round) >> shift;
    }
    // In FNUZ the negative-zero code is reserved for NaN.
    return (fmt.nan_code == 0x80 && code == 0) ? 0 : (u8)(sign | code);
}

__device__ __forceinline__ float compute_quant_scale(float amax, QuantFormat fmt, int pow2_scale) {
    if (amax == 0.f) return 1.f;
    const float inv_max = __fdiv_rn(1.f, fmt.max_finite);
    const float tiny = __uint_as_float(0x00800000u);     // float32 min normal = 2^-126
    float s = fmaxf(amax * inv_max, tiny);
    if (pow2_scale) {
        // Exact IEEE-754 power-of-two ceil for positive normal float32.
        unsigned u = __float_as_uint(s);
        u = (u + 0x007FFFFFu) & 0xFF800000u;
        s = __uint_as_float(u);
    }
    return s;
}

// Four elements per lane. A warp processes 4, 2 or 1 independent groups.
// Tail groups return as whole subwarps; shuffles only name participating lanes.
template <int G, typename WT>
__device__ void quantize_warp_impl(const WT* __restrict__ w, u8* __restrict__ q,
                                   float* __restrict__ s_out, int num_groups, QuantFormat fmt, int pow2_scale) {
    constexpr int lanes = G / 4;
    const int gid = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (gid >= num_groups) return;
    const int lane = threadIdx.x % lanes;
    const u64 base = (u64)gid * G + lane * 4;
    const unsigned mask = (0xffffffffu >> (32 - lanes)) << (threadIdx.x & (32 - lanes));

    float v[4];
    if constexpr (sizeof(WT) == 2) {
        uint2 raw = *reinterpret_cast<const uint2*>(w + base);
        float2 f0 = is_bf16<WT>()
            ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x))
            : __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = is_bf16<WT>()
            ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y))
            : __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    } else {
        float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w) + base);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    }

    // Unsigned magnitudes sort NaNs above infinity, so a single reduction
    // propagates non-finite groups without mixing neighboring subwarps.
    unsigned peak = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) peak = max(peak, __float_as_uint(v[i]) & 0x7fffffffu);
#pragma unroll
    for (int o = lanes / 2; o > 0; o >>= 1)
        peak = max(peak, __shfl_xor_sync(mask, peak, o, lanes));
    const float s = peak > 0x7f800000u ? __int_as_float(0x7FC00000)
                                      : compute_quant_scale(__uint_as_float(peak), fmt, pow2_scale);
    if (lane == 0) s_out[gid] = s;

    const bool use_mul = (pow2_scale != 0) && (s < 1e37f);
    const float inv_s = use_mul ? (1.f / s) : 0.f;
    u8 b0 = enc_fp8_rne(use_mul ? (v[0] * inv_s) : __fdiv_rn(v[0], s), fmt);
    u8 b1 = enc_fp8_rne(use_mul ? (v[1] * inv_s) : __fdiv_rn(v[1], s), fmt);
    u8 b2 = enc_fp8_rne(use_mul ? (v[2] * inv_s) : __fdiv_rn(v[2], s), fmt);
    u8 b3 = enc_fp8_rne(use_mul ? (v[3] * inv_s) : __fdiv_rn(v[3], s), fmt);
    unsigned packed = (unsigned)b0 | ((unsigned)b1 << 8) | ((unsigned)b2 << 16) | ((unsigned)b3 << 24);
    *reinterpret_cast<unsigned*>(q + base) = packed;
}

// General block-per-group kernel for arbitrary G (per-channel G = K, G = 32, etc.).
template <typename WT>
__device__ void quantize_block_impl(const WT* __restrict__ w, u8* __restrict__ q,
                                    float* __restrict__ s_out, int num_groups, int G,
                                    QuantFormat fmt, int pow2_scale) {
    const int gid = blockIdx.x;
    if (gid >= num_groups) return;
    const WT* wr = w + (u64)gid * G;
    u8* qr = q + (u64)gid * G;
    const bool vec8 = ((G & 7) == 0) && (((reinterpret_cast<u64>(wr) & 15ull) == 0ull) && ((reinterpret_cast<u64>(qr) & 7ull) == 0ull));

    float amax = 0.f;
    bool any_nan = false;
    if constexpr (sizeof(WT) == 2) {
        if (vec8) {
            const int nvec = G >> 3;
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                uint4 raw = *reinterpret_cast<const uint4*>(wr + (i << 3));
                const unsigned u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float2 f = is_bf16<WT>()
                        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[t]))
                        : __half22float2(*reinterpret_cast<const __half2*>(&u[t]));
                    any_nan |= isnan(f.x) | isnan(f.y);
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        } else {
            for (int i = threadIdx.x; i < G; i += blockDim.x) {
                float v = as_f32(wr[i]);
                any_nan |= isnan(v);
                amax = fmaxf(amax, fabsf(v));
            }
        }
    } else {
        if (vec8) {
            const int nvec = G >> 2;
            const float* wrf = reinterpret_cast<const float*>(wr);
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                float4 f = *reinterpret_cast<const float4*>(wrf + (i << 2));
                any_nan |= isnan(f.x) | isnan(f.y) | isnan(f.z) | isnan(f.w);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        } else {
            for (int i = threadIdx.x; i < G; i += blockDim.x) {
                float v = as_f32(wr[i]);
                any_nan |= isnan(v);
                amax = fmaxf(amax, fabsf(v));
            }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __shared__ float sW[32];
    if ((threadIdx.x & 31) == 0) sW[threadIdx.x >> 5] = amax;
    const bool block_nan = (__syncthreads_or(any_nan) != 0);
    amax = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) amax = fmaxf(amax, sW[i]);

    const float s = block_nan ? __int_as_float(0x7FC00000) : compute_quant_scale(amax, fmt, pow2_scale);
    if (threadIdx.x == 0) s_out[gid] = s;

    const bool use_mul = (pow2_scale != 0) && (s < 1e37f);
    const float inv_s = use_mul ? (1.f / s) : 0.f;
    if constexpr (sizeof(WT) == 2) {
        if (vec8) {
            const int nvec = G >> 3;
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                uint4 raw = *reinterpret_cast<const uint4*>(wr + (i << 3));
                const unsigned u[4] = {raw.x, raw.y, raw.z, raw.w};
                u8 b[8];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float2 f = is_bf16<WT>()
                        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[t]))
                        : __half22float2(*reinterpret_cast<const __half2*>(&u[t]));
                    b[2 * t]     = enc_fp8_rne(use_mul ? (f.x * inv_s) : __fdiv_rn(f.x, s), fmt);
                    b[2 * t + 1] = enc_fp8_rne(use_mul ? (f.y * inv_s) : __fdiv_rn(f.y, s), fmt);
                }
                unsigned p0 = (unsigned)b[0] | ((unsigned)b[1] << 8) | ((unsigned)b[2] << 16) | ((unsigned)b[3] << 24);
                unsigned p1 = (unsigned)b[4] | ((unsigned)b[5] << 8) | ((unsigned)b[6] << 16) | ((unsigned)b[7] << 24);
                *reinterpret_cast<uint2*>(qr + (i << 3)) = make_uint2(p0, p1);
            }
        } else {
            for (int i = threadIdx.x; i < G; i += blockDim.x) {
                float v = as_f32(wr[i]);
                qr[i] = enc_fp8_rne(use_mul ? (v * inv_s) : __fdiv_rn(v, s), fmt);
            }
        }
    } else {
        if (vec8) {
            const int nvec = G >> 3;
            const float* wrf = reinterpret_cast<const float*>(wr);
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
                float4 f0 = *reinterpret_cast<const float4*>(wrf + (i << 3));
                float4 f1 = *reinterpret_cast<const float4*>(wrf + (i << 3) + 4);
                unsigned p0 = (unsigned)enc_fp8_rne(use_mul ? (f0.x * inv_s) : __fdiv_rn(f0.x, s), fmt)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f0.y * inv_s) : __fdiv_rn(f0.y, s), fmt) << 8)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f0.z * inv_s) : __fdiv_rn(f0.z, s), fmt) << 16)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f0.w * inv_s) : __fdiv_rn(f0.w, s), fmt) << 24);
                unsigned p1 = (unsigned)enc_fp8_rne(use_mul ? (f1.x * inv_s) : __fdiv_rn(f1.x, s), fmt)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f1.y * inv_s) : __fdiv_rn(f1.y, s), fmt) << 8)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f1.z * inv_s) : __fdiv_rn(f1.z, s), fmt) << 16)
                            | ((unsigned)enc_fp8_rne(use_mul ? (f1.w * inv_s) : __fdiv_rn(f1.w, s), fmt) << 24);
                *reinterpret_cast<uint2*>(qr + (i << 3)) = make_uint2(p0, p1);
            }
        } else {
            for (int i = threadIdx.x; i < G; i += blockDim.x) {
                float v = as_f32(wr[i]);
                qr[i] = enc_fp8_rne(use_mul ? (v * inv_s) : __fdiv_rn(v, s), fmt);
            }
        }
    }
}

#define QUANT_ARGS int mbits, int bias, int nan_code, float max_finite, int p2
#define QUANT_FWD QuantFormat{mbits, bias, nan_code, max_finite}, p2

#define QUANT_WARP(G, TAG, WT) \
extern "C" __global__ void tfp8_quant_g##G##_##TAG(const WT* w, u8* q, float* s, int ng, QUANT_ARGS) \
    { quantize_warp_impl<G>(w, q, s, ng, QUANT_FWD); }

QUANT_WARP(32, f16, __half)
QUANT_WARP(32, bf16, __nv_bfloat16)
QUANT_WARP(32, f32, float)
QUANT_WARP(64, f16, __half)
QUANT_WARP(64, bf16, __nv_bfloat16)
QUANT_WARP(64, f32, float)
QUANT_WARP(128, f16, __half)
QUANT_WARP(128, bf16, __nv_bfloat16)
QUANT_WARP(128, f32, float)
#undef QUANT_WARP

extern "C" __global__ void tfp8_quant_blk_f16(const __half* w, u8* q, float* s, int ng, int G, QUANT_ARGS)
    { quantize_block_impl(w, q, s, ng, G, QUANT_FWD); }
extern "C" __global__ void tfp8_quant_blk_bf16(const __nv_bfloat16* w, u8* q, float* s, int ng, int G, QUANT_ARGS)
    { quantize_block_impl(w, q, s, ng, G, QUANT_FWD); }
extern "C" __global__ void tfp8_quant_blk_f32(const float* w, u8* q, float* s, int ng, int G, QUANT_ARGS)
    { quantize_block_impl(w, q, s, ng, G, QUANT_FWD); }

// Training fake quantization. Scales are computed by the training recipe, so
// block and tensor modes retain its exact rounding and zero-group policy.
// The compact variant stores the unscaled FP8 values losslessly in half;
// tensor scales are then applied once to the FP32 GEMM result.
extern "C" __global__ void tfp8_train_cast(const float* x, const float* scales,
                                           const __half* table, void* out, u64* counts,
                                           int count, int block32, int e5, int compact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool nz = false, flushed = false;
    if (i < count) {
        float scale = scales ? scales[block32 ? i >> 5 : 0] : 1.f;
        float raw = x[i];
        float v = __fdiv_rn(raw, scale);
        u8 code = e5 ? enc_fp8_rne(v, QuantFormat{2, 15, 127, 57344.f})
                     : enc_fp8_rne(v, QuantFormat{3, 7, 127, 448.f});
        __half h = table[code];
        float result = compact ? __half2float(h) : __half2float(h) * scale;
        if (compact) static_cast<__half*>(out)[i] = h;
        else static_cast<float*>(out)[i] = result;
        nz = raw != 0.f;
        flushed = nz && result == 0.f;
    }
    // Include inactive tail lanes in both block-wide reductions.
    if (counts) {
        int n = __syncthreads_count(nz);
        int f = __syncthreads_count(flushed);
        if (threadIdx.x == 0) {
            atomicAdd(counts, (u64)n);
            if (f) atomicAdd(counts + 1, (u64)f);
        }
    }
}
