// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 Native Packed PTQ1_0 (28 B / 128 weights, 1.75 bpp) Top-K MoE kernels.
//
// Design properties:
//   - Zero PTQ2 expansion: expert weights remain natively packed block_ptq1_0
//     (qs[24], qh[2], __half d = 28 bytes per 128 ternary weights {-d, 0, +d}).
//   - Arbitrary K % 128 == 0 (no K % 512 == 0 restriction): directly handles
//     Inkling-2-Mini H=2304 (bpr=18) and I=1152 (bpr=9) without weight padding.
//   - Optional zero-overhead warp-level FWHT-128 rotation fused into Q8_128
//     activation quantization (1/sqrt(128) folded into the block float2 scale).
//   - Native Inkling-2 row-interleaved w13 layout (row 2*r = gate, 2*r+1 = up)
//     and exact FP32 softcapped SwiGLU:
//       gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * tanh(u / up_cap)
//     (falls back to standard SiLU(g) * u when gate_cap <= 0).
//   - 100% CUDA-graph capture safe across decode (M=1..8) and grouped-MoE
//     INT8 Tensor Core prefill (M>8): zero host sync, fixed grid bounds.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int QK_PTQ1_0 = 128;
constexpr int WARP_SIZE = 32;
constexpr float INV_SQRT_128 = 0.08838834764831845f; // 1 / sqrt(128)

struct block_ptq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    __half d;
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 must be 28 bytes");

// ---------------------------------------------------------------------------
// Low-level SM87 primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ int dp4a_us(const uint32_t a, const int b, int c) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int & c0, int & c1, int & c2, int & c3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void * ptr, int word_idx) {
    uint32_t v;
    const uint32_t * p = reinterpret_cast<const uint32_t *>(ptr) + word_idx;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async_ca_4(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint32_t *>(smem_ptr) = *reinterpret_cast<const uint32_t *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
    }
    return val;
}

// Shift-add base-3 trit extraction (2x throughput over IMAD on SM87 INT32 pipe).
__device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ uint32_t ptq1_0_trit_last(const uint32_t vlo, const uint32_t vhi) {
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    return __byte_perm(wlo, whi, 0x7531);
}

// Exact Inkling-2 softcapped SwiGLU in FP32 (standard SiLU*up when gate_cap <= 0).
__device__ __forceinline__ float eval_swiglu(
    const float gate, const float up, const float gate_cap, const float up_cap
) {
    const float sig = 1.0f / (1.0f + __expf(-gate));
    if (gate_cap > 0.0f) {
        const float g_cap = gate_cap * tanhf(gate / gate_cap);
        const float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(up / up_cap)) : up;
        return g_cap * sig * u_cap;
    }
    return (gate * sig) * up;
}

// In-register 1-warp unscaled Walsh-Hadamard Transform on 128 elements:
//   lane holds x0=elem[lane], x1=elem[32+lane], x2=elem[64+lane], x3=elem[96+lane].
// Callers fold 1/sqrt(128) either into the output or into the Q8_128 block scale.
__device__ __forceinline__ void fwht_128_warp_inplace(
    float & x0, float & x1, float & x2, float & x3, const int lane
) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const bool hi = (lane & h) != 0;
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, x0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, x1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, x2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, x3, h, WARP_SIZE);
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
        x2 = hi ? (o2 - x2) : (x2 + o2);
        x3 = hi ? (o3 - x3) : (x3 + o3);
    }
    const float a0 = x0 + x1;
    const float a1 = x0 - x1;
    const float a2 = x2 + x3;
    const float a3 = x2 - x3;
    x0 = a0 + a2;
    x1 = a1 + a3;
    x2 = a0 - a2;
    x3 = a1 - a3;
}

// ---------------------------------------------------------------------------
// 1. Standalone FWHT-128 & Exact PTQ1_0 Pack / Dequant Utilities
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS, bool INVERSE>
__launch_bounds__(128, 8)
__global__ void fwht_128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __nv_bfloat16 * __restrict__ dst,
    const float * __restrict__ signs,
    const int64_t n_rows,
    const int bpr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t)blockIdx.x * 4 + warp;
    const int64_t total_blks = n_rows * bpr;
    if (idx >= total_blks) return;

    const int kb = (int)(idx % bpr);
    const __nv_bfloat16 * sptr = src + idx * QK_PTQ1_0;
    __nv_bfloat16 * dptr = dst + idx * QK_PTQ1_0;
    const float * sgn = HAS_SIGNS ? (signs + kb * QK_PTQ1_0) : nullptr;

    float x0 = __bfloat162float(sptr[  0 + lane]);
    float x1 = __bfloat162float(sptr[ 32 + lane]);
    float x2 = __bfloat162float(sptr[ 64 + lane]);
    float x3 = __bfloat162float(sptr[ 96 + lane]);

    if constexpr (HAS_SIGNS && !INVERSE) {
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    fwht_128_warp_inplace(x0, x1, x2, x3, lane);
    x0 *= INV_SQRT_128;
    x1 *= INV_SQRT_128;
    x2 *= INV_SQRT_128;
    x3 *= INV_SQRT_128;
    if constexpr (HAS_SIGNS && INVERSE) {
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    dptr[  0 + lane] = __float2bfloat16(x0);
    dptr[ 32 + lane] = __float2bfloat16(x1);
    dptr[ 64 + lane] = __float2bfloat16(x2);
    dptr[ 96 + lane] = __float2bfloat16(x3);
}

// Pack exact int8 trits in {-1, 0, +1} and fp16 scales into block_ptq1_0.
// 1 warp packs 1 block_ptq1_0 (lanes 0..15 -> qs[0..15], 16..23 -> qs[16..23],
// lanes 24..25 -> qh[0..1], lane 26 -> d).
__launch_bounds__(128, 8)
__global__ void pack_ptq1_0_from_trits_kernel(
    const int8_t * __restrict__ trits,
    const __half * __restrict__ scales,
    block_ptq1_0 * __restrict__ out,
    const int64_t nb
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * 4 + warp;
    if (ib >= nb) return;

    const int8_t * t = trits + ib * QK_PTQ1_0;
    block_ptq1_0 * dst = out + ib;

    if (lane < 16) {
        const int j = lane;
        const int s = ((int)t[j +  0] + 1) * 81
                    + ((int)t[j + 16] + 1) * 27
                    + ((int)t[j + 32] + 1) * 9
                    + ((int)t[j + 48] + 1) * 3
                    + ((int)t[j + 64] + 1);
        dst->qs[j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 24) {
        const int j = lane - 16;
        const int s = ((int)t[80 + j] + 1) * 81
                    + ((int)t[88 + j] + 1) * 27
                    + ((int)t[96 + j] + 1) * 9
                    + ((int)t[104 + j] + 1) * 3
                    + ((int)t[112 + j] + 1);
        dst->qs[16 + j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 26) {
        const int j = lane - 24;
        const int s = ((int)t[120 + j] + 1) * 27
                    + ((int)t[122 + j] + 1) * 9
                    + ((int)t[124 + j] + 1) * 3
                    + ((int)t[126 + j] + 1);
        dst->qh[j] = (uint8_t)((s * 256 + 80) / 81);
    } else if (lane == 26) {
        dst->d = scales[ib];
    }
}

// Quantize BF16 rows -> block_ptq1_0 with optional FWHT-128 rotation and
// 3-iteration MSE-optimal ternary scale per 128-element block.
template <bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(128, 4)
__global__ void quantize_pack_ptq1_0_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ signs,
    block_ptq1_0 * __restrict__ out,
    const int64_t n_rows,
    const int bpr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * 4 + warp;
    if (ib >= n_rows * bpr) return;

    __shared__ int8_t sm_trits[4][QK_PTQ1_0];

    const int kb = (int)(ib % bpr);
    const __nv_bfloat16 * sptr = src + ib * QK_PTQ1_0;
    float x0 = __bfloat162float(sptr[  0 + lane]);
    float x1 = __bfloat162float(sptr[ 32 + lane]);
    float x2 = __bfloat162float(sptr[ 64 + lane]);
    float x3 = __bfloat162float(sptr[ 96 + lane]);

    if constexpr (USE_FWHT) {
        if constexpr (HAS_SIGNS) {
            const float * sgn = signs + kb * QK_PTQ1_0;
            x0 *= sgn[  0 + lane];
            x1 *= sgn[ 32 + lane];
            x2 *= sgn[ 64 + lane];
            x3 *= sgn[ 96 + lane];
        }
        fwht_128_warp_inplace(x0, x1, x2, x3, lane);
        x0 *= INV_SQRT_128;
        x1 *= INV_SQRT_128;
        x2 *= INV_SQRT_128;
        x3 *= INV_SQRT_128;
    }

    const float ax0 = fabsf(x0), ax1 = fabsf(x1), ax2 = fabsf(x2), ax3 = fabsf(x3);
    float d = warp_reduce_sum_f32(ax0 + ax1 + ax2 + ax3) * (1.0f / 128.0f);
    // 3 fixed-point iterations for L2-optimal symmetric ternary scale.
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const float thr = 0.5f * d;
        float num = (ax0 > thr ? ax0 : 0.0f) + (ax1 > thr ? ax1 : 0.0f)
                  + (ax2 > thr ? ax2 : 0.0f) + (ax3 > thr ? ax3 : 0.0f);
        int cnt = (ax0 > thr) + (ax1 > thr) + (ax2 > thr) + (ax3 > thr);
        num = warp_reduce_sum_f32(num);
        cnt = warp_reduce_sum_i32(cnt);
        if (cnt > 0) d = num / (float)cnt;
    }
    const __half d_h = __float2half(d);
    const float d_q = __half2float(d_h);
    const float thr = 0.5f * d_q;
    auto to_trit = [&](float v) -> int8_t {
        if (d_q == 0.0f) return 0;
        if (v > thr) return 1;
        if (v < -thr) return -1;
        return 0;
    };
    int8_t * t = sm_trits[warp];
    t[  0 + lane] = to_trit(x0);
    t[ 32 + lane] = to_trit(x1);
    t[ 64 + lane] = to_trit(x2);
    t[ 96 + lane] = to_trit(x3);
    __syncwarp();

    block_ptq1_0 * dst = out + ib;
    if (lane < 16) {
        const int j = lane;
        const int s = ((int)t[j +  0] + 1) * 81
                    + ((int)t[j + 16] + 1) * 27
                    + ((int)t[j + 32] + 1) * 9
                    + ((int)t[j + 48] + 1) * 3
                    + ((int)t[j + 64] + 1);
        dst->qs[j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 24) {
        const int j = lane - 16;
        const int s = ((int)t[80 + j] + 1) * 81
                    + ((int)t[88 + j] + 1) * 27
                    + ((int)t[96 + j] + 1) * 9
                    + ((int)t[104 + j] + 1) * 3
                    + ((int)t[112 + j] + 1);
        dst->qs[16 + j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 26) {
        const int j = lane - 24;
        const int s = ((int)t[120 + j] + 1) * 27
                    + ((int)t[122 + j] + 1) * 9
                    + ((int)t[124 + j] + 1) * 3
                    + ((int)t[126 + j] + 1);
        dst->qh[j] = (uint8_t)((s * 256 + 80) / 81);
    } else if (lane == 26) {
        dst->d = d_h;
    }
}

__device__ __forceinline__ void dequantize_ptq1_0_qs4(
    uint32_t packed, const __nv_bfloat16 (&lut)[3], __nv_bfloat16 * y, int base, int stride
) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo + (v_lo << 1);
        const uint32_t w_hi = v_hi + (v_hi << 1);
        v_lo = w_lo & 0x00FF00FFu;
        v_hi = w_hi & 0x00FF00FFu;
        const uint32_t q = __byte_perm(w_lo, w_hi, 0x7531);
        y[base + t * stride + 0] = lut[(q      ) & 3u];
        y[base + t * stride + 1] = lut[(q >>  8) & 3u];
        y[base + t * stride + 2] = lut[(q >> 16) & 3u];
        y[base + t * stride + 3] = lut[(q >> 24) & 3u];
    }
}

__global__ void dequantize_ptq1_0_bf16_kernel(
    const block_ptq1_0 * __restrict__ x,
    __nv_bfloat16 * __restrict__ y,
    const int64_t nb
) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int T_PER_BLK = 8;
    constexpr int Q_PER_CTA = BLOCK_SIZE / T_PER_BLK;
    __shared__ __align__(16) __nv_bfloat16 smem[Q_PER_CTA * QK_PTQ1_0];

    const int64_t ib0 = (int64_t)blockIdx.x * Q_PER_CTA;
    const int64_t ib = ib0 + threadIdx.x / T_PER_BLK;
    const int lane = threadIdx.x % T_PER_BLK;
    const bool valid = ib < nb;

    const block_ptq1_0 * bq = valid ? x + ib : x;
    float d = (valid && lane == 7) ? __half2float(bq->d) : 0.0f;
    d = __shfl_sync(__activemask(), d, 7, T_PER_BLK);

    const __nv_bfloat16 lut[3] = {
        __float2bfloat16(-d),
        __float2bfloat16(0.0f),
        __float2bfloat16(d),
    };

    __nv_bfloat16 * out = smem + (threadIdx.x / T_PER_BLK) * QK_PTQ1_0;
    if (valid && lane < 4) {
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(bq->qs) + lane);
        dequantize_ptq1_0_qs4(packed, lut, out, 4 * lane, 16);
    } else if (valid && lane < 6) {
        const int g = lane - 4;
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(bq->qs + 16) + g);
        dequantize_ptq1_0_qs4(packed, lut, out, 80 + 4 * g, 8);
    } else if (valid && lane == 6) {
        uint32_t v = (uint32_t)bq->qh[0] | ((uint32_t)bq->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v + (v << 1);
            v = w & 0x00FF00FFu;
            out[120 + 2 * t + 0] = lut[(w >> 8) & 3u];
            out[120 + 2 * t + 1] = lut[(w >> 24) & 3u];
        }
    }
    __syncthreads();

    const int nblocks = (nb - ib0 < Q_PER_CTA) ? (int)(nb - ib0) : Q_PER_CTA;
    const int nvec = nblocks * (QK_PTQ1_0 >> 3);
    uint4 * y4 = reinterpret_cast<uint4 *>(y + ib0 * QK_PTQ1_0);
    const uint4 * s4 = reinterpret_cast<const uint4 *>(smem);
    for (int i = threadIdx.x; i < nvec; i += BLOCK_SIZE) {
        y4[i] = s4[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Q8_128 Activation Quantization (+ Optional Fused Warp FWHT-128)
// ---------------------------------------------------------------------------
// Decode layout (per-row contiguous planes for L1 broadcast across top-k slots):
//   planes: int4  [num_rows][bpr][8]        (offset 0)
//   db:     float2[num_rows][bpr]           (offset num_rows * bpr * 128)
//
// Prefill TC layout (block-major for coalesced mma.m16n8k32 gather/load):
//   tc:     uint4 [bpr][num_rows][8]        (offset 0)
//   db:     float2[bpr][num_rows]           (offset bpr * num_rows * 128)
template <bool TC_LAYOUT, bool USE_FWHT>
__device__ __forceinline__ void quantize_store_q8_128_moe_warp(
    float x0, float x1, float x2, float x3,
    uint8_t * __restrict__ vy,
    const int bpr,
    const int kb,
    const int num_rows,
    const int row,
    const int lane
) {
    if constexpr (USE_FWHT) {
        fwht_128_warp_inplace(x0, x1, x2, x3, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = warp_reduce_max(amax);
    const float scale_mul = USE_FWHT ? (INV_SQRT_128 / 127.0f) : (1.0f / 127.0f);
    const float d = amax * scale_mul;
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    auto qclamp = [&](float v) -> int {
        const int qi = __float2int_rn(v * inv_d);
        return max(-127, min(127, qi));
    };
    const int q0 = qclamp(x0);
    const int q1 = qclamp(x1);
    const int q2 = qclamp(x2);
    const int q3 = qclamp(x3);
    const int isum = warp_reduce_sum_i32(q0 + q1 + q2 + q3);

    auto pack4 = [](int q) -> uint32_t {
        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFF, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFF, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFF, b0, 3);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t w0 = pack4(q0);
    const uint32_t w1 = pack4(q1);
    const uint32_t w2 = pack4(q2);
    const uint32_t w3 = pack4(q3);

    const int64_t total_blks = (int64_t)num_rows * bpr;
    if constexpr (TC_LAYOUT) {
        const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFF, w0, 16);
        const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFF, w1, 16);
        const uint32_t o2 = __shfl_xor_sync(0xFFFFFFFF, w2, 16);
        const uint32_t o3 = __shfl_xor_sync(0xFFFFFFFF, w3, 16);
        if ((lane & 3) == 0 && lane < 16) {
            const int tid4 = lane >> 2;
            uint4 * y_tc = reinterpret_cast<uint4 *>(vy) + ((int64_t)kb * num_rows + row) * 8;
            y_tc[tid4 * 2 + 0] = make_uint4(w0, o0, w1, o1);
            y_tc[tid4 * 2 + 1] = make_uint4(w2, o2, w3, o3);
        }
        if (lane == 0) {
            float2 * y_db = reinterpret_cast<float2 *>(vy + total_blks * 128);
            y_db[(int64_t)kb * num_rows + row] = make_float2(d, -d * (float)isum);
        }
    } else {
        if ((lane & 3) == 0) {
            const int half = lane >> 4;
            const int tid4 = (lane & 15) >> 2;
            uint32_t * y32 = reinterpret_cast<uint32_t *>(vy) + ((int64_t)row * bpr + kb) * 32;
            y32[(0 + half) * 4 + tid4] = w0;
            y32[(2 + half) * 4 + tid4] = w1;
            y32[(4 + half) * 4 + tid4] = w2;
            y32[(6 + half) * 4 + tid4] = w3;
        }
        if (lane == 0) {
            float2 * y_db = reinterpret_cast<float2 *>(vy + total_blks * 128);
            y_db[(int64_t)row * bpr + kb] = make_float2(d, -d * (float)isum);
        }
    }
}

template <bool TC_LAYOUT, bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(128, 8)
__global__ void quantize_q8_128_moe_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int bpr,
    const int num_rows
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (kb >= bpr || row >= num_rows) return;

    const __nv_bfloat16 * x_blk = x + ((int64_t)row * bpr + kb) * QK_PTQ1_0;
    float x0 = __bfloat162float(x_blk[  0 + lane]);
    float x1 = __bfloat162float(x_blk[ 32 + lane]);
    float x2 = __bfloat162float(x_blk[ 64 + lane]);
    float x3 = __bfloat162float(x_blk[ 96 + lane]);
    if constexpr (USE_FWHT && HAS_SIGNS) {
        const float * sgn = signs + kb * QK_PTQ1_0;
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    quantize_store_q8_128_moe_warp<TC_LAYOUT, USE_FWHT>(x0, x1, x2, x3, vy, bpr, kb, num_rows, row, lane);
}

// ---------------------------------------------------------------------------
// 3. Decode Kernels (M = 1..8, zero-SMEM dp4a MMVQ, zero atomics)
// ---------------------------------------------------------------------------
// Helper: dot 1 block_ptq1_0 against 1 per-row Q8_128 block (8 contiguous int4 planes).
__device__ __forceinline__ float ptq1_0_decode_1blk_dot(
    const block_ptq1_0 * __restrict__ bq,
    const int4 * __restrict__ yp,
    const float2 db
) {
    int sumi = 0;
    uint32_t vlo[4], vhi[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs, g);
        vlo[g] = __byte_perm(packed, 0, 0x4140);
        vhi[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int4 u = __ldg(yp + t);
        const uint32_t q0 = (t < 4) ? ptq1_0_trit_step(vlo[0], vhi[0]) : ptq1_0_trit_last(vlo[0], vhi[0]);
        const uint32_t q1 = (t < 4) ? ptq1_0_trit_step(vlo[1], vhi[1]) : ptq1_0_trit_last(vlo[1], vhi[1]);
        const uint32_t q2 = (t < 4) ? ptq1_0_trit_step(vlo[2], vhi[2]) : ptq1_0_trit_last(vlo[2], vhi[2]);
        const uint32_t q3 = (t < 4) ? ptq1_0_trit_step(vlo[3], vhi[3]) : ptq1_0_trit_last(vlo[3], vhi[3]);
        sumi = dp4a_us(q0, u.x, sumi);
        sumi = dp4a_us(q1, u.y, sumi);
        sumi = dp4a_us(q2, u.z, sumi);
        sumi = dp4a_us(q3, u.w, sumi);
    }

    uint32_t vlo2[2], vhi2[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs + 16, g);
        vlo2[g] = __byte_perm(packed, 0, 0x4140);
        vhi2[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const int4 u = __ldg(yp + p);
        const uint32_t q0 = ptq1_0_trit_step(vlo2[0], vhi2[0]);
        const uint32_t q1 = ptq1_0_trit_step(vlo2[1], vhi2[1]);
        const uint32_t q2 = ptq1_0_trit_step(vlo2[0], vhi2[0]);
        const uint32_t q3 = ptq1_0_trit_step(vlo2[1], vhi2[1]);
        sumi = dp4a_us(q0, u.x, sumi);
        sumi = dp4a_us(q1, u.y, sumi);
        sumi = dp4a_us(q2, u.z, sumi);
        sumi = dp4a_us(q3, u.w, sumi);
    }

    const int4 u7 = __ldg(yp + 7);
    const uint32_t q0 = ptq1_0_trit_last(vlo2[0], vhi2[0]);
    const uint32_t q1 = ptq1_0_trit_last(vlo2[1], vhi2[1]);
    const uint32_t w6 = ld_cs_u32(bq, 6);
    const float d_w = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
    uint32_t v = __byte_perm(w6, 0, 0x4140);
    const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
    const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
    const uint32_t q2 = __byte_perm(w0, w1, 0x7531);
    const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = v + (v << 1);
    const uint32_t q3 = __byte_perm(w2, w3, 0x7531);
    sumi = dp4a_us(q0, u7.x, sumi);
    sumi = dp4a_us(q1, u7.y, sumi);
    sumi = dp4a_us(q2, u7.z, sumi);
    sumi = dp4a_us(q3, u7.w, sumi);
    return d_w * __fmaf_rn(db.x, (float)sumi, db.y);
}

// Helper: dot 2 rows (gate + up, or 2 adjacent w2 rows) simultaneously against the same Q8_128 block.
// USE_LDG=true uses __ldg (L1-cached, preserves 32B sectors across consecutive kb iterations for small SUBW);
// USE_LDG=false uses ld.global.cs.u32 (streaming hint).
template <bool USE_LDG = false>
__device__ __forceinline__ void ptq1_0_decode_1blk_dot2(
    const block_ptq1_0 * __restrict__ bq_gate,
    const block_ptq1_0 * __restrict__ bq_up,
    const int4 * __restrict__ yp,
    const float2 db,
    float & sum_gate,
    float & sum_up
) {
    auto load_w = [](const void * ptr, int word_idx) -> uint32_t {
        if constexpr (USE_LDG) {
            return __ldg(reinterpret_cast<const uint32_t *>(ptr) + word_idx);
        } else {
            return ld_cs_u32(ptr, word_idx);
        }
    };
    const block_ptq1_0 * bq[2] = {bq_gate, bq_up};
    int sumi[2] = {0, 0};

    uint32_t vlo[2][4], vhi[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = load_w(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int4 u = __ldg(yp + t);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t q0 = (t < 4) ? ptq1_0_trit_step(vlo[i][0], vhi[i][0]) : ptq1_0_trit_last(vlo[i][0], vhi[i][0]);
            const uint32_t q1 = (t < 4) ? ptq1_0_trit_step(vlo[i][1], vhi[i][1]) : ptq1_0_trit_last(vlo[i][1], vhi[i][1]);
            const uint32_t q2 = (t < 4) ? ptq1_0_trit_step(vlo[i][2], vhi[i][2]) : ptq1_0_trit_last(vlo[i][2], vhi[i][2]);
            const uint32_t q3 = (t < 4) ? ptq1_0_trit_step(vlo[i][3], vhi[i][3]) : ptq1_0_trit_last(vlo[i][3], vhi[i][3]);
            sumi[i] = dp4a_us(q0, u.x, sumi[i]);
            sumi[i] = dp4a_us(q1, u.y, sumi[i]);
            sumi[i] = dp4a_us(q2, u.z, sumi[i]);
            sumi[i] = dp4a_us(q3, u.w, sumi[i]);
        }
    }

    uint32_t vlo2[2][2], vhi2[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = load_w(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const int4 u = __ldg(yp + p);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t q0 = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            const uint32_t q1 = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
            const uint32_t q2 = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            const uint32_t q3 = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
            sumi[i] = dp4a_us(q0, u.x, sumi[i]);
            sumi[i] = dp4a_us(q1, u.y, sumi[i]);
            sumi[i] = dp4a_us(q2, u.z, sumi[i]);
            sumi[i] = dp4a_us(q3, u.w, sumi[i]);
        }
    }

    const int4 u7 = __ldg(yp + 7);
    float d_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t q0 = ptq1_0_trit_last(vlo2[i][0], vhi2[i][0]);
        const uint32_t q1 = ptq1_0_trit_last(vlo2[i][1], vhi2[i][1]);
        const uint32_t w6 = load_w(bq[i], 6);
        d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
        uint32_t v = __byte_perm(w6, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        const uint32_t q2 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        const uint32_t q3 = __byte_perm(w2, w3, 0x7531);
        sumi[i] = dp4a_us(q0, u7.x, sumi[i]);
        sumi[i] = dp4a_us(q1, u7.y, sumi[i]);
        sumi[i] = dp4a_us(q2, u7.z, sumi[i]);
        sumi[i] = dp4a_us(q3, u7.w, sumi[i]);
    }
    sum_gate = __fmaf_rn(d_row[0], __fmaf_rn(db.x, (float)sumi[0], db.y), sum_gate);
    sum_up   = __fmaf_rn(d_row[1], __fmaf_rn(db.x, (float)sumi[1], db.y), sum_up);
}

// Zero-spill, compile-time-unrolled N-token (N in {1, 2, 4}) 1-block (2-row) PTQ1_0 dp4a helper.
// Unpacks each 28-byte block_ptq1_0 ONCE and applies dp4a_us across N L1-cached Q8_128 token vectors.
template <int N, bool USE_LDG = false>
__device__ __forceinline__ void ptq1_0_decode_1blk_dot2_n(
    const block_ptq1_0 * __restrict__ bq_gate,
    const block_ptq1_0 * __restrict__ bq_up,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int (&rkb)[N],
    float (&sg)[N],
    float (&su)[N]
) {
    auto load_w = [](const void * ptr, int word_idx) -> uint32_t {
        if constexpr (USE_LDG) {
            return __ldg(reinterpret_cast<const uint32_t *>(ptr) + word_idx);
        } else {
            return ld_cs_u32(ptr, word_idx);
        }
    };
    const block_ptq1_0 * bq[2] = {bq_gate, bq_up};
    int sumi_g[N], sumi_u[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { sumi_g[j] = 0; sumi_u[j] = 0; }

    uint32_t vlo[2][4], vhi[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = load_w(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t qg0 = (t < 4) ? ptq1_0_trit_step(vlo[0][0], vhi[0][0]) : ptq1_0_trit_last(vlo[0][0], vhi[0][0]);
        const uint32_t qg1 = (t < 4) ? ptq1_0_trit_step(vlo[0][1], vhi[0][1]) : ptq1_0_trit_last(vlo[0][1], vhi[0][1]);
        const uint32_t qg2 = (t < 4) ? ptq1_0_trit_step(vlo[0][2], vhi[0][2]) : ptq1_0_trit_last(vlo[0][2], vhi[0][2]);
        const uint32_t qg3 = (t < 4) ? ptq1_0_trit_step(vlo[0][3], vhi[0][3]) : ptq1_0_trit_last(vlo[0][3], vhi[0][3]);
        const uint32_t qu0 = (t < 4) ? ptq1_0_trit_step(vlo[1][0], vhi[1][0]) : ptq1_0_trit_last(vlo[1][0], vhi[1][0]);
        const uint32_t qu1 = (t < 4) ? ptq1_0_trit_step(vlo[1][1], vhi[1][1]) : ptq1_0_trit_last(vlo[1][1], vhi[1][1]);
        const uint32_t qu2 = (t < 4) ? ptq1_0_trit_step(vlo[1][2], vhi[1][2]) : ptq1_0_trit_last(vlo[1][2], vhi[1][2]);
        const uint32_t qu3 = (t < 4) ? ptq1_0_trit_step(vlo[1][3], vhi[1][3]) : ptq1_0_trit_last(vlo[1][3], vhi[1][3]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + t);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }

    uint32_t vlo2[2][2], vhi2[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = load_w(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const uint32_t qg0 = ptq1_0_trit_step(vlo2[0][0], vhi2[0][0]);
        const uint32_t qg1 = ptq1_0_trit_step(vlo2[0][1], vhi2[0][1]);
        const uint32_t qg2 = ptq1_0_trit_step(vlo2[0][0], vhi2[0][0]);
        const uint32_t qg3 = ptq1_0_trit_step(vlo2[0][1], vhi2[0][1]);
        const uint32_t qu0 = ptq1_0_trit_step(vlo2[1][0], vhi2[1][0]);
        const uint32_t qu1 = ptq1_0_trit_step(vlo2[1][1], vhi2[1][1]);
        const uint32_t qu2 = ptq1_0_trit_step(vlo2[1][0], vhi2[1][0]);
        const uint32_t qu3 = ptq1_0_trit_step(vlo2[1][1], vhi2[1][1]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + p);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }

    uint32_t ql0[2], ql1[2], ql2[2], ql3[2];
    float d_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        ql0[i] = ptq1_0_trit_last(vlo2[i][0], vhi2[i][0]);
        ql1[i] = ptq1_0_trit_last(vlo2[i][1], vhi2[i][1]);
        const uint32_t w6 = load_w(bq[i], 6);
        d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
        uint32_t v = __byte_perm(w6, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        ql2[i] = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        ql3[i] = __byte_perm(w2, w3, 0x7531);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int4 u7 = __ldg(q8_base + rkb[j] * 8 + 7);
        const float2 db = __ldg(db_base + rkb[j]);
        sumi_g[j] = dp4a_us(ql0[0], u7.x, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql1[0], u7.y, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql2[0], u7.z, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql3[0], u7.w, sumi_g[j]);
        sumi_u[j] = dp4a_us(ql0[1], u7.x, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql1[1], u7.y, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql2[1], u7.z, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql3[1], u7.w, sumi_u[j]);
        sg[j] = __fmaf_rn(d_row[0], __fmaf_rn(db.x, (float)sumi_g[j], db.y), sg[j]);
        su[j] = __fmaf_rn(d_row[1], __fmaf_rn(db.x, (float)sumi_u[j], db.y), su[j]);
    }
}

template <int N, int SUBW, bool USE_LDG>
__device__ __forceinline__ void moe_ptq1_0_w13_grouped_run_n(
    const block_ptq1_0 * __restrict__ bq_g,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ inter_out,
    const int start,
    const int slane,
    const int row,
    const int bpr_H,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    int rkb[N];
    float sg[N], su[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = sorted_slot_ids[start + j];
        rkb[j] = (s / K_top) * bpr_H + slane;
        sg[j] = 0.0f;
        su[j] = 0.0f;
    }
    const block_ptq1_0 * bqp = bq_g;
#pragma unroll 1
    for (int kb = slane; kb < bpr_H; kb += SUBW) {
        ptq1_0_decode_1blk_dot2_n<N, USE_LDG>(bqp, bqp + bpr_H, q8_base, db_base, rkb, sg, su);
        bqp += SUBW;
#pragma unroll
        for (int j = 0; j < N; ++j) rkb[j] += SUBW;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int off = SUBW >> 1; off > 0; off >>= 1) {
            sg[j] += __shfl_xor_sync(0xFFFFFFFF, sg[j], off, SUBW);
            su[j] += __shfl_xor_sync(0xFFFFFFFF, su[j], off, SUBW);
        }
        if (slane == 0) {
            const int s = sorted_slot_ids[start + j];
            inter_out[(int64_t)s * I + row] = __float2bfloat16(eval_swiglu(sg[j], su[j], gate_cap, up_cap));
        }
    }
}

// Zero-SMEM, zero-spill grouped-expert w13 + softcapped SwiGLU kernel (M = 2..8, MAX_N in {2, 4}).
template <int MAX_N, int BLK, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w13_grouped_bf16_kernel(
    const block_ptq1_0 * __restrict__ w13_bank,     // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,             // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ sorted_slot_ids,   // [T]
    const int32_t * __restrict__ tile_expert,       // [max_tiles]
    const int32_t * __restrict__ tile_start,        // [max_tiles]
    const int32_t * __restrict__ tile_len,          // [max_tiles]
    __nv_bfloat16 * __restrict__ inter_out,         // [T, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= I) return;

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_in);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128);

    if (len == 1) {
        moe_ptq1_0_w13_grouped_run_n<1, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    } else if constexpr (MAX_N == 2) {
        moe_ptq1_0_w13_grouped_run_n<2, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    } else {
        if (len == 2)      moe_ptq1_0_w13_grouped_run_n<2, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else if (len == 3) moe_ptq1_0_w13_grouped_run_n<3, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else               moe_ptq1_0_w13_grouped_run_n<4, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    }
}

template <int N, int GROUPS_PER_CTA, int SUBW, bool USE_LDG>
__device__ __forceinline__ void moe_ptq1_0_w2_grouped_run_n(
    const block_ptq1_0 * __restrict__ bq0_init,
    const block_ptq1_0 * __restrict__ bq1_init,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ down_slot,
    float (&sm_acc0)[GROUPS_PER_CTA][SUBW],
    float (&sm_acc1)[GROUPS_PER_CTA][SUBW],
    const int start,
    const int g_loc,
    const int slane,
    const int row0,
    const int bpr_I,
    const int H
) {
    int rkb[N];
    float s0[N], s1[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = sorted_slot_ids[start + j];
        rkb[j] = s * bpr_I + slane;
        s0[j] = 0.0f;
        s1[j] = 0.0f;
    }
    if (row0 < H) {
        const block_ptq1_0 * bq0 = bq0_init;
        const block_ptq1_0 * bq1 = bq1_init;
#pragma unroll 1
        for (int kb = slane; kb < bpr_I; kb += SUBW) {
            ptq1_0_decode_1blk_dot2_n<N, USE_LDG>(bq0, bq1, q8_base, db_base, rkb, s0, s1);
            bq0 += SUBW;
            bq1 += SUBW;
#pragma unroll
            for (int j = 0; j < N; ++j) rkb[j] += SUBW;
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        sm_acc0[g_loc][slane] = s0[j];
        sm_acc1[g_loc][slane] = s1[j];
        __syncthreads();
        if (threadIdx.x < GROUPS_PER_CTA) {
            const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
            if (r0 < H) {
                float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
                for (int s = 0; s < SUBW; ++s) {
                    t0 += sm_acc0[threadIdx.x][s];
                    t1 += sm_acc1[threadIdx.x][s];
                }
                const int slot = sorted_slot_ids[start + j];
                down_slot[(int64_t)slot * H + r0] = __float2bfloat16(t0);
                if (r0 + 1 < H) down_slot[(int64_t)slot * H + r0 + 1] = __float2bfloat16(t1);
            }
        }
        if (j + 1 < N) __syncthreads();
    }
}

// Zero-spill grouped-expert w2 kernel (M = 2..8, MAX_N in {2, 4}, 2 rows/sub-group via dot2, exact SUBW=3 divisor of bpr_I=9).
template <int MAX_N, int GROUPS_PER_CTA, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_grouped_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,      // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,          // [T, bpr_I] decode Q8_128
    const int32_t * __restrict__ sorted_slot_ids,   // [T]
    const int32_t * __restrict__ tile_expert,       // [max_tiles]
    const int32_t * __restrict__ tile_start,        // [max_tiles]
    const int32_t * __restrict__ tile_len,          // [max_tiles]
    __nv_bfloat16 * __restrict__ down_slot,         // [T, H]
    const int bpr_I,
    const int T,
    const int H
) {
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const block_ptq1_0 * bq0_init = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
    const block_ptq1_0 * bq1_init = (row0 + 1 < H) ? (bq0_init + bpr_I) : bq0_init;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)T * bpr_I * 128);

    if (len == 1) {
        moe_ptq1_0_w2_grouped_run_n<1, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    } else if constexpr (MAX_N == 2) {
        moe_ptq1_0_w2_grouped_run_n<2, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    } else {
        if (len == 2)      moe_ptq1_0_w2_grouped_run_n<2, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
        else if (len == 3) moe_ptq1_0_w2_grouped_run_n<3, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
        else               moe_ptq1_0_w2_grouped_run_n<4, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    }
}

// Pass 1A (high-occupancy split): w13 + softcapped SwiGLU -> BF16 [M*K_top, I]
// Grid: ((I + SUBS - 1) / SUBS, M * K_top), BLK = 64, SUBW in {2, 4, 8}.
template <int BLK, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w13_decode_bf16_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ inter_out,     // [M * K_top, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= I) return;

    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
    const int4 * yp = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
    const float2 * dbp = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;

    float sg = 0.0f, su = 0.0f;
#pragma unroll 1
    for (int kb = slane; kb < bpr_H; kb += SUBW) {
        ptq1_0_decode_1blk_dot2<USE_LDG>(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
        bq_g += SUBW;
        yp += SUBW * 8;
        dbp += SUBW;
    }

#pragma unroll
    for (int off = SUBW >> 1; off > 0; off >>= 1) {
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, off, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, off, SUBW);
    }

    if (slane == 0) {
        inter_out[(int64_t)slot * I + row] = __float2bfloat16(eval_swiglu(sg, su, gate_cap, up_cap));
    }
}

// Pass 1B (fully fused): w13 + softcapped SwiGLU + optional FWHT-128 + Q8_128 quantize
// -> writes q8_inter directly (zero BF16 intermediate, zero extra kernel launch!).
// Grid: (bpr_I, M * K_top), BLK = 256 (64 sub-warps of SUBW=4, 2 output channels/sub-warp).
template <bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(256, 4)
__global__ void moe_ptq1_0_w13_decode_fused_q8_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    const float * __restrict__ signs_down,      // optional [I]
    uint8_t * __restrict__ q8_inter,            // [M * K_top, bpr_I] decode Q8_128
    const int bpr_H,
    const int bpr_I,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    constexpr int SUBW = 4;
    constexpr int SUBS = 256 / SUBW; // 64
    __shared__ float sm_act[QK_PTQ1_0];

    const int kb_out = blockIdx.x;
    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * w_e = w13_bank + (int64_t)e * expert_stride;
    const int4 * yp0 = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
    const float2 * dbp0 = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_r = sub + p * SUBS; // 0..127
        const int row = kb_out * QK_PTQ1_0 + local_r;
        const block_ptq1_0 * bq_g = w_e + (int64_t)(2 * row) * bpr_H + slane;
        const int4 * yp = yp0;
        const float2 * dbp = dbp0;
        float sg = 0.0f, su = 0.0f;
#pragma unroll 1
        for (int kb = slane; kb < bpr_H; kb += SUBW) {
            ptq1_0_decode_1blk_dot2(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
            bq_g += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, 2, SUBW);
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, 1, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, 2, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, 1, SUBW);
        if (slane == 0) {
            sm_act[local_r] = eval_swiglu(sg, su, gate_cap, up_cap);
        }
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        float x0 = sm_act[  0 + lane];
        float x1 = sm_act[ 32 + lane];
        float x2 = sm_act[ 64 + lane];
        float x3 = sm_act[ 96 + lane];
        if constexpr (USE_FWHT && HAS_SIGNS) {
            const float * sgn = signs_down + kb_out * QK_PTQ1_0;
            x0 *= sgn[  0 + lane];
            x1 *= sgn[ 32 + lane];
            x2 *= sgn[ 64 + lane];
            x3 *= sgn[ 96 + lane];
        }
        quantize_store_q8_128_moe_warp<false, USE_FWHT>(
            x0, x1, x2, x3, q8_inter, bpr_I, kb_out, M * K_top, slot, lane
        );
    }
}

// Pass 1C (exact non-power-of-2 divisor, e.g. SUBW=9 for bpr=18 -> 2 exact iters, 0 idle lanes;
// or SUBW=6 -> 3 exact iters): 1 expert per CTA, <=64 regs/thread, 1 SMEM reduction at epilogue.
template <int ROWS_PER_CTA, int SUBW, int MIN_BLKS>
__launch_bounds__(ROWS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w13_decode_div_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ inter_out,     // [M * K_top, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    __shared__ float sm_g[ROWS_PER_CTA][SUBW];
    __shared__ float sm_u[ROWS_PER_CTA][SUBW];

    const int r_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - r_loc * SUBW;
    const int row = blockIdx.x * ROWS_PER_CTA + r_loc;
    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];

    float sg = 0.0f, su = 0.0f;
    if (row < I) {
        const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
        const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
        const int4 * yp = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
        const float2 * dbp = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;
#pragma unroll 1
        for (int kb = slane; kb < bpr_H; kb += SUBW) {
            ptq1_0_decode_1blk_dot2(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
            bq_g += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
    }
    sm_g[r_loc][slane] = sg;
    sm_u[r_loc][slane] = su;
    __syncthreads();

    if (threadIdx.x < ROWS_PER_CTA) {
        const int r = blockIdx.x * ROWS_PER_CTA + threadIdx.x;
        if (r < I) {
            float gtot = 0.0f, utot = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                gtot += sm_g[threadIdx.x][s];
                utot += sm_u[threadIdx.x][s];
            }
            inter_out[(int64_t)slot * I + r] = __float2bfloat16(eval_swiglu(gtot, utot, gate_cap, up_cap));
        }
    }
}

// Pass 2 (1-expert-per-CTA exact divisor, ROWS2=2 rows/sub-group via dot2 -> 2x ILP & 2x fewer q8 loads!):
// All warps in a CTA read the SAME expert e -> 100% coalesced DRAM access. Writes down_slot[M*K_top, H] (L2 hot).
template <int GROUPS_PER_CTA, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_split_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ down_slot,     // [M * K_top, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];

    float s0 = 0.0f, s1 = 0.0f;
    if (row0 < H) {
        const int64_t expert_stride = (int64_t)H * bpr_I;
        const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
        const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
        const int4 * yp = reinterpret_cast<const int4 *>(q8_inter) + ((int64_t)slot * bpr_I + slane) * 8;
        const float2 * dbp = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128) + (int64_t)slot * bpr_I + slane;
#pragma unroll 1
        for (int kb = slane; kb < bpr_I; kb += SUBW) {
            ptq1_0_decode_1blk_dot2<USE_LDG>(bq0, bq1, yp, __ldg(dbp), s0, s1);
            bq0 += SUBW;
            bq1 += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
    }
    if constexpr (SUBW == 1) {
        if (row0 < H) {
            down_slot[(int64_t)slot * H + row0] = __float2bfloat16(s0);
            if (row0 + 1 < H) down_slot[(int64_t)slot * H + row0 + 1] = __float2bfloat16(s1);
        }
        return;
    }
    sm_acc0[g_loc][slane] = s0;
    sm_acc1[g_loc][slane] = s1;
    __syncthreads();

    if (threadIdx.x < GROUPS_PER_CTA) {
        const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
        if (r0 < H) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                t0 += sm_acc0[threadIdx.x][s];
                t1 += sm_acc1[threadIdx.x][s];
            }
            down_slot[(int64_t)slot * H + r0] = __float2bfloat16(t0);
            if (r0 + 1 < H) down_slot[(int64_t)slot * H + r0 + 1] = __float2bfloat16(t1);
        }
    }
}

// Zero-SMEM SUBW=1 w2 decode (1 thread = 2 rows via dot2, 9 exact iters on bpr=9, 0 shuffles, 0 barriers!)
template <int BLK, int MIN_BLKS, bool USE_LDG>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_split_subw1_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ down_slot,     // [M * K_top, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    const int row0 = (blockIdx.x * BLK + threadIdx.x) * 2;
    if (row0 >= H) return;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];
    const int64_t expert_stride = (int64_t)H * bpr_I;
    const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I;
    const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
    const int4 * yp = reinterpret_cast<const int4 *>(q8_inter) + (int64_t)slot * bpr_I * 8;
    const float2 * dbp = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128) + (int64_t)slot * bpr_I;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
    for (int kb = 0; kb < bpr_I; ++kb) {
        ptq1_0_decode_1blk_dot2<USE_LDG>(bq0, bq1, yp, __ldg(dbp), s0, s1);
        bq0 += 1;
        bq1 += 1;
        yp += 8;
        dbp += 1;
    }
    down_slot[(int64_t)slot * H + row0] = __float2bfloat16(s0);
    if (row0 + 1 < H) down_slot[(int64_t)slot * H + row0 + 1] = __float2bfloat16(s1);
}

// Pass 2 (fused K_top loop inside 1-expert-at-a-time CTA, 2 rows/sub-group via dot2, zero intermediate write!):
template <int GROUPS_PER_CTA, int SUBW, int MIN_BLKS>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_seqk_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M, K_top]
    const float * __restrict__ topk_weights,    // [M, K_top]
    __nv_bfloat16 * __restrict__ out,           // [M, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int m = blockIdx.y;

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const int4 * y_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128);

    float wsum0 = 0.0f, wsum1 = 0.0f;
    if (row0 < H) {
        for (int k = 0; k < K_top; ++k) {
            const int slot = m * K_top + k;
            const int e = topk_ids[slot];
            const float wt = topk_weights[slot];
            const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
            const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
            const int4 * yp = y_base + ((int64_t)slot * bpr_I + slane) * 8;
            const float2 * dbp = db_base + (int64_t)slot * bpr_I + slane;
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll 1
            for (int kb = slane; kb < bpr_I; kb += SUBW) {
                ptq1_0_decode_1blk_dot2(bq0, bq1, yp, __ldg(dbp), p0, p1);
                bq0 += SUBW;
                bq1 += SUBW;
                yp += SUBW * 8;
                dbp += SUBW;
            }
            wsum0 = __fmaf_rn(wt, p0, wsum0);
            wsum1 = __fmaf_rn(wt, p1, wsum1);
        }
    }
    sm_acc0[g_loc][slane] = wsum0;
    sm_acc1[g_loc][slane] = wsum1;
    __syncthreads();

    if (threadIdx.x < GROUPS_PER_CTA) {
        const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
        if (r0 < H) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                t0 += sm_acc0[threadIdx.x][s];
                t1 += sm_acc1[threadIdx.x][s];
            }
            out[(int64_t)m * H + r0] = __float2bfloat16(t0);
            if (r0 + 1 < H) out[(int64_t)m * H + r0 + 1] = __float2bfloat16(t1);
        }
    }
}

// Pass 2 (legacy mixed-k reduce kernel kept for comparison)
template <int ROWS_PER_CTA, int K_PAR, int SUBW, int MIN_BLKS>
__launch_bounds__(ROWS_PER_CTA * K_PAR * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_reduce_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M, K_top]
    const float * __restrict__ topk_weights,    // [M, K_top]
    __nv_bfloat16 * __restrict__ out,           // [M, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc[ROWS_PER_CTA][K_PAR];

    const int slane = threadIdx.x & (SUBW - 1);
    const int sub_id = threadIdx.x / SUBW;
    const int k_tid = sub_id % K_PAR;
    const int r_loc = sub_id / K_PAR;
    const int row = blockIdx.x * ROWS_PER_CTA + r_loc;
    const int m = blockIdx.y;

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const int4 * y_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128);

    float row_partial = 0.0f;
    if (row < H) {
        for (int k = k_tid; k < K_top; k += K_PAR) {
            const int slot = m * K_top + k;
            const int e = topk_ids[slot];
            const float wt = topk_weights[slot];
            const block_ptq1_0 * bq = w2_bank + (int64_t)e * expert_stride + (int64_t)row * bpr_I + slane;
            const int4 * yp = y_base + ((int64_t)slot * bpr_I + slane) * 8;
            const float2 * dbp = db_base + (int64_t)slot * bpr_I + slane;

            float sum = 0.0f;
#pragma unroll 1
            for (int kb = slane; kb < bpr_I; kb += SUBW) {
                sum += ptq1_0_decode_1blk_dot(bq, yp, __ldg(dbp));
                bq += SUBW;
                yp += SUBW * 8;
                dbp += SUBW;
            }
#pragma unroll
            for (int off = SUBW >> 1; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, off, SUBW);
            }
            if (slane == 0) {
                row_partial = __fmaf_rn(wt, sum, row_partial);
            }
        }
    }
    if (slane == 0) {
        sm_acc[r_loc][k_tid] = row_partial;
    }
    __syncthreads();

    if (threadIdx.x < ROWS_PER_CTA) {
        const int r = blockIdx.x * ROWS_PER_CTA + threadIdx.x;
        if (r < H) {
            float total = 0.0f;
#pragma unroll
            for (int k = 0; k < K_PAR; ++k) {
                total += sm_acc[threadIdx.x][k];
            }
            out[(int64_t)m * H + r] = __float2bfloat16(total);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Prefill Grouped-MoE INT8 Tensor Core PTQ1_0 Kernels (M > 8, ANY bpr!)
// ---------------------------------------------------------------------------
// Single-CTA GPU routing sort + tile-table builder (CUDA-graph-safe, E <= 256).
__launch_bounds__(256, 1)
__global__ void moe_build_tile_table_kernel(
    const int32_t * __restrict__ topk_ids, // [T]
    int32_t * __restrict__ sorted_slot_ids, // [T]
    int32_t * __restrict__ tile_expert,     // [max_tiles]
    int32_t * __restrict__ tile_start,      // [max_tiles]
    int32_t * __restrict__ tile_len,        // [max_tiles]
    const int T,
    const int E,
    const int BM,
    const int max_tiles
) {
    __shared__ int32_t sm_counts[256];
    __shared__ int32_t sm_offsets[257];
    __shared__ int32_t sm_tile_offsets[257];
    __shared__ int32_t sm_write_ptr[256];

    const int th = threadIdx.x;
    if (th < E) sm_counts[th] = 0;
    __syncthreads();

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (th == 0) {
        int off = 0;
        int toff = 0;
        for (int e = 0; e < E; ++e) {
            const int c = sm_counts[e];
            sm_offsets[e] = off;
            sm_write_ptr[e] = off;
            sm_tile_offsets[e] = toff;
            off += c;
            toff += (c + BM - 1) / BM;
        }
        sm_offsets[E] = off;
        sm_tile_offsets[E] = toff;
    }
    __syncthreads();

    const int num_tiles = sm_tile_offsets[E];
    if (th < E) {
        const int c = sm_counts[th];
        const int nt = (c + BM - 1) / BM;
        const int t0 = sm_tile_offsets[th];
        const int s0 = sm_offsets[th];
        for (int ti = 0; ti < nt; ++ti) {
            const int len = min(BM, c - ti * BM);
            tile_expert[t0 + ti] = th;
            tile_start[t0 + ti] = s0 + ti * BM;
            tile_len[t0 + ti] = len;
        }
    }
    for (int t = num_tiles + th; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_len[t] = 0;
    }

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        const int pos = atomicAdd(&sm_write_ptr[e], 1);
        sorted_slot_ids[pos] = t;
    }
}

// 1-block (128 K-elements) SM87 INT8 Tensor Core helper for NT n-tiles (NT=2 for BM=16, NT=4 for BM=32).
// Works for ANY bpr (no bpr % 4 == 0 restriction!).
template <int NT>
__device__ __forceinline__ void ptq1_0_tc128_do_1blk_nt(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int gid,
    const int tid,
    const int col_base,
    float (&acc)[NT][4]
) {
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    uint4 b03[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b03[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 0];
    }

    // Sub-block 0 (planes 0, 1)
    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
        }
    }
    // Sub-block 1 (planes 2, 3)
    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
        }
    }

    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b47[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 1];
    }

    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    // Sub-block 2 (planes 4, 5)
    {
        const uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        const uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        const uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        const uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        const uint32_t a3 = (tid < 2) ? sh_s0 : s1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    // Sub-block 3 (planes 6, 7 + qh + scales)
    {
        const uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        const uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        const uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        const uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        const uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        const uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        const uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        const uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        const uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        const uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        const uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        const uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        const uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        const uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db_c0 = sm_db[col_base + nt * 8 + 2 * tid + 0];
            const float2 db_c1 = sm_db[col_base + nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c0.x, (float)c[nt][0], db_c0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c1.x, (float)c[nt][1], db_c1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c0.x, (float)c[nt][2], db_c0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c1.x, (float)c[nt][3], db_c1.y), acc[nt][3]);
        }
    }
}

// Grouped-MoE SM87 INT8 Tensor Core PTQ1_0 kernel (4 warps = 128 threads, BN=64 raw rows, BM=16 or 32).
// Keeping 1 col-warp per CTA (NT=2 for BM=16, NT=4 for BM=32) decodes each PTQ1_0 weight block ONCE across
// all BM tokens, halving INT32 trit-unpack work at BM=32.
// - HAS_GATE=true  (Pass 1): gathers from q8_in_tc[kb, slot/K_top], applies softcapped SwiGLU,
//                            writes coalesced inter_sorted[sorted_pos, r].
// - HAS_GATE=false (Pass 2): loads contiguous q8_inter_tc[kb, sorted_pos],
//                            scatters to down_slot[slot_id, h].
// Grid: (max_tiles, (raw_N + 63) / 64). Uses 4-byte cp.async.ca on weights -> ANY bpr supported!
template <int BM, bool HAS_GATE>
__launch_bounds__(128, (BM == 32) ? 3 : 6)
__global__ void moe_ptq1_0_tc128_gemm_kernel(
    const block_ptq1_0 * __restrict__ w_bank, // [E, raw_N, bpr]
    const uint8_t * __restrict__ q8_tc,       // [bpr, num_y_rows, 128] + float2[bpr, num_y_rows]
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int num_y_rows,
    const int K_top,
    const int N, // I when HAS_GATE, H when !HAS_GATE
    const float gate_cap,
    const float up_cap
) {
    constexpr int NT = BM / 8;
    const int tile_idx = blockIdx.x;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = blockIdx.y * 64;
    if (raw_row0 >= raw_N) return;

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    // 8.25 KiB (BM=16) or 13.0 KiB (BM=32) static SMEM -> 0 bank conflicts on sm_w (stride 7) & sm_b (stride 9).
    __shared__ __align__(16) uint32_t sm_w[2][64][7];
    __shared__ __align__(16) uint4    sm_b[2][BM][9];
    __shared__ __align__(16) float2   sm_db[2][BM];
    __shared__ int32_t sm_slots[BM];
    __shared__ int32_t sm_yrow[BM];

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm_slots[th] = slot;
        sm_yrow[th] = (th < len) ? (HAS_GATE ? (slot / K_top) : (start + th)) : 0;
    }
    __syncthreads();

    const block_ptq1_0 * vx_e = w_bank + (int64_t)e * raw_N * bpr;
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    int wr[4], wu[4];
    const uint32_t * wgp[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = th + k * 128;
        if (idx < 448) {
            const int r = idx / 7;
            const int u = idx - r * 7;
            const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
            wr[k] = r;
            wu[k] = u;
            wgp[k] = reinterpret_cast<const uint32_t *>(vx_e + (int64_t)gr * bpr) + u;
        } else {
            wr[k] = 0; wu[k] = 0; wgp[k] = nullptr;
        }
    }

    const int b_row0 = th >> 3;
    const int b_col = th & 7;
    const int yr0 = sm_yrow[b_row0];
    const int yr1 = (BM == 32) ? sm_yrow[b_row0 + 16] : 0;
    const int yr_db = (th < BM) ? sm_yrow[th] : 0;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (wgp[k] != nullptr) cp_async_ca_4(&sm_w[0][wr[k]][wu[k]], wgp[k]);
    }
    cp_async_cg_16(&sm_b[0][b_row0][b_col], y_tc_base + (int64_t)yr0 * 8 + b_col);
    if constexpr (BM == 32) {
        cp_async_cg_16(&sm_b[0][b_row0 + 16][b_col], y_tc_base + (int64_t)yr1 * 8 + b_col);
    }
    cp_async_commit();
    if (th < BM) {
        sm_db[0][th] = __ldg(y_db_base + yr_db);
    }
    cp_async_wait<0>();
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row_lo = warp * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

#pragma unroll 1
    for (int kb = 0; kb < bpr; ++kb) {
        const int st = kb & 1;
        const int nst = st ^ 1;
        if (kb + 1 < bpr) {
            const int kb_u32 = (kb + 1) * 7;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (wgp[k] != nullptr) cp_async_ca_4(&sm_w[nst][wr[k]][wu[k]], wgp[k] + kb_u32);
            }
            const uint4 * y_next = y_tc_base + (int64_t)(kb + 1) * num_y_rows * 8;
            cp_async_cg_16(&sm_b[nst][b_row0][b_col], y_next + (int64_t)yr0 * 8 + b_col);
            if constexpr (BM == 32) {
                cp_async_cg_16(&sm_b[nst][b_row0 + 16][b_col], y_next + (int64_t)yr1 * 8 + b_col);
            }
            cp_async_commit();
            if (th < BM) {
                sm_db[nst][th] = __ldg(y_db_base + (int64_t)(kb + 1) * num_y_rows + yr_db);
            }
        }

        ptq1_0_tc128_do_1blk_nt<NT>(
            sm_w[st][w_row_lo], sm_w[st][w_row_hi], sm_b[st], sm_db[st], gid, tid, 0, acc
        );

        if (kb + 1 < bpr) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (HAS_GATE) {
        const int out_lo = (raw_row0 + w_row_lo) >> 1;
        const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float u0 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][0], 4);
            const float u1 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][1], 4);
            const float u2 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][2], 4);
            const float u3 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][3], 4);
            if ((gid & 1) == 0) {
                const int col0 = nt * 8 + 2 * tid;
                const int col1 = col0 + 1;
                if (col0 < len && out_lo < N)
                    dst[(int64_t)(start + col0) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][0], u0, gate_cap, up_cap));
                if (col1 < len && out_lo < N)
                    dst[(int64_t)(start + col1) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][1], u1, gate_cap, up_cap));
                if (col0 < len && out_hi < N)
                    dst[(int64_t)(start + col0) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][2], u2, gate_cap, up_cap));
                if (col1 < len && out_hi < N)
                    dst[(int64_t)(start + col1) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][3], u3, gate_cap, up_cap));
            }
        }
    } else {
        const int out_lo = raw_row0 + w_row_lo;
        const int out_hi = raw_row0 + w_row_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
            const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
            if (slot0 >= 0 && out_lo < N) dst[(int64_t)slot0 * N + out_lo] = __float2bfloat16(acc[nt][0]);
            if (slot1 >= 0 && out_lo < N) dst[(int64_t)slot1 * N + out_lo] = __float2bfloat16(acc[nt][1]);
            if (slot0 >= 0 && out_hi < N) dst[(int64_t)slot0 * N + out_hi] = __float2bfloat16(acc[nt][2]);
            if (slot1 >= 0 && out_hi < N) dst[(int64_t)slot1 * N + out_hi] = __float2bfloat16(acc[nt][3]);
        }
    }
}

// Deterministic FP32 weighted Top-K reduction for prefill:
//   out[m, h] = sum_{k=0..K_top-1} topk_weights[m, k] * down_slot[m * K_top + k, h]
__launch_bounds__(256, 4)
__global__ void moe_weighted_reduce_bf16_kernel(
    const __nv_bfloat16 * __restrict__ down_slot, // [M, K_top, H]
    const float * __restrict__ topk_weights,      // [M, K_top]
    __nv_bfloat16 * __restrict__ out,             // [M, H]
    const int M,
    const int K_top,
    const int H
) {
    const int h = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return;

    float acc = 0.0f;
    const __nv_bfloat16 * base = down_slot + (int64_t)m * K_top * H + h;
    const float * wptr = topk_weights + (int64_t)m * K_top;
#pragma unroll 8
    for (int k = 0; k < K_top; ++k) {
        acc = __fmaf_rn(wptr[k], __bfloat162float(base[(int64_t)k * H]), acc);
    }
    out[(int64_t)m * H + h] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// Host dispatch helpers
// ---------------------------------------------------------------------------
void launch_quantize_q8_128_moe(
    const __nv_bfloat16 * x,
    const float * signs,
    uint8_t * vy,
    int bpr,
    int num_rows,
    bool tc_layout,
    bool use_fwht,
    cudaStream_t stream
) {
    dim3 grid((unsigned)((bpr + 3) / 4), (unsigned)num_rows);
    const bool has_signs = (signs != nullptr);
    if (tc_layout) {
        if (!use_fwht) {
            quantize_q8_128_moe_kernel<true, false, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows);
        } else if (has_signs) {
            quantize_q8_128_moe_kernel<true, true, true><<<grid, 128, 0, stream>>>(x, signs, vy, bpr, num_rows);
        } else {
            quantize_q8_128_moe_kernel<true, true, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows);
        }
    } else {
        if (!use_fwht) {
            quantize_q8_128_moe_kernel<false, false, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows);
        } else if (has_signs) {
            quantize_q8_128_moe_kernel<false, true, true><<<grid, 128, 0, stream>>>(x, signs, vy, bpr, num_rows);
        } else {
            quantize_q8_128_moe_kernel<false, true, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// PyTorch Extension Entrypoints
// ---------------------------------------------------------------------------
void fwht_128_bf16(
    torch::Tensor src,
    c10::optional<torch::Tensor> signs_opt,
    bool inverse,
    torch::Tensor dst
) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 && dst.is_contiguous());
    const int64_t K = src.size(-1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0 && src.numel() == dst.numel());
    const int bpr = (int)(K / QK_PTQ1_0);
    const int64_t n_rows = src.numel() / K;
    const float * signs = nullptr;
    if (signs_opt.has_value() && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->is_cuda() && signs_opt->dtype() == torch::kFloat32 && signs_opt->numel() == K);
        signs = signs_opt->contiguous().data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t total_blks = n_rows * bpr;
    const int grid = (int)((total_blks + 3) / 4);
    const auto * sptr = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    auto * dptr = reinterpret_cast<__nv_bfloat16 *>(dst.data_ptr());
    if (signs) {
        if (inverse) fwht_128_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(sptr, dptr, signs, n_rows, bpr);
        else         fwht_128_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(sptr, dptr, signs, n_rows, bpr);
    } else {
        fwht_128_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(sptr, dptr, nullptr, n_rows, bpr);
    }
}

void pack_ptq1_0_from_trits(torch::Tensor trits, torch::Tensor scales, torch::Tensor out_ptq1) {
    TORCH_CHECK(trits.is_cuda() && trits.dtype() == torch::kInt8 && trits.is_contiguous());
    TORCH_CHECK(scales.is_cuda() && scales.dtype() == torch::kFloat16 && scales.is_contiguous());
    TORCH_CHECK(out_ptq1.is_cuda() && out_ptq1.dtype() == torch::kUInt8 && out_ptq1.is_contiguous());
    TORCH_CHECK(trits.numel() % QK_PTQ1_0 == 0);
    const int64_t nb = trits.numel() / QK_PTQ1_0;
    TORCH_CHECK(scales.numel() == nb && out_ptq1.numel() == nb * 28);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 3) / 4);
    pack_ptq1_0_from_trits_kernel<<<grid, 128, 0, stream>>>(
        trits.data_ptr<int8_t>(),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<block_ptq1_0 *>(out_ptq1.data_ptr()),
        nb
    );
}

void quantize_pack_ptq1_0_bf16(
    torch::Tensor w_bf16,
    bool use_fwht128,
    c10::optional<torch::Tensor> signs_opt,
    torch::Tensor out_ptq1
) {
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.dtype() == torch::kBFloat16 && w_bf16.is_contiguous());
    TORCH_CHECK(out_ptq1.is_cuda() && out_ptq1.dtype() == torch::kUInt8 && out_ptq1.is_contiguous());
    const int64_t K = w_bf16.size(-1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    const int bpr = (int)(K / QK_PTQ1_0);
    const int64_t n_rows = w_bf16.numel() / K;
    const int64_t nb = n_rows * bpr;
    TORCH_CHECK(out_ptq1.numel() == nb * 28);
    const float * signs = nullptr;
    if (use_fwht128 && signs_opt.has_value() && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->is_cuda() && signs_opt->dtype() == torch::kFloat32 && signs_opt->numel() == K);
        signs = signs_opt->contiguous().data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 3) / 4);
    const auto * sptr = reinterpret_cast<const __nv_bfloat16 *>(w_bf16.data_ptr());
    auto * optr = reinterpret_cast<block_ptq1_0 *>(out_ptq1.data_ptr());
    if (!use_fwht128) {
        quantize_pack_ptq1_0_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(sptr, nullptr, optr, n_rows, bpr);
    } else if (signs) {
        quantize_pack_ptq1_0_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(sptr, signs, optr, n_rows, bpr);
    } else {
        quantize_pack_ptq1_0_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(sptr, nullptr, optr, n_rows, bpr);
    }
}

void dequantize_ptq1_0_bf16(torch::Tensor w_ptq1, torch::Tensor out_bf16) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    TORCH_CHECK(out_bf16.is_cuda() && out_bf16.dtype() == torch::kBFloat16 && out_bf16.is_contiguous());
    TORCH_CHECK(w_ptq1.numel() % 28 == 0);
    const int64_t nb = w_ptq1.numel() / 28;
    TORCH_CHECK(out_bf16.numel() == nb * QK_PTQ1_0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 31) / 32);
    dequantize_ptq1_0_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_bf16.data_ptr()),
        nb
    );
}

void moe_ptq1_0_decode_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t w13_mode,   // 0=subw4, 1=subw8, 2=fused_q8, 3=subw6(BLK=96), 4=subw9(BLK=288)
    int64_t w2_mode,    // 4=mixed4, 8=mixed8, 3=split_subw3, 9=split_subw9, 10=seqk_subw9, 11=seqk_subw3
    torch::Tensor q8_in,
    torch::Tensor inter_bf16,
    torch::Tensor q8_inter,
    torch::Tensor down_slot,
    torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    TORCH_CHECK(w13_bank.size(2) == bpr_H * 28);
    TORCH_CHECK(w2_bank.size(0) == E && w2_bank.size(1) == H && w2_bank.size(2) == bpr_I * 28);

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    uint8_t * q8_in_ptr = q8_in.data_ptr<uint8_t>();
    uint8_t * q8_inter_ptr = q8_inter.data_ptr<uint8_t>();
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    // 1. Quantize x[M, H] (+ optional warp FWHT-128) -> decode Q8_128.
    launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, false, use_fwht128, stream);

    // 2. Pass 1: w13 + softcapped SwiGLU (+ optional fused FWHT-128 + Q8_128).
    if (w13_mode == 2) {
        dim3 grid((unsigned)bpr_I, (unsigned)(M * K_top));
        if (!use_fwht128) {
            moe_ptq1_0_w13_decode_fused_q8_kernel<false, false><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, nullptr, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        } else if (signs_down) {
            moe_ptq1_0_w13_decode_fused_q8_kernel<true, true><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, signs_down, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        } else {
            moe_ptq1_0_w13_decode_fused_q8_kernel<true, false><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, nullptr, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        }
    } else {
        auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_bf16.data_ptr());
        if (w13_mode == 6) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 2, 16, true><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 5) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 2, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 7) {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, true><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 4) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 3) {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_div_kernel<16, 6, 10><<<grid, 96, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 1) {
            dim3 grid((unsigned)((I + 7) / 8), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 8, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        }
        launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, M * K_top, false, use_fwht128, stream);
    }

    // 3. Pass 2: w2 + deterministic Top-K weighted reduction -> out[M, H].
    if (w2_mode == 1 || w2_mode == 2) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 127) / 128), (unsigned)(M * K_top));
        if (w2_mode == 1) {
            moe_ptq1_0_w2_decode_split_subw1_kernel<64, 16, true><<<grid, 64, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
            );
        } else {
            moe_ptq1_0_w2_decode_split_subw1_kernel<64, 16, false><<<grid, 64, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
            );
        }
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 13) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, true><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 9) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 3) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 10) {
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)M);
        moe_ptq1_0_w2_decode_seqk_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else if (w2_mode == 11) {
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)M);
        moe_ptq1_0_w2_decode_seqk_div_kernel<32, 3, 10><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else if (w2_mode == 8) {
        constexpr int ROWS = 2, KPAR = 8, SUBW = 8; // 128 threads
        dim3 grid((unsigned)((H + ROWS - 1) / ROWS), (unsigned)M);
        moe_ptq1_0_w2_decode_reduce_kernel<ROWS, KPAR, SUBW, 8><<<grid, ROWS * KPAR * SUBW, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else {
        constexpr int ROWS = 4, KPAR = 8, SUBW = 4; // 128 threads
        dim3 grid((unsigned)((H + ROWS - 1) / ROWS), (unsigned)M);
        moe_ptq1_0_w2_decode_reduce_kernel<ROWS, KPAR, SUBW, 8><<<grid, ROWS * KPAR * SUBW, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    }
}

void moe_ptq1_0_prefill_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t bm, // 16 or 32
    torch::Tensor sorted_slot_ids,
    torch::Tensor tile_expert,
    torch::Tensor tile_start,
    torch::Tensor tile_len,
    torch::Tensor q8_in_tc,
    torch::Tensor inter_sorted,
    torch::Tensor q8_inter_tc,
    torch::Tensor down_slot,
    torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    TORCH_CHECK(bm == 16 || bm == 32, "moe_ptq1_0_prefill_bf16 supports bm in {16, 32}");

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(E <= 256 && H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;
    const int max_tiles = (int)tile_expert.size(0);
    const int req_tiles = std::min(T, (T + E * ((int)bm - 1)) / (int)bm);
    TORCH_CHECK(max_tiles >= req_tiles, "tile table too small");

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    int32_t * s_slots = sorted_slot_ids.data_ptr<int32_t>();
    int32_t * t_exp = tile_expert.data_ptr<int32_t>();
    int32_t * t_start = tile_start.data_ptr<int32_t>();
    int32_t * t_len = tile_len.data_ptr<int32_t>();
    uint8_t * q8_in_ptr = q8_in_tc.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter_tc.data_ptr<uint8_t>();
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    // 1. Build routing tile table (1 CTA, graph-safe).
    moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
        ids_ptr, s_slots, t_exp, t_start, t_len, T, E, (int)bm, max_tiles
    );

    // 2. Quantize x[M, H] (+ optional warp FWHT-128) -> TC-packed Q8_128.
    launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, true, use_fwht128, stream);

    // 3. Pass 1: Grouped-MoE w13 + softcapped SwiGLU -> inter_sorted[T, I].
    dim3 grid1((unsigned)max_tiles, (unsigned)((2 * I + 63) / 64));
    if (bm == 16) {
        moe_ptq1_0_tc128_gemm_kernel<16, true><<<grid1, 128, 0, stream>>>(
            w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
            bpr_H, M, K_top, I, gcap, ucap
        );
    } else {
        moe_ptq1_0_tc128_gemm_kernel<32, true><<<grid1, 128, 0, stream>>>(
            w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
            bpr_H, M, K_top, I, gcap, ucap
        );
    }

    // 4. Quantize inter_sorted[T, I] (+ optional warp FWHT-128) -> TC-packed Q8_128.
    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, true, use_fwht128, stream);

    // 5. Pass 2: Grouped-MoE w2 -> down_slot[T, H].
    dim3 grid2((unsigned)max_tiles, (unsigned)((H + 63) / 64));
    if (bm == 16) {
        moe_ptq1_0_tc128_gemm_kernel<16, false><<<grid2, 128, 0, stream>>>(
            w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
            bpr_I, T, K_top, H, gcap, ucap
        );
    } else {
        moe_ptq1_0_tc128_gemm_kernel<32, false><<<grid2, 128, 0, stream>>>(
            w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
            bpr_I, T, K_top, H, gcap, ucap
        );
    }

    // 6. Deterministic weighted Top-K reduction -> out[M, H].
    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, wts_ptr, out_ptr, M, K_top, H
    );
}

void moe_ptq1_0_grouped_decode_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t chunk_mode, // 0 = 5.25 KiB SMEM (chunk=6/3), 1 = 15.75 KiB SMEM (chunk=18/9 full-row)
    torch::Tensor sorted_slot_ids,
    torch::Tensor tile_expert,
    torch::Tensor tile_start,
    torch::Tensor tile_len,
    torch::Tensor q8_in,
    torch::Tensor inter_bf16,
    torch::Tensor q8_inter,
    torch::Tensor down_slot,
    torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(M >= 1 && M <= 8 && E <= 256 && H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    uint8_t * q8_in_ptr = q8_in.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_bf16.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter.data_ptr<uint8_t>();
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    const int max_len = (M <= 1) ? 1 : ((M <= 2) ? 2 : 4);
    int max_tiles = T;
    int32_t * s_slots = nullptr;
    int32_t * t_exp = nullptr;
    int32_t * t_start = nullptr;
    int32_t * t_len = nullptr;
    if (M > 1) {
        max_tiles = (int)tile_expert.size(0);
        TORCH_CHECK(max_tiles >= T, "grouped decode tile table needs >= M*K_top entries");
        s_slots = sorted_slot_ids.data_ptr<int32_t>();
        t_exp = tile_expert.data_ptr<int32_t>();
        t_start = tile_start.data_ptr<int32_t>();
        t_len = tile_len.data_ptr<int32_t>();
        moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots, t_exp, t_start, t_len, T, E, max_len, max_tiles
        );
    }

    // 1. Quantize x[M, H] (+ optional FWHT-128) -> decode Q8_128.
    launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, false, use_fwht128, stream);

    // 2. Pass 1: Zero-SMEM, zero-spill grouped w13 + softcapped SwiGLU -> inter_bf16[T, I].
    dim3 grid1((unsigned)((I + 15) / 16), (unsigned)max_tiles);
    if (M == 1) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    } else if (max_len == 2) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_grouped_bf16_kernel<2, 64, 4, 12, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_grouped_bf16_kernel<2, 64, 4, 12, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    } else {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_grouped_bf16_kernel<4, 64, 4, 8, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_grouped_bf16_kernel<4, 64, 4, 8, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    }

    // 3. Quantize inter_bf16[T, I] (+ optional FWHT-128) -> decode Q8_128.
    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, false, use_fwht128, stream);

    // 4. Pass 2: Zero-spill grouped w2 -> down_slot[T, H].
    dim3 grid2((unsigned)((H + 63) / 64), (unsigned)max_tiles);
    if (M == 1) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H);
        } else {
            moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H);
        }
    } else if (max_len == 2) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_grouped_div_kernel<2, 32, 3, 8, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        } else {
            moe_ptq1_0_w2_grouped_div_kernel<2, 32, 3, 8, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        }
    } else {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_grouped_div_kernel<4, 32, 3, 6, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        } else {
            moe_ptq1_0_w2_grouped_div_kernel<4, 32, 3, 6, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        }
    }

    // 5. Deterministic weighted Top-K reduction -> out[M, H].
    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, wts_ptr, out_ptr, M, K_top, H
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht_128_bf16", &fwht_128_bf16, "Warp-level orthogonal FWHT-128 on BF16");
    m.def("pack_ptq1_0_from_trits", &pack_ptq1_0_from_trits, "Pack exact int8 trits + fp16 scales to block_ptq1_0");
    m.def("quantize_pack_ptq1_0_bf16", &quantize_pack_ptq1_0_bf16, "Quantize BF16 (+ optional FWHT-128) to block_ptq1_0");
    m.def("dequantize_ptq1_0_bf16", &dequantize_ptq1_0_bf16, "Dequantize block_ptq1_0 to BF16");
    m.def("moe_ptq1_0_decode_bf16", &moe_ptq1_0_decode_bf16, "SM87 packed PTQ1_0 Top-K MoE decode");
    m.def("moe_ptq1_0_grouped_decode_bf16", &moe_ptq1_0_grouped_decode_bf16, "SM87 coalesced grouped-expert PTQ1_0 Top-K MoE decode/verify (M=1..8)");
    m.def("moe_ptq1_0_prefill_bf16", &moe_ptq1_0_prefill_bf16, "SM87 packed PTQ1_0 Top-K MoE grouped TC prefill");
}
