// SPDX-License-Identifier: MIT
// Harvested and adapted from PrismML-Eng/llama.cpp (ggml-cuda):
//   - fwht.cu (Fast Walsh-Hadamard Transform, block_size=1024)
//   - quantize.cu (GGML_CUDA_Q8_1_PT planar-transposed Q8_1 activation quantizer)
//   - mmvq-ptq1_0.cuh (ptq1_0_pt_block_dot + mul_mat_vec_ptq1_0_pt)
//   - convert.cu (dequantize_block_ptq1_0)

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int QK_PTQ1_0 = 128;
constexpr int QK8_1 = 32;
constexpr int WARP_SIZE = 32;

struct block_ptq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    __half d;
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 must be 28 bytes");

__device__ __forceinline__ int dp4a_us(const uint32_t a, const int b, int c) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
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

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ int int4_at(const int4 & v, const int k) {
    switch (k & 3) {
        case 0:  return v.x;
        case 1:  return v.y;
        case 2:  return v.z;
        default: return v.w;
    }
}

__device__ __forceinline__ uint32_t load_u32_aligned(const void * ptr, int word_idx) {
    return __ldg(reinterpret_cast<const uint32_t *>(ptr) + word_idx);
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void * ptr, int word_idx) {
    uint32_t v;
    const uint32_t * p = reinterpret_cast<const uint32_t *>(ptr) + word_idx;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    // Use shift-add instead of IMAD (2x throughput on Ampere SM87 INT32 pipe).
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ uint32_t ptq1_0_trit_last(const uint32_t vlo, const uint32_t vhi) {
    // Final trit step of a 5-trit byte: skip dead remainder masking.
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    return __byte_perm(wlo, whi, 0x7531);
}

// Warp-packed 32-bit store of 32 int8 quantized values into v6 odd-padded planes (4x fewer STGs).
__device__ __forceinline__ void store_q8_subblock_warp(
    uint32_t * __restrict__ y_planes32,
    const int64_t nblk128,
    const int64_t kb,
    const int cpad,
    const int64_t row,
    const int s,
    const int lane,
    const int8_t q
) {
    const uint32_t b0 = (uint32_t)(uint8_t)q;
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFF, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFF, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFF, b0, 3);
    if ((lane & 3) == 0) {
        const uint32_t pack = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int plane = (s << 1) + (lane >> 4);
        y_planes32[((plane * nblk128 + kb) * cpad + row) * 4 + ((lane & 15) >> 2)] = pack;
    }
}

// Unified Q8_128 activation quantizer (1 FP32 scale + bias per 128-element PTQ1_0 block):
// - M >= 3 && (nblk128 & 3) == 0: TC-packed [bpr][cpad][4_tid][2_u4] (2x LDG.128 per block, 0 pointer math)
// - M <= 2 || (nblk128 & 3) != 0: plane-major [8][bpr][cpad][4_tid] (0 L1 bank/sector thrashing for SCALAR128)
// - Scales/biases: float2 y_db[bpr][cpad] = {d, -d * isum} at byte offset bpr * cpad * 128.
__device__ __forceinline__ void quantize_store_q8_128_warp(
    const float x0, const float x1, const float x2, const float x3,
    uint8_t * __restrict__ vy,
    const int64_t nblk128,
    const int64_t kb,
    const int M,
    const int cpad,
    const int64_t row,
    const int lane
) {
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = warp_reduce_max(amax);
    const float d = amax * (1.0f / 127.0f);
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

    const int64_t bpr_c = nblk128 * cpad;
    if (M >= 3 && (nblk128 & 3) == 0) {
        const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFF, w0, 16);
        const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFF, w1, 16);
        const uint32_t o2 = __shfl_xor_sync(0xFFFFFFFF, w2, 16);
        const uint32_t o3 = __shfl_xor_sync(0xFFFFFFFF, w3, 16);
        if ((lane & 3) == 0 && lane < 16) {
            const int tid4 = lane >> 2;
            uint4 * y_tc = reinterpret_cast<uint4 *>(vy) + (kb * cpad + row) * 8;
            y_tc[tid4 * 2 + 0] = make_uint4(w0, o0, w1, o1);
            y_tc[tid4 * 2 + 1] = make_uint4(w2, o2, w3, o3);
        }
    } else {
        if ((lane & 3) == 0) {
            const int half = lane >> 4;
            const int tid4 = (lane & 15) >> 2;
            uint32_t * y_planes32 = reinterpret_cast<uint32_t *>(vy);
            const int64_t pstep32 = bpr_c * 4;
            const int64_t base = (kb * cpad + row) * 4 + tid4;
            y_planes32[(0 + half) * pstep32 + base] = w0;
            y_planes32[(2 + half) * pstep32 + base] = w1;
            y_planes32[(4 + half) * pstep32 + base] = w2;
            y_planes32[(6 + half) * pstep32 + base] = w3;
        }
    }
    if (lane == 0) {
        float2 * y_db = reinterpret_cast<float2 *>(vy + bpr_c * 128);
        y_db[kb * cpad + row] = make_float2(d, -d * (float)isum);
    }
}

// ---------------------------------------------------------------------------
// 1. Fast Walsh-Hadamard Transform (N = 1024, scale = 1/32.0) on BF16 rows
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS, bool INVERSE>
__launch_bounds__(128, 1)
__global__ void fwht_1024_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __nv_bfloat16 * __restrict__ dst,
    const float * __restrict__ signs,
    const int64_t n_rows,
    const int n_blk
) {
    constexpr int N = 1024;
    constexpr int EL_W = N / WARP_SIZE; // 32
    constexpr float SCALE = 0.03125f;   // 1 / sqrt(1024)

    const int64_t r = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }
    const int lane = threadIdx.x;
    src += r * N;
    dst += r * N;
    const float * signs_row = HAS_SIGNS ? signs + (r % n_blk) * N : nullptr;

    float reg[EL_W];
#pragma unroll
    for (int i = 0; i < EL_W; ++i) {
        float v = __bfloat162float(src[i * WARP_SIZE + lane]) * SCALE;
        if constexpr (HAS_SIGNS && !INVERSE) {
            v *= signs_row[i * WARP_SIZE + lane];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < EL_W; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, WARP_SIZE);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < EL_W; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < EL_W; ++i) {
        float v = reg[i];
        if constexpr (HAS_SIGNS && INVERSE) {
            v *= signs_row[i * WARP_SIZE + lane];
        }
        dst[i * WARP_SIZE + lane] = __float2bfloat16(v);
    }
}

// Odd-padded transposed Q8_1_PT v6 buffer helpers (zero L1 bank conflicts for all M=1..8):
//   cpad = (M & 1) ? M : (M + 1)
//   [0 .. 8*bpr*cpad*16)            : int4   planes[8][bpr][cpad]
//   [8*bpr*cpad*16 .. 9*bpr*cpad*16): float4 d4[bpr][cpad]         (d0, d1, d2, d3)
//   [9*bpr*cpad*16 .. +4*bpr*cpad)  : float  bias[bpr][cpad]       (-(d0*is0+d1*is1+d2*is2+d3*is3))
//   [10*bpr*cpad*16 .. +8*bpr*cpad) : short4 isum4[bpr][cpad]      (is0, is1, is2, is3 for Q4_0)
__host__ __device__ __forceinline__ int q8_pt_cpad(int M) {
    return (M & 1) ? M : (M + 1);
}

// ---------------------------------------------------------------------------
// 2. Planar-Transposed Q8_1 Activation Quantizer (v6 odd-padded + float4 d + bias)
// ---------------------------------------------------------------------------
// 1 warp per 128-element block (kb), 4 warps per CTA -> writes planes, d4, bias, isum4 directly.
__launch_bounds__(128, 8)
__global__ void quantize_q8_1_pt_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    uint8_t * __restrict__ vy,
    const int64_t K,
    const int64_t M
) {
    const int64_t bpr = K >> 7;
    const int cpad = q8_pt_cpad((int)M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t kb = (int64_t)blockIdx.x * 4 + warp;
    const int64_t row = blockIdx.y;
    if (kb >= bpr || row >= M) {
        return;
    }

    const int64_t bpr_c = bpr * cpad;
    uint32_t * y_planes32 = reinterpret_cast<uint32_t *>(vy);
    float4 * y_d4 = reinterpret_cast<float4 *>(vy + 8 * bpr_c * 16);
    float * y_bias = reinterpret_cast<float *>(vy + 9 * bpr_c * 16);
    short4 * y_isum4 = reinterpret_cast<short4 *>(vy + 10 * bpr_c * 16);

    const __nv_bfloat16 * x_blk = x + row * K + kb * QK_PTQ1_0;
    float d_arr[4];
    short is_arr[4];
    float bias = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float xi = __bfloat162float(x_blk[s * 32 + lane]);
        const float amax = warp_reduce_max(fabsf(xi));
        const float d = amax * (1.0f / 127.0f);
        const int8_t q = amax == 0.0f ? 0 : (int8_t)rintf(xi / d);
        store_q8_subblock_warp(y_planes32, bpr, kb, cpad, row, s, lane, q);
        const int isum = warp_reduce_sum_i32((int)q);
        if (lane == 0) {
            d_arr[s] = d;
            is_arr[s] = (short)isum;
            bias = __fmaf_rn(-d, (float)isum, bias);
        }
    }
    if (lane == 0) {
        const int64_t idx = kb * cpad + row;
        y_d4[idx] = make_float4(d_arr[0], d_arr[1], d_arr[2], d_arr[3]);
        y_bias[idx] = bias;
        y_isum4[idx] = make_short4(is_arr[0], is_arr[1], is_arr[2], is_arr[3]);
    }
}

__launch_bounds__(128, 8)
__global__ void quantize_q8_128_pt_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    uint8_t * __restrict__ vy,
    const int64_t K,
    const int64_t M
) {
    const int64_t bpr = K >> 7;
    const int cpad = q8_pt_cpad((int)M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t kb = (int64_t)blockIdx.x * 4 + warp;
    const int64_t row = blockIdx.y;
    if (kb >= bpr || row >= M) return;
    const __nv_bfloat16 * x_blk = x + row * K + kb * QK_PTQ1_0;
    quantize_store_q8_128_warp(
        __bfloat162float(x_blk[  0 + lane]),
        __bfloat162float(x_blk[ 32 + lane]),
        __bfloat162float(x_blk[ 64 + lane]),
        __bfloat162float(x_blk[ 96 + lane]),
        vy, bpr, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 3. PTQ1_0 Planar-Transposed MMVQ (ncols = 1..8)
// ---------------------------------------------------------------------------
template <int NCOLS, int NROWS>
__device__ __forceinline__ void ptq1_0_pt_block_dot(
    const block_ptq1_0 * const (&bq)[NROWS],
    const uint8_t * const (&ycol)[NCOLS],
    const int kbx,
    const int nblk,
    float (&result)[NCOLS][NROWS]
) {
    int4 dsraw[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        dsraw[j] = __ldg((const int4 *)ycol[j] + 8 * nblk + kbx);
    }

    int sumi[NCOLS][NROWS];
    float acc[NCOLS][NROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            sumi[j][i] = 0;
            acc[j][i] = 0.0f;
        }
    }

    auto fold = [&](const int k) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const __half2 ds = ((const __half2 *)&dsraw[j])[k];
            const float d8 = __low2float(ds);
            const int isum = (int)__half_as_short(__high2half(ds));
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                acc[j][i] = __fmaf_rn(d8, (float)(sumi[j][i] - isum), acc[j][i]);
                sumi[j][i] = 0;
            }
        }
    };

    uint32_t vlo[NROWS][4];
    uint32_t vhi[NROWS][4];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = load_u32_aligned(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int4 u[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            u[j] = __ldg((const int4 *)ycol[j] + t * nblk + kbx);
        }
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q = ptq1_0_trit_step(vlo[i][g], vhi[i][g]);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    sumi[j][i] = dp4a_us(q, int4_at(u[j], g), sumi[j][i]);
                }
            }
        }
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    uint32_t vlo2[NROWS][2];
    uint32_t vhi2[NROWS][2];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = load_u32_aligned(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
    int4 u2[NCOLS];
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        if (t % 2 == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                u2[j] = __ldg((const int4 *)ycol[j] + (5 + t / 2) * nblk + kbx);
            }
        }
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t q = ptq1_0_trit_step(vlo2[i][g], vhi2[i][g]);
                const int w = 20 + 2 * t + g;
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    sumi[j][i] = dp4a_us(q, int4_at(u2[j], w & 3), sumi[j][i]);
                }
            }
        }
        if (t == 1) fold(2);
    }

    float d_row[NROWS];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
        const uint32_t w6 = load_u32_aligned(bq[i], 6);
        uint32_t v = (w6 & 0xFFu) | ((w6 & 0xFF00u) << 8);
        d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3;
            v = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3;
            v = w1 & 0x00FF00FF;
            const uint32_t q = __byte_perm(w0, w1, 0x7531);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                sumi[j][i] = dp4a_us(q, int4_at(u2[j], 2 + t / 2), sumi[j][i]);
            }
        }
    }
    fold(3);

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            result[j][i] = __fmul_rn(d_row[i], acc[j][i]);
        }
    }
}

template <int NCOLS, int ROWS>
__launch_bounds__(128, (NCOLS <= 2 ? 4 : (NCOLS <= 4 ? 3 : 2)))
__global__ void mul_mat_vec_ptq1_0_pt_kernel(
    const block_ptq1_0 * __restrict__ vx,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int K,
    const int N,
    const int rows_per_cta
) {
    extern __shared__ float partials[];
    const int bpr = K / QK_PTQ1_0;
    const int bprp = bpr + 1;
    const int row0 = rows_per_cta * blockIdx.x;
    const int tid = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, N - row0);
    if (n_rows_cta <= 0) {
        return;
    }

    const uint8_t * ycol[NCOLS];
    const int64_t col_stride = (int64_t)K * 9 / 8;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        ycol[j] = vy + j * col_stride;
    }

    const int n_items = (rows_per_cta / ROWS) * bpr;
    for (int idx = tid; idx < n_items; idx += 128) {
        const int rg = idx / bpr;
        const int kbx = idx - rg * bpr;
        const block_ptq1_0 * bq[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            int r = rg * ROWS + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1;
            bq[i] = vx + (int64_t)(row0 + r) * bpr + kbx;
        }
        float dots[NCOLS][ROWS];
        ptq1_0_pt_block_dot<NCOLS, ROWS>(bq, ycol, kbx, bpr, dots);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                partials[(j * rows_per_cta + rg * ROWS + i) * bprp + kbx] = dots[j][i];
            }
        }
    }
    __syncthreads();

    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    for (int w = warp; w < rows_per_cta * NCOLS; w += 4) {
        const int j = w / rows_per_cta;
        const int r = w - j * rows_per_cta;
        const int row = row0 + r;
        float sum = 0.0f;
        for (int kbx = lane; kbx < bpr; kbx += WARP_SIZE) {
            sum += partials[(j * rows_per_cta + r) * bprp + kbx];
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0 && row < N) {
            dst[(int64_t)j * N + row] = __float2bfloat16(sum);
        }
    }
}

static int choose_rows_per_cta(int bpr, int ncols, int rows_per_item) {
    constexpr int SMEM_FLOATS = 4096;
    constexpr int MAX_ROWS = 16;
    int rmax = SMEM_FLOATS / (ncols * (bpr + 1));
    rmax = rmax < rows_per_item ? rows_per_item : (rmax > MAX_ROWS ? MAX_ROWS : rmax);
    rmax -= rmax % rows_per_item;
    int best = rows_per_item;
    double best_util = 0.0;
    for (int r = rows_per_item; r <= rmax; r += rows_per_item) {
        int items = (r / rows_per_item) * bpr;
        int iters = (items + 127) / 128;
        double util = (double)items / (double)(iters * 128);
        if (util > best_util + 1e-9) {
            best_util = util;
            best = r;
        }
        if (util > 0.999) break;
    }
    return best;
}

// Dedicated zero-SMEM warp-per-row kernel for M=1 decode (4 warps / CTA = 4 rows / CTA).
__launch_bounds__(128, 4)
__global__ void mul_mat_vec_ptq1_0_warp1_kernel(
    const block_ptq1_0 * __restrict__ vx,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int K,
    const int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp;
    if (row >= N) {
        return;
    }
    const int bpr = K >> 7; // K / 128
    const block_ptq1_0 * row_ptr = vx + (int64_t)row * bpr;
    const uint8_t * ycol[1] = { vy };

    float sum = 0.0f;
    for (int kbx = lane; kbx < bpr; kbx += WARP_SIZE) {
        const block_ptq1_0 * bq[1] = { row_ptr + kbx };
        float dot[1][1];
        ptq1_0_pt_block_dot<1, 1>(bq, ycol, kbx, bpr, dot);
        sum += dot[0][0];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        dst[row] = __float2bfloat16(sum);
    }
}

// Single-block dot product (low register pressure -> 6 CTAs/SM at M=2, 0 spills!).
template <int NCOLS>
__device__ __forceinline__ void ptq1_0_pt_block_dot_1blk(
    const block_ptq1_0 * const bq,
    const int4 * __restrict__ yp,
    const float4 * __restrict__ dp,
    const float * __restrict__ bp,
    const int pstride,
    float (&sum)[NCOLS]
) {
    int sumi[NCOLS];
    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        sumi[j] = 0;
        acc[j] = __ldg(bp + j);
    }
    auto fold = [&](const int k) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float d8 = __ldg(reinterpret_cast<const float *>(dp + j) + k);
            acc[j] = __fmaf_rn(d8, (float)sumi[j], acc[j]);
            sumi[j] = 0;
        }
    };

    uint32_t vlo[4], vhi[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs, g);
        vlo[g] = __byte_perm(packed, 0, 0x4140);
        vhi[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t q0 = (t < 4) ? ptq1_0_trit_step(vlo[0], vhi[0]) : ptq1_0_trit_last(vlo[0], vhi[0]);
        const uint32_t q1 = (t < 4) ? ptq1_0_trit_step(vlo[1], vhi[1]) : ptq1_0_trit_last(vlo[1], vhi[1]);
        const uint32_t q2 = (t < 4) ? ptq1_0_trit_step(vlo[2], vhi[2]) : ptq1_0_trit_last(vlo[2], vhi[2]);
        const uint32_t q3 = (t < 4) ? ptq1_0_trit_step(vlo[3], vhi[3]) : ptq1_0_trit_last(vlo[3], vhi[3]);
        const int4 * ypt = yp + t * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
            sumi[j] = dp4a_us(q0, u.x, sumi[j]);
            sumi[j] = dp4a_us(q1, u.y, sumi[j]);
            sumi[j] = dp4a_us(q2, u.z, sumi[j]);
            sumi[j] = dp4a_us(q3, u.w, sumi[j]);
        }
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    uint32_t vlo2[2], vhi2[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs + 16, g);
        vlo2[g] = __byte_perm(packed, 0, 0x4140);
        vhi2[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int p = 5; p < 7; ++p) {
        const uint32_t q0 = ptq1_0_trit_step(vlo2[0], vhi2[0]);
        const uint32_t q1 = ptq1_0_trit_step(vlo2[1], vhi2[1]);
        const uint32_t q2 = ptq1_0_trit_step(vlo2[0], vhi2[0]);
        const uint32_t q3 = ptq1_0_trit_step(vlo2[1], vhi2[1]);
        const int4 * ypt = yp + p * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
            sumi[j] = dp4a_us(q0, u.x, sumi[j]);
            sumi[j] = dp4a_us(q1, u.y, sumi[j]);
            sumi[j] = dp4a_us(q2, u.z, sumi[j]);
            sumi[j] = dp4a_us(q3, u.w, sumi[j]);
        }
        if (p == 5) fold(2);
    }

    const uint32_t q0 = ptq1_0_trit_last(vlo2[0], vhi2[0]);
    const uint32_t q1 = ptq1_0_trit_last(vlo2[1], vhi2[1]);
    const uint32_t w6 = ld_cs_u32(bq, 6);
    const float d_row = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
    uint32_t v = (w6 & 0xFFu) | ((w6 & 0xFF00u) << 8);
    const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
    const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
    const uint32_t q2 = __byte_perm(w0, w1, 0x7531);
    const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = v + (v << 1);
    const uint32_t q3 = __byte_perm(w2, w3, 0x7531);
    const int4 * ypt = yp + 7 * pstride;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const int4 u = __ldg(ypt + j);
        sumi[j] = dp4a_us(q0, u.x, sumi[j]);
        sumi[j] = dp4a_us(q1, u.y, sumi[j]);
        sumi[j] = dp4a_us(q2, u.z, sumi[j]);
        sumi[j] = dp4a_us(q3, u.w, sumi[j]);
    }
    fold(3);
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        sum[j] = __fmaf_rn(d_row, acc[j], sum[j]);
    }
}

// Low-register streaming PTQ1_0 block dot product (v6.5):
// - Transposed odd-padded vy [8][bpr][CPAD] -> zero L1 bank conflicts, zero 64-bit IMAD.WIDE!
// - Precomputed float4 d4[bpr][CPAD] + float bias[bpr][CPAD] -> zero half->float, zero isum decode/sub!
// - ptq1_0_trit_last skips dead masks on final step; ONE_BQ frees registers/LDGs at M=3,4!
template <int NCOLS, int NROWS>
__device__ __forceinline__ void ptq1_0_pt_block_dot_lowreg(
    const block_ptq1_0 * const (&bq)[NROWS],
    const int4 * __restrict__ yp,
    const float4 * __restrict__ dp,
    const float * __restrict__ bp,
    const int pstride,
    float (&sum)[NCOLS][NROWS]
) {
    int sumi[NCOLS][NROWS];
    float acc[NCOLS][NROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const float b0 = __ldg(bp + j);
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            sumi[j][i] = 0;
            acc[j][i] = b0;
        }
    }

    auto fold = [&](const int k) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float d8 = __ldg(reinterpret_cast<const float *>(dp + j) + k);
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                acc[j][i] = __fmaf_rn(d8, (float)sumi[j][i], acc[j][i]);
                sumi[j][i] = 0;
            }
        }
    };

    uint32_t vlo[NROWS][4], vhi[NROWS][4];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = ld_cs_u32(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        uint32_t q[NROWS][4];
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                q[i][g] = (t < 4) ? ptq1_0_trit_step(vlo[i][g], vhi[i][g])
                                  : ptq1_0_trit_last(vlo[i][g], vhi[i][g]);
            }
        }
        const int4 * ypt = yp + t * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
            }
        }
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    uint32_t vlo2[NROWS][2], vhi2[NROWS][2];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = ld_cs_u32(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
    // Plane 5: t=0,1
    {
        uint32_t q[NROWS][4];
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            q[i][0] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            q[i][1] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
            q[i][2] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            q[i][3] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
        }
        const int4 * ypt = yp + 5 * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
            }
        }
        fold(2);
    }
    // Plane 6: t=2,3
    {
        uint32_t q[NROWS][4];
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            q[i][0] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            q[i][1] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
            q[i][2] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
            q[i][3] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
        }
        const int4 * ypt = yp + 6 * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
            }
        }
    }
    // Plane 7: t=4 + qh + d_row
    float d_row[NROWS];
    {
        uint32_t q[NROWS][4];
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            q[i][0] = ptq1_0_trit_last(vlo2[i][0], vhi2[i][0]);
            q[i][1] = ptq1_0_trit_last(vlo2[i][1], vhi2[i][1]);
            const uint32_t w6 = ld_cs_u32(bq[i], 6);
            d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
            uint32_t v = (w6 & 0xFFu) | ((w6 & 0xFF00u) << 8);
            const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
            const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
            q[i][2] = __byte_perm(w0, w1, 0x7531);
            const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
            const uint32_t w3 = v + (v << 1);
            q[i][3] = __byte_perm(w2, w3, 0x7531);
        }
        const int4 * ypt = yp + 7 * pstride;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(ypt + j);
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
            }
        }
        fold(3);
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            sum[j][i] = __fmaf_rn(d_row[i], acc[j][i], sum[j][i]);
        }
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int & c0, int & c1, int & c2, int & c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint4 ld_cs_u4_ptq(const uint4 * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16_ptq(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_ptq() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_ptq() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

// Zero-SMEM, SUBW-lane sub-warp native 1.625-bit PTQ1_0 Q8_128 MMVQ (plane-major layout, M=1..2 & bpr%4!=0 fallback).
// Uses a single int32 accumulator and single float2 {d, bias} per 128-element block (4x fewer I2FP & FFMA ops).
template <int NCOLS, int ROWS, bool HAS_GATE, int BLK, int SUBW, int MIN_BLKS, bool PACKED_UG>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void mul_mat_vec_ptq1_0_sw8_q8128_kernel(
    const block_ptq1_0 * __restrict__ vx,
    const block_ptq1_0 * __restrict__ gx,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N
) {
    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row0 = (blockIdx.x * SUBS + sub) * ROWS;
    if (row0 >= N) return;

    constexpr int NB = HAS_GATE ? (2 * ROWS) : ROWS;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const int pstride = bpr * CPAD;
    const int4 * yp = reinterpret_cast<const int4 *>(vy) + slane * CPAD;
    const float2 * dbp = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * CPAD * 128) + slane * CPAD;

    float sum[NCOLS][NB];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < NB; ++i) sum[j][i] = 0.0f;

    const block_ptq1_0 * bq0 = (HAS_GATE && PACKED_UG)
        ? (vx + (int64_t)(2 * row0) * bpr + slane)
        : (vx + (int64_t)row0 * bpr + slane);
    const int r1_off = (HAS_GATE && PACKED_UG) ? bpr : ((row0 + 1 < N) ? bpr : 0);
    const block_ptq1_0 * gx0 = (HAS_GATE && !PACKED_UG) ? (gx + (int64_t)row0 * bpr + slane) : nullptr;

#pragma unroll 1
    for (int kbx = slane; kbx < bpr; kbx += SUBW) {
        const block_ptq1_0 * bq[NB];
        bq[0] = bq0;
        if constexpr (NB == 2) {
            bq[1] = (HAS_GATE && !PACKED_UG) ? gx0 : (bq0 + r1_off);
        }

        int sumi[NCOLS][NB];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < NB; ++i) sumi[j][i] = 0;

        uint32_t vlo[NB][4], vhi[NB][4];
#pragma unroll
        for (int i = 0; i < NB; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t packed = ld_cs_u32(bq[i]->qs, g);
                vlo[i][g] = __byte_perm(packed, 0, 0x4140);
                vhi[i][g] = __byte_perm(packed, 0, 0x4342);
            }
        }
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t q[NB][4];
#pragma unroll
            for (int i = 0; i < NB; ++i)
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    q[i][g] = (t < 4) ? ptq1_0_trit_step(vlo[i][g], vhi[i][g])
                                      : ptq1_0_trit_last(vlo[i][g], vhi[i][g]);
            const int4 * ypt = yp + t * pstride;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int4 u = __ldg(ypt + j);
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
                }
            }
        }

        uint32_t vlo2[NB][2], vhi2[NB][2];
#pragma unroll
        for (int i = 0; i < NB; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t packed = ld_cs_u32(bq[i]->qs + 16, g);
                vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
                vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
            }
        }
#pragma unroll
        for (int p = 5; p <= 6; ++p) {
            uint32_t q[NB][4];
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                q[i][0] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
                q[i][1] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
                q[i][2] = ptq1_0_trit_step(vlo2[i][0], vhi2[i][0]);
                q[i][3] = ptq1_0_trit_step(vlo2[i][1], vhi2[i][1]);
            }
            const int4 * ypt = yp + p * pstride;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int4 u = __ldg(ypt + j);
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
                }
            }
        }

        float d_row[NB];
        {
            uint32_t q[NB][4];
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                q[i][0] = ptq1_0_trit_last(vlo2[i][0], vhi2[i][0]);
                q[i][1] = ptq1_0_trit_last(vlo2[i][1], vhi2[i][1]);
                const uint32_t w6 = ld_cs_u32(bq[i], 6);
                d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
                uint32_t v = __byte_perm(w6, 0, 0x4140);
                const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
                const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
                q[i][2] = __byte_perm(w0, w1, 0x7531);
                const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
                const uint32_t w3 = v + (v << 1);
                q[i][3] = __byte_perm(w2, w3, 0x7531);
            }
            const int4 * ypt = yp + 7 * pstride;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int4 u = __ldg(ypt + j);
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    sumi[j][i] = dp4a_us(q[i][0], u.x, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][1], u.y, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][2], u.z, sumi[j][i]);
                    sumi[j][i] = dp4a_us(q[i][3], u.w, sumi[j][i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float2 db = __ldg(dbp + j);
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                sum[j][i] = __fmaf_rn(d_row[i], __fmaf_rn(db.x, (float)sumi[j][i], db.y), sum[j][i]);
            }
        }

        bq0 += SUBW;
        if constexpr (HAS_GATE && !PACKED_UG) gx0 += SUBW;
        yp += SUBW * CPAD;
        dbp += SUBW * CPAD;
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float v = sum[j][i];
            if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFF, v, 8, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, SUBW);
            sum[j][i] = v;
        }
    }

    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = row0 + i;
                if (r < N) {
                    float res = sum[j][i];
                    if constexpr (HAS_GATE) {
                        const float g = sum[j][ROWS + i];
                        res = (g / (1.0f + __expf(-g))) * res;
                    }
                    dst[(int64_t)j * N + r] = __float2bfloat16(res);
                }
            }
        }
    }
}

// Warp-private, zero-barrier INT8 Tensor Core PTQ1_0 Q8_128 1-block helper (M=3..8).
// - Reads TC-packed activations [bpr][cpad][4_tid][2_u4] via 2x LDG.128 (zero pstep_bytes arithmetic).
// - Accumulates all 4 MMAs into one int32 c0..c3 (4x fewer I2FP & FFMA ops on the 4-wide SM87 XU pipe).
// - Uses __byte_perm for qh extraction and __half22float2 for packed weight scales.
__device__ __forceinline__ void ptq1_0_tc128_do_1blk(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 * __restrict__ y_u4,
    const float2 * __restrict__ db0,
    const int tid,
    float & sum0, float & sum1, float & sum2, float & sum3
) {
    const uint4 b03 = __ldg(y_u4);
    const uint4 b47 = __ldg(y_u4 + 1);
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    // Sub-block 0 (planes 0, 1)
    {
        uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b03.x, b03.y);
    }
    // Sub-block 1 (planes 2, 3)
    {
        uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b03.z, b03.w);
    }

    // Deduplicated qs[16..23]: tid=0,1 decode row_lo, tid=2,3 decode row_hi
    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    // Sub-block 2 (planes 4, 5)
    {
        uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        uint32_t a3 = (tid < 2) ? sh_s0 : s1;
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b47.x, b47.y);
    }
    // Sub-block 3 (planes 6, 7 + qh + scales)
    {
        uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        uint32_t w3 = v + (v << 1);
        uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b47.z, b47.w);

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
        const float2 db_c0 = __ldg(db0);
        const float2 db_c1 = __ldg(db0 + 1);
        sum0 = __fmaf_rn(d_lh.x, __fmaf_rn(db_c0.x, (float)c0, db_c0.y), sum0);
        sum1 = __fmaf_rn(d_lh.x, __fmaf_rn(db_c1.x, (float)c1, db_c1.y), sum1);
        sum2 = __fmaf_rn(d_lh.y, __fmaf_rn(db_c0.x, (float)c2, db_c0.y), sum2);
        sum3 = __fmaf_rn(d_lh.y, __fmaf_rn(db_c1.x, (float)c3, db_c1.y), sum3);
    }
}

// Warp-private, zero-barrier INT8 Tensor Core PTQ1_0 Q8_128 kernel (M=3..8, requires bpr % 4 == 0).
// WARPS=2, STAGES=2, MIN_BLKS=10 -> 92-96 regs, 0 spills, 7168 B SMEM (default 64 KB L1 / 64 KB SMEM carveout).
template <int NCOLS, bool HAS_GATE, int WARPS, int MIN_BLKS>
__launch_bounds__(WARPS * 32, MIN_BLKS)
__global__ void ptq1_0_tc128_warp_kernel(
    const block_ptq1_0 * __restrict__ vx,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = (blockIdx.x * WARPS + warp) * 16;
    if (raw_row0 >= raw_N) return;

    __shared__ __align__(16) uint32_t sm_w[WARPS][2][16][28];

    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const int col_b = (gid < NCOLS) ? gid : 0;
    const int col0 = 2 * tid;
    const int col1 = 2 * tid + 1;
    const int c0_cl = (col0 < NCOLS) ? col0 : 0;

    const bool ld_active = (lane < 28);
    const int ld_r0 = lane / 7;
    const int ld_u4 = lane - ld_r0 * 7;
    const int gr0 = (raw_row0 + ld_r0      < raw_N) ? (raw_row0 + ld_r0     ) : (raw_N - 1);
    const int gr1 = (raw_row0 + ld_r0 +  4 < raw_N) ? (raw_row0 + ld_r0 +  4) : (raw_N - 1);
    const int gr2 = (raw_row0 + ld_r0 +  8 < raw_N) ? (raw_row0 + ld_r0 +  8) : (raw_N - 1);
    const int gr3 = (raw_row0 + ld_r0 + 12 < raw_N) ? (raw_row0 + ld_r0 + 12) : (raw_N - 1);

    const uint4 * gp0 = reinterpret_cast<const uint4 *>(vx + (int64_t)gr0 * bpr) + ld_u4;
    const uint4 * gp1 = reinterpret_cast<const uint4 *>(vx + (int64_t)gr1 * bpr) + ld_u4;
    const uint4 * gp2 = reinterpret_cast<const uint4 *>(vx + (int64_t)gr2 * bpr) + ld_u4;
    const uint4 * gp3 = reinterpret_cast<const uint4 *>(vx + (int64_t)gr3 * bpr) + ld_u4;

    uint4 * sp0 = reinterpret_cast<uint4 *>(&sm_w[warp][0][ld_r0     ][0]) + ld_u4;
    uint4 * sp1 = reinterpret_cast<uint4 *>(&sm_w[warp][0][ld_r0 +  4][0]) + ld_u4;
    uint4 * sp2 = reinterpret_cast<uint4 *>(&sm_w[warp][0][ld_r0 +  8][0]) + ld_u4;
    uint4 * sp3 = reinterpret_cast<uint4 *>(&sm_w[warp][0][ld_r0 + 12][0]) + ld_u4;
    constexpr int STAGE_U4 = 16 * 7;

    const uint4 * y_u4 = reinterpret_cast<const uint4 *>(vy) + (col_b * 4 + tid) * 2;
    const float2 * db0 = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * CPAD * 128) + c0_cl;

    const int n_tiles = bpr >> 2;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    if (n_tiles > 0 && ld_active) {
        *sp0 = ld_cs_u4_ptq(gp0); gp0 += 7;
        *sp1 = ld_cs_u4_ptq(gp1); gp1 += 7;
        *sp2 = ld_cs_u4_ptq(gp2); gp2 += 7;
        *sp3 = ld_cs_u4_ptq(gp3); gp3 += 7;
    }
    __syncwarp();

#pragma unroll 1
    for (int t = 0; t < n_tiles; ++t) {
        const int stage = t & 1;
        const int next_off = (stage ^ 1) ? STAGE_U4 : 0;
        const bool has_next = (t + 1 < n_tiles) && ld_active;
        uint4 p0, p1;
        if (has_next) { p0 = ld_cs_u4_ptq(gp0); gp0 += 7; p1 = ld_cs_u4_ptq(gp1); gp1 += 7; }

        const uint32_t * sm_lo_p = &sm_w[warp][stage][gid][0];
        const uint32_t * sm_hi_p = &sm_w[warp][stage][gid + 8][0];
        ptq1_0_tc128_do_1blk(sm_lo_p +  0, sm_hi_p +  0, y_u4 + 0 * CPAD * 8, db0 + 0 * CPAD, tid, sum0, sum1, sum2, sum3);
        ptq1_0_tc128_do_1blk(sm_lo_p +  7, sm_hi_p +  7, y_u4 + 1 * CPAD * 8, db0 + 1 * CPAD, tid, sum0, sum1, sum2, sum3);

        if (has_next) {
            *(sp0 + next_off) = p0; *(sp1 + next_off) = p1;
            p0 = ld_cs_u4_ptq(gp2); gp2 += 7; p1 = ld_cs_u4_ptq(gp3); gp3 += 7;
        }

        ptq1_0_tc128_do_1blk(sm_lo_p + 14, sm_hi_p + 14, y_u4 + 2 * CPAD * 8, db0 + 2 * CPAD, tid, sum0, sum1, sum2, sum3);
        ptq1_0_tc128_do_1blk(sm_lo_p + 21, sm_hi_p + 21, y_u4 + 3 * CPAD * 8, db0 + 3 * CPAD, tid, sum0, sum1, sum2, sum3);
        y_u4 += 4 * CPAD * 8;
        db0 += 4 * CPAD;

        if (has_next) {
            *(sp2 + next_off) = p0; *(sp3 + next_off) = p1;
        }
        __syncwarp();
    }

    if constexpr (HAS_GATE) {
        float g0 = __shfl_xor_sync(0xFFFFFFFF, sum0, 4);
        float g1 = __shfl_xor_sync(0xFFFFFFFF, sum1, 4);
        float g2 = __shfl_xor_sync(0xFFFFFFFF, sum2, 4);
        float g3 = __shfl_xor_sync(0xFFFFFFFF, sum3, 4);
        if ((gid & 1) == 0) {
            const int out_lo = (raw_row0 + gid) >> 1;
            const int out_hi = (raw_row0 + gid + 8) >> 1;
            if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * sum0);
            if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * sum1);
            if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * sum2);
            if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * sum3);
        }
    } else {
        const int out_lo = raw_row0 + gid;
        const int out_hi = raw_row0 + gid + 8;
        if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16(sum0);
        if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16(sum1);
        if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16(sum2);
        if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16(sum3);
    }
}

// Single-launch SM87 INT8 Tensor Core PTQ1_0 Q8_128 GEMM (+ fused row-interleaved SwiGLU) for M > 8.
// CTA tile: BN=64 output rows x BM=64 tokens, 256 threads = 8 warps (4 row-warps x 2 col-warps).
// Each warp computes 16 rows x 32 tokens (4 x m16n8k32 n-tiles), decoding each PTQ1_0 weight block once
// across all 4 n-tiles (2,730 INT8 ops per decode instruction). Zero intermediate BF16 weight scratch.
__device__ __forceinline__ void ptq1_0_tc128_do_1blk_4nt(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int gid,
    const int tid,
    const int col_base,
    float (&acc)[4][4]
) {
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    uint4 b03[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        b03[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 0];
    }

    // Sub-block 0 (planes 0, 1)
    {
        uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
        }
    }
    // Sub-block 1 (planes 2, 3)
    {
        uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
        }
    }

    uint4 b47[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        b47[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 1];
    }

    // Deduplicated qs[16..23]: tid=0,1 decode row_lo, tid=2,3 decode row_hi
    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    // Sub-block 2 (planes 4, 5)
    {
        uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        uint32_t a3 = (tid < 2) ? sh_s0 : s1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    // Sub-block 3 (planes 6, 7 + qh + scales)
    {
        uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        uint32_t w3 = v + (v << 1);
        uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float2 db_c0 = sm_db[col_base + nt * 8 + 2 * tid + 0];
            const float2 db_c1 = sm_db[col_base + nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c0.x, (float)c[nt][0], db_c0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c1.x, (float)c[nt][1], db_c1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c0.x, (float)c[nt][2], db_c0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c1.x, (float)c[nt][3], db_c1.y), acc[nt][3]);
        }
    }
}

template <bool HAS_GATE>
__launch_bounds__(256, 2)
__global__ void ptq1_0_tc128_gemm_kernel(
    const block_ptq1_0 * __restrict__ vx,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int M,
    const int N
) {
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int row_warp = warp >> 1;   // 0..3 (16 rows each -> 64 rows/CTA)
    const int col_warp = warp & 1;    // 0..1 (32 tokens each -> 64 tokens/CTA)

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int m0 = blockIdx.x * 64;
    const int raw_row0 = blockIdx.y * 64;
    if (m0 >= M || raw_row0 >= raw_N) return;

    // 33.0 KiB static SMEM: 0 bank conflicts on both sm_w (stride 28 u32) and sm_b (stride 9 u4 = 36 u32).
    __shared__ __align__(16) uint32_t sm_w[2][64][28];
    __shared__ __align__(16) uint4    sm_b[2][64][9];
    __shared__ __align__(16) float2   sm_db[2][64];

    const int cpad = q8_pt_cpad(M);
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * cpad * 128);
    const int n_tiles = bpr >> 2;

    // Precompute coalesced B-load indices (256 threads x 2 u4 = 512 u4 = 64 tokens x 128 B).
    const int b_row0 = th >> 3;
    const int b_col = th & 7;
    const int m_cl0 = (m0 + b_row0      < M) ? (m0 + b_row0     ) : (M - 1);
    const int m_cl1 = (m0 + b_row0 + 32 < M) ? (m0 + b_row0 + 32) : (M - 1);
    const int m_cl_db = (m0 + th < M) ? (m0 + th) : (M - 1);

    // Precompute quarter-tile W-load indices (112 threads x 1 u4 per sub-block -> 448 u4 = 64 rows x 4 blks).
    const int w_r0 = th / 7;
    const int w_u0 = th - w_r0 * 7;

    // Prologue: load t=0 weights (all 448 u4) and kb=0 activations + db.
    for (int i = th; i < 448; i += 256) {
        const int r = i / 7;
        const int u = i - r * 7;
        const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
        cp_async_cg_16_ptq(&sm_w[0][r][u * 4], reinterpret_cast<const uint4 *>(vx + (int64_t)gr * bpr) + u);
    }
    cp_async_cg_16_ptq(&sm_b[0][b_row0     ][b_col], y_tc_base + (int64_t)m_cl0 * 8 + b_col);
    cp_async_cg_16_ptq(&sm_b[0][b_row0 + 32][b_col], y_tc_base + (int64_t)m_cl1 * 8 + b_col);
    cp_async_commit_ptq();
    if (th < 64) {
        sm_db[0][th] = __ldg(y_db_base + m_cl_db);
    }
    cp_async_wait_ptq<0>();
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int col_base = col_warp * 32;
    const int w_row_lo = row_warp * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

#pragma unroll 1
    for (int kb = 0; kb < bpr; ++kb) {
        const int t = kb >> 2;
        const int sub = kb & 3;
        const int sw = t & 1;
        const int sb = kb & 1;

        if (kb + 1 < bpr) {
            const uint4 * y_next = y_tc_base + (int64_t)(kb + 1) * cpad * 8;
            cp_async_cg_16_ptq(&sm_b[sb ^ 1][b_row0     ][b_col], y_next + (int64_t)m_cl0 * 8 + b_col);
            cp_async_cg_16_ptq(&sm_b[sb ^ 1][b_row0 + 32][b_col], y_next + (int64_t)m_cl1 * 8 + b_col);
            if (t + 1 < n_tiles && th < 112) {
                const int r = (sub << 4) + w_r0;
                const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
                cp_async_cg_16_ptq(
                    &sm_w[sw ^ 1][r][w_u0 * 4],
                    reinterpret_cast<const uint4 *>(vx + (int64_t)gr * bpr + (t + 1) * 4) + w_u0
                );
            }
            cp_async_commit_ptq();
            if (th < 64) {
                sm_db[sb ^ 1][th] = __ldg(y_db_base + (int64_t)(kb + 1) * cpad + m_cl_db);
            }
        }

        ptq1_0_tc128_do_1blk_4nt(
            &sm_w[sw][w_row_lo][sub * 7],
            &sm_w[sw][w_row_hi][sub * 7],
            sm_b[sb],
            sm_db[sb],
            gid, tid, col_base, acc
        );

        if (kb + 1 < bpr) {
            cp_async_wait_ptq<0>();
            __syncthreads();
        }
    }

    if constexpr (HAS_GATE) {
        const int out_lo = (raw_row0 + w_row_lo) >> 1;
        const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][0], 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][1], 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][2], 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][3], 4);
            if ((gid & 1) == 0) {
                const int col0 = m0 + col_base + nt * 8 + 2 * tid;
                const int col1 = col0 + 1;
                if (col0 < M && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * acc[nt][0]);
                if (col1 < M && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * acc[nt][1]);
                if (col0 < M && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * acc[nt][2]);
                if (col1 < M && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * acc[nt][3]);
            }
        }
    } else {
        const int out_lo = raw_row0 + w_row_lo;
        const int out_hi = raw_row0 + w_row_hi;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = m0 + col_base + nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            if (col0 < M && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16(acc[nt][0]);
            if (col1 < M && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16(acc[nt][1]);
            if (col0 < M && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16(acc[nt][2]);
            if (col1 < M && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16(acc[nt][3]);
        }
    }
}

template <bool HAS_GATE>
static void launch_ptq1_0_tc128_gemm(
    const block_ptq1_0 * vx,
    const uint8_t * vy,
    __nv_bfloat16 * dst,
    int K,
    int M,
    int N,
    cudaStream_t stream
) {
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(
            ptq1_0_tc128_gemm_kernel<HAS_GATE>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        carveout_set = true;
    }
    const int bpr = K >> 7;
    const int raw_N = HAS_GATE ? (2 * N) : N;
    // blockIdx.x = M-tiles (inner) so all M-tiles for the same 64 weight rows run concurrently and hit L2!
    dim3 grid((unsigned)((M + 63) >> 6), (unsigned)((raw_N + 63) >> 6));
    ptq1_0_tc128_gemm_kernel<HAS_GATE><<<grid, 256, 0, stream>>>(vx, vy, dst, bpr, M, N);
}

template <int NCOLS, bool HAS_GATE, bool PACKED_UG>
static void launch_ptq1_0_sw8(
    const block_ptq1_0 * vx,
    const block_ptq1_0 * gx,
    const uint8_t * vy,
    __nv_bfloat16 * dst,
    int K,
    int N,
    cudaStream_t stream
) {
    const int bpr = K >> 7;
    if constexpr (NCOLS >= 3 && (!HAS_GATE || PACKED_UG)) {
        if ((bpr & 3) == 0 && bpr >= 4) {
            const int raw_N = HAS_GATE ? (2 * N) : N;
            const int grid = (raw_N + 31) >> 5;
            ptq1_0_tc128_warp_kernel<NCOLS, HAS_GATE, 2, 10><<<grid, 64, 0, stream>>>(vx, vy, dst, bpr, N);
            return;
        }
    }

    if constexpr (!HAS_GATE) {
        if constexpr (NCOLS == 1) {
            if (N == 5120 && bpr >= 48) {
                const int grid = (N + 3) >> 2;
                mul_mat_vec_ptq1_0_sw8_q8128_kernel<1, 1, false, 64, 16, 16, false><<<grid, 64, 0, stream>>>(vx, gx, vy, dst, bpr, N);
            } else {
                const int grid = (N + 7) >> 3;
                mul_mat_vec_ptq1_0_sw8_q8128_kernel<1, 1, false, 64, 8, 16, false><<<grid, 64, 0, stream>>>(vx, gx, vy, dst, bpr, N);
            }
        } else if constexpr (NCOLS == 2) {
            const int grid = (N + 7) >> 3;
            mul_mat_vec_ptq1_0_sw8_q8128_kernel<2, 2, false, 32, 8, 16, false><<<grid, 32, 0, stream>>>(vx, gx, vy, dst, bpr, N);
        } else {
            const int grid = (N + 15) >> 4;
            mul_mat_vec_ptq1_0_sw8_q8128_kernel<NCOLS, 1, false, 128, 8, 4, false><<<grid, 128, 0, stream>>>(vx, gx, vy, dst, bpr, N);
        }
    } else {
        if constexpr (NCOLS == 1) {
            const int grid = (N + 7) >> 3;
            mul_mat_vec_ptq1_0_sw8_q8128_kernel<1, 1, true, 64, 8, 16, PACKED_UG><<<grid, 64, 0, stream>>>(vx, gx, vy, dst, bpr, N);
        } else if constexpr (NCOLS == 2) {
            const int grid = (N + 7) >> 3;
            mul_mat_vec_ptq1_0_sw8_q8128_kernel<2, 1, true, 64, 8, 10, PACKED_UG><<<grid, 64, 0, stream>>>(vx, gx, vy, dst, bpr, N);
        } else {
            const int grid = (N + 15) >> 4;
            mul_mat_vec_ptq1_0_sw8_q8128_kernel<NCOLS, 1, true, 128, 8, 4, PACKED_UG><<<grid, 128, 0, stream>>>(vx, gx, vy, dst, bpr, N);
        }
    }
}

template <int NCOLS>
static void launch_mmvq_pt(
    const block_ptq1_0 * vx,
    const uint8_t * vy,
    __nv_bfloat16 * dst,
    int K,
    int N,
    cudaStream_t stream
) {
    launch_ptq1_0_sw8<NCOLS, false, false>(vx, nullptr, vy, dst, K, N, stream);
}

// ---------------------------------------------------------------------------
// 4. PTQ1_0 Dequantization to BF16 (3-entry BF16 LUT + uint4 STG.E.128 stores)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequantize_ptq1_0_qs4(
    uint32_t packed, const __nv_bfloat16 (&lut)[3], __nv_bfloat16 * y, int base, int stride
) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo * 3;
        const uint32_t w_hi = v_hi * 3;
        v_lo = w_lo & 0x00FF00FF;
        v_hi = w_hi & 0x00FF00FF;
        const uint32_t q = __byte_perm(w_lo, w_hi, 0x7531);
        y[base + t * stride + 0] = lut[(q      ) & 3u];
        y[base + t * stride + 1] = lut[(q >>  8) & 3u];
        y[base + t * stride + 2] = lut[(q >> 16) & 3u];
        y[base + t * stride + 3] = lut[(q >> 24) & 3u];
    }
}

__global__ void dequantize_block_ptq1_0_bf16_kernel(
    const block_ptq1_0 * __restrict__ x,
    __nv_bfloat16 * __restrict__ y,
    const int64_t nb
) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int T_PER_BLK = 8;
    constexpr int Q_PER_CTA = BLOCK_SIZE / T_PER_BLK; // 32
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
        const uint32_t packed = load_u32_aligned(bq->qs, lane);
        dequantize_ptq1_0_qs4(packed, lut, out, 4 * lane, 16);
    } else if (valid && lane < 6) {
        const int g = lane - 4;
        const uint32_t packed = load_u32_aligned(bq->qs + 16, g);
        dequantize_ptq1_0_qs4(packed, lut, out, 80 + 4 * g, 8);
    } else if (valid && lane == 6) {
        uint32_t v = (uint32_t)bq->qh[0] | ((uint32_t)bq->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v * 3;
            v = w & 0x00FF00FF;
            out[120 + 2 * t + 0] = lut[(w >> 8) & 3u];
            out[120 + 2 * t + 1] = lut[(w >> 24) & 3u];
        }
    }
    __syncthreads();

    const int nblocks = (nb - ib0 < Q_PER_CTA) ? (int)(nb - ib0) : Q_PER_CTA;
    const int nvec = nblocks * (QK_PTQ1_0 >> 3); // 16 uint4s per 128-bf16 block
    uint4 * y4 = reinterpret_cast<uint4 *>(y + ib0 * QK_PTQ1_0);
    const uint4 * s4 = reinterpret_cast<const uint4 *>(smem);
    for (int i = threadIdx.x; i < nvec; i += BLOCK_SIZE) {
        y4[i] = s4[i];
    }
}

// ---------------------------------------------------------------------------
// 5. PTQ1_0 Direct Row Embedding Lookup -> BF16 [T, K]
// ---------------------------------------------------------------------------
template <typename IdxT>
__global__ void ptq1_0_embedding_bf16_kernel(
    const block_ptq1_0 * __restrict__ table,
    const IdxT * __restrict__ ids,
    __nv_bfloat16 * __restrict__ out,
    const int64_t vocab_size,
    const int64_t K
) {
    const int64_t tok = blockIdx.x;
    const int64_t bpr = K / QK_PTQ1_0;
    const int64_t id = (int64_t)ids[tok];
    __nv_bfloat16 * dst_row = out + tok * K;

    if (id < 0 || id >= vocab_size) {
        for (int64_t i = threadIdx.x; i < K; i += blockDim.x) {
            dst_row[i] = __float2bfloat16(0.0f);
        }
        return;
    }

    const block_ptq1_0 * row_blocks = table + id * bpr;
    const int blk_in_cta = threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    const int blks_per_iter = blockDim.x / 8;

    for (int64_t kb = blk_in_cta; kb < bpr; kb += blks_per_iter) {
        const block_ptq1_0 * bq = row_blocks + kb;
        float d = (lane == 7) ? __half2float(bq->d) : 0.0f;
        d = __shfl_sync(0xFFFFFFFF, d, 7, 8);
        const __nv_bfloat16 lut[3] = {
            __float2bfloat16(-d),
            __float2bfloat16(0.0f),
            __float2bfloat16(d),
        };
        __nv_bfloat16 * dst = dst_row + kb * QK_PTQ1_0;
        if (lane < 4) {
            const uint32_t packed = load_u32_aligned(bq->qs, lane);
            dequantize_ptq1_0_qs4(packed, lut, dst, 4 * lane, 16);
        } else if (lane < 6) {
            const int g = lane - 4;
            const uint32_t packed = load_u32_aligned(bq->qs + 16, g);
            dequantize_ptq1_0_qs4(packed, lut, dst, 80 + 4 * g, 8);
        } else if (lane == 6) {
            uint32_t v = (uint32_t)bq->qh[0] | ((uint32_t)bq->qh[1] << 16);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t w = v * 3;
                v = w & 0x00FF00FF;
                dst[120 + 2 * t + 0] = lut[(w >> 8) & 3u];
                dst[120 + 2 * t + 1] = lut[(w >> 24) & 3u];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Aligned 2-bit Ternary (PTQ2) Repack + Contiguous Q8_1 + Fast MMVQ (+ SwiGLU)
// ---------------------------------------------------------------------------
// Layout:
//   qs:     uint32_t[N * bpr * 8]  (32B / 128 weights, 16-byte aligned for LDG.E.128)
//   scales: __half[N * bpr]        (2B / 128 weights)
// Inside each 16-element group (e = 0..15), trit (0,1,2) is placed at bit (e%4)*8 + (e/4)*2
// so (w >> (2*p)) & 0x03030303u yields contiguous elements [4*p+0 .. 4*p+3] for dp4a!

__global__ void repack_ptq1_to_ptq2_kernel(
    const block_ptq1_0 * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_d,
    const int64_t nb
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb) {
        return;
    }
    const block_ptq1_0 * bq = src + ib;
    dst_d[ib] = bq->d;

    uint8_t trits[128];
    // qs[0..15]: 4 groups of 4 bytes, 5 trits each -> element 16*t + 4*g + b
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t packed = load_u32_aligned(bq->qs, g);
        uint32_t vlo = __byte_perm(packed, 0, 0x4140);
        uint32_t vhi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_0_trit_step(vlo, vhi);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                trits[16 * t + 4 * g + b] = (uint8_t)((q >> (8 * b)) & 0xFFu);
            }
        }
    }
    // qs[16..23]: 2 groups of 4 bytes, 5 trits each -> element 80 + 8*t + 4*g + b
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t packed = load_u32_aligned(bq->qs + 16, g);
        uint32_t vlo = __byte_perm(packed, 0, 0x4140);
        uint32_t vhi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_0_trit_step(vlo, vhi);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                trits[80 + 8 * t + 4 * g + b] = (uint8_t)((q >> (8 * b)) & 0xFFu);
            }
        }
    }
    // qh[0..1]: 4 trits each -> element 120 + 2*t + h
    uint32_t v = (uint32_t)bq->qh[0] | ((uint32_t)bq->qh[1] << 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w = v * 3;
        v = w & 0x00FF00FFu;
        trits[120 + 2 * t + 0] = (uint8_t)((w >> 8) & 0xFFu);
        trits[120 + 2 * t + 1] = (uint8_t)((w >> 24) & 0xFFu);
    }

    // Pack into 8 uint32 words (16 trits per word)
    uint32_t * out = dst_qs + ib * 8;
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        uint32_t word = 0;
        const int base = grp * 16;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const uint32_t trit = (uint32_t)(trits[base + e] & 3u);
            const int bit_pos = (e & 3) * 8 + (e >> 2) * 2;
            word |= (trit << bit_pos);
        }
        out[grp] = word;
    }
}

__launch_bounds__(256, 1)
__global__ void quantize_q8_1_contig_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    int8_t * __restrict__ y_q,
    __half2 * __restrict__ y_ds,
    const int64_t K,
    const int64_t M
) {
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (i0 >= K || row >= M) {
        return;
    }
    const float xi = __bfloat162float(x[row * K + i0]);
    const float amax = warp_reduce_max(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)rintf(xi / d);
    y_q[row * K + i0] = q;
    const int isum = warp_reduce_sum_i32((int)q);
    if ((i0 & 31) == 0) {
        y_ds[row * (K >> 5) + (i0 >> 5)] = make_half2(__float2half(d), __short_as_half((short)isum));
    }
}

template <int NCOLS, int NROWS>
__device__ __forceinline__ void ptq2_planar_block_dot(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const int64_t (&blk_idx)[NROWS],
    const uint8_t * const (&ycol)[NCOLS],
    const int kbx,
    const int bpr,
    float (&result)[NCOLS][NROWS]
) {
    int4 dsraw[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        dsraw[j] = __ldg((const int4 *)ycol[j] + 8 * bpr + kbx);
    }

    uint4 w0[NROWS], w1[NROWS];
    float d_w[NROWS];
#pragma unroll
    for (int i = 0; i < NROWS; ++i) {
        w0[i] = __ldg(qs + blk_idx[i] * 2 + 0);
        w1[i] = __ldg(qs + blk_idx[i] * 2 + 1);
        d_w[i] = __half2float(__ldg(scales + blk_idx[i]));
    }

    float acc[NCOLS][NROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            acc[j][i] = 0.0f;
        }
    }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int4 a0[NCOLS], a1[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            a0[j] = __ldg((const int4 *)ycol[j] + (2 * s + 0) * bpr + kbx);
            a1[j] = __ldg((const int4 *)ycol[j] + (2 * s + 1) * bpr + kbx);
        }
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            const uint32_t wa = (s == 0) ? w0[i].x : ((s == 1) ? w0[i].z : ((s == 2) ? w1[i].x : w1[i].z));
            const uint32_t wb = (s == 0) ? w0[i].y : ((s == 1) ? w0[i].w : ((s == 2) ? w1[i].y : w1[i].w));
            const uint32_t qa0 = wa & 0x03030303u;
            const uint32_t qa1 = (wa >> 2) & 0x03030303u;
            const uint32_t qa2 = (wa >> 4) & 0x03030303u;
            const uint32_t qa3 = (wa >> 6) & 0x03030303u;
            const uint32_t qb0 = wb & 0x03030303u;
            const uint32_t qb1 = (wb >> 2) & 0x03030303u;
            const uint32_t qb2 = (wb >> 4) & 0x03030303u;
            const uint32_t qb3 = (wb >> 6) & 0x03030303u;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                int sumi = 0;
                sumi = dp4a_us(qa0, a0[j].x, sumi);
                sumi = dp4a_us(qa1, a0[j].y, sumi);
                sumi = dp4a_us(qa2, a0[j].z, sumi);
                sumi = dp4a_us(qa3, a0[j].w, sumi);
                sumi = dp4a_us(qb0, a1[j].x, sumi);
                sumi = dp4a_us(qb1, a1[j].y, sumi);
                sumi = dp4a_us(qb2, a1[j].z, sumi);
                sumi = dp4a_us(qb3, a1[j].w, sumi);
                const __half2 ds = ((const __half2 *)&dsraw[j])[s];
                const float d8 = __low2float(ds);
                const int isum = (int)__half_as_short(__high2half(ds));
                acc[j][i] = __fmaf_rn(d8, (float)(sumi - isum), acc[j][i]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            result[j][i] = __fmul_rn(d_w[i], acc[j][i]);
        }
    }
}

template <int NCOLS, int ROWS, bool HAS_GATE>
__launch_bounds__(128, (NCOLS <= 2 ? 4 : 2))
__global__ void mul_mat_vec_ptq2_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint4 * __restrict__ gate_qs,
    const __half * __restrict__ gate_scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int K,
    const int N,
    const int rows_per_cta,
    const uint32_t bpr_mul,
    const uint32_t bpr_shr
) {
    extern __shared__ float partials[];
    const int bpr = K >> 7;
    const int bprp = bpr + 1;
    const int row0 = rows_per_cta * blockIdx.x;
    const int tid = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, N - row0);
    if (n_rows_cta <= 0) {
        return;
    }
    float * partials_gate = partials + NCOLS * rows_per_cta * bprp;

    const uint8_t * ycol[NCOLS];
    const int64_t col_stride = (int64_t)K * 9 / 8;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        ycol[j] = vy + j * col_stride;
    }

    const int n_items = (rows_per_cta / ROWS) * bpr;
    for (int idx = tid; idx < n_items; idx += 128) {
        const int rg = (int)(((uint64_t)(uint32_t)idx * (uint64_t)bpr_mul) >> (32 + bpr_shr));
        const int kbx = idx - rg * bpr;

        int64_t blk_idx[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            int r = rg * ROWS + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1;
            blk_idx[i] = (int64_t)(row0 + r) * bpr + kbx;
        }
        float dots[NCOLS][ROWS];
        ptq2_planar_block_dot<NCOLS, ROWS>(qs, scales, blk_idx, ycol, kbx, bpr, dots);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                partials[(j * rows_per_cta + rg * ROWS + i) * bprp + kbx] = dots[j][i];
            }
        }
        if constexpr (HAS_GATE) {
            ptq2_planar_block_dot<NCOLS, ROWS>(gate_qs, gate_scales, blk_idx, ycol, kbx, bpr, dots);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    partials_gate[(j * rows_per_cta + rg * ROWS + i) * bprp + kbx] = dots[j][i];
                }
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int w = warp; w < rows_per_cta * NCOLS; w += 4) {
        const int j = w / rows_per_cta;
        const int r = w - j * rows_per_cta;
        const int row = row0 + r;
        float sum = 0.0f;
        float sum_g = 0.0f;
        for (int kbx = lane; kbx < bpr; kbx += WARP_SIZE) {
            sum += partials[(j * rows_per_cta + r) * bprp + kbx];
            if constexpr (HAS_GATE) {
                sum_g += partials_gate[(j * rows_per_cta + r) * bprp + kbx];
            }
        }
        sum = warp_reduce_sum(sum);
        if constexpr (HAS_GATE) {
            sum_g = warp_reduce_sum(sum_g);
        }
        if (lane == 0 && row < N) {
            float res = sum;
            if constexpr (HAS_GATE) {
                res = (sum_g / (1.0f + __expf(-sum_g))) * sum;
            }
            dst[(int64_t)j * N + row] = __float2bfloat16(res);
        }
    }
}

static void make_fastdiv(uint32_t d, uint32_t & mul, uint32_t & shr) {
    if (d <= 1) {
        mul = 1;
        shr = 0;
        return;
    }
    uint32_t l = 0;
    while ((1u << l) < d) ++l;
    shr = l;
    uint64_t m = ((1ULL << (32 + l)) + d - 1) / d;
    if (m >= (1ULL << 32)) {
        shr = l - 1;
        m = ((1ULL << (32 + shr)) + d - 1) / d;
    }
    mul = (uint32_t)m;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4 * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Zero-SMEM, 8-lane sub-warp PTQ2 MMVQ for M=1..8 (100% lane utilization for all K % 1024 == 0).
template <int NCOLS, int ROWS, bool HAS_GATE, bool USE_CS>
__launch_bounds__(128)
__global__ void mul_mat_vec_ptq2_sw8_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint4 * __restrict__ gqs,
    const __half * __restrict__ gscales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N
) {
    const int sub = threadIdx.x >> 3;     // 0..15
    const int slane = threadIdx.x & 7;    // 0..7
    const int row0 = (blockIdx.x * 16 + sub) * ROWS;
    if (row0 >= N) {
        return;
    }

    const int64_t col_stride = (int64_t)bpr * 128 * 9 / 8;
    const uint8_t * ycol[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        ycol[j] = vy + j * col_stride;
    }

    float sum[NCOLS][ROWS];
    float sum_g[NCOLS][ROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            sum[j][i] = 0.0f;
            sum_g[j][i] = 0.0f;
        }
    }

    int64_t row_base[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int r = (row0 + i < N) ? (row0 + i) : (N - 1);
        row_base[i] = (int64_t)r * bpr;
    }

    for (int kbx = slane; kbx < bpr; kbx += 8) {
        int4 dsraw[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            dsraw[j] = __ldg((const int4 *)ycol[j] + 8 * bpr + kbx);
        }

        auto do_mat = [&](const uint4 * mq, const __half * ms, float (&out_acc)[NCOLS][ROWS]) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int64_t bi = row_base[i] + kbx;
                const uint4 w0 = USE_CS ? ld_cs_u4(mq + bi * 2 + 0) : __ldg(mq + bi * 2 + 0);
                const uint4 w1 = USE_CS ? ld_cs_u4(mq + bi * 2 + 1) : __ldg(mq + bi * 2 + 1);
                const float dw = __half2float(__ldg(ms + bi));
                float acc[NCOLS];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t wa = (s == 0) ? w0.x : ((s == 1) ? w0.z : ((s == 2) ? w1.x : w1.z));
                    const uint32_t wb = (s == 0) ? w0.y : ((s == 1) ? w0.w : ((s == 2) ? w1.y : w1.w));
                    const uint32_t qa0 = wa & 0x03030303u;
                    const uint32_t qa1 = (wa >> 2) & 0x03030303u;
                    const uint32_t qa2 = (wa >> 4) & 0x03030303u;
                    const uint32_t qa3 = (wa >> 6) & 0x03030303u;
                    const uint32_t qb0 = wb & 0x03030303u;
                    const uint32_t qb1 = (wb >> 2) & 0x03030303u;
                    const uint32_t qb2 = (wb >> 4) & 0x03030303u;
                    const uint32_t qb3 = (wb >> 6) & 0x03030303u;
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const int4 a0 = __ldg((const int4 *)ycol[j] + (2 * s + 0) * bpr + kbx);
                        const int4 a1 = __ldg((const int4 *)ycol[j] + (2 * s + 1) * bpr + kbx);
                        int sumi = 0;
                        sumi = dp4a_us(qa0, a0.x, sumi);
                        sumi = dp4a_us(qa1, a0.y, sumi);
                        sumi = dp4a_us(qa2, a0.z, sumi);
                        sumi = dp4a_us(qa3, a0.w, sumi);
                        sumi = dp4a_us(qb0, a1.x, sumi);
                        sumi = dp4a_us(qb1, a1.y, sumi);
                        sumi = dp4a_us(qb2, a1.z, sumi);
                        sumi = dp4a_us(qb3, a1.w, sumi);
                        const __half2 ds = ((const __half2 *)&dsraw[j])[s];
                        const float d8 = __low2float(ds);
                        const int isum = (int)__half_as_short(__high2half(ds));
                        acc[j] = __fmaf_rn(d8, (float)(sumi - isum), acc[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    out_acc[j][i] = __fmaf_rn(dw, acc[j], out_acc[j][i]);
                }
            }
        };

        do_mat(qs, scales, sum);
        if constexpr (HAS_GATE) {
            do_mat(gqs, gscales, sum_g);
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            float v = sum[j][i];
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, 8);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, 8);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, 8);
            float vg = 0.0f;
            if constexpr (HAS_GATE) {
                vg = sum_g[j][i];
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 4, 8);
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 2, 8);
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 1, 8);
            }
            if (slane == 0 && row0 + i < N) {
                float res = HAS_GATE ? ((vg / (1.0f + __expf(-vg))) * v) : v;
                dst[(int64_t)j * N + row0 + i] = __float2bfloat16(res);
            }
        }
    }
}

template <int NCOLS, bool HAS_GATE>
static void launch_ptq2_mmvq(
    const uint4 * qs, const __half * scales,
    const uint4 * gate_qs, const __half * gate_scales,
    const uint8_t * vy,
    __nv_bfloat16 * dst, int K, int N, cudaStream_t stream
) {
    const int bpr = K >> 7;
    if constexpr (NCOLS == 1) {
        if constexpr (HAS_GATE) {
            const int grid = (N + 15) >> 4;
            mul_mat_vec_ptq2_sw8_kernel<1, 1, true, true><<<grid, 128, 0, stream>>>(
                qs, scales, gate_qs, gate_scales, vy, dst, bpr, N);
        } else if (N >= 65536) {
            const int grid = (N + 31) >> 5;
            mul_mat_vec_ptq2_sw8_kernel<1, 2, false, false><<<grid, 128, 0, stream>>>(
                qs, scales, gate_qs, gate_scales, vy, dst, bpr, N);
        } else if (bpr > 64) {
            const int grid = (N + 63) >> 6;
            mul_mat_vec_ptq2_sw8_kernel<1, 4, false, true><<<grid, 128, 0, stream>>>(
                qs, scales, gate_qs, gate_scales, vy, dst, bpr, N);
        } else {
            const int grid = (N + 31) >> 5;
            mul_mat_vec_ptq2_sw8_kernel<1, 2, false, true><<<grid, 128, 0, stream>>>(
                qs, scales, gate_qs, gate_scales, vy, dst, bpr, N);
        }
        return;
    }
    // M = 2..8: zero-SMEM 8-lane sub-warp kernel (ROWS=1 keeps register pressure low and streams weights once).
    const int grid = (N + 15) >> 4;
    mul_mat_vec_ptq2_sw8_kernel<NCOLS, 1, HAS_GATE, true><<<grid, 128, 0, stream>>>(
        qs, scales, gate_qs, gate_scales, vy, dst, bpr, N);
}

// ---------------------------------------------------------------------------
// 7. PTQ2 Dequantize -> BF16 (vectorized STG.E.128 for prefill M > 8 + cuBLAS)
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void ptq2_dequant_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    __nv_bfloat16 * __restrict__ out,
    const int64_t nb
) {
    // 8 threads per 128-weight block -> 1 thread per uint32 (16 weights = 32B = 2 x uint4)
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = gid >> 3;
    if (ib >= nb) {
        return;
    }
    const float d = __half2float(__ldg(scales + ib));
    const __nv_bfloat16 lut[4] = {
        __float2bfloat16(-d),
        __float2bfloat16(0.0f),
        __float2bfloat16(d),
        __float2bfloat16(0.0f),
    };
    const uint32_t w = __ldg(qs + gid);
    uint4 out0, out1;
    __nv_bfloat16 * p0 = reinterpret_cast<__nv_bfloat16 *>(&out0);
    __nv_bfloat16 * p1 = reinterpret_cast<__nv_bfloat16 *>(&out1);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t q = (w >> (2 * p)) & 0x03030303u;
        p0[p * 4 + 0] = lut[(q >> 0) & 3u];
        p0[p * 4 + 1] = lut[(q >> 8) & 3u];
        p0[p * 4 + 2] = lut[(q >> 16) & 3u];
        p0[p * 4 + 3] = lut[(q >> 24) & 3u];
    }
#pragma unroll
    for (int p = 2; p < 4; ++p) {
        const uint32_t q = (w >> (2 * p)) & 0x03030303u;
        p1[(p - 2) * 4 + 0] = lut[(q >> 0) & 3u];
        p1[(p - 2) * 4 + 1] = lut[(q >> 8) & 3u];
        p1[(p - 2) * 4 + 2] = lut[(q >> 16) & 3u];
        p1[(p - 2) * 4 + 3] = lut[(q >> 24) & 3u];
    }
    uint4 * dst = reinterpret_cast<uint4 *>(out) + gid * 2;
    dst[0] = out0;
    dst[1] = out1;
}

// ---------------------------------------------------------------------------
// 8. Fused FWHT-1024 + Planar Q8_1 Quantize (8 warps/CTA, 4 elems/thread, SMEM)
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS>
__launch_bounds__(256, 2)
__global__ void fused_fwht_1024_q8_pt_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t K
) {
    constexpr int N = 1024;
    constexpr float SCALE = 0.03125f;

    const int n_blk_1024 = (int)(K >> 10);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_1024) {
        return;
    }
    const int64_t row = r / n_blk_1024;
    const int blk = (int)(r - row * n_blk_1024);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem[N];

    const __nv_bfloat16 * s_row = src + r * N;
    const uint2 sv = __ldg(reinterpret_cast<const uint2 *>(s_row + tid * 4));
    const __nv_bfloat162 * s2 = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float2 f01 = __bfloat1622float2(s2[0]);
    float2 f23 = __bfloat1622float2(s2[1]);
    float v0 = f01.x * SCALE;
    float v1 = f01.y * SCALE;
    float v2 = f23.x * SCALE;
    float v3 = f23.y * SCALE;

    if constexpr (HAS_SIGNS) {
        const float4 sg = __ldg(reinterpret_cast<const float4 *>(signs + blk * N + tid * 4));
        v0 *= sg.x;
        v1 *= sg.y;
        v2 *= sg.z;
        v3 *= sg.w;
    }

    // Stages 0 & 1 (strides 1 and 2) in-register
    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
    }

    // Stages 2..6 (strides 4, 8, 16, 32, 64) via warp shuffles (only 20 shuffles total)
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, v0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, v1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, v2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, v3, h, WARP_SIZE);
        const bool lo = (lane & h) == 0;
        v0 = lo ? (v0 + o0) : (o0 - v0);
        v1 = lo ? (v1 + o1) : (o1 - v1);
        v2 = lo ? (v2 + o2) : (o2 - v2);
        v3 = lo ? (v3 + o3) : (o3 - v3);
    }

    smem[tid * 4 + 0] = v0;
    smem[tid * 4 + 1] = v1;
    smem[tid * 4 + 2] = v2;
    smem[tid * 4 + 3] = v3;
    __syncthreads();

    // Stages 7..9 (strides 128, 256, 512) in-register on 128 threads (bank-conflict-free)
    if (tid < 128) {
        float u0 = smem[tid + 0 * 128];
        float u1 = smem[tid + 1 * 128];
        float u2 = smem[tid + 2 * 128];
        float u3 = smem[tid + 3 * 128];
        float u4 = smem[tid + 4 * 128];
        float u5 = smem[tid + 5 * 128];
        float u6 = smem[tid + 6 * 128];
        float u7 = smem[tid + 7 * 128];
        // stride 128
        float b0 = u0 + u1, b1 = u0 - u1;
        float b2 = u2 + u3, b3 = u2 - u3;
        float b4 = u4 + u5, b5 = u4 - u5;
        float b6 = u6 + u7, b7 = u6 - u7;
        // stride 256
        float c0 = b0 + b2, c2 = b0 - b2;
        float c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6;
        float c5 = b5 + b7, c7 = b5 - b7;
        // stride 512
        smem[tid + 0 * 128] = c0 + c4;
        smem[tid + 4 * 128] = c0 - c4;
        smem[tid + 1 * 128] = c1 + c5;
        smem[tid + 5 * 128] = c1 - c5;
        smem[tid + 2 * 128] = c2 + c6;
        smem[tid + 6 * 128] = c2 - c6;
        smem[tid + 3 * 128] = c3 + c7;
        smem[tid + 7 * 128] = c3 - c7;
    }
    __syncthreads();

    // Quantize to unified Q8_128 (plane-major for M<=2 / bpr%4!=0, TC-packed for M>=3 && bpr%4==0)
    const int64_t nblk128 = K >> 7;
    const int cpad = q8_pt_cpad((int)M);
    const int64_t kb = (int64_t)blk * 8 + warp;
    const float * sm_blk = smem + warp * 128;
    quantize_store_q8_128_warp(
        sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
        vy, nblk128, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 9. Vectorized Fused Residual Add + RMSNorm -> BF16 (uint4 = 8x bf16 loads!)
// ---------------------------------------------------------------------------
template <bool HAS_RESIDUAL>
__launch_bounds__(256, 4)
__global__ void fused_add_rmsnorm_bf16_kernel(
    __nv_bfloat16 * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ delta,
    const float * __restrict__ weight,
    __nv_bfloat16 * __restrict__ out,
    const int K,
    const float eps
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    uint4 * h_v = reinterpret_cast<uint4 *>(hidden + (int64_t)tok * K);
    const uint4 * d_v = HAS_RESIDUAL ? reinterpret_cast<const uint4 *>(delta + (int64_t)tok * K) : nullptr;
    const float4 * w_v = reinterpret_cast<const float4 *>(weight);
    uint4 * o_v = reinterpret_cast<uint4 *>(out + (int64_t)tok * K);
    const int n_vec = K >> 3; // K / 8

    float sq = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 hv = h_v[i];
        __nv_bfloat162 * h2 = reinterpret_cast<__nv_bfloat162 *>(&hv);
        if constexpr (HAS_RESIDUAL) {
            const uint4 dv = __ldg(d_v + i);
            const __nv_bfloat162 * d2 = reinterpret_cast<const __nv_bfloat162 *>(&dv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 hf = __bfloat1622float2(h2[k]);
                float2 df = __bfloat1622float2(d2[k]);
                hf.x += df.x;
                hf.y += df.y;
                sq += hf.x * hf.x + hf.y * hf.y;
                h2[k] = __float22bfloat162_rn(hf);
            }
            h_v[i] = hv;
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 hf = __bfloat1622float2(h2[k]);
                sq += hf.x * hf.x + hf.y * hf.y;
            }
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float warp_sq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? warp_sq[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) warp_sq[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    const float rrms = warp_sq[0];
    for (int i = tid; i < n_vec; i += 256) {
        uint4 hv = h_v[i];
        const __nv_bfloat162 * h2 = reinterpret_cast<const __nv_bfloat162 *>(&hv);
        const float4 w0 = __ldg(w_v + 2 * i + 0);
        const float4 w1 = __ldg(w_v + 2 * i + 1);
        uint4 ov;
        __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&ov);
        float2 f0 = __bfloat1622float2(h2[0]);
        float2 f1 = __bfloat1622float2(h2[1]);
        float2 f2 = __bfloat1622float2(h2[2]);
        float2 f3 = __bfloat1622float2(h2[3]);
        o2[0] = __float22bfloat162_rn(make_float2(f0.x * rrms * w0.x, f0.y * rrms * w0.y));
        o2[1] = __float22bfloat162_rn(make_float2(f1.x * rrms * w0.z, f1.y * rrms * w0.w));
        o2[2] = __float22bfloat162_rn(make_float2(f2.x * rrms * w1.x, f2.y * rrms * w1.y));
        o2[3] = __float22bfloat162_rn(make_float2(f3.x * rrms * w1.z, f3.y * rrms * w1.w));
        o_v[i] = ov;
    }
}

// ---------------------------------------------------------------------------
// 10. Fused GDN Gated RMSNorm + Optional [rep=3, nk=16] -> [nk=16, rep=3] Permute
// ---------------------------------------------------------------------------
__launch_bounds__(128, 4)
__global__ void fused_gdn_norm_gate_perm_bf16_kernel(
    const __nv_bfloat16 * __restrict__ gdn_out, // [T, 48, 128]
    const __nv_bfloat16 * __restrict__ z,       // [T, 48, 128]
    const float * __restrict__ ssm_norm_w,      // [128]
    __nv_bfloat16 * __restrict__ out,           // [T, 6144]
    const float eps,
    const int num_v_heads,
    const int num_k_heads,
    const bool permute_grouped
) {
    // 1 warp per (token, v_head), 4 warps per CTA; each lane handles 4 elements of d=128.
    const int head_idx = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int total_heads = blockIdx.y * num_v_heads;
    (void)total_heads;
    const int tok = blockIdx.y;
    const int hv = head_idx;
    if (hv >= num_v_heads) return;
    const int lane = threadIdx.x & 31;

    const int64_t in_base = ((int64_t)tok * num_v_heads + hv) * 128;
    const __nv_bfloat16 * g_ptr = gdn_out + in_base;
    const __nv_bfloat16 * z_ptr = z + in_base;

    float gv[4], zv[4];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = lane * 4 + k;
        gv[k] = __bfloat162float(__ldg(g_ptr + idx));
        zv[k] = __bfloat162float(__ldg(z_ptr + idx));
        sq += gv[k] * gv[k];
    }
    sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    int out_hv = hv;
    if (permute_grouped) {
        const int rep = num_v_heads / num_k_heads; // 3
        const int r = hv / num_k_heads;
        const int hk = hv - r * num_k_heads;
        out_hv = hk * rep + r;
    }
    __nv_bfloat16 * o_ptr = out + ((int64_t)tok * num_v_heads + out_hv) * 128;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = lane * 4 + k;
        const float w = __ldg(ssm_norm_w + idx);
        const float silu_z = zv[k] / (1.0f + __expf(-zv[k]));
        o_ptr[idx] = __float2bfloat16(gv[k] * rrms * w * silu_z);
    }
}

// ---------------------------------------------------------------------------
// 11. Fast Small-N Multi-Col BF16 GEMV for ssm_alpha_beta (N=96, K=5120, M<=8)
//     1 CTA/row (grid=96 = exact 6 full waves on AGX, 12 on Nano), 4 warps split-K,
//     optional fused (hidden * rrms * norm_w) so GDN layers never write BF16 normed!
// ---------------------------------------------------------------------------
template <int M, bool FUSE_NORM>
__launch_bounds__(128, 6)
__global__ void small_bf16_gemv_v3_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, K] (hidden if FUSE_NORM else normed)
    const float * __restrict__ rrms,           // [M] or nullptr
    const float * __restrict__ norm_w,         // [K] or nullptr
    const __nv_bfloat16 * __restrict__ w,      // [N, K]
    __nv_bfloat16 * __restrict__ out,          // [M, N]
    const int N,
    const int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4 * wv = reinterpret_cast<const uint4 *>(w + (int64_t)row * K);
    const float4 * nwv = FUSE_NORM ? reinterpret_cast<const float4 *>(norm_w) : nullptr;
    const int n_vec = K >> 3;

    float sum[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sum[m] = 0.0f;

    for (int i = tid; i < n_vec; i += 128) {
        const uint4 wa = ld_cs_u4(wv + i);
        const __nv_bfloat162 * w2 = reinterpret_cast<const __nv_bfloat162 *>(&wa);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]), wf3 = __bfloat1622float2(w2[3]);
        if constexpr (FUSE_NORM) {
            const float4 nw0 = __ldg(nwv + 2 * i + 0);
            const float4 nw1 = __ldg(nwv + 2 * i + 1);
            wf0.x *= nw0.x; wf0.y *= nw0.y;
            wf1.x *= nw0.z; wf1.y *= nw0.w;
            wf2.x *= nw1.x; wf2.y *= nw1.y;
            wf3.x *= nw1.z; wf3.y *= nw1.w;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xa = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * K) + i);
            const __nv_bfloat162 * x2 = reinterpret_cast<const __nv_bfloat162 *>(&xa);
            const float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
            const float2 xf2 = __bfloat1622float2(x2[2]), xf3 = __bfloat1622float2(x2[3]);
            sum[m] = __fmaf_rn(xf0.x, wf0.x, sum[m]); sum[m] = __fmaf_rn(xf0.y, wf0.y, sum[m]);
            sum[m] = __fmaf_rn(xf1.x, wf1.x, sum[m]); sum[m] = __fmaf_rn(xf1.y, wf1.y, sum[m]);
            sum[m] = __fmaf_rn(xf2.x, wf2.x, sum[m]); sum[m] = __fmaf_rn(xf2.y, wf2.y, sum[m]);
            sum[m] = __fmaf_rn(xf3.x, wf3.x, sum[m]); sum[m] = __fmaf_rn(xf3.y, wf3.y, sum[m]);
        }
    }
    __shared__ float sm[4][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s = warp_reduce_sum(sum[m]);
        if (lane == 0) sm[warp][m] = s;
    }
    __syncthreads();
    if (tid < M) {
        float tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if constexpr (FUSE_NORM) {
            tot *= rrms[tid];
        }
        out[(int64_t)tid * N + row] = __float2bfloat16(tot);
    }
}

template <bool FUSE_NORM>
static void launch_small_bf16_gemv_v3(
    const __nv_bfloat16 * x, const float * rrms, const float * norm_w,
    const __nv_bfloat16 * w, __nv_bfloat16 * out, int M, int N, int K, cudaStream_t stream
) {
    switch (M) {
        case 1: small_bf16_gemv_v3_kernel<1, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 2: small_bf16_gemv_v3_kernel<2, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 3: small_bf16_gemv_v3_kernel<3, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 4: small_bf16_gemv_v3_kernel<4, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 5: small_bf16_gemv_v3_kernel<5, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 6: small_bf16_gemv_v3_kernel<6, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 7: small_bf16_gemv_v3_kernel<7, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
        case 8: small_bf16_gemv_v3_kernel<8, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w, out, N, K); break;
    }
}

// ---------------------------------------------------------------------------
// 11b. Fast Small-N Q8_G128 (group-128 int8 + FP16 scale) GEMV/GEMM for ssm_alpha_beta
//      2x lower weight memory & bandwidth than BF16 (22.85 MiB vs 45.00 MiB across 48 GDN layers),
//      supports both M <= 8 (decode) and M > 8 (prefill256) with optional fused RMSNorm.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint2 ld_cs_u2_q8(const uint2 * ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

template <int M, bool FUSE_NORM>
__launch_bounds__(128, 6)
__global__ void small_q8_g128_gemv_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, K]
    const float * __restrict__ rrms,           // [M] or nullptr
    const float * __restrict__ norm_w,         // [K] or nullptr
    const int8_t * __restrict__ w_qs,          // [N, K]
    const __half * __restrict__ w_scales,      // [N, K/128]
    __nv_bfloat16 * __restrict__ out,          // [M, N]
    const int N,
    const int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint2 * qv = reinterpret_cast<const uint2 *>(w_qs + (int64_t)row * K);
    const __half * sv = w_scales + (int64_t)row * (K >> 7);
    const float4 * nwv = FUSE_NORM ? reinterpret_cast<const float4 *>(norm_w) : nullptr;
    const int n_vec = K >> 3;

    float sum[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sum[m] = 0.0f;

    for (int i = tid; i < n_vec; i += 128) {
        const uint2 qa = ld_cs_u2_q8(qv + i);
        const int8_t * qb = reinterpret_cast<const int8_t *>(&qa);
        const float d = __half2float(__ldg(sv + (i >> 4)));
        float wf0 = (float)qb[0] * d, wf1 = (float)qb[1] * d;
        float wf2 = (float)qb[2] * d, wf3 = (float)qb[3] * d;
        float wf4 = (float)qb[4] * d, wf5 = (float)qb[5] * d;
        float wf6 = (float)qb[6] * d, wf7 = (float)qb[7] * d;
        if constexpr (FUSE_NORM) {
            const float4 nw0 = __ldg(nwv + 2 * i + 0);
            const float4 nw1 = __ldg(nwv + 2 * i + 1);
            wf0 *= nw0.x; wf1 *= nw0.y; wf2 *= nw0.z; wf3 *= nw0.w;
            wf4 *= nw1.x; wf5 *= nw1.y; wf6 *= nw1.z; wf7 *= nw1.w;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xa = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * K) + i);
            const __nv_bfloat162 * x2 = reinterpret_cast<const __nv_bfloat162 *>(&xa);
            const float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
            const float2 xf2 = __bfloat1622float2(x2[2]), xf3 = __bfloat1622float2(x2[3]);
            sum[m] = __fmaf_rn(xf0.x, wf0, sum[m]); sum[m] = __fmaf_rn(xf0.y, wf1, sum[m]);
            sum[m] = __fmaf_rn(xf1.x, wf2, sum[m]); sum[m] = __fmaf_rn(xf1.y, wf3, sum[m]);
            sum[m] = __fmaf_rn(xf2.x, wf4, sum[m]); sum[m] = __fmaf_rn(xf2.y, wf5, sum[m]);
            sum[m] = __fmaf_rn(xf3.x, wf6, sum[m]); sum[m] = __fmaf_rn(xf3.y, wf7, sum[m]);
        }
    }
    __shared__ float sm[4][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s = warp_reduce_sum(sum[m]);
        if (lane == 0) sm[warp][m] = s;
    }
    __syncthreads();
    if (tid < M) {
        float tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if constexpr (FUSE_NORM) {
            tot *= rrms[tid];
        }
        out[(int64_t)tid * N + row] = __float2bfloat16(tot);
    }
}

template <bool FUSE_NORM>
__launch_bounds__(128, 4)
__global__ void small_q8_g128_gemm_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, K]
    const float * __restrict__ rrms,           // [M] or nullptr
    const float * __restrict__ norm_w,         // [K] or nullptr
    const int8_t * __restrict__ w_qs,          // [N, K]
    const __half * __restrict__ w_scales,      // [N, K/128]
    __nv_bfloat16 * __restrict__ out,          // [M, N]
    const int M,
    const int N,
    const int K
) {
    constexpr int MT = 16;
    const int m0 = blockIdx.x * MT;
    const int row = blockIdx.y;
    const int m_cnt = (M - m0 < MT) ? (M - m0) : MT;
    if (m_cnt <= 0 || row >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint2 * qv = reinterpret_cast<const uint2 *>(w_qs + (int64_t)row * K);
    const __half * sv = w_scales + (int64_t)row * (K >> 7);
    const float4 * nwv = FUSE_NORM ? reinterpret_cast<const float4 *>(norm_w) : nullptr;
    const int n_vec = K >> 3;

    float sum[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) sum[m] = 0.0f;

    for (int i = tid; i < n_vec; i += 128) {
        const uint2 qa = __ldg(qv + i);
        const int8_t * qb = reinterpret_cast<const int8_t *>(&qa);
        const float d = __half2float(__ldg(sv + (i >> 4)));
        float wf0 = (float)qb[0] * d, wf1 = (float)qb[1] * d;
        float wf2 = (float)qb[2] * d, wf3 = (float)qb[3] * d;
        float wf4 = (float)qb[4] * d, wf5 = (float)qb[5] * d;
        float wf6 = (float)qb[6] * d, wf7 = (float)qb[7] * d;
        if constexpr (FUSE_NORM) {
            const float4 nw0 = __ldg(nwv + 2 * i + 0);
            const float4 nw1 = __ldg(nwv + 2 * i + 1);
            wf0 *= nw0.x; wf1 *= nw0.y; wf2 *= nw0.z; wf3 *= nw0.w;
            wf4 *= nw1.x; wf5 *= nw1.y; wf6 *= nw1.z; wf7 *= nw1.w;
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mc = (m < m_cnt) ? (m0 + m) : (M - 1);
            const uint4 xa = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)mc * K) + i);
            const __nv_bfloat162 * x2 = reinterpret_cast<const __nv_bfloat162 *>(&xa);
            const float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
            const float2 xf2 = __bfloat1622float2(x2[2]), xf3 = __bfloat1622float2(x2[3]);
            sum[m] = __fmaf_rn(xf0.x, wf0, sum[m]); sum[m] = __fmaf_rn(xf0.y, wf1, sum[m]);
            sum[m] = __fmaf_rn(xf1.x, wf2, sum[m]); sum[m] = __fmaf_rn(xf1.y, wf3, sum[m]);
            sum[m] = __fmaf_rn(xf2.x, wf4, sum[m]); sum[m] = __fmaf_rn(xf2.y, wf5, sum[m]);
            sum[m] = __fmaf_rn(xf3.x, wf6, sum[m]); sum[m] = __fmaf_rn(xf3.y, wf7, sum[m]);
        }
    }
    __shared__ float sm[4][MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_reduce_sum(sum[m]);
        if (lane == 0) sm[warp][m] = s;
    }
    __syncthreads();
    if (tid < m_cnt) {
        float tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if constexpr (FUSE_NORM) {
            tot *= rrms[m0 + tid];
        }
        out[(int64_t)(m0 + tid) * N + row] = __float2bfloat16(tot);
    }
}

template <bool FUSE_NORM>
static void launch_small_q8_g128(
    const __nv_bfloat16 * x, const float * rrms, const float * norm_w,
    const int8_t * w_qs, const __half * w_scales, __nv_bfloat16 * out,
    int M, int N, int K, cudaStream_t stream
) {
    if (M > 8) {
        dim3 grid((unsigned)((M + 15) >> 4), (unsigned)N);
        small_q8_g128_gemm_kernel<FUSE_NORM><<<grid, 128, 0, stream>>>(
            x, rrms, norm_w, w_qs, w_scales, out, M, N, K
        );
        return;
    }
    switch (M) {
        case 1: small_q8_g128_gemv_kernel<1, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 2: small_q8_g128_gemv_kernel<2, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 3: small_q8_g128_gemv_kernel<3, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 4: small_q8_g128_gemv_kernel<4, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 5: small_q8_g128_gemv_kernel<5, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 6: small_q8_g128_gemv_kernel<6, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 7: small_q8_g128_gemv_kernel<7, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
        case 8: small_q8_g128_gemv_kernel<8, FUSE_NORM><<<N, 128, 0, stream>>>(x, rrms, norm_w, w_qs, w_scales, out, N, K); break;
    }
}

// ---------------------------------------------------------------------------
// 12. Fused Full-Attention Q/K RMSNorm + Partial RoPE + Paged KV Write + Gate Split
// ---------------------------------------------------------------------------
// Supports head_dim = 256, rope_dim = 64 (half = 32 = WARP_SIZE).
// Grid: (num_heads + num_kv_heads, T), Block: 32 threads (1 warp per head).
template <typename KVT>
__launch_bounds__(32, 8)
__global__ void fused_qk_norm_rope_kv_write_bf16_kernel(
    const __nv_bfloat16 * __restrict__ qkv_all,   // [T, num_heads*512 + 2*num_kv_heads*256]
    const float * __restrict__ q_norm_w,          // [256]
    const float * __restrict__ k_norm_w,          // [256]
    const float * __restrict__ cos_buf,           // [T, 32]
    const float * __restrict__ sin_buf,           // [T, 32]
    const int64_t * __restrict__ slots,           // [T]
    __nv_bfloat16 * __restrict__ q_out,           // [T, num_heads, 256]
    __nv_bfloat16 * __restrict__ gate_out,        // [T, num_heads * 256]
    KVT * __restrict__ k_cache,                   // [num_pages, page_size, num_kv_heads, 256]
    KVT * __restrict__ v_cache,                   // [num_pages, page_size, num_kv_heads, 256]
    const int num_heads,
    const int num_kv_heads,
    const int page_size,
    const int64_t kc_stride_p,
    const int64_t kc_stride_t,
    const int64_t kc_stride_h,
    const float eps
) {
    constexpr int HD = 256;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;

    const int q_w = num_heads * HD * 2;
    const int kv_w = num_kv_heads * HD;
    const int total_w = q_w + 2 * kv_w;
    const __nv_bfloat16 * row = qkv_all + (int64_t)tok * total_w;

    const float c = __ldg(cos_buf + (int64_t)tok * 32 + lane);
    const float s = __ldg(sin_buf + (int64_t)tok * 32 + lane);

    if (h < num_heads) {
        // Q head + gate copy
        const __nv_bfloat16 * q_src = row + h * (2 * HD);
        const __nv_bfloat16 * g_src = q_src + HD;
        __nv_bfloat16 * q_dst = q_out + ((int64_t)tok * num_heads + h) * HD;
        __nv_bfloat16 * g_dst = gate_out + ((int64_t)tok * num_heads + h) * HD;

        float qv[8];
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            const float x = __bfloat162float(__ldg(q_src + idx));
            qv[k] = x;
            sq += x * x;
            g_dst[idx] = __ldg(g_src + idx);
        }
        sq = warp_reduce_sum(sq);
        const float rrms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            qv[k] = qv[k] * rrms * __ldg(q_norm_w + idx);
        }
        // Partial RoPE on first 64 dims: k=0 is [0..31], k=1 is [32..63]
        const float x1 = qv[0];
        const float x2 = qv[1];
        qv[0] = x1 * c - x2 * s;
        qv[1] = x2 * c + x1 * s;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_dst[k * 32 + lane] = __float2bfloat16(qv[k]);
        }
    } else {
        // K head norm + partial RoPE + paged K/V cache write (BF16 or FP8 E4M3)
        const int64_t slot = slots[tok];
        if (slot < 0) return;
        const int hkv = h - num_heads;
        const __nv_bfloat16 * k_src = row + q_w + hkv * HD;
        const __nv_bfloat16 * v_src = row + q_w + kv_w + hkv * HD;

        const int64_t page = slot / page_size;
        const int64_t off = slot - page * page_size;
        const int64_t cache_base = page * kc_stride_p + off * kc_stride_t + hkv * kc_stride_h;
        KVT * kc_dst = k_cache + cache_base;
        KVT * vc_dst = v_cache + cache_base;

        float kv[8];
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            const float x = __bfloat162float(__ldg(k_src + idx));
            kv[k] = x;
            sq += x * x;
            const __nv_bfloat16 v_bf16 = __ldg(v_src + idx);
            if constexpr (std::is_same_v<KVT, __nv_fp8_e4m3>) {
                vc_dst[idx] = __nv_fp8_e4m3(__bfloat162float(v_bf16));
            } else {
                vc_dst[idx] = v_bf16;
            }
        }
        sq = warp_reduce_sum(sq);
        const float rrms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            kv[k] = kv[k] * rrms * __ldg(k_norm_w + idx);
        }
        const float x1 = kv[0];
        const float x2 = kv[1];
        kv[0] = x1 * c - x2 * s;
        kv[1] = x2 * c + x1 * s;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (std::is_same_v<KVT, __nv_fp8_e4m3>) {
                kc_dst[k * 32 + lane] = __nv_fp8_e4m3(kv[k]);
            } else {
                kc_dst[k * 32 + lane] = __float2bfloat16(kv[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Fused Attention Output Sigmoid Gate -> BF16 (vectorized uint4 = 8x bf16)
// ---------------------------------------------------------------------------
__launch_bounds__(256, 4)
__global__ void fused_attn_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16 * __restrict__ attn_out,
    const __nv_bfloat16 * __restrict__ gate,
    __nv_bfloat16 * __restrict__ out,
    const int64_t n_vec
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;
    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(attn_out) + idx);
    const uint4 gv = __ldg(reinterpret_cast<const uint4 *>(gate) + idx);
    const __nv_bfloat162 * a2 = reinterpret_cast<const __nv_bfloat162 *>(&av);
    const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
    uint4 ov;
    __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 af = __bfloat1622float2(a2[k]);
        float2 gf = __bfloat1622float2(g2[k]);
        const float sx = 1.0f / (1.0f + __expf(-gf.x));
        const float sy = 1.0f / (1.0f + __expf(-gf.y));
        o2[k] = __float22bfloat162_rn(make_float2(af.x * sx, af.y * sy));
    }
    reinterpret_cast<uint4 *>(out)[idx] = ov;
}

// ---------------------------------------------------------------------------
// 14. Aligned Q4_0 Repack + Zero-SMEM sw8 MMVQ (+ SwiGLU) + Vectorized Dequant
// ---------------------------------------------------------------------------
// Original GGUF Q4_0: 18 bytes / 32 weights = { __half d; uint8_t qs[16]; }
//   lo nibble of qs[j] -> elem j (0..15), hi nibble -> elem j+16 (16..31).
// Aligned Q4_0 per 128 weights (4 x Q4_0 blocks):
//   qs:     uint32_t[nb128 * 16] (4 x uint4 = 64B, 16-byte aligned for LDG.E.128)
//   scales: __half[nb128 * 4]    (8B)
// Each uint4 (sub-block s = 0..3, 32 weights) packs 4 uint32 words where:
//   w.x lo=0..3, hi=4..7; w.y lo=8..11, hi=12..15; w.z lo=16..19, hi=20..23; w.w lo=24..27, hi=28..31.
// Directly compatible with planar Q8_1 activations via dp4a_us(q, a, sumi) - 8 * isum!

__global__ void repack_q4_0_aligned_kernel(
    const uint8_t * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_scales,
    const int64_t nb32
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb32) return;
    const uint8_t * blk = src + ib * 18;
    uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    dst_scales[ib] = __ushort_as_half(d_bits);

    uint8_t q[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = blk[2 + j];
        q[j] = b & 0x0Fu;
        q[j + 16] = b >> 4;
    }

    uint32_t * out = dst_qs + ib * 4;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = g * 8;
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t lo = q[base + b];
            const uint32_t hi = q[base + 4 + b];
            w |= ((lo | (hi << 4)) << (8 * b));
        }
        out[g] = w;
    }
}

template <int NCOLS, int ROWS, bool HAS_GATE, int SUBW, int MIN_BLKS>
__launch_bounds__(128, MIN_BLKS)
__global__ void mul_mat_vec_q4_0_sw8_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint4 * __restrict__ gqs,
    const __half * __restrict__ gscales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N,
    const int * __restrict__ live_count
) {
    if (live_count != nullptr && __ldg(live_count) <= 0) return;
    constexpr int SUBS = 128 / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row0 = (blockIdx.x * SUBS + sub) * ROWS;
    if (row0 >= N) return;

    // 100%-coalesced loads: slane walks 32-weight sub-blocks sb=0..bpr*4-1 contiguously!
    // At M=1, SUBW=32 (1 warp/row) reads full 64B (2x 32B sectors) of scales -> 100.0% DRAM floor!
    const int n_sb = bpr * 4;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const int pstride = bpr * CPAD;
    const int4 * y_planes = reinterpret_cast<const int4 *>(vy);
    const float4 * y_d4 = reinterpret_cast<const float4 *>(vy + (int64_t)8 * pstride * 16);
    const short4 * y_isum4 = reinterpret_cast<const short4 *>(vy + (int64_t)10 * pstride * 16);

    float sum[NCOLS][ROWS];
    float sum_g[NCOLS][ROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            sum[j][i] = 0.0f;
            sum_g[j][i] = 0.0f;
        }
    }

    int64_t row_sb_base[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int r = (row0 + i < N) ? (row0 + i) : (N - 1);
        row_sb_base[i] = (int64_t)r * n_sb;
    }

    for (int sb = slane; sb < n_sb; sb += SUBW) {
        const int kbx = sb >> 2;
        const int s = sb & 3;
        uint4 wu[ROWS], wg[ROWS];
        float dwu[ROWS], dwg[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            const int64_t idx = row_sb_base[i] + sb;
            wu[i] = ld_cs_u4(qs + idx);
            uint16_t su;
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(su) : "l"(scales + idx));
            dwu[i] = __half2float(__ushort_as_half(su));
            if constexpr (HAS_GATE) {
                wg[i] = ld_cs_u4(gqs + idx);
                uint16_t sg;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sg) : "l"(gscales + idx));
                dwg[i] = __half2float(__ushort_as_half(sg));
            }
        }
        const int4 * yp0 = y_planes + ((2 * s + 0) * bpr + kbx) * CPAD;
        const int4 * yp1 = y_planes + ((2 * s + 1) * bpr + kbx) * CPAD;
        const float4 * dp = y_d4 + kbx * CPAD;
        const short4 * ip = y_isum4 + kbx * CPAD;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 a0 = __ldg(yp0 + j);
            const int4 a1 = __ldg(yp1 + j);
            const float d8 = __ldg(reinterpret_cast<const float *>(dp + j) + s);
            const int isum8 = 8 * (int)__ldg(reinterpret_cast<const short *>(ip + j) + s);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                int sumi = 0;
                sumi = dp4a_us(wu[i].x & 0x0F0F0F0Fu,        a0.x, sumi);
                sumi = dp4a_us((wu[i].x >> 4) & 0x0F0F0F0Fu, a0.y, sumi);
                sumi = dp4a_us(wu[i].y & 0x0F0F0F0Fu,        a0.z, sumi);
                sumi = dp4a_us((wu[i].y >> 4) & 0x0F0F0F0Fu, a0.w, sumi);
                sumi = dp4a_us(wu[i].z & 0x0F0F0F0Fu,        a1.x, sumi);
                sumi = dp4a_us((wu[i].z >> 4) & 0x0F0F0F0Fu, a1.y, sumi);
                sumi = dp4a_us(wu[i].w & 0x0F0F0F0Fu,        a1.z, sumi);
                sumi = dp4a_us((wu[i].w >> 4) & 0x0F0F0F0Fu, a1.w, sumi);
                sum[j][i] = __fmaf_rn(dwu[i] * d8, (float)(sumi - isum8), sum[j][i]);

                if constexpr (HAS_GATE) {
                    int sumg = 0;
                    sumg = dp4a_us(wg[i].x & 0x0F0F0F0Fu,        a0.x, sumg);
                    sumg = dp4a_us((wg[i].x >> 4) & 0x0F0F0F0Fu, a0.y, sumg);
                    sumg = dp4a_us(wg[i].y & 0x0F0F0F0Fu,        a0.z, sumg);
                    sumg = dp4a_us((wg[i].y >> 4) & 0x0F0F0F0Fu, a0.w, sumg);
                    sumg = dp4a_us(wg[i].z & 0x0F0F0F0Fu,        a1.x, sumg);
                    sumg = dp4a_us((wg[i].z >> 4) & 0x0F0F0F0Fu, a1.y, sumg);
                    sumg = dp4a_us(wg[i].w & 0x0F0F0F0Fu,        a1.z, sumg);
                    sumg = dp4a_us((wg[i].w >> 4) & 0x0F0F0F0Fu, a1.w, sumg);
                    sum_g[j][i] = __fmaf_rn(dwg[i] * d8, (float)(sumg - isum8), sum_g[j][i]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            float v = sum[j][i];
            if constexpr (SUBW >= 32) v += __shfl_xor_sync(0xFFFFFFFF, v, 16, SUBW);
            if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFF, v,  8, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, SUBW);
            float vg = 0.0f;
            if constexpr (HAS_GATE) {
                vg = sum_g[j][i];
                if constexpr (SUBW >= 32) vg += __shfl_xor_sync(0xFFFFFFFF, vg, 16, SUBW);
                if constexpr (SUBW >= 16) vg += __shfl_xor_sync(0xFFFFFFFF, vg,  8, SUBW);
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 4, SUBW);
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 2, SUBW);
                vg += __shfl_xor_sync(0xFFFFFFFF, vg, 1, SUBW);
            }
            if (slane == 0 && row0 + i < N) {
                float res = HAS_GATE ? ((vg / (1.0f + __expf(-vg))) * v) : v;
                dst[(int64_t)j * N + row0 + i] = __float2bfloat16(res);
            }
        }
    }
}

template <int NCOLS, bool HAS_GATE>
static void launch_q4_0_mmvq(
    const uint4 * qs, const __half * scales,
    const uint4 * gqs, const __half * gscales,
    const uint8_t * vy, __nv_bfloat16 * dst, int K, int N,
    const int * live_count, cudaStream_t stream
) {
    const int bpr = K >> 7;
    if constexpr (NCOLS == 1) {
        constexpr int ROWS = 1;
        constexpr int SUBW = 32;
        constexpr int SUBS = 128 / SUBW;
        const int grid = (N + SUBS * ROWS - 1) / (SUBS * ROWS);
        mul_mat_vec_q4_0_sw8_kernel<NCOLS, ROWS, HAS_GATE, SUBW, 8><<<grid, 128, 0, stream>>>(
            qs, scales, gqs, gscales, vy, dst, bpr, N, live_count
        );
    } else if constexpr (!HAS_GATE && NCOLS <= 4) {
        constexpr int ROWS = 2;
        const int grid = (N + 16 * ROWS - 1) / (16 * ROWS);
        mul_mat_vec_q4_0_sw8_kernel<NCOLS, ROWS, false, 8, 4><<<grid, 128, 0, stream>>>(
            qs, scales, gqs, gscales, vy, dst, bpr, N, live_count
        );
    } else {
        constexpr int ROWS = 1;
        const int grid = (N + 16 * ROWS - 1) / (16 * ROWS);
        mul_mat_vec_q4_0_sw8_kernel<NCOLS, ROWS, HAS_GATE, 8, 4><<<grid, 128, 0, stream>>>(
            qs, scales, gqs, gscales, vy, dst, bpr, N, live_count
        );
    }
}

__launch_bounds__(256)
__global__ void q4_0_dequant_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    __nv_bfloat16 * __restrict__ out,
    const int64_t nb32
) {
    // 4 threads per 32-weight block -> 1 thread per uint32 (8 weights = 16B = 1 x uint4)
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = gid >> 2;
    if (ib >= nb32) return;
    const float d = __half2float(__ldg(scales + ib));
    const uint32_t w = __ldg(qs + gid);
    uint4 outv;
    __nv_bfloat16 * p = reinterpret_cast<__nv_bfloat16 *>(&outv);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t byte = (w >> (8 * b)) & 0xFFu;
        p[b] = __float2bfloat16(d * (float)((int)(byte & 0x0Fu) - 8));
        p[4 + b] = __float2bfloat16(d * (float)((int)(byte >> 4) - 8));
    }
    reinterpret_cast<uint4 *>(out)[gid] = outv;
}

// Fused MTP feedback: out[tok] = concat(RMSNorm(emb[tok], enorm_w), RMSNorm(h[tok], hnorm_w)) -> [T, 2*K]
__launch_bounds__(256, 4)
__global__ void fused_mtp_eh_norm_concat_bf16_kernel(
    const __nv_bfloat16 * __restrict__ emb,
    const __nv_bfloat16 * __restrict__ h,
    const float * __restrict__ enorm_w,
    const float * __restrict__ hnorm_w,
    __nv_bfloat16 * __restrict__ out,
    const int K,
    const float eps
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec = K >> 3;
    const uint4 * ev = reinterpret_cast<const uint4 *>(emb + (int64_t)tok * K);
    const uint4 * hv = reinterpret_cast<const uint4 *>(h + (int64_t)tok * K);
    const float4 * ew = reinterpret_cast<const float4 *>(enorm_w);
    const float4 * hw = reinterpret_cast<const float4 *>(hnorm_w);
    uint4 * oe = reinterpret_cast<uint4 *>(out + (int64_t)tok * (2 * K));
    uint4 * oh = reinterpret_cast<uint4 *>(out + (int64_t)tok * (2 * K) + K);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        const uint4 ea = __ldg(ev + i);
        const uint4 ha = __ldg(hv + i);
        const __nv_bfloat162 * e2 = reinterpret_cast<const __nv_bfloat162 *>(&ea);
        const __nv_bfloat162 * h2 = reinterpret_cast<const __nv_bfloat162 *>(&ha);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 ef = __bfloat1622float2(e2[k]);
            float2 hf = __bfloat1622float2(h2[k]);
            sq_e += ef.x * ef.x + ef.y * ef.y;
            sq_h += hf.x * hf.x + hf.y * hf.y;
        }
    }
    sq_e = warp_reduce_sum(sq_e);
    sq_h = warp_reduce_sum(sq_h);
    __shared__ float sm[16];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sm[warp] = sq_e;
        sm[8 + warp] = sq_h;
    }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? sm[lane] : 0.0f;
        float th = (lane < 8) ? sm[8 + lane] : 0.0f;
        te = warp_reduce_sum(te);
        th = warp_reduce_sum(th);
        if (lane == 0) {
            sm[0] = rsqrtf(te / (float)K + eps);
            sm[1] = rsqrtf(th / (float)K + eps);
        }
    }
    __syncthreads();
    const float re = sm[0];
    const float rh = sm[1];
    for (int i = tid; i < n_vec; i += 256) {
        const uint4 ea = __ldg(ev + i);
        const uint4 ha = __ldg(hv + i);
        const __nv_bfloat162 * e2 = reinterpret_cast<const __nv_bfloat162 *>(&ea);
        const __nv_bfloat162 * h2 = reinterpret_cast<const __nv_bfloat162 *>(&ha);
        const float4 ew0 = __ldg(ew + 2 * i + 0), ew1 = __ldg(ew + 2 * i + 1);
        const float4 hw0 = __ldg(hw + 2 * i + 0), hw1 = __ldg(hw + 2 * i + 1);
        uint4 oev, ohv;
        __nv_bfloat162 * oe2 = reinterpret_cast<__nv_bfloat162 *>(&oev);
        __nv_bfloat162 * oh2 = reinterpret_cast<__nv_bfloat162 *>(&ohv);
        float2 ef0 = __bfloat1622float2(e2[0]), ef1 = __bfloat1622float2(e2[1]);
        float2 ef2 = __bfloat1622float2(e2[2]), ef3 = __bfloat1622float2(e2[3]);
        oe2[0] = __float22bfloat162_rn(make_float2(ef0.x * re * ew0.x, ef0.y * re * ew0.y));
        oe2[1] = __float22bfloat162_rn(make_float2(ef1.x * re * ew0.z, ef1.y * re * ew0.w));
        oe2[2] = __float22bfloat162_rn(make_float2(ef2.x * re * ew1.x, ef2.y * re * ew1.y));
        oe2[3] = __float22bfloat162_rn(make_float2(ef3.x * re * ew1.z, ef3.y * re * ew1.w));
        oe[i] = oev;

        float2 hf0 = __bfloat1622float2(h2[0]), hf1 = __bfloat1622float2(h2[1]);
        float2 hf2 = __bfloat1622float2(h2[2]), hf3 = __bfloat1622float2(h2[3]);
        oh2[0] = __float22bfloat162_rn(make_float2(hf0.x * rh * hw0.x, hf0.y * rh * hw0.y));
        oh2[1] = __float22bfloat162_rn(make_float2(hf1.x * rh * hw0.z, hf1.y * rh * hw0.w));
        oh2[2] = __float22bfloat162_rn(make_float2(hf2.x * rh * hw1.x, hf2.y * rh * hw1.y));
        oh2[3] = __float22bfloat162_rn(make_float2(hf3.x * rh * hw1.z, hf3.y * rh * hw1.w));
        oh[i] = ohv;
    }
}

// ---------------------------------------------------------------------------
// 15. Fused GDN Norm + SiLU Gate + Head Permute + FWHT-1024 + v6 Q8_1_PT
//     Accepts strided z (eliminates z.contiguous() + gdn_norm_gate + fwht_q8!)
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS>
__launch_bounds__(256, 4)
__global__ void fused_gdn_norm_gate_perm_fwht_q8_kernel(
    const __nv_bfloat16 * __restrict__ gdn_out,  // [M, num_v_heads, 128]
    const __nv_bfloat16 * __restrict__ z,        // [M, num_v_heads*128] strided by z_row_stride
    const float * __restrict__ ssm_norm_w,       // [128]
    const float * __restrict__ signs,            // [K] or nullptr
    uint8_t * __restrict__ vy,                   // v6 odd-padded Q8_1_PT buffer
    const int64_t M,
    const int64_t z_row_stride,
    const float eps,
    const int num_v_heads,
    const int num_k_heads,
    const bool permute_grouped
) {
    // K = num_v_heads * 128 (6144 = 6 * 1024); 1 CTA = 1024 elements = 8 output heads (1 warp/head)
    const int n_blk_1024 = (num_v_heads * 128) >> 10;
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_1024) return;
    const int64_t row = r / n_blk_1024;
    const int blk = (int)(r - row * n_blk_1024);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31 -> 4 elements per thread

    const int out_h = blk * 8 + warp;
    int src_h = out_h;
    if (permute_grouped) {
        const int rep = num_v_heads / num_k_heads; // 3
        const int hk = out_h / rep;
        const int grp = out_h - hk * rep;
        src_h = grp * num_k_heads + hk;
    }

    const __nv_bfloat16 * gp = gdn_out + ((int64_t)row * num_v_heads + src_h) * 128;
    const __nv_bfloat16 * zp = z + (int64_t)row * z_row_stride + (int64_t)src_h * 128;

    const uint2 gv = __ldg(reinterpret_cast<const uint2 *>(gp + lane * 4));
    const uint2 zv = __ldg(reinterpret_cast<const uint2 *>(zp + lane * 4));
    const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
    const __nv_bfloat162 * z2 = reinterpret_cast<const __nv_bfloat162 *>(&zv);
    float2 gf01 = __bfloat1622float2(g2[0]), gf23 = __bfloat1622float2(g2[1]);
    float2 zf01 = __bfloat1622float2(z2[0]), zf23 = __bfloat1622float2(z2[1]);

    float sq = gf01.x * gf01.x + gf01.y * gf01.y + gf23.x * gf23.x + gf23.y * gf23.y;
    sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float4 nw = __ldg(reinterpret_cast<const float4 *>(ssm_norm_w + lane * 4));
    constexpr float SCALE = 0.03125f;
    float v0 = gf01.x * rrms * nw.x * (zf01.x / (1.0f + __expf(-zf01.x))) * SCALE;
    float v1 = gf01.y * rrms * nw.y * (zf01.y / (1.0f + __expf(-zf01.y))) * SCALE;
    float v2 = gf23.x * rrms * nw.z * (zf23.x / (1.0f + __expf(-zf23.x))) * SCALE;
    float v3 = gf23.y * rrms * nw.w * (zf23.y / (1.0f + __expf(-zf23.y))) * SCALE;

    if constexpr (HAS_SIGNS) {
        const float4 sg = __ldg(reinterpret_cast<const float4 *>(signs + blk * 1024 + tid * 4));
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
    }

    {
        const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, v0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, v1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, v2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, v3, h, WARP_SIZE);
        const bool lo = (lane & h) == 0;
        v0 = lo ? (v0 + o0) : (o0 - v0); v1 = lo ? (v1 + o1) : (o1 - v1);
        v2 = lo ? (v2 + o2) : (o2 - v2); v3 = lo ? (v3 + o3) : (o3 - v3);
    }

    __shared__ float smem[1024];
    smem[tid * 4 + 0] = v0; smem[tid * 4 + 1] = v1;
    smem[tid * 4 + 2] = v2; smem[tid * 4 + 3] = v3;
    __syncthreads();

    if (tid < 128) {
        float u0 = smem[tid + 0 * 128], u1 = smem[tid + 1 * 128], u2 = smem[tid + 2 * 128], u3 = smem[tid + 3 * 128];
        float u4 = smem[tid + 4 * 128], u5 = smem[tid + 5 * 128], u6 = smem[tid + 6 * 128], u7 = smem[tid + 7 * 128];
        float b0 = u0 + u1, b1 = u0 - u1, b2 = u2 + u3, b3 = u2 - u3;
        float b4 = u4 + u5, b5 = u4 - u5, b6 = u6 + u7, b7 = u6 - u7;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
        smem[tid + 0 * 128] = c0 + c4; smem[tid + 4 * 128] = c0 - c4;
        smem[tid + 1 * 128] = c1 + c5; smem[tid + 5 * 128] = c1 - c5;
        smem[tid + 2 * 128] = c2 + c6; smem[tid + 6 * 128] = c2 - c6;
        smem[tid + 3 * 128] = c3 + c7; smem[tid + 7 * 128] = c3 - c7;
    }
    __syncthreads();

    const int64_t nblk128 = num_v_heads; // (num_v_heads * 128) / 128
    const int cpad = q8_pt_cpad((int)M);
    const int64_t kb = (int64_t)blk * 8 + warp;
    const float * sm_blk = smem + warp * 128;
    quantize_store_q8_128_warp(
        sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
        vy, nblk128, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 16. Fused Attention Output Sigmoid Gate + FWHT-1024 + v6 Q8_1_PT
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS>
__launch_bounds__(256, 4)
__global__ void fused_attn_sigmoid_gate_fwht_q8_kernel(
    const __nv_bfloat16 * __restrict__ attn_out, // [M, K]
    const __nv_bfloat16 * __restrict__ gate,     // [M, K]
    const float * __restrict__ signs,            // [K] or nullptr
    uint8_t * __restrict__ vy,                   // v6 odd-padded Q8_1_PT buffer
    const int64_t M,
    const int64_t K
) {
    constexpr float SCALE = 0.03125f;
    const int n_blk_1024 = (int)(K >> 10);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_1024) return;
    const int64_t row = r / n_blk_1024;
    const int blk = (int)(r - row * n_blk_1024);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16 * ap = attn_out + r * 1024;
    const __nv_bfloat16 * gp = gate + r * 1024;
    const uint2 av = __ldg(reinterpret_cast<const uint2 *>(ap + tid * 4));
    const uint2 gv = __ldg(reinterpret_cast<const uint2 *>(gp + tid * 4));
    const __nv_bfloat162 * a2 = reinterpret_cast<const __nv_bfloat162 *>(&av);
    const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
    float2 af01 = __bfloat1622float2(a2[0]), af23 = __bfloat1622float2(a2[1]);
    float2 gf01 = __bfloat1622float2(g2[0]), gf23 = __bfloat1622float2(g2[1]);

    float v0 = af01.x / (1.0f + __expf(-gf01.x)) * SCALE;
    float v1 = af01.y / (1.0f + __expf(-gf01.y)) * SCALE;
    float v2 = af23.x / (1.0f + __expf(-gf23.x)) * SCALE;
    float v3 = af23.y / (1.0f + __expf(-gf23.y)) * SCALE;

    if constexpr (HAS_SIGNS) {
        const float4 sg = __ldg(reinterpret_cast<const float4 *>(signs + blk * 1024 + tid * 4));
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
    }

    {
        const float x0 = v0 + v1, x1 = v0 - v1, x2 = v2 + v3, x3 = v2 - v3;
        v0 = x0 + x2; v2 = x0 - x2; v1 = x1 + x3; v3 = x1 - x3;
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, v0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, v1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, v2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, v3, h, WARP_SIZE);
        const bool lo = (lane & h) == 0;
        v0 = lo ? (v0 + o0) : (o0 - v0); v1 = lo ? (v1 + o1) : (o1 - v1);
        v2 = lo ? (v2 + o2) : (o2 - v2); v3 = lo ? (v3 + o3) : (o3 - v3);
    }

    __shared__ float smem[1024];
    smem[tid * 4 + 0] = v0; smem[tid * 4 + 1] = v1;
    smem[tid * 4 + 2] = v2; smem[tid * 4 + 3] = v3;
    __syncthreads();

    if (tid < 128) {
        float u0 = smem[tid + 0 * 128], u1 = smem[tid + 1 * 128], u2 = smem[tid + 2 * 128], u3 = smem[tid + 3 * 128];
        float u4 = smem[tid + 4 * 128], u5 = smem[tid + 5 * 128], u6 = smem[tid + 6 * 128], u7 = smem[tid + 7 * 128];
        float b0 = u0 + u1, b1 = u0 - u1, b2 = u2 + u3, b3 = u2 - u3;
        float b4 = u4 + u5, b5 = u4 - u5, b6 = u6 + u7, b7 = u6 - u7;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
        smem[tid + 0 * 128] = c0 + c4; smem[tid + 4 * 128] = c0 - c4;
        smem[tid + 1 * 128] = c1 + c5; smem[tid + 5 * 128] = c1 - c5;
        smem[tid + 2 * 128] = c2 + c6; smem[tid + 6 * 128] = c2 - c6;
        smem[tid + 3 * 128] = c3 + c7; smem[tid + 7 * 128] = c3 - c7;
    }
    __syncthreads();

    const int64_t nblk128 = K >> 7;
    const int cpad = q8_pt_cpad((int)M);
    const int64_t kb = (int64_t)blk * 8 + warp;
    const float * sm_blk = smem + warp * 128;
    quantize_store_q8_128_warp(
        sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
        vy, nblk128, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 17. Zero-spill CUDA GDN Speculative Recurrence Kernel (BF16 state, D=128)
//     2.28x faster than Triton on SM87 (0.60 ms vs 1.37 ms across 48 layers)!
// ---------------------------------------------------------------------------
__launch_bounds__(256, 2)
__global__ void gdn_recurrent_spec_bf16_cuda_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,   // [T, channels]
    const __nv_bfloat16 * __restrict__ alpha_p,    // [T, num_v_heads] (strided)
    const __nv_bfloat16 * __restrict__ beta_p,     // [T, num_v_heads] (strided)
    const float * __restrict__ dt_bias_p,          // [num_v_heads]
    const float * __restrict__ ssm_a_p,            // [num_v_heads]
    const __nv_bfloat16 * __restrict__ ssm_state,  // [R, num_v_heads, 128, 128]
    __nv_bfloat16 * __restrict__ out_p,            // [T, num_v_heads, 128]
    float * __restrict__ rec_k,                    // [B, W, num_k_heads, 128]
    float * __restrict__ rec_delta,                // [B, W, num_v_heads, 128]
    float * __restrict__ rec_decay,                // [B, W, num_v_heads]
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    const int64_t stride_qkv_t,
    const int64_t stride_a_t,
    const int64_t stride_b_t,
    const int64_t stride_st_r,
    const int64_t stride_st_h,
    const int num_k_heads,
    const int num_v_heads,
    const int max_w,
    const float q_scale,
    const float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    if (q_end <= q_start) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int tid = threadIdx.x; // 0..255
    const int tx  = tid & 63;    // 0..63 (v-pair: cols 2*tx, 2*tx+1)
    const int ty  = tid >> 6;    // 0..3  (k-group: 32 k-rows each)
    const int hk  = hv % num_k_heads;

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_red[4][128];
    __shared__ float smem_sc[4];

    const uint32_t * st_base = reinterpret_cast<const uint32_t *>(
        ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h + (int64_t)(ty * 32) * 128
    ) + tx;

    float h0[32], h1[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint32_t raw;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw) : "l"(st_base + k * 64));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        h0[k] = f.x;
        h1[k] = f.y;
    }

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    int step = 0;
    for (int tok = q_start; tok < q_end; ++tok) {
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(row_qkv[hk * 128 + tid]);
            smem_q[tid] = qv;
            float sq = warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) smem_red[0][tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(row_qkv[k_base + hk * 128 + ki]);
            smem_k[ki] = kv;
            float sq = warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) smem_red[1][ki >> 5] = sq;
        }
        __syncthreads();

        if (tid == 0) {
            float qsum = smem_red[0][0] + smem_red[0][1] + smem_red[0][2] + smem_red[0][3];
            float ksum = smem_red[1][0] + smem_red[1][1] + smem_red[1][2] + smem_red[1][3];
            smem_sc[0] = rsqrtf(qsum + eps) * q_scale;
            smem_sc[1] = rsqrtf(ksum + eps);
            float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
            float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
            float xsp = ar + dt_b;
            float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
            smem_sc[2] = __expf(sp * a_val);
            smem_sc[3] = 1.0f / (1.0f + __expf(-br));
        }
        __syncthreads();

        const float q_inv = smem_sc[0];
        const float k_inv = smem_sc[1];
        const float decay = smem_sc[2];
        const float beta  = smem_sc[3];

        if (tid < 128) {
            smem_q[tid] *= q_inv;
        } else {
            int ki = tid - 128;
            float kn = smem_k[ki] * k_inv;
            smem_k[ki] = kn;
            if (hv < num_k_heads) {
                rec_k[(((int64_t)req * max_w + step) * num_k_heads + hk) * 128 + ki] = kn;
            }
        }
        if (tid == 0) {
            rec_decay[((int64_t)req * max_w + step) * num_v_heads + hv] = decay;
        }
        __syncthreads();

        float vp0 = 0.0f, vp1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = smem_k[ty * 32 + k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        smem_red[ty][2 * tx]     = vp0;
        smem_red[ty][2 * tx + 1] = vp1;
        __syncthreads();

        float v_pred0 = smem_red[0][2 * tx]     + smem_red[1][2 * tx]     + smem_red[2][2 * tx]     + smem_red[3][2 * tx];
        float v_pred1 = smem_red[0][2 * tx + 1] + smem_red[1][2 * tx + 1] + smem_red[2][2 * tx + 1] + smem_red[3][2 * tx + 1];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(row_qkv + v_base + hv * 128 + 2 * tx);
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        if (ty == 0) {
            float * rd = rec_delta + (((int64_t)req * max_w + step) * num_v_heads + hv) * 128 + 2 * tx;
            rd[0] = d0;
            rd[1] = d1;
        }

        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = smem_k[ty * 32 + k];
            float qv = smem_q[ty * 32 + k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        smem_red[ty][2 * tx]     = o0;
        smem_red[ty][2 * tx + 1] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = smem_red[0][2 * tx]     + smem_red[1][2 * tx]     + smem_red[2][2 * tx]     + smem_red[3][2 * tx];
            float out1 = smem_red[0][2 * tx + 1] + smem_red[1][2 * tx + 1] + smem_red[2][2 * tx + 1] + smem_red[3][2 * tx + 1];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
        __syncthreads();
        step += 1;
    }
}

// Fast preloaded GDN speculative recurrence for 3 <= W <= 8:
// - Preloads and normalizes all W tokens' q/k/decay/beta in a single prologue barrier.
// - Bank-conflict-free split sm_vp0/1 and sm_o0/1 (stride 1 by tx -> 0 bank conflicts).
// - Only 2 __syncthreads() per token inside the recurrence loop (down from 6).
__launch_bounds__(256, 2)
__global__ void gdn_recurrent_spec_fast_bf16_cuda_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    const __nv_bfloat16 * __restrict__ ssm_state,
    __nv_bfloat16 * __restrict__ out_p,
    float * __restrict__ rec_k,
    float * __restrict__ rec_delta,
    float * __restrict__ rec_decay,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    const int64_t stride_qkv_t,
    const int64_t stride_a_t,
    const int64_t stride_b_t,
    const int64_t stride_st_r,
    const int64_t stride_st_h,
    const int num_k_heads,
    const int num_v_heads,
    const int max_w,
    const float q_scale,
    const float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    const int W = q_end - q_start;
    if (W <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int tid = threadIdx.x; // 0..255
    const int tx  = tid & 63;    // 0..63
    const int ty  = tid >> 6;    // 0..3
    const int hk  = hv % num_k_heads;

    __shared__ float sm_q[8][128];
    __shared__ float sm_k[8][128];
    __shared__ float sm_qsq[8][4];
    __shared__ float sm_ksq[8][4];
    __shared__ float sm_dec[8];
    __shared__ float sm_beta[8];
    __shared__ float sm_vp0[4][64];
    __shared__ float sm_vp1[4][64];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    // Prologue phase 1: load all W tokens' raw q, k and compute per-warp norm squares (0 barriers in loop!).
    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(__ldg(row_qkv + hk * 128 + tid));
            sm_q[step][tid] = qv;
            float sq = warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) sm_qsq[step][tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(__ldg(row_qkv + k_base + hk * 128 + ki));
            sm_k[step][ki] = kv;
            float sq = warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) sm_ksq[step][ki >> 5] = sq;
        }
    }
    if (tid < W) {
        const int tok = q_start + tid;
        float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
        float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
        float xsp = ar + dt_b;
        float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
        float dec = __expf(sp * a_val);
        sm_dec[tid] = dec;
        sm_beta[tid] = 1.0f / (1.0f + __expf(-br));
        rec_decay[((int64_t)req * max_w + tid) * num_v_heads + hv] = dec;
    }
    __syncthreads();

    // Prologue phase 2: normalize all W tokens' q and k in-place and write rec_k.
    for (int step = 0; step < W; ++step) {
        if (tid < 128) {
            float qinv = rsqrtf(sm_qsq[step][0] + sm_qsq[step][1] + sm_qsq[step][2] + sm_qsq[step][3] + eps) * q_scale;
            sm_q[step][tid] *= qinv;
        } else {
            int ki = tid - 128;
            float kinv = rsqrtf(sm_ksq[step][0] + sm_ksq[step][1] + sm_ksq[step][2] + sm_ksq[step][3] + eps);
            float kn = sm_k[step][ki] * kinv;
            sm_k[step][ki] = kn;
            if (hv < num_k_heads) {
                rec_k[(((int64_t)req * max_w + step) * num_k_heads + hk) * 128 + ki] = kn;
            }
        }
    }

    const uint32_t * st_base = reinterpret_cast<const uint32_t *>(
        ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h + (int64_t)(ty * 32) * 128
    ) + tx;
    float h0[32], h1[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint32_t raw;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw) : "l"(st_base + k * 64));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        h0[k] = f.x;
        h1[k] = f.y;
    }
    __syncthreads();

    // Recurrence loop: only 2 __syncthreads() per token, 0 SMEM bank conflicts.
    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const float decay = sm_dec[step];
        const float beta  = sm_beta[step];
        const float * kp = &sm_k[step][ty * 32];
        const float * qp = &sm_q[step][ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            conv_qkv + (int64_t)tok * stride_qkv_t + v_base + hv * 128 + 2 * tx
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        if (ty == 0) {
            float * rd = rec_delta + (((int64_t)req * max_w + step) * num_v_heads + hv) * 128 + 2 * tx;
            rd[0] = d0;
            rd[1] = d1;
        }

        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float out1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
    }
}

// ---------------------------------------------------------------------------
// 18. Fused Residual Add + RRMS-only (skips BF16 normed write) + Fused Norm+FWHT+Q8
// ---------------------------------------------------------------------------
template <bool HAS_RESIDUAL, int BLK>
__launch_bounds__(BLK, (BLK <= 256 ? 4 : 2))
__global__ void fused_add_rrms_bf16_kernel(
    __nv_bfloat16 * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ delta,
    float * __restrict__ rrms_out,
    const int K,
    const float eps
) {
    constexpr int WARPS = BLK >> 5;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    uint4 * h_v = reinterpret_cast<uint4 *>(hidden + (int64_t)tok * K);
    const uint4 * d_v = HAS_RESIDUAL ? reinterpret_cast<const uint4 *>(delta + (int64_t)tok * K) : nullptr;
    const int n_vec = K >> 3;

    float sq = 0.0f;
    for (int i = tid; i < n_vec; i += BLK) {
        uint4 hv = h_v[i];
        __nv_bfloat162 * h2 = reinterpret_cast<__nv_bfloat162 *>(&hv);
        if constexpr (HAS_RESIDUAL) {
            const uint4 dv = __ldg(d_v + i);
            const __nv_bfloat162 * d2 = reinterpret_cast<const __nv_bfloat162 *>(&dv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 hf = __bfloat1622float2(h2[k]);
                float2 df = __bfloat1622float2(d2[k]);
                hf.x += df.x;
                hf.y += df.y;
                sq += hf.x * hf.x + hf.y * hf.y;
                h2[k] = __float22bfloat162_rn(hf);
            }
            h_v[i] = hv;
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 hf = __bfloat1622float2(h2[k]);
                sq += hf.x * hf.x + hf.y * hf.y;
            }
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float warp_sq[WARPS];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < WARPS) ? warp_sq[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) rrms_out[tok] = rsqrtf(tot / (float)K + eps);
    }
}

template <bool HAS_SIGNS>
__launch_bounds__(256, 4)
__global__ void fused_norm_fwht_q8_bf16_kernel(
    const __nv_bfloat16 * __restrict__ hidden,
    const float * __restrict__ rrms_in,
    const float * __restrict__ norm_w,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t K
) {
    constexpr float SCALE = 0.03125f;
    const int n_blk_1024 = (int)(K >> 10);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_1024) return;
    const int64_t row = r / n_blk_1024;
    const int blk = (int)(r - row * n_blk_1024);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float sc = __ldg(rrms_in + row) * SCALE;
    const uint2 sv = __ldg(reinterpret_cast<const uint2 *>(hidden + r * 1024 + tid * 4));
    const __nv_bfloat162 * s2 = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    const float2 f01 = __bfloat1622float2(s2[0]);
    const float2 f23 = __bfloat1622float2(s2[1]);
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(norm_w + blk * 1024 + tid * 4));
    float v0 = f01.x * sc * nw.x;
    float v1 = f01.y * sc * nw.y;
    float v2 = f23.x * sc * nw.z;
    float v3 = f23.y * sc * nw.w;

    if constexpr (HAS_SIGNS) {
        const float4 sg = __ldg(reinterpret_cast<const float4 *>(signs + blk * 1024 + tid * 4));
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
    }

    {
        const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, v0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, v1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, v2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, v3, h, WARP_SIZE);
        const bool lo = (lane & h) == 0;
        v0 = lo ? (v0 + o0) : (o0 - v0); v1 = lo ? (v1 + o1) : (o1 - v1);
        v2 = lo ? (v2 + o2) : (o2 - v2); v3 = lo ? (v3 + o3) : (o3 - v3);
    }

    __shared__ float smem[1024];
    smem[tid * 4 + 0] = v0; smem[tid * 4 + 1] = v1;
    smem[tid * 4 + 2] = v2; smem[tid * 4 + 3] = v3;
    __syncthreads();

    if (tid < 128) {
        float u0 = smem[tid + 0 * 128], u1 = smem[tid + 1 * 128], u2 = smem[tid + 2 * 128], u3 = smem[tid + 3 * 128];
        float u4 = smem[tid + 4 * 128], u5 = smem[tid + 5 * 128], u6 = smem[tid + 6 * 128], u7 = smem[tid + 7 * 128];
        float b0 = u0 + u1, b1 = u0 - u1, b2 = u2 + u3, b3 = u2 - u3;
        float b4 = u4 + u5, b5 = u4 - u5, b6 = u6 + u7, b7 = u6 - u7;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
        smem[tid + 0 * 128] = c0 + c4; smem[tid + 4 * 128] = c0 - c4;
        smem[tid + 1 * 128] = c1 + c5; smem[tid + 5 * 128] = c1 - c5;
        smem[tid + 2 * 128] = c2 + c6; smem[tid + 6 * 128] = c2 - c6;
        smem[tid + 3 * 128] = c3 + c7; smem[tid + 7 * 128] = c3 - c7;
    }
    __syncthreads();

    const int64_t nblk128 = K >> 7;
    const int cpad = q8_pt_cpad((int)M);
    const int64_t kb = (int64_t)blk * 8 + warp;
    const float * sm_blk = smem + warp * 128;
    quantize_store_q8_128_warp(
        sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
        vy, nblk128, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 19. Zero-spill CUDA GDN Conv1D (spec & non-spec), Commit (conv & rec), Non-spec Rec
// ---------------------------------------------------------------------------
template <bool SPEC, int BLK>
__launch_bounds__(BLK, 4)
__global__ void gdn_conv1d_silu_cuda_kernel(
    const __nv_bfloat16 * __restrict__ qkv,        // [T, channels] strided by stride_qkv_t
    const float * __restrict__ conv_w,             // [channels, 4]
    __nv_bfloat16 * __restrict__ conv_state,       // [R, 3, channels]
    __nv_bfloat16 * __restrict__ out,              // [T, channels]
    __nv_bfloat16 * __restrict__ rec_x,            // [B, max_w, channels] (SPEC only)
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    const int64_t stride_qkv_t,
    const int64_t stride_cs_r,
    const int channels,
    const int max_w
) {
    const int req = blockIdx.y;
    const int idx = (blockIdx.x * BLK + threadIdx.x) * 2;
    if (idx >= channels) return;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    if (q_end <= q_start) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const float4 wa = __ldg(reinterpret_cast<const float4 *>(conv_w + (int64_t)idx * 4));
    const float4 wb = __ldg(reinterpret_cast<const float4 *>(conv_w + (int64_t)(idx + 1) * 4));
    __nv_bfloat16 * cs = conv_state + (int64_t)srow * stride_cs_r;
    float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 0 * channels + idx));
    float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 1 * channels + idx));
    float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 2 * channels + idx));

    int step = 0;
    for (int tok = q_start; tok < q_end; ++tok) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162 *>(qkv + (int64_t)tok * stride_qkv_t + idx);
        if constexpr (SPEC) {
            *reinterpret_cast<__nv_bfloat162 *>(rec_x + ((int64_t)req * max_w + step) * channels + idx) = x2;
        }
        const float2 x = __bfloat1622float2(x2);
        float ya = s0.x * wa.x + s1.x * wa.y + s2.x * wa.z + x.x * wa.w;
        float yb = s0.y * wb.x + s1.y * wb.y + s2.y * wb.z + x.y * wb.w;
        ya = ya / (1.0f + __expf(-ya));
        yb = yb / (1.0f + __expf(-yb));
        *reinterpret_cast<__nv_bfloat162 *>(out + (int64_t)tok * channels + idx) = __floats2bfloat162_rn(ya, yb);
        s0 = s1;
        s1 = s2;
        s2 = x;
        step += 1;
    }
    if constexpr (!SPEC) {
        *reinterpret_cast<__nv_bfloat162 *>(cs + 0 * channels + idx) = __float22bfloat162_rn(s0);
        *reinterpret_cast<__nv_bfloat162 *>(cs + 1 * channels + idx) = __float22bfloat162_rn(s1);
        *reinterpret_cast<__nv_bfloat162 *>(cs + 2 * channels + idx) = __float22bfloat162_rn(s2);
    }
}

__launch_bounds__(256, 4)
__global__ void gdn_commit_conv_cuda_kernel(
    __nv_bfloat16 * __restrict__ conv_state,       // [R, 3, channels]
    const __nv_bfloat16 * __restrict__ rec_x,      // [B, max_w, channels]
    const int * __restrict__ state_idx,
    const int * __restrict__ counts,
    const int64_t stride_cs_r,
    const int channels,
    const int max_w
) {
    const int req = blockIdx.y;
    const int idx = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx >= channels) return;
    const int count = counts[req];
    if (count <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    __nv_bfloat16 * cs = conv_state + (int64_t)srow * stride_cs_r;
    __nv_bfloat162 s0 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 0 * channels + idx);
    __nv_bfloat162 s1 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 1 * channels + idx);
    __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 2 * channels + idx);
    for (int t = 0; t < count; ++t) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162 *>(rec_x + ((int64_t)req * max_w + t) * channels + idx);
        s0 = s1;
        s1 = s2;
        s2 = x2;
    }
    *reinterpret_cast<__nv_bfloat162 *>(cs + 0 * channels + idx) = s0;
    *reinterpret_cast<__nv_bfloat162 *>(cs + 1 * channels + idx) = s1;
    *reinterpret_cast<__nv_bfloat162 *>(cs + 2 * channels + idx) = s2;
}

__launch_bounds__(256, 4)
__global__ void gdn_commit_recurrent_cuda_kernel(
    __nv_bfloat16 * __restrict__ ssm_state,        // [R, num_v_heads, 128, 128]
    const float * __restrict__ rec_k,              // [B, max_w, num_k_heads, 128]
    const float * __restrict__ rec_delta,          // [B, max_w, num_v_heads, 128]
    const float * __restrict__ rec_decay,          // [B, max_w, num_v_heads]
    const int * __restrict__ state_idx,
    const int * __restrict__ counts,
    const int64_t stride_st_r,
    const int64_t stride_st_h,
    const int num_k_heads,
    const int num_v_heads,
    const int max_w
) {
    const int req = blockIdx.y;
    const int count = counts[req];
    if (count <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int hv = blockIdx.x >> 2;
    const int k_blk = (blockIdx.x & 3) * 32;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int v_vec = tid & 15; // 0..15 -> 8 v-cols = 1 uint4 = 16B
    const int k_sub = tid >> 4; // 0..15

    uint4 * st4 = reinterpret_cast<uint4 *>(
        ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h
    );
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int k = k_blk + it * 16 + k_sub;
        uint4 * ptr = st4 + k * 16 + v_vec;
        uint4 raw = ld_cs_u4(ptr);
        __nv_bfloat162 * b2 = reinterpret_cast<__nv_bfloat162 *>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
        for (int t = 0; t < count; ++t) {
            const float dec = __ldg(rec_decay + ((int64_t)req * max_w + t) * num_v_heads + hv);
            const float kv  = __ldg(rec_k + (((int64_t)req * max_w + t) * num_k_heads + hk) * 128 + k);
            const float * dp = rec_delta + (((int64_t)req * max_w + t) * num_v_heads + hv) * 128 + v_vec * 8;
            const float4 d0 = __ldg(reinterpret_cast<const float4 *>(dp));
            const float4 d1 = __ldg(reinterpret_cast<const float4 *>(dp + 4));
            f0.x = __fmaf_rn(kv, d0.x, f0.x * dec); f0.y = __fmaf_rn(kv, d0.y, f0.y * dec);
            f1.x = __fmaf_rn(kv, d0.z, f1.x * dec); f1.y = __fmaf_rn(kv, d0.w, f1.y * dec);
            f2.x = __fmaf_rn(kv, d1.x, f2.x * dec); f2.y = __fmaf_rn(kv, d1.y, f2.y * dec);
            f3.x = __fmaf_rn(kv, d1.z, f3.x * dec); f3.y = __fmaf_rn(kv, d1.w, f3.y * dec);
        }
        b2[0] = __float22bfloat162_rn(f0); b2[1] = __float22bfloat162_rn(f1);
        b2[2] = __float22bfloat162_rn(f2); b2[3] = __float22bfloat162_rn(f3);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w));
    }
}

__launch_bounds__(256, 4)
__global__ void gdn_commit_conv_all_cuda_kernel(
    uint8_t * __restrict__ state_backing,          // [R, row_stride_b] uint8
    const __nv_bfloat16 * __restrict__ rec_x_all,  // [L, B, max_w, channels]
    const int * __restrict__ state_idx,
    const int * __restrict__ counts,
    const int64_t row_stride_b,
    const int64_t conv0_off_b,
    const int64_t layer_stride_b,
    const int64_t rx_layer_stride,
    const int channels,
    const int max_w
) {
    const int req = blockIdx.z;
    const int l   = blockIdx.y;
    const int idx = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx >= channels) return;
    const int count = counts[req];
    if (count <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    __nv_bfloat16 * cs = reinterpret_cast<__nv_bfloat16 *>(
        state_backing + (int64_t)srow * row_stride_b + conv0_off_b + (int64_t)l * layer_stride_b
    );
    const __nv_bfloat16 * rec_x = rec_x_all + (int64_t)l * rx_layer_stride;
    __nv_bfloat162 s0 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 0 * channels + idx);
    __nv_bfloat162 s1 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 1 * channels + idx);
    __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162 *>(cs + 2 * channels + idx);
    for (int t = 0; t < count; ++t) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162 *>(rec_x + ((int64_t)req * max_w + t) * channels + idx);
        s0 = s1;
        s1 = s2;
        s2 = x2;
    }
    *reinterpret_cast<__nv_bfloat162 *>(cs + 0 * channels + idx) = s0;
    *reinterpret_cast<__nv_bfloat162 *>(cs + 1 * channels + idx) = s1;
    *reinterpret_cast<__nv_bfloat162 *>(cs + 2 * channels + idx) = s2;
}

__launch_bounds__(256, 4)
__global__ void gdn_commit_recurrent_all_cuda_kernel(
    uint8_t * __restrict__ state_backing,          // [R, row_stride_b] uint8
    const float * __restrict__ rec_k_all,          // [L, B, max_w, num_k_heads, 128]
    const float * __restrict__ rec_delta_all,      // [L, B, max_w, num_v_heads, 128]
    const float * __restrict__ rec_decay_all,      // [L, B, max_w, num_v_heads]
    const int * __restrict__ state_idx,
    const int * __restrict__ counts,
    const int64_t row_stride_b,
    const int64_t rec0_off_b,
    const int64_t layer_stride_b,
    const int64_t rk_layer_stride,
    const int64_t rd_layer_stride,
    const int64_t ry_layer_stride,
    const int num_k_heads,
    const int num_v_heads,
    const int max_w
) {
    const int req = blockIdx.z;
    const int count = counts[req];
    if (count <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int l = blockIdx.y;
    const int hv = blockIdx.x >> 2;
    const int k_blk = (blockIdx.x & 3) * 32;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int v_vec = tid & 15; // 0..15 -> 8 v-cols = 1 uint4 = 16B
    const int k_sub = tid >> 4; // 0..15

    __nv_bfloat16 * ssm_state = reinterpret_cast<__nv_bfloat16 *>(
        state_backing + (int64_t)srow * row_stride_b + rec0_off_b + (int64_t)l * layer_stride_b
    );
    const float * rec_k     = rec_k_all     + (int64_t)l * rk_layer_stride;
    const float * rec_delta = rec_delta_all + (int64_t)l * rd_layer_stride;
    const float * rec_decay = rec_decay_all + (int64_t)l * ry_layer_stride;

    uint4 * st4 = reinterpret_cast<uint4 *>(ssm_state + (int64_t)hv * 16384);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int k = k_blk + it * 16 + k_sub;
        uint4 * ptr = st4 + k * 16 + v_vec;
        uint4 raw = ld_cs_u4(ptr);
        __nv_bfloat162 * b2 = reinterpret_cast<__nv_bfloat162 *>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
        for (int t = 0; t < count; ++t) {
            const float dec = __ldg(rec_decay + ((int64_t)req * max_w + t) * num_v_heads + hv);
            const float kv  = __ldg(rec_k + (((int64_t)req * max_w + t) * num_k_heads + hk) * 128 + k);
            const float * dp = rec_delta + (((int64_t)req * max_w + t) * num_v_heads + hv) * 128 + v_vec * 8;
            const float4 d0 = __ldg(reinterpret_cast<const float4 *>(dp));
            const float4 d1 = __ldg(reinterpret_cast<const float4 *>(dp + 4));
            f0.x = __fmaf_rn(kv, d0.x, f0.x * dec); f0.y = __fmaf_rn(kv, d0.y, f0.y * dec);
            f1.x = __fmaf_rn(kv, d0.z, f1.x * dec); f1.y = __fmaf_rn(kv, d0.w, f1.y * dec);
            f2.x = __fmaf_rn(kv, d1.x, f2.x * dec); f2.y = __fmaf_rn(kv, d1.y, f2.y * dec);
            f3.x = __fmaf_rn(kv, d1.z, f3.x * dec); f3.y = __fmaf_rn(kv, d1.w, f3.y * dec);
        }
        b2[0] = __float22bfloat162_rn(f0); b2[1] = __float22bfloat162_rn(f1);
        b2[2] = __float22bfloat162_rn(f2); b2[3] = __float22bfloat162_rn(f3);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w));
    }
}

__launch_bounds__(256, 2)
__global__ void gdn_recurrent_nonspec_bf16_cuda_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    __nv_bfloat16 * __restrict__ ssm_state,
    __nv_bfloat16 * __restrict__ out_p,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    const int64_t stride_qkv_t,
    const int64_t stride_a_t,
    const int64_t stride_b_t,
    const int64_t stride_st_r,
    const int64_t stride_st_h,
    const int num_k_heads,
    const int num_v_heads,
    const float q_scale,
    const float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    if (q_end <= q_start) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int tid = threadIdx.x;
    const int tx  = tid & 63;
    const int ty  = tid >> 6;
    const int hk  = hv % num_k_heads;

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_red[4][128];
    __shared__ float smem_sc[4];

    uint32_t * st_base = reinterpret_cast<uint32_t *>(
        ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h + (int64_t)(ty * 32) * 128
    ) + tx;

    float h0[32], h1[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint32_t raw;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw) : "l"(st_base + k * 64));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        h0[k] = f.x;
        h1[k] = f.y;
    }

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    for (int tok = q_start; tok < q_end; ++tok) {
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(row_qkv[hk * 128 + tid]);
            smem_q[tid] = qv;
            float sq = warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) smem_red[0][tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(row_qkv[k_base + hk * 128 + ki]);
            smem_k[ki] = kv;
            float sq = warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) smem_red[1][ki >> 5] = sq;
        }
        __syncthreads();

        if (tid == 0) {
            float qsum = smem_red[0][0] + smem_red[0][1] + smem_red[0][2] + smem_red[0][3];
            float ksum = smem_red[1][0] + smem_red[1][1] + smem_red[1][2] + smem_red[1][3];
            smem_sc[0] = rsqrtf(qsum + eps) * q_scale;
            smem_sc[1] = rsqrtf(ksum + eps);
            float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
            float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
            float xsp = ar + dt_b;
            float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
            smem_sc[2] = __expf(sp * a_val);
            smem_sc[3] = 1.0f / (1.0f + __expf(-br));
        }
        __syncthreads();

        const float q_inv = smem_sc[0];
        const float k_inv = smem_sc[1];
        const float decay = smem_sc[2];
        const float beta  = smem_sc[3];

        if (tid < 128) smem_q[tid] *= q_inv;
        else smem_k[tid - 128] *= k_inv;
        __syncthreads();

        float vp0 = 0.0f, vp1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = smem_k[ty * 32 + k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        smem_red[ty][2 * tx]     = vp0;
        smem_red[ty][2 * tx + 1] = vp1;
        __syncthreads();

        float v_pred0 = smem_red[0][2 * tx]     + smem_red[1][2 * tx]     + smem_red[2][2 * tx]     + smem_red[3][2 * tx];
        float v_pred1 = smem_red[0][2 * tx + 1] + smem_red[1][2 * tx + 1] + smem_red[2][2 * tx + 1] + smem_red[3][2 * tx + 1];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(row_qkv + v_base + hv * 128 + 2 * tx);
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = smem_k[ty * 32 + k];
            float qv = smem_q[ty * 32 + k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        smem_red[ty][2 * tx]     = o0;
        smem_red[ty][2 * tx + 1] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = smem_red[0][2 * tx]     + smem_red[1][2 * tx]     + smem_red[2][2 * tx]     + smem_red[3][2 * tx];
            float out1 = smem_red[0][2 * tx + 1] + smem_red[1][2 * tx + 1] + smem_red[2][2 * tx + 1] + smem_red[3][2 * tx + 1];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(h0[k], h1[k]);
        const uint32_t raw = *reinterpret_cast<const uint32_t *>(&b2);
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(st_base + k * 64), "r"(raw));
    }
}

} // namespace

void ptq2_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb * 8;
    const int grid = (int)((threads + 255) / 256);
    ptq2_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb
    );
}

void fused_fwht_1024_q8_pt_bf16(torch::Tensor src, c10::optional<torch::Tensor> signs, torch::Tensor out_q8) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    const int64_t M = src.size(0);
    const int64_t K = src.size(1);
    TORCH_CHECK(K % 1024 == 0);
    const int64_t n_rows = M * (K >> 10);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 block(256);
    dim3 grid((unsigned)n_rows);
    const __nv_bfloat16 * s_ptr = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_fwht_1024_q8_pt_kernel<true><<<grid, block, 0, stream>>>(
            s_ptr, signs.value().data_ptr<float>(), vy, M, K);
    } else {
        fused_fwht_1024_q8_pt_kernel<false><<<grid, block, 0, stream>>>(
            s_ptr, nullptr, vy, M, K);
    }
}

void fused_qk_norm_rope_kv_write_bf16(
    torch::Tensor qkv_all,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    torch::Tensor cos_buf,
    torch::Tensor sin_buf,
    torch::Tensor slots,
    torch::Tensor q_out,
    torch::Tensor gate_out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    int64_t num_heads,
    int64_t num_kv_heads,
    double eps
) {
    const int T = (int)qkv_all.size(0);
    const int page_size = (int)k_cache.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_heads + num_kv_heads), (unsigned)T);
    if (k_cache.dtype() == torch::kFloat8_e4m3fn) {
        fused_qk_norm_rope_kv_write_bf16_kernel<__nv_fp8_e4m3><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(qkv_all.data_ptr()),
            q_norm_w.data_ptr<float>(),
            k_norm_w.data_ptr<float>(),
            cos_buf.data_ptr<float>(),
            sin_buf.data_ptr<float>(),
            slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(gate_out.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3 *>(k_cache.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3 *>(v_cache.data_ptr()),
            (int)num_heads, (int)num_kv_heads, page_size,
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            (float)eps
        );
    } else {
        fused_qk_norm_rope_kv_write_bf16_kernel<__nv_bfloat16><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(qkv_all.data_ptr()),
            q_norm_w.data_ptr<float>(),
            k_norm_w.data_ptr<float>(),
            cos_buf.data_ptr<float>(),
            sin_buf.data_ptr<float>(),
            slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(gate_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(k_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(v_cache.data_ptr()),
            (int)num_heads, (int)num_kv_heads, page_size,
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            (float)eps
        );
    }
}

void fused_qk_norm_rope_kv_write_packed_fp8(
    torch::Tensor qkv_all,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    torch::Tensor cos_buf,
    torch::Tensor sin_buf,
    torch::Tensor slots,
    torch::Tensor q_out,
    torch::Tensor gate_out,
    torch::Tensor kv_cache_u8,
    int64_t layer_idx,
    int64_t num_layers,
    int64_t page_size,
    int64_t num_heads,
    int64_t num_kv_heads,
    double eps
) {
    const int T = (int)qkv_all.size(0);
    const int64_t plane_bytes = page_size * num_kv_heads * 256;
    const int64_t page_stride = num_layers * 2 * plane_bytes;
    auto * base = reinterpret_cast<__nv_fp8_e4m3 *>(kv_cache_u8.data_ptr<uint8_t>());
    auto * k_ptr = base + (layer_idx * 2) * plane_bytes;
    auto * v_ptr = base + (layer_idx * 2 + 1) * plane_bytes;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_heads + num_kv_heads), (unsigned)T);
    fused_qk_norm_rope_kv_write_bf16_kernel<__nv_fp8_e4m3><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv_all.data_ptr()),
        q_norm_w.data_ptr<float>(),
        k_norm_w.data_ptr<float>(),
        cos_buf.data_ptr<float>(),
        sin_buf.data_ptr<float>(),
        slots.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(gate_out.data_ptr()),
        k_ptr,
        v_ptr,
        (int)num_heads, (int)num_kv_heads, (int)page_size,
        page_stride, num_kv_heads * 256, 256,
        (float)eps
    );
}

void fused_attn_sigmoid_gate_bf16(torch::Tensor attn_out, torch::Tensor gate, torch::Tensor out) {
    const int64_t n_vec = out.numel() >> 3;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((n_vec + 255) / 256);
    fused_attn_sigmoid_gate_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(attn_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        n_vec
    );
}

void fused_add_rmsnorm_bf16(
    torch::Tensor hidden,
    c10::optional<torch::Tensor> delta,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    const int M = (int)hidden.size(0);
    const int K = (int)hidden.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    __nv_bfloat16 * h_ptr = reinterpret_cast<__nv_bfloat16 *>(hidden.data_ptr());
    const float * w_ptr = weight.data_ptr<float>();
    __nv_bfloat16 * o_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (delta.has_value() && delta.value().defined()) {
        const __nv_bfloat16 * d_ptr = reinterpret_cast<const __nv_bfloat16 *>(delta.value().data_ptr());
        fused_add_rmsnorm_bf16_kernel<true><<<M, 256, 0, stream>>>(h_ptr, d_ptr, w_ptr, o_ptr, K, (float)eps);
    } else {
        fused_add_rmsnorm_bf16_kernel<false><<<M, 256, 0, stream>>>(h_ptr, nullptr, w_ptr, o_ptr, K, (float)eps);
    }
}

void fused_gdn_norm_gate_perm_bf16(
    torch::Tensor gdn_out,
    torch::Tensor z,
    torch::Tensor ssm_norm_w,
    torch::Tensor out,
    double eps,
    int64_t num_v_heads,
    int64_t num_k_heads,
    bool permute_grouped
) {
    const int T = (int)gdn_out.size(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((num_v_heads + 3) >> 2), (unsigned)T);
    fused_gdn_norm_gate_perm_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(gdn_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(z.data_ptr()),
        ssm_norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (float)eps, (int)num_v_heads, (int)num_k_heads, permute_grouped
    );
}

void small_bf16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w.size(0);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    launch_small_bf16_gemv_v3<false>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        nullptr,
        nullptr,
        reinterpret_cast<const __nv_bfloat16 *>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        M, N, K, stream
    );
}

void small_bf16_gemv_norm(
    torch::Tensor hidden, torch::Tensor rrms, torch::Tensor norm_w, torch::Tensor w, torch::Tensor out
) {
    const int M = (int)hidden.size(0);
    const int K = (int)hidden.size(1);
    const int N = (int)w.size(0);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    launch_small_bf16_gemv_v3<true>(
        reinterpret_cast<const __nv_bfloat16 *>(hidden.data_ptr()),
        rrms.data_ptr<float>(),
        norm_w.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        M, N, K, stream
    );
}

void small_q8_g128_gemv(torch::Tensor x, torch::Tensor w_qs, torch::Tensor w_scales, torch::Tensor out) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w_qs.size(0);
    TORCH_CHECK(M >= 1 && (K & 127) == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    launch_small_q8_g128<false>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        nullptr,
        nullptr,
        w_qs.data_ptr<int8_t>(),
        reinterpret_cast<const __half *>(w_scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        M, N, K, stream
    );
}

void small_q8_g128_gemv_norm(
    torch::Tensor hidden, torch::Tensor rrms, torch::Tensor norm_w,
    torch::Tensor w_qs, torch::Tensor w_scales, torch::Tensor out
) {
    const int M = (int)hidden.size(0);
    const int K = (int)hidden.size(1);
    const int N = (int)w_qs.size(0);
    TORCH_CHECK(M >= 1 && (K & 127) == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    launch_small_q8_g128<true>(
        reinterpret_cast<const __nv_bfloat16 *>(hidden.data_ptr()),
        rrms.data_ptr<float>(),
        norm_w.data_ptr<float>(),
        w_qs.data_ptr<int8_t>(),
        reinterpret_cast<const __half *>(w_scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        M, N, K, stream
    );
}

void repack_ptq1_to_ptq2(torch::Tensor w_ptq1, torch::Tensor out_qs, torch::Tensor out_d) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    const int64_t nb = out_d.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 255) / 256);
    repack_ptq1_to_ptq2_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr()),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        reinterpret_cast<__half *>(out_d.data_ptr()),
        nb
    );
}

void quantize_q8_1_contig_bf16(torch::Tensor x, torch::Tensor y_q, torch::Tensor y_ds) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 block(256);
    dim3 grid((unsigned)((K + 255) / 256), (unsigned)M);
    quantize_q8_1_contig_bf16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        y_q.data_ptr<int8_t>(),
        reinterpret_cast<__half2 *>(y_ds.data_ptr()),
        K, M
    );
}

void ptq2_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8_pt, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * qsp = reinterpret_cast<const uint4 *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: launch_ptq2_mmvq<1, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 2: launch_ptq2_mmvq<2, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 3: launch_ptq2_mmvq<3, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 4: launch_ptq2_mmvq<4, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 5: launch_ptq2_mmvq<5, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 6: launch_ptq2_mmvq<6, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 7: launch_ptq2_mmvq<7, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
        case 8: launch_ptq2_mmvq<8, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, stream); break;
    }
}

void ptq2_mmvq_swiglu_bf16(
    torch::Tensor up_qs, torch::Tensor up_scales,
    torch::Tensor gate_qs, torch::Tensor gate_scales,
    torch::Tensor x_q8_pt, torch::Tensor out, int64_t K
) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * uqp = reinterpret_cast<const uint4 *>(up_qs.data_ptr());
    const __half * usp = reinterpret_cast<const __half *>(up_scales.data_ptr());
    const uint4 * gqp = reinterpret_cast<const uint4 *>(gate_qs.data_ptr());
    const __half * gsp = reinterpret_cast<const __half *>(gate_scales.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: launch_ptq2_mmvq<1, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 2: launch_ptq2_mmvq<2, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 3: launch_ptq2_mmvq<3, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 4: launch_ptq2_mmvq<4, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 5: launch_ptq2_mmvq<5, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 6: launch_ptq2_mmvq<6, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 7: launch_ptq2_mmvq<7, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
        case 8: launch_ptq2_mmvq<8, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, stream); break;
    }
}

void fwht_1024_bf16(
    torch::Tensor src,
    c10::optional<torch::Tensor> signs,
    bool inverse,
    torch::Tensor dst
) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 && dst.is_contiguous());
    const int64_t K = src.size(-1);
    TORCH_CHECK(K % 1024 == 0, "FWHT-1024 requires last dim divisible by 1024");
    const int n_blk = (int)(K / 1024);
    const int64_t n_rows = src.numel() / 1024;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 block(WARP_SIZE, 4);
    dim3 grid((unsigned)((n_rows + 3) / 4));
    const __nv_bfloat16 * s_ptr = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    __nv_bfloat16 * d_ptr = reinterpret_cast<__nv_bfloat16 *>(dst.data_ptr());
    if (signs.has_value() && signs.value().defined()) {
        const float * sign_ptr = signs.value().data_ptr<float>();
        if (inverse) {
            fwht_1024_bf16_kernel<true, true><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sign_ptr, n_rows, n_blk);
        } else {
            fwht_1024_bf16_kernel<true, false><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sign_ptr, n_rows, n_blk);
        }
    } else {
        fwht_1024_bf16_kernel<false, false><<<grid, block, 0, stream>>>(s_ptr, d_ptr, nullptr, n_rows, n_blk);
    }
}

void quantize_q8_1_pt_bf16(torch::Tensor x, torch::Tensor out_q8) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(out_q8.is_cuda() && out_q8.dtype() == torch::kUInt8 && out_q8.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    const int64_t bpr = K >> 7;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 block(128);
    dim3 grid((unsigned)((bpr + 3) >> 2), (unsigned)M);
    quantize_q8_1_pt_bf16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        out_q8.data_ptr<uint8_t>(),
        K, M
    );
}

void quantize_q8_128_pt_bf16(torch::Tensor x, torch::Tensor out_q8) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(out_q8.is_cuda() && out_q8.dtype() == torch::kUInt8 && out_q8.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    const int64_t bpr = K >> 7;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 block(128);
    dim3 grid((unsigned)((bpr + 3) >> 2), (unsigned)M);
    quantize_q8_128_pt_bf16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        out_q8.data_ptr<uint8_t>(),
        K, M
    );
}

void ptq1_0_mmvq_bf16(torch::Tensor w_ptq1, torch::Tensor x_q8_pt, torch::Tensor out, int64_t K) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    TORCH_CHECK(x_q8_pt.is_cuda() && x_q8_pt.dtype() == torch::kUInt8 && x_q8_pt.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1, "ptq1_0_mmvq_bf16 requires M >= 1, got ", M);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const block_ptq1_0 * vx = reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (M > 8) {
        TORCH_CHECK(((K >> 7) & 3) == 0 && (K >> 7) >= 4, "ptq1_0_tc128_gemm requires K % 512 == 0");
        launch_ptq1_0_tc128_gemm<false>(vx, vy, dst, (int)K, M, N, stream);
        return;
    }
    switch (M) {
        case 1: launch_mmvq_pt<1>(vx, vy, dst, (int)K, N, stream); break;
        case 2: launch_mmvq_pt<2>(vx, vy, dst, (int)K, N, stream); break;
        case 3: launch_mmvq_pt<3>(vx, vy, dst, (int)K, N, stream); break;
        case 4: launch_mmvq_pt<4>(vx, vy, dst, (int)K, N, stream); break;
        case 5: launch_mmvq_pt<5>(vx, vy, dst, (int)K, N, stream); break;
        case 6: launch_mmvq_pt<6>(vx, vy, dst, (int)K, N, stream); break;
        case 7: launch_mmvq_pt<7>(vx, vy, dst, (int)K, N, stream); break;
        case 8: launch_mmvq_pt<8>(vx, vy, dst, (int)K, N, stream); break;
    }
}

void ptq1_0_mmvq_swiglu_bf16(
    torch::Tensor up_ptq1, torch::Tensor gate_ptq1, torch::Tensor x_q8_pt, torch::Tensor out, int64_t K
) {
    TORCH_CHECK(up_ptq1.is_cuda() && up_ptq1.dtype() == torch::kUInt8 && up_ptq1.is_contiguous());
    TORCH_CHECK(gate_ptq1.is_cuda() && gate_ptq1.dtype() == torch::kUInt8 && gate_ptq1.is_contiguous());
    TORCH_CHECK(x_q8_pt.is_cuda() && x_q8_pt.dtype() == torch::kUInt8 && x_q8_pt.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8, "ptq1_0_mmvq_swiglu_bf16 supports 1 <= M <= 8, got ", M);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const block_ptq1_0 * vx = reinterpret_cast<const block_ptq1_0 *>(up_ptq1.data_ptr());
    const block_ptq1_0 * gx = reinterpret_cast<const block_ptq1_0 *>(gate_ptq1.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: launch_ptq1_0_sw8<1, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 2: launch_ptq1_0_sw8<2, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 3: launch_ptq1_0_sw8<3, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 4: launch_ptq1_0_sw8<4, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 5: launch_ptq1_0_sw8<5, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 6: launch_ptq1_0_sw8<6, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 7: launch_ptq1_0_sw8<7, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
        case 8: launch_ptq1_0_sw8<8, true, false>(vx, gx, vy, dst, (int)K, N, stream); break;
    }
}

void ptq1_0_mmvq_swiglu_packed_bf16(
    torch::Tensor up_gate_ptq1, torch::Tensor x_q8_pt, torch::Tensor out, int64_t K
) {
    TORCH_CHECK(up_gate_ptq1.is_cuda() && up_gate_ptq1.dtype() == torch::kUInt8 && up_gate_ptq1.is_contiguous());
    TORCH_CHECK(x_q8_pt.is_cuda() && x_q8_pt.dtype() == torch::kUInt8 && x_q8_pt.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1, "ptq1_0_mmvq_swiglu_packed_bf16 requires M >= 1, got ", M);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const block_ptq1_0 * vx = reinterpret_cast<const block_ptq1_0 *>(up_gate_ptq1.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (M > 8) {
        TORCH_CHECK(((K >> 7) & 3) == 0 && (K >> 7) >= 4, "ptq1_0_tc128_gemm requires K % 512 == 0");
        launch_ptq1_0_tc128_gemm<true>(vx, vy, dst, (int)K, M, N, stream);
        return;
    }
    switch (M) {
        case 1: launch_ptq1_0_sw8<1, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 2: launch_ptq1_0_sw8<2, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 3: launch_ptq1_0_sw8<3, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 4: launch_ptq1_0_sw8<4, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 5: launch_ptq1_0_sw8<5, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 6: launch_ptq1_0_sw8<6, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 7: launch_ptq1_0_sw8<7, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
        case 8: launch_ptq1_0_sw8<8, true, true>(vx, nullptr, vy, dst, (int)K, N, stream); break;
    }
}

void ptq1_0_dequant_bf16(torch::Tensor w_ptq1, torch::Tensor out) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int64_t nb = out.numel() / QK_PTQ1_0;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 31) / 32);
    dequantize_block_ptq1_0_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb
    );
}

void ptq1_0_embedding_bf16(torch::Tensor w_ptq1, torch::Tensor ids, torch::Tensor out, int64_t vocab_size) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int64_t T = ids.numel();
    const int64_t K = out.size(-1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const block_ptq1_0 * table = reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr());
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (ids.dtype() == torch::kInt32) {
        ptq1_0_embedding_bf16_kernel<int32_t><<<(unsigned)T, 256, 0, stream>>>(
            table, ids.data_ptr<int32_t>(), dst, vocab_size, K);
    } else {
        ptq1_0_embedding_bf16_kernel<int64_t><<<(unsigned)T, 256, 0, stream>>>(
            table, ids.data_ptr<int64_t>(), dst, vocab_size, K);
    }
}

void repack_q4_0_aligned(torch::Tensor w_q4, torch::Tensor out_qs, torch::Tensor out_scales) {
    const int64_t nb32 = out_scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb32 + 255) / 256);
    repack_q4_0_aligned_kernel<<<grid, 256, 0, stream>>>(
        w_q4.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        reinterpret_cast<__half *>(out_scales.data_ptr()),
        nb32
    );
}

void q4_0_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8_pt, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * qsp = reinterpret_cast<const uint4 *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: launch_q4_0_mmvq<1, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 2: launch_q4_0_mmvq<2, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 3: launch_q4_0_mmvq<3, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 4: launch_q4_0_mmvq<4, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 5: launch_q4_0_mmvq<5, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 6: launch_q4_0_mmvq<6, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 7: launch_q4_0_mmvq<7, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
        case 8: launch_q4_0_mmvq<8, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, nullptr, stream); break;
    }
}

void q4_0_mmvq_bf16_guarded(
    torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8_pt,
    torch::Tensor out, torch::Tensor live_count, int64_t K
) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * qsp = reinterpret_cast<const uint4 *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const int * lc = live_count.data_ptr<int>();
    switch (M) {
        case 1: launch_q4_0_mmvq<1, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 2: launch_q4_0_mmvq<2, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 3: launch_q4_0_mmvq<3, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 4: launch_q4_0_mmvq<4, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 5: launch_q4_0_mmvq<5, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 6: launch_q4_0_mmvq<6, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 7: launch_q4_0_mmvq<7, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
        case 8: launch_q4_0_mmvq<8, false>(qsp, sp, nullptr, nullptr, vy, dst, (int)K, N, lc, stream); break;
    }
}

void q4_0_mmvq_swiglu_bf16(
    torch::Tensor up_qs, torch::Tensor up_scales,
    torch::Tensor gate_qs, torch::Tensor gate_scales,
    torch::Tensor x_q8_pt, torch::Tensor out, int64_t K
) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * uqp = reinterpret_cast<const uint4 *>(up_qs.data_ptr());
    const __half * usp = reinterpret_cast<const __half *>(up_scales.data_ptr());
    const uint4 * gqp = reinterpret_cast<const uint4 *>(gate_qs.data_ptr());
    const __half * gsp = reinterpret_cast<const __half *>(gate_scales.data_ptr());
    const uint8_t * vy = x_q8_pt.data_ptr<uint8_t>();
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: launch_q4_0_mmvq<1, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 2: launch_q4_0_mmvq<2, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 3: launch_q4_0_mmvq<3, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 4: launch_q4_0_mmvq<4, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 5: launch_q4_0_mmvq<5, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 6: launch_q4_0_mmvq<6, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 7: launch_q4_0_mmvq<7, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
        case 8: launch_q4_0_mmvq<8, true>(uqp, usp, gqp, gsp, vy, dst, (int)K, N, nullptr, stream); break;
    }
}

void q4_0_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb32 = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb32 * 4;
    const int grid = (int)((threads + 255) / 256);
    q4_0_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb32
    );
}

void fused_mtp_eh_norm_concat_bf16(
    torch::Tensor emb, torch::Tensor h, torch::Tensor enorm_w, torch::Tensor hnorm_w, torch::Tensor out, double eps
) {
    const int T = (int)emb.size(0);
    const int K = (int)emb.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_mtp_eh_norm_concat_bf16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(emb.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(h.data_ptr()),
        enorm_w.data_ptr<float>(),
        hnorm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        K, (float)eps
    );
}

void fused_gdn_norm_gate_perm_fwht_q8(
    torch::Tensor gdn_out,
    torch::Tensor z,
    torch::Tensor ssm_norm_w,
    c10::optional<torch::Tensor> signs,
    torch::Tensor out_q8,
    double eps,
    int64_t num_v_heads,
    int64_t num_k_heads,
    bool permute_grouped
) {
    const int64_t M = gdn_out.size(0);
    const int n_blk_1024 = (int)((num_v_heads * 128) >> 10);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(M * n_blk_1024));
    const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(gdn_out.data_ptr());
    const __nv_bfloat16 * zp = reinterpret_cast<const __nv_bfloat16 *>(z.data_ptr());
    const float * nw = ssm_norm_w.data_ptr<float>();
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    const int64_t z_stride = z.stride(0);
    if (signs.has_value() && signs.value().defined()) {
        fused_gdn_norm_gate_perm_fwht_q8_kernel<true><<<grid, 256, 0, stream>>>(
            gp, zp, nw, signs.value().data_ptr<float>(), vy, M, z_stride, (float)eps,
            (int)num_v_heads, (int)num_k_heads, permute_grouped
        );
    } else {
        fused_gdn_norm_gate_perm_fwht_q8_kernel<false><<<grid, 256, 0, stream>>>(
            gp, zp, nw, nullptr, vy, M, z_stride, (float)eps,
            (int)num_v_heads, (int)num_k_heads, permute_grouped
        );
    }
}

void fused_attn_sigmoid_gate_fwht_q8(
    torch::Tensor attn_out,
    torch::Tensor gate,
    c10::optional<torch::Tensor> signs,
    torch::Tensor out_q8
) {
    const int64_t M = attn_out.size(0);
    const int64_t K = attn_out.numel() / M;
    const int n_blk_1024 = (int)(K >> 10);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(M * n_blk_1024));
    const __nv_bfloat16 * ap = reinterpret_cast<const __nv_bfloat16 *>(attn_out.data_ptr());
    const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr());
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_attn_sigmoid_gate_fwht_q8_kernel<true><<<grid, 256, 0, stream>>>(
            ap, gp, signs.value().data_ptr<float>(), vy, M, K
        );
    } else {
        fused_attn_sigmoid_gate_fwht_q8_kernel<false><<<grid, 256, 0, stream>>>(
            ap, gp, nullptr, vy, M, K
        );
    }
}

void gdn_recurrent_spec_cuda(
    torch::Tensor conv_out,
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor dt_bias,
    torch::Tensor ssm_a,
    torch::Tensor ssm_state,
    torch::Tensor gdn_out,
    torch::Tensor rec_k,
    torch::Tensor rec_d,
    torch::Tensor rec_y,
    torch::Tensor cu_seqlens_q,
    torch::Tensor state_indices,
    int64_t num_k_heads,
    int64_t num_v_heads,
    double q_scale,
    double eps,
    int64_t layer_slot
) {
    const int B = (int)state_indices.size(0);
    const bool stacked = rec_y.dim() == 4;
    const int max_w = (int)(stacked ? rec_y.size(2) : rec_y.size(1));
    float * rk_ptr = rec_k.data_ptr<float>() + (stacked ? layer_slot * rec_k.stride(0) : 0);
    float * rd_ptr = rec_d.data_ptr<float>() + (stacked ? layer_slot * rec_d.stride(0) : 0);
    float * ry_ptr = rec_y.data_ptr<float>() + (stacked ? layer_slot * rec_y.stride(0) : 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)num_v_heads, (unsigned)B);
    if (max_w >= 3 && max_w <= 8) {
        gdn_recurrent_spec_fast_bf16_cuda_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(conv_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
            dt_bias.data_ptr<float>(),
            ssm_a.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(ssm_state.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(gdn_out.data_ptr()),
            rk_ptr,
            rd_ptr,
            ry_ptr,
            cu_seqlens_q.data_ptr<int>(),
            state_indices.data_ptr<int>(),
            conv_out.stride(0),
            alpha.stride(0),
            beta.stride(0),
            ssm_state.stride(0),
            ssm_state.stride(1),
            (int)num_k_heads,
            (int)num_v_heads,
            max_w,
            (float)q_scale,
            (float)eps
        );
    } else {
        gdn_recurrent_spec_bf16_cuda_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(conv_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
            dt_bias.data_ptr<float>(),
            ssm_a.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(ssm_state.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(gdn_out.data_ptr()),
            rk_ptr,
            rd_ptr,
            ry_ptr,
            cu_seqlens_q.data_ptr<int>(),
            state_indices.data_ptr<int>(),
            conv_out.stride(0),
            alpha.stride(0),
            beta.stride(0),
            ssm_state.stride(0),
            ssm_state.stride(1),
            (int)num_k_heads,
            (int)num_v_heads,
            max_w,
            (float)q_scale,
            (float)eps
        );
    }
}

void fused_add_rrms_bf16(
    torch::Tensor hidden,
    c10::optional<torch::Tensor> delta,
    torch::Tensor rrms_out,
    double eps
) {
    const int M = (int)hidden.size(0);
    const int K = (int)hidden.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    __nv_bfloat16 * h_ptr = reinterpret_cast<__nv_bfloat16 *>(hidden.data_ptr());
    float * r_ptr = rrms_out.data_ptr<float>();
    if (delta.has_value() && delta.value().defined()) {
        const __nv_bfloat16 * d_ptr = reinterpret_cast<const __nv_bfloat16 *>(delta.value().data_ptr());
        if (K == 5120) {
            fused_add_rrms_bf16_kernel<true, 640><<<M, 640, 0, stream>>>(h_ptr, d_ptr, r_ptr, K, (float)eps);
        } else {
            fused_add_rrms_bf16_kernel<true, 256><<<M, 256, 0, stream>>>(h_ptr, d_ptr, r_ptr, K, (float)eps);
        }
    } else {
        if (K == 5120) {
            fused_add_rrms_bf16_kernel<false, 640><<<M, 640, 0, stream>>>(h_ptr, nullptr, r_ptr, K, (float)eps);
        } else {
            fused_add_rrms_bf16_kernel<false, 256><<<M, 256, 0, stream>>>(h_ptr, nullptr, r_ptr, K, (float)eps);
        }
    }
}

void fused_norm_fwht_q8_bf16(
    torch::Tensor hidden,
    torch::Tensor rrms_in,
    torch::Tensor norm_w,
    c10::optional<torch::Tensor> signs,
    torch::Tensor out_q8
) {
    const int64_t M = hidden.size(0);
    const int64_t K = hidden.size(1);
    const int64_t n_rows = M * (K >> 10);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * hp = reinterpret_cast<const __nv_bfloat16 *>(hidden.data_ptr());
    const float * rp = rrms_in.data_ptr<float>();
    const float * nw = norm_w.data_ptr<float>();
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_norm_fwht_q8_bf16_kernel<true><<<(unsigned)n_rows, 256, 0, stream>>>(
            hp, rp, nw, signs.value().data_ptr<float>(), vy, M, K
        );
    } else {
        fused_norm_fwht_q8_bf16_kernel<false><<<(unsigned)n_rows, 256, 0, stream>>>(
            hp, rp, nw, nullptr, vy, M, K
        );
    }
}

void gdn_conv1d_silu_spec_cuda(
    torch::Tensor qkv, torch::Tensor conv_w, torch::Tensor conv_state,
    torch::Tensor out, torch::Tensor rec_x,
    torch::Tensor cu_seqlens_q, torch::Tensor state_indices,
    int64_t layer_slot
) {
    const int B = (int)state_indices.size(0);
    const int channels = (int)out.size(1);
    const bool stacked = rec_x.dim() == 4;
    const int max_w = (int)(stacked ? rec_x.size(2) : rec_x.size(1));
    __nv_bfloat16 * rx_ptr = reinterpret_cast<__nv_bfloat16 *>(rec_x.data_ptr())
        + (stacked ? layer_slot * rec_x.stride(0) : 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((channels + 319) / 320), (unsigned)B);
    gdn_conv1d_silu_cuda_kernel<true, 160><<<grid, 160, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
        conv_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        rx_ptr,
        cu_seqlens_q.data_ptr<int>(),
        state_indices.data_ptr<int>(),
        qkv.stride(0), conv_state.stride(0), channels, max_w
    );
}

void gdn_conv1d_silu_nonspec_cuda(
    torch::Tensor qkv, torch::Tensor conv_w, torch::Tensor conv_state,
    torch::Tensor out, torch::Tensor cu_seqlens_q, torch::Tensor state_indices
) {
    const int B = (int)state_indices.size(0);
    const int channels = (int)out.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((channels + 319) / 320), (unsigned)B);
    gdn_conv1d_silu_cuda_kernel<false, 160><<<grid, 160, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
        conv_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nullptr,
        cu_seqlens_q.data_ptr<int>(),
        state_indices.data_ptr<int>(),
        qkv.stride(0), conv_state.stride(0), channels, 0
    );
}

void gdn_commit_conv_cuda(
    torch::Tensor conv_state, torch::Tensor rec_x,
    torch::Tensor state_indices, torch::Tensor emitted_counts
) {
    const int B = (int)state_indices.size(0);
    const int channels = (int)rec_x.size(2);
    const int max_w = (int)rec_x.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((channels + 511) / 512), (unsigned)B);
    gdn_commit_conv_cuda_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rec_x.data_ptr()),
        state_indices.data_ptr<int>(),
        emitted_counts.data_ptr<int>(),
        conv_state.stride(0), channels, max_w
    );
}

void gdn_commit_recurrent_cuda(
    torch::Tensor ssm_state, torch::Tensor rec_k, torch::Tensor rec_d, torch::Tensor rec_y,
    torch::Tensor state_indices, torch::Tensor emitted_counts,
    int64_t num_k_heads, int64_t num_v_heads
) {
    const int B = (int)state_indices.size(0);
    const int max_w = (int)rec_y.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_v_heads * 4), (unsigned)B);
    gdn_commit_recurrent_cuda_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(ssm_state.data_ptr()),
        rec_k.data_ptr<float>(),
        rec_d.data_ptr<float>(),
        rec_y.data_ptr<float>(),
        state_indices.data_ptr<int>(),
        emitted_counts.data_ptr<int>(),
        ssm_state.stride(0), ssm_state.stride(1),
        (int)num_k_heads, (int)num_v_heads, max_w
    );
}

void gdn_commit_conv_all_cuda(
    torch::Tensor state_backing, torch::Tensor rec_x_all,
    torch::Tensor state_indices, torch::Tensor emitted_counts,
    int64_t conv0_off_b, int64_t layer_stride_b, int64_t num_layers
) {
    const int B = (int)state_indices.size(0);
    const int max_w = (int)rec_x_all.size(2);
    const int channels = (int)rec_x_all.size(3);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((channels + 511) / 512), (unsigned)num_layers, (unsigned)B);
    gdn_commit_conv_all_cuda_kernel<<<grid, 256, 0, stream>>>(
        state_backing.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16 *>(rec_x_all.data_ptr()),
        state_indices.data_ptr<int>(),
        emitted_counts.data_ptr<int>(),
        state_backing.stride(0), conv0_off_b, layer_stride_b,
        rec_x_all.stride(0), channels, max_w
    );
}

void gdn_commit_recurrent_all_cuda(
    torch::Tensor state_backing, torch::Tensor rec_k_all, torch::Tensor rec_d_all, torch::Tensor rec_y_all,
    torch::Tensor state_indices, torch::Tensor emitted_counts,
    int64_t rec0_off_b, int64_t layer_stride_b, int64_t num_layers,
    int64_t num_k_heads, int64_t num_v_heads
) {
    const int B = (int)state_indices.size(0);
    const int max_w = (int)rec_y_all.size(2);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_v_heads * 4), (unsigned)num_layers, (unsigned)B);
    gdn_commit_recurrent_all_cuda_kernel<<<grid, 256, 0, stream>>>(
        state_backing.data_ptr<uint8_t>(),
        rec_k_all.data_ptr<float>(),
        rec_d_all.data_ptr<float>(),
        rec_y_all.data_ptr<float>(),
        state_indices.data_ptr<int>(),
        emitted_counts.data_ptr<int>(),
        state_backing.stride(0), rec0_off_b, layer_stride_b,
        rec_k_all.stride(0), rec_d_all.stride(0), rec_y_all.stride(0),
        (int)num_k_heads, (int)num_v_heads, max_w
    );
}

void gdn_recurrent_nonspec_cuda(
    torch::Tensor conv_out, torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor dt_bias, torch::Tensor ssm_a, torch::Tensor ssm_state,
    torch::Tensor gdn_out, torch::Tensor cu_seqlens_q, torch::Tensor state_indices,
    int64_t num_k_heads, int64_t num_v_heads, double q_scale, double eps
) {
    const int B = (int)state_indices.size(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)num_v_heads, (unsigned)B);
    gdn_recurrent_nonspec_bf16_cuda_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
        dt_bias.data_ptr<float>(),
        ssm_a.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(ssm_state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(gdn_out.data_ptr()),
        cu_seqlens_q.data_ptr<int>(),
        state_indices.data_ptr<int>(),
        conv_out.stride(0), alpha.stride(0), beta.stride(0),
        ssm_state.stride(0), ssm_state.stride(1),
        (int)num_k_heads, (int)num_v_heads,
        (float)q_scale, (float)eps
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht_1024_bf16", &fwht_1024_bf16, "Fast Walsh-Hadamard Transform (N=1024) on BF16");
    m.def("quantize_q8_1_pt_bf16", &quantize_q8_1_pt_bf16, "Planar-transposed Q8_1 quantization from BF16 (Q4_0)");
    m.def("quantize_q8_128_pt_bf16", &quantize_q8_128_pt_bf16, "Unified Q8_128 quantization from BF16 (PTQ1_0)");
    m.def("ptq1_0_mmvq_bf16", &ptq1_0_mmvq_bf16, "PTQ1_0 zero-SMEM sw8 MMVQ (1..8 cols) -> BF16");
    m.def("ptq1_0_mmvq_swiglu_bf16", &ptq1_0_mmvq_swiglu_bf16, "Fused SwiGLU PTQ1_0 zero-SMEM sw8 MMVQ (1..8 cols) -> BF16");
    m.def("ptq1_0_mmvq_swiglu_packed_bf16", &ptq1_0_mmvq_swiglu_packed_bf16, "Fused row-interleaved SwiGLU PTQ1_0 sw8 MMVQ -> BF16");
    m.def("ptq1_0_dequant_bf16", &ptq1_0_dequant_bf16, "PTQ1_0 LUT+STG128 dequantization -> BF16");
    m.def("ptq1_0_embedding_bf16", &ptq1_0_embedding_bf16, "PTQ1_0 direct row embedding lookup -> BF16");
    m.def("repack_ptq1_to_ptq2", &repack_ptq1_to_ptq2, "Repack PTQ1_0 -> aligned 2-bit PTQ2");
    m.def("quantize_q8_1_contig_bf16", &quantize_q8_1_contig_bf16, "Contiguous Q8_1 quantization from BF16");
    m.def("ptq2_mmvq_bf16", &ptq2_mmvq_bf16, "Aligned 2-bit PTQ2 MMVQ (1..8 cols) -> BF16");
    m.def("ptq2_mmvq_swiglu_bf16", &ptq2_mmvq_swiglu_bf16, "Fused SwiGLU PTQ2 MMVQ (1..8 cols) -> BF16");
    m.def("ptq2_dequant_bf16", &ptq2_dequant_bf16, "Aligned 2-bit PTQ2 dequant -> BF16");
    m.def("fused_fwht_1024_q8_pt_bf16", &fused_fwht_1024_q8_pt_bf16, "Fused FWHT-1024 + planar Q8_1 quantization");
    m.def("fused_add_rmsnorm_bf16", &fused_add_rmsnorm_bf16, "Fused residual add + RMSNorm -> BF16");
    m.def("fused_add_rrms_bf16", &fused_add_rrms_bf16, "Fused residual add + RRMS only (skips BF16 normed write)");
    m.def("fused_norm_fwht_q8_bf16", &fused_norm_fwht_q8_bf16, "Fused RMSNorm + FWHT-1024 + Q8_1_PT");
    m.def("fused_gdn_norm_gate_perm_bf16", &fused_gdn_norm_gate_perm_bf16, "Fused GDN gated RMSNorm + grouped head permute");
    m.def("fused_gdn_norm_gate_perm_fwht_q8", &fused_gdn_norm_gate_perm_fwht_q8, "Fused GDN norm+gate+perm+FWHT-1024+Q8_1_PT");
    m.def("small_bf16_gemv", &small_bf16_gemv, "Fast small-N multi-col BF16 GEMV for ssm_alpha_beta");
    m.def("small_bf16_gemv_norm", &small_bf16_gemv_norm, "Fused RMSNorm + small-N multi-col BF16 GEMV for ssm_alpha_beta");
    m.def("small_q8_g128_gemv", &small_q8_g128_gemv, "Fast small-N Q8_G128 GEMV/GEMM for ssm_alpha_beta");
    m.def("small_q8_g128_gemv_norm", &small_q8_g128_gemv_norm, "Fused RMSNorm + small-N Q8_G128 GEMV/GEMM for ssm_alpha_beta");
    m.def("fused_qk_norm_rope_kv_write_bf16", &fused_qk_norm_rope_kv_write_bf16, "Fused Q/K RMSNorm + partial RoPE + paged KV write");
    m.def("fused_qk_norm_rope_kv_write_packed_fp8", &fused_qk_norm_rope_kv_write_packed_fp8, "Fused Q/K RMSNorm + partial RoPE + packed FP8 paged KV write");
    m.def("fused_attn_sigmoid_gate_bf16", &fused_attn_sigmoid_gate_bf16, "Fused attention output sigmoid gate");
    m.def("fused_attn_sigmoid_gate_fwht_q8", &fused_attn_sigmoid_gate_fwht_q8, "Fused attention sigmoid gate + FWHT-1024 + Q8_1_PT");
    m.def("gdn_recurrent_spec_cuda", &gdn_recurrent_spec_cuda, "Zero-spill CUDA GDN speculative recurrence (BF16 state)");
    m.def("gdn_recurrent_nonspec_cuda", &gdn_recurrent_nonspec_cuda, "Zero-spill CUDA GDN in-place recurrence (BF16 state)");
    m.def("gdn_conv1d_silu_spec_cuda", &gdn_conv1d_silu_spec_cuda, "Zero-spill CUDA GDN speculative conv1d+SiLU");
    m.def("gdn_conv1d_silu_nonspec_cuda", &gdn_conv1d_silu_nonspec_cuda, "Zero-spill CUDA GDN in-place conv1d+SiLU");
    m.def("gdn_commit_conv_cuda", &gdn_commit_conv_cuda, "Zero-spill CUDA GDN conv state commit");
    m.def("gdn_commit_recurrent_cuda", &gdn_commit_recurrent_cuda, "Zero-spill CUDA GDN recurrent state commit");
    m.def("gdn_commit_conv_all_cuda", &gdn_commit_conv_all_cuda, "Batched 48-layer CUDA GDN conv state commit");
    m.def("gdn_commit_recurrent_all_cuda", &gdn_commit_recurrent_all_cuda, "Batched 48-layer CUDA GDN recurrent state commit");
    m.def("repack_q4_0_aligned", &repack_q4_0_aligned, "Repack GGUF Q4_0 -> 16B-aligned Q4_0");
    m.def("q4_0_mmvq_bf16", &q4_0_mmvq_bf16, "Aligned Q4_0 zero-SMEM sw8 MMVQ (1..8 cols) -> BF16");
    m.def("q4_0_mmvq_bf16_guarded", &q4_0_mmvq_bf16_guarded, "Guarded aligned Q4_0 zero-SMEM sw8 MMVQ with live_count early exit");
    m.def("q4_0_mmvq_swiglu_bf16", &q4_0_mmvq_swiglu_bf16, "Fused SwiGLU Q4_0 zero-SMEM sw8 MMVQ (1..8 cols) -> BF16");
    m.def("q4_0_dequant_bf16", &q4_0_dequant_bf16, "Aligned Q4_0 vectorized dequant -> BF16");
    m.def("fused_mtp_eh_norm_concat_bf16", &fused_mtp_eh_norm_concat_bf16, "Fused MTP enorm + hnorm + concat -> BF16");
}
