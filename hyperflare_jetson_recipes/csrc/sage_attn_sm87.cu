// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 SageAttention v1 (HEAD_DIM=128, Bidirectional + Optional GPU valid_k_len Mask)
//   - Smooth-K per-head channel mean (strictly over [0, eff_k_len))
//   - Per-token symmetric INT8 Q quantizer (q_scale [B, H, Sq])
//   - Per-tile (BK=64) Smooth-K symmetric INT8 K quantizer (k_scale [B, H, ceil(Sk/64)])
//   - Zero-spill fused FlashAttention forward kernel:
//       * BQ=64, BK=64, HEAD_DIM=128, 4 warps (128 threads, 16x64 per warp)
//       * Double-buffered cp.async.cg SMEM: 2*(8 KiB K_q8 + 16 KiB V_bf16) = 48 KiB
//       * Q_q8 resident in 16 u32 registers per thread
//       * Q x K^T via ldmatrix.m8n8.x4 + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//       * Online safe softmax via ex2.approx.ftz.f32 (MUFU.EX2)
//       * P x V via ldmatrix.trans.m8n8.x4 + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

inline void check_sm80_or_newer(int device_index) {
    const auto* prop = at::cuda::getDeviceProperties(device_index);
    TORCH_CHECK(
        prop->major >= 8,
        "sage_attn_sm87 requires an SM80+ (Ampere/SM87) CUDA GPU, got sm_",
        prop->major,
        prop->minor
    );
}

constexpr int HEAD_DIM = 128;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ int resolve_eff_k_len(
    int Sk,
    const int32_t* valid_k_len_i32,
    const int64_t* valid_k_len_i64
) {
    int64_t raw = Sk;
    if (valid_k_len_i32 != nullptr) {
        raw = static_cast<int64_t>(*valid_k_len_i32);
    } else if (valid_k_len_i64 != nullptr) {
        raw = *valid_k_len_i64;
    }
    if (raw < 0) return 0;
    if (raw > Sk) return Sk;
    return static_cast<int>(raw);
}

__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ int8_t quant_sym_i8(float val, float inv_scale) {
    int q = __float2int_rn(val * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint2 quant_pack_i8x8(const float (&vals)[8], float inv_scale) {
    uint2 packed;
    packed.x = pack_i8x4(
        quant_sym_i8(vals[0], inv_scale),
        quant_sym_i8(vals[1], inv_scale),
        quant_sym_i8(vals[2], inv_scale),
        quant_sym_i8(vals[3], inv_scale)
    );
    packed.y = pack_i8x4(
        quant_sym_i8(vals[4], inv_scale),
        quant_sym_i8(vals[5], inv_scale),
        quant_sym_i8(vals[6], inv_scale),
        quant_sym_i8(vals[7], inv_scale)
    );
    return packed;
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t* R, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t* R, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t* d,
    const uint32_t* a,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float* d,
    const uint32_t* a,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

// ---------------------------------------------------------------------------
// Kernel 1: Smooth-K Per-Head Channel Mean
//   k:      [B*H, Sk, 128] bf16
//   k_mean: [B*H, 128] f32
//   Averages strictly over tokens j in [0, eff_k_len).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) sage_smooth_k_mean_kernel(
    const __nv_bfloat16* __restrict__ k,
    float* __restrict__ k_mean,
    int Sk,
    const int32_t* __restrict__ valid_k_len_i32,
    const int64_t* __restrict__ valid_k_len_i64
) {
    const int bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 4;   // 0..15
    const int col_grp = tid & 15;      // 0..15 (8 bf16 per group = 128 cols)

    const int eff_k_len = resolve_eff_k_len(Sk, valid_k_len_i32, valid_k_len_i64);
    const __nv_bfloat16* k_bh = k + static_cast<int64_t>(bh) * Sk * HEAD_DIM;

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
    }

    for (int j = row_in_blk; j < eff_k_len; j += 16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            k_bh + static_cast<int64_t>(j) * HEAD_DIM + col_grp * 8
        );
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(v2[p]);
            acc[2 * p + 0] += f.x;
            acc[2 * p + 1] += f.y;
        }
    }

    __shared__ float smem_sum[16][HEAD_DIM];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_sum[row_in_blk][col_grp * 8 + i] = acc[i];
    }
    __syncthreads();

    if (tid < HEAD_DIM) {
        float total = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            total += smem_sum[r][tid];
        }
        const float inv_n = (eff_k_len > 0) ? (1.0f / static_cast<float>(eff_k_len)) : 0.0f;
        k_mean[static_cast<int64_t>(bh) * HEAD_DIM + tid] = total * inv_n;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Smooth-K + Per-Tile (BK=64) Symmetric INT8 K Quantizer
//   k:       [B*H, Sk, 128] bf16
//   k_mean:  [B*H, 128] f32
//   k_q8:    [B*H, Sk, 128] int8
//   k_scale: [B*H, ceil(Sk/64)] f32
//   Masked tokens (j >= eff_k_len) are excluded from absmax and written as 0.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) sage_quant_k_smooth_tile64_kernel(
    const __nv_bfloat16* __restrict__ k,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ k_q8,
    float* __restrict__ k_scale,
    int Sk,
    int num_k_tiles,
    const int32_t* __restrict__ valid_k_len_i32,
    const int64_t* __restrict__ valid_k_len_i64
) {
    const int kb = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 4;   // 0..15
    const int col_grp = tid & 15;      // 0..15 -> 8 elems
    const int col_base = col_grp * 8;

    const int eff_k_len = resolve_eff_k_len(Sk, valid_k_len_i32, valid_k_len_i64);
    const int kb_base = kb * BK;

    const __nv_bfloat16* k_bh = k + static_cast<int64_t>(bh) * Sk * HEAD_DIM;
    int8_t* kq_bh = k_q8 + static_cast<int64_t>(bh) * Sk * HEAD_DIM;
    const float* km_bh = k_mean + static_cast<int64_t>(bh) * HEAD_DIM;

    float km_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        km_reg[i] = km_bh[col_base + i];
    }

    float vals[4][8];
    float local_max = 0.0f;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int j = kb_base + it * 16 + row_in_blk;
        if (j < eff_k_len) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                k_bh + static_cast<int64_t>(j) * HEAD_DIM + col_base
            );
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(v2[p]);
                const float s0 = f.x - km_reg[2 * p + 0];
                const float s1 = f.y - km_reg[2 * p + 1];
                vals[it][2 * p + 0] = s0;
                vals[it][2 * p + 1] = s1;
                local_max = fmaxf(local_max, fmaxf(fabsf(s0), fabsf(s1)));
            }
        }
    }

    // Block-wide max reduction across 256 threads (8 warps)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }

    __shared__ float warp_max[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        warp_max[warp_id] = local_max;
    }
    __syncthreads();

    float tile_max = 0.0f;
    if (warp_id == 0) {
        tile_max = (lane_id < 8) ? warp_max[lane_id] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, offset));
        }
        if (lane_id == 0) {
            warp_max[0] = tile_max;
        }
    }
    __syncthreads();

    tile_max = warp_max[0];
    const float scale = (tile_max > 0.0f) ? (tile_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = (tile_max > 0.0f) ? (127.0f / tile_max) : 0.0f;

    if (tid == 0) {
        k_scale[static_cast<int64_t>(bh) * num_k_tiles + kb] = scale;
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int j = kb_base + it * 16 + row_in_blk;
        if (j < Sk) {
            const uint2 packed = (j < eff_k_len)
                ? quant_pack_i8x8(vals[it], inv_scale)
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(
                kq_bh + static_cast<int64_t>(j) * HEAD_DIM + col_base
            ) = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Per-Token Symmetric INT8 Q Quantizer
//   q:       [B*H, Sq, 128] bf16
//   q_q8:    [B*H, Sq, 128] int8
//   q_scale: [B*H, Sq] f32
//   16 threads (half-warp) per token row, 16 rows per CTA, 0 SMEM.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 6) sage_quant_q_per_token_kernel(
    const __nv_bfloat16* __restrict__ q,
    int8_t* __restrict__ q_q8,
    float* __restrict__ q_scale,
    int Sq
) {
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 4;   // 0..15
    const int col_grp = tid & 15;      // 0..15 -> 8 elems
    const int q_idx = blockIdx.x * 16 + row_in_blk;

    if (q_idx >= Sq) return;

    const int col_base = col_grp * 8;
    const __nv_bfloat16* q_row = q + (static_cast<int64_t>(bh) * Sq + q_idx) * HEAD_DIM;
    int8_t* qq_row = q_q8 + (static_cast<int64_t>(bh) * Sq + q_idx) * HEAD_DIM;

    const uint4 raw = *reinterpret_cast<const uint4*>(q_row + col_base);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(v2[p]);
        vals[2 * p + 0] = f.x;
        vals[2 * p + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    // Half-warp (16-lane) max reduction using exact 16-lane active mask (safe on odd Sq under ITS)
    const unsigned half_warp_mask = (row_in_blk & 1) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(half_warp_mask, amax, offset, 16));
    }

    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    if (col_grp == 0) {
        q_scale[static_cast<int64_t>(bh) * Sq + q_idx] = scale;
    }

    *reinterpret_cast<uint2*>(qq_row + col_base) = quant_pack_i8x8(vals, inv_scale);
}

// ---------------------------------------------------------------------------
// Kernel 4: SM87 SageAttention v1 Forward (HEAD_DIM=128, Bidirectional + Mask)
//   Tile: BQ=64, BK=64, HEAD_DIM=128, 4 warps (128 threads, 16x64 per warp)
//   SMEM: 2 * (64*128B K_q8 + 64*256B V_bf16) = 49,152 B (48 KiB exact)
//   Q x K^T: IMMA.16832.S8.S8 (32 inst/warp/tile)
//   Softmax: MUFU.EX2 (ex2.approx.ftz.f32)
//   P x V:   HMMA.16816.F32.BF16 (64 inst/warp/tile)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int swizzle_k_u4(int r, int c) {
    return r * 8 + (c ^ (r & 7));
}

__device__ __forceinline__ int swizzle_v_u4(int r, int c) {
    return r * 16 + (c ^ (r & 7));
}

template <int R_LO>
__device__ __forceinline__ void store_o_row(
    __nv_bfloat16* __restrict__ out_bh,
    const float (&o_acc)[8][8],
    int q_row,
    int Sq,
    int tid_in_grp,
    float inv_l
) {
    if (q_row < Sq) {
        __nv_bfloat16* dst = out_bh + static_cast<int64_t>(q_row) * HEAD_DIM;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int c0 = dt * 16 + tid_in_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + c0) =
                pack_bf16x2(o_acc[dt][R_LO] * inv_l, o_acc[dt][R_LO + 1] * inv_l);
            *reinterpret_cast<uint32_t*>(dst + c0 + 8) =
                pack_bf16x2(o_acc[dt][R_LO + 4] * inv_l, o_acc[dt][R_LO + 5] * inv_l);
        }
    }
}

__global__ void __launch_bounds__(128, 3) sage_attn_fwd_hd128_bf16_kernel(
    const int8_t* __restrict__ q_q8,
    const int8_t* __restrict__ k_q8,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ out,
    int Sq,
    int Sk,
    int num_k_tiles_alloc,
    float sm_scale_log2,
    const int32_t* __restrict__ valid_k_len_i32,
    const int64_t* __restrict__ valid_k_len_i64
) {
    const int q_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;       // 0..3
    const int lane_id = tid & 31;       // 0..31
    const int group_id = lane_id >> 2;  // 0..7
    const int tid_in_grp = lane_id & 3; // 0..3

    const int eff_k_len = resolve_eff_k_len(Sk, valid_k_len_i32, valid_k_len_i64);
    const int num_k_tiles = (eff_k_len + BK - 1) / BK;

    // Double-buffered SMEM: 16 KiB K_q8 + 32 KiB V_bf16 = 48 KiB exact
    __shared__ uint4 k_smem[2][BK * 8];
    __shared__ uint4 v_smem[2][BK * 16];

    // Persistent FP32 output accumulators and online softmax states
    float o_acc[8][8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            o_acc[dt][r] = 0.0f;
        }
    }
    float l0 = 0.0f;
    float l1 = 0.0f;

    if (num_k_tiles > 0) {
        // Load Q_q8 directly into m16n8k32 A-fragments (16 u32 registers per thread)
        uint32_t q_frag[4][4];
        float qs0;
        float qs1;
        {
            const int q_row_base = q_tile * BQ + warp_id * 16;
            const int q_row0 = q_row_base + group_id;
            const int q_row1 = q_row0 + 8;
            const int8_t* q_bh = q_q8 + static_cast<int64_t>(bh) * Sq * HEAD_DIM;
            const float* qs_bh = q_scale + static_cast<int64_t>(bh) * Sq;
            const int q_col_lo = tid_in_grp * 4;
            const int q_col_hi = 16 + tid_in_grp * 4;
            const int8_t* q_ptr0 = q_bh + static_cast<int64_t>(q_row0) * HEAD_DIM;
            const int8_t* q_ptr1 = q_bh + static_cast<int64_t>(q_row1) * HEAD_DIM;

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d_off = ks * 32;
                if (q_row0 < Sq) {
                    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(q_ptr0 + d_off + q_col_lo);
                    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(q_ptr0 + d_off + q_col_hi);
                } else {
                    q_frag[ks][0] = 0u;
                    q_frag[ks][2] = 0u;
                }
                if (q_row1 < Sq) {
                    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(q_ptr1 + d_off + q_col_lo);
                    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(q_ptr1 + d_off + q_col_hi);
                } else {
                    q_frag[ks][1] = 0u;
                    q_frag[ks][3] = 0u;
                }
            }
            qs0 = (q_row0 < Sq) ? (qs_bh[q_row0] * sm_scale_log2) : 0.0f;
            qs1 = (q_row1 < Sq) ? (qs_bh[q_row1] * sm_scale_log2) : 0.0f;
        }

        const int64_t kv_bh_off = static_cast<int64_t>(bh) * Sk * HEAD_DIM;
        const int8_t* k_bh = k_q8 + kv_bh_off;
        const __nv_bfloat16* v_bh = v + kv_bh_off;
        const float* ks_bh = k_scale + static_cast<int64_t>(bh) * num_k_tiles_alloc;

        auto issue_load_k = [&](int stage, int kb_idx) {
            const int kb_base = kb_idx * BK;
            const int k_ld_row = tid >> 3;   // 0..15
            const int k_ld_col = tid & 7;    // 0..7 (16B chunks = 128B row)
            uint4* dst_base = k_smem[stage];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = it * 16 + k_ld_row;
                const int g_row = kb_base + r;
                const bool valid = (g_row < eff_k_len);
                const void* src = valid
                    ? static_cast<const void*>(k_bh + static_cast<int64_t>(g_row) * HEAD_DIM + k_ld_col * 16)
                    : static_cast<const void*>(k_bh);
                cp_async_cg_16_z(dst_base + swizzle_k_u4(r, k_ld_col), src, valid ? 16 : 0);
            }
        };

        auto issue_load_v = [&](int stage, int kb_idx) {
            const int kb_base = kb_idx * BK;
            const int v_ld_row = tid >> 4;   // 0..7
            const int v_ld_col = tid & 15;   // 0..15 (16B chunks = 256B row)
            uint4* dst_base = v_smem[stage];
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = it * 8 + v_ld_row;
                const int g_row = kb_base + r;
                const bool valid = (g_row < eff_k_len);
                const void* src = valid
                    ? static_cast<const void*>(v_bh + static_cast<int64_t>(g_row) * HEAD_DIM + v_ld_col * 8)
                    : static_cast<const void*>(v_bh);
                cp_async_cg_16_z(dst_base + swizzle_v_u4(r, v_ld_col), src, valid ? 16 : 0);
            }
        };

        // Prologue: enqueue K[0] and V[0] into stage 0
        issue_load_k(0, 0);
        cp_async_commit();
        issue_load_v(0, 0);
        cp_async_commit();

        float m0 = -INFINITY;
        float m1 = -INFINITY;

        for (int kb = 0; kb < num_k_tiles; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const int kb_base = kb * BK;

            // Wait for K[kb] while V[kb] stays in flight
            cp_async_wait<1>();
            __syncthreads();

            // 1. Q x K^T in INT32 via mma.m16n8k32.row.col.s32.s8.s8.s32
            int32_t s_i32[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_i32[nt][0] = 0;
                s_i32[nt][1] = 0;
                s_i32[nt][2] = 0;
                s_i32[nt][3] = 0;
            }

            const uint4* k_stage = k_smem[cur];
            const int k_ldm_r_off = ((lane_id >> 4) << 3) + (lane_id & 7);
            const int k_ldm_c_off = (lane_id >> 3) & 1;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c_k = ks * 2 + k_ldm_c_off;
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int r_k = np * 16 + k_ldm_r_off;
                    uint32_t b_frag[4];
                    ldmatrix_m8n8x4(b_frag, k_stage + swizzle_k_u4(r_k, c_k));
                    mma_m16n8k32_s8(s_i32[2 * np + 0], q_frag[ks], b_frag[0], b_frag[1]);
                    mma_m16n8k32_s8(s_i32[2 * np + 1], q_frag[ks], b_frag[2], b_frag[3]);
                }
            }

            // Wait for V[kb] and ensure all warps finished reading k_smem[cur]
            cp_async_wait<0>();
            __syncthreads();

            // Prefetch K[kb+1] and V[kb+1] into nxt stage, overlapped with Softmax + P x V
            if (kb + 1 < num_k_tiles) {
                issue_load_k(nxt, kb + 1);
                cp_async_commit();
                issue_load_v(nxt, kb + 1);
                cp_async_commit();
            }

            // 2. Dequantize INT32 logits -> base-2 log scores + boundary valid_k_len mask
            const float k_sc = ks_bh[kb];
            const float scale0 = qs0 * k_sc;
            const float scale1 = qs1 * k_sc;

            float s_f32[8][4];
            if (kb_base + BK <= eff_k_len) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_f32[nt][0] = static_cast<float>(s_i32[nt][0]) * scale0;
                    s_f32[nt][1] = static_cast<float>(s_i32[nt][1]) * scale0;
                    s_f32[nt][2] = static_cast<float>(s_i32[nt][2]) * scale1;
                    s_f32[nt][3] = static_cast<float>(s_i32[nt][3]) * scale1;
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = kb_base + nt * 8 + tid_in_grp * 2;
                    const int c1 = c0 + 1;
                    s_f32[nt][0] = (c0 < eff_k_len) ? (static_cast<float>(s_i32[nt][0]) * scale0) : -INFINITY;
                    s_f32[nt][1] = (c1 < eff_k_len) ? (static_cast<float>(s_i32[nt][1]) * scale0) : -INFINITY;
                    s_f32[nt][2] = (c0 < eff_k_len) ? (static_cast<float>(s_i32[nt][2]) * scale1) : -INFINITY;
                    s_f32[nt][3] = (c1 < eff_k_len) ? (static_cast<float>(s_i32[nt][3]) * scale1) : -INFINITY;
                }
            }

            // 3. Online safe softmax (row max -> rescale O & l -> exp2 -> BF16x2 P_reg)
            float m_cur0 = -INFINITY;
            float m_cur1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                m_cur0 = fmaxf(m_cur0, fmaxf(s_f32[nt][0], s_f32[nt][1]));
                m_cur1 = fmaxf(m_cur1, fmaxf(s_f32[nt][2], s_f32[nt][3]));
            }
            m_cur0 = fmaxf(m_cur0, __shfl_xor_sync(0xFFFFFFFFu, m_cur0, 1));
            m_cur0 = fmaxf(m_cur0, __shfl_xor_sync(0xFFFFFFFFu, m_cur0, 2));
            m_cur1 = fmaxf(m_cur1, __shfl_xor_sync(0xFFFFFFFFu, m_cur1, 1));
            m_cur1 = fmaxf(m_cur1, __shfl_xor_sync(0xFFFFFFFFu, m_cur1, 2));

            const float m_new0 = fmaxf(m0, m_cur0);
            const float m_new1 = fmaxf(m1, m_cur1);

            if (kb > 0) {
                const float alpha0 = ptx_exp2(m0 - m_new0);
                const float alpha1 = ptx_exp2(m1 - m_new1);
                l0 *= alpha0;
                l1 *= alpha1;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                    o_acc[dt][4] *= alpha0;
                    o_acc[dt][5] *= alpha0;
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                    o_acc[dt][6] *= alpha1;
                    o_acc[dt][7] *= alpha1;
                }
            }
            m0 = m_new0;
            m1 = m_new1;

            uint32_t p_reg[4][4];
            float l_tile0 = 0.0f;
            float l_tile1 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = 2 * kt;
                const int nt1 = 2 * kt + 1;
                const float p00 = ptx_exp2(s_f32[nt0][0] - m_new0);
                const float p01 = ptx_exp2(s_f32[nt0][1] - m_new0);
                const float p02 = ptx_exp2(s_f32[nt0][2] - m_new1);
                const float p03 = ptx_exp2(s_f32[nt0][3] - m_new1);
                const float p10 = ptx_exp2(s_f32[nt1][0] - m_new0);
                const float p11 = ptx_exp2(s_f32[nt1][1] - m_new0);
                const float p12 = ptx_exp2(s_f32[nt1][2] - m_new1);
                const float p13 = ptx_exp2(s_f32[nt1][3] - m_new1);

                l_tile0 += (p00 + p01) + (p10 + p11);
                l_tile1 += (p02 + p03) + (p12 + p13);

                p_reg[kt][0] = pack_bf16x2(p00, p01);
                p_reg[kt][1] = pack_bf16x2(p02, p03);
                p_reg[kt][2] = pack_bf16x2(p10, p11);
                p_reg[kt][3] = pack_bf16x2(p12, p13);
            }

            l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
            l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
            l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
            l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
            l0 += l_tile0;
            l1 += l_tile1;

            // 4. P x V via ldmatrix.trans.m8n8.x4 + mma.m16n8k16.row.col.f32.bf16.bf16.f32
            const uint4* v_stage = v_smem[cur];
            const int v_ldm_r_off = lane_id & 15;
            const int v_ldm_c_off = lane_id >> 4;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int r_v = kt * 16 + v_ldm_r_off;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int c_v = dt * 2 + v_ldm_c_off;
                    uint32_t b_frag[4];
                    ldmatrix_m8n8x4_trans(b_frag, v_stage + swizzle_v_u4(r_v, c_v));
                    mma_m16n8k16_bf16(o_acc[dt] + 0, p_reg[kt], b_frag[0], b_frag[1]);
                    mma_m16n8k16_bf16(o_acc[dt] + 4, p_reg[kt], b_frag[2], b_frag[3]);
                }
            }
        }
    }

    // 5. Epilogue: divide by l_i (0 when eff_k_len == 0) and store BF16 output
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int q_row0 = q_tile * BQ + warp_id * 16 + group_id;
    __nv_bfloat16* out_bh = out + static_cast<int64_t>(bh) * Sq * HEAD_DIM;

    store_o_row<0>(out_bh, o_acc, q_row0, Sq, tid_in_grp, inv_l0);
    store_o_row<2>(out_bh, o_acc, q_row0 + 8, Sq, tid_in_grp, inv_l1);
}

void extract_valid_k_len_ptrs(
    const c10::optional<torch::Tensor>& valid_k_len,
    const torch::Device& expected_device,
    const int32_t*& ptr_i32,
    const int64_t*& ptr_i64
) {
    ptr_i32 = nullptr;
    ptr_i64 = nullptr;
    if (!valid_k_len.has_value() || !valid_k_len.value().defined()) return;
    const torch::Tensor& t = valid_k_len.value();
    TORCH_CHECK(t.is_cuda(), "valid_k_len must be a CUDA tensor");
    TORCH_CHECK(t.device() == expected_device, "valid_k_len must be on the same CUDA device");
    TORCH_CHECK(t.numel() == 1, "valid_k_len must have numel() == 1, got ", t.numel());
    if (t.scalar_type() == torch::kInt32) {
        ptr_i32 = t.data_ptr<int32_t>();
    } else if (t.scalar_type() == torch::kInt64) {
        ptr_i64 = t.data_ptr<int64_t>();
    } else {
        TORCH_CHECK(false, "valid_k_len must be int32 or int64, got ", t.scalar_type());
    }
}

}  // namespace

void sage_attn_hd128_bf16_out(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor q_q8,
    torch::Tensor k_q8,
    torch::Tensor q_scale,
    torch::Tensor k_scale,
    torch::Tensor k_mean,
    c10::optional<torch::Tensor> valid_k_len,
    double sm_scale
) {
    TORCH_CHECK(q.defined() && k.defined() && v.defined() && out.defined(),
                "q, k, v, out must be defined tensors");
    TORCH_CHECK(q_q8.defined() && k_q8.defined() && q_scale.defined() &&
                k_scale.defined() && k_mean.defined(),
                "scratch tensors must be defined");
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda(),
                "q, k, v, out must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && out.is_contiguous(),
                "q, k, v, out must be contiguous");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 &&
                v.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
                "q, k, v, out must be bfloat16");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4,
                "q, k, v, out must be 4D [B, H, S, 128]");
    TORCH_CHECK(q.size(3) == HEAD_DIM && k.size(3) == HEAD_DIM &&
                v.size(3) == HEAD_DIM && out.size(3) == HEAD_DIM,
                "head_dim must be 128");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1), "B and H must match");
    TORCH_CHECK(v.sizes() == k.sizes(), "v shape must match k");
    TORCH_CHECK(out.sizes() == q.sizes(), "out shape must match q");

    const int B = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(1));
    const int Sq = static_cast<int>(q.size(2));
    const int Sk = static_cast<int>(k.size(2));
    const int BH = B * H;
    const int num_k_tiles = (Sk + BK - 1) / BK;

    TORCH_CHECK(q_q8.is_cuda() && q_q8.is_contiguous() && q_q8.scalar_type() == torch::kInt8,
                "q_q8 must be contiguous CUDA int8");
    TORCH_CHECK(k_q8.is_cuda() && k_q8.is_contiguous() && k_q8.scalar_type() == torch::kInt8,
                "k_q8 must be contiguous CUDA int8");
    TORCH_CHECK(q_scale.is_cuda() && q_scale.is_contiguous() && q_scale.scalar_type() == torch::kFloat32,
                "q_scale must be contiguous CUDA float32");
    TORCH_CHECK(k_scale.is_cuda() && k_scale.is_contiguous() && k_scale.scalar_type() == torch::kFloat32,
                "k_scale must be contiguous CUDA float32");
    TORCH_CHECK(k_mean.is_cuda() && k_mean.is_contiguous() && k_mean.scalar_type() == torch::kFloat32,
                "k_mean must be contiguous CUDA float32");
    TORCH_CHECK(q_q8.sizes() == q.sizes(), "q_q8 shape mismatch");
    TORCH_CHECK(k_q8.sizes() == k.sizes(), "k_q8 shape mismatch");
    TORCH_CHECK(q_scale.numel() == static_cast<int64_t>(BH) * Sq, "q_scale numel mismatch");
    TORCH_CHECK(k_scale.numel() == static_cast<int64_t>(BH) * num_k_tiles, "k_scale numel mismatch");
    TORCH_CHECK(k_mean.numel() == static_cast<int64_t>(BH) * HEAD_DIM, "k_mean numel mismatch");

    TORCH_CHECK(k.device() == q.device() && v.device() == q.device() && out.device() == q.device() &&
                q_q8.device() == q.device() && k_q8.device() == q.device() &&
                q_scale.device() == q.device() && k_scale.device() == q.device() &&
                k_mean.device() == q.device(),
                "All tensors must be on the same CUDA device");

    const int32_t* ptr_i32 = nullptr;
    const int64_t* ptr_i64 = nullptr;
    extract_valid_k_len_ptrs(valid_k_len, q.device(), ptr_i32, ptr_i64);

    const int dev_idx = q.get_device();
    check_sm80_or_newer(dev_idx);

    auto check_align = [](const torch::Tensor& t, uintptr_t align, const char* name) {
        if (t.numel() > 0) {
            TORCH_CHECK(
                (reinterpret_cast<uintptr_t>(t.data_ptr()) & (align - 1u)) == 0u,
                name,
                " must be ",
                align,
                "-byte aligned"
            );
        }
    };
    check_align(q, 16u, "q");
    check_align(k, 16u, "k");
    check_align(v, 16u, "v");
    check_align(q_q8, 16u, "q_q8");
    check_align(k_q8, 16u, "k_q8");
    check_align(out, 4u, "out");

    if (BH > 0 && Sq > 0 && Sk > 0) {
        const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
        const auto out_end = out_begin + out.nbytes();
        const auto v_begin = reinterpret_cast<uintptr_t>(v.data_ptr());
        const auto v_end = v_begin + v.nbytes();
        TORCH_CHECK(out_end <= v_begin || v_end <= out_begin, "out must not alias or overlap v");
    }

    if (BH == 0 || Sq == 0) return;

    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (Sk > 0) {
        sage_smooth_k_mean_kernel<<<dim3(BH), dim3(256), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            k_mean.data_ptr<float>(),
            Sk,
            ptr_i32,
            ptr_i64
        );
        sage_quant_k_smooth_tile64_kernel<<<dim3(num_k_tiles, BH), dim3(256), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            k_mean.data_ptr<float>(),
            k_q8.data_ptr<int8_t>(),
            k_scale.data_ptr<float>(),
            Sk,
            num_k_tiles,
            ptr_i32,
            ptr_i64
        );
    }

    const int num_q_blocks = (Sq + 15) / 16;
    sage_quant_q_per_token_kernel<<<dim3(num_q_blocks, BH), dim3(256), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        q_q8.data_ptr<int8_t>(),
        q_scale.data_ptr<float>(),
        Sq
    );

    const int num_q_tiles = (Sq + BQ - 1) / BQ;
    const float sm_scale_log2 = static_cast<float>(sm_scale) * LOG2E;
    sage_attn_fwd_hd128_bf16_kernel<<<dim3(num_q_tiles, BH), dim3(128), 0, stream>>>(
        q_q8.data_ptr<int8_t>(),
        k_q8.data_ptr<int8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        q_scale.data_ptr<float>(),
        k_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        Sq,
        Sk,
        num_k_tiles,
        sm_scale_log2,
        ptr_i32,
        ptr_i64
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef SAGE_ATTN_SM87_SOURCE_SHA256
    m.attr("SOURCE_SHA256") = SAGE_ATTN_SM87_SOURCE_SHA256;
#endif
    m.def("sage_attn_hd128_bf16_out", &sage_attn_hd128_bf16_out,
          "SM87 SageAttention v1 fused Smooth-K/INT8 quant + forward with preallocated scratch");
}
