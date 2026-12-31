// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (Jetson Orin / ga10b) INT8 Tensor Core GEMM Kernels (IMMA.16832.S8.S8):
//   1. quantize_per_row_s8_bf16_into:
//        Per-token-row symmetric INT8 activation quantizer (1 f32 scale per row,
//        optional fused SmoothQuant per-channel inv_scale).
//   2. q8_pc_w8a8_gemm_bf16_into:
//        Per-channel W8A8 INT8 TC GEMM (BM=128/64, BN=128, BK=64, 8 warps, 3-stage cp.async.cg,
//        bank-conflict-free XOR-swizzled SMEM + LDSM.x4 for A & B, zero I2F/FFMA/FMUL in K loop,
//        single epilogue scaling pass).
//   3. q4_g128_w4a8_gemm_bf16_into:
//        Group-128 W4A8 INT8 TC GEMM (BM=64, BN=128, BK=128, 8 warps, 3-stage cp.async.cg,
//        accumulates 4x K=32 IMMA.16832 slices in s32 before 1 w_scale FMA pass per K=128 group,
//        single x_scale epilogue pass; supports fp16 and bf16 group scales).
//
// Packed Q4 weight layout [N, K / 2] uint8 (K-contiguous, K % 32 == 0):
//   For each 32-element K-block (kb = k / 32) of row n, byte j in [0..15] stores:
//     low  nibble (bits 0..3): u[n, kb*32 + j]      = q + 8  (q in [-8, +7], u in [0, 15])
//     high nibble (bits 4..7): u[n, kb*32 + j + 16] = q + 8  (q in [-8, +7], u in [0, 15])
//   This matches ldmatrix.m8n8.x4 directly so one 32-bit loaded word p unpacks via pure integer
//   ops into {b0, b1} for mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with zero shuffles.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int WARP_SIZE = 32;

// ---------------------------------------------------------------------------
// Low-level SM80+/SM87 PTX primitives (verified against PTX ISA 9.5)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k32_s8(
    int & d0, int & d1, int & d2, int & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void cp_async_cg_16_z(
    uint32_t smem_addr, const void * gmem_ptr, int src_bytes
) {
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

// Pure-integer branchless s4 -> s8x4 unpack (ZERO FP32 / I2F / PRMT / SHFL).
// Input p holds 4 bytes; byte i contains low nibble u_lo = q_lo + 8 in [0..15]
// and high nibble u_hi = q_hi + 8 in [0..15].
// For any u in [0..15]:
//   u + 0x78 in [0x78..0x87] (strictly < 0x100 -> zero inter-byte carry in 32-bit add)
//   (u + 0x78) ^ 0x80 maps [0..7] -> [0xF8..0xFF] (-8..-1) and [8..15] -> [0x00..0x07] (0..+7).
__device__ __forceinline__ void unpack_q4_u8_to_s8x4_pair(
    uint32_t p, uint32_t & b0, uint32_t & b1
) {
    const uint32_t lo = p & 0x0F0F0F0Fu;
    const uint32_t hi = (p >> 4) & 0x0F0F0F0Fu;
    b0 = (lo + 0x78787878u) ^ 0x80808080u;
    b1 = (hi + 0x78787878u) ^ 0x80808080u;
}

// Bank-conflict-free SMEM XOR swizzles (16-byte chunk index):
//   - 64-byte row (4 chunks of 16B): row parity selects bank half (0..15 vs 16..31),
//     ((row >> 1) & 3) permutes the 4 chunks -> 8 consecutive rows hit all 32 banks with 0 conflicts.
//     Adding any multiple of 16 rows preserves ((row >> 1) & 3) -> constant immediate offset!
//   - 128-byte row (8 chunks of 16B): (row & 7) permutes all 8 chunks -> 8 rows hit all 32 banks with 0 conflicts.
//     Adding any multiple of 16 rows preserves (row & 7) -> constant immediate offset!
__device__ __forceinline__ uint32_t swizzle_64b(int row, int chunk) {
    return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ uint32_t swizzle_128b(int row, int chunk) {
    return static_cast<uint32_t>(row * 128 + ((chunk ^ (row & 7)) << 4));
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ uint32_t pack_s8x4(int q0, int q1, int q2, int q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ int quant_s8_sym(float v, float inv_scale) {
    int qi = __float2int_rn(v * inv_scale);
    return max(-127, min(127, qi));
}

// L2-friendly CTA rasterization (group_m = 8 along M before advancing N).
__device__ __forceinline__ void swizzle_cta_pid(
    int pid, int grid_m, int grid_n, int & pid_m, int & pid_n
) {
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int rem = pid - group_id * num_pid_in_group;
    pid_m = first_pid_m + (rem % group_size_m);
    pid_n = rem / group_size_m;
}

inline void check_sm80_or_newer(int device_index) {
    const auto * prop = at::cuda::getDeviceProperties(device_index);
    TORCH_CHECK(
        prop->major >= 8,
        "sm87_int8tc_ops requires an SM80+ (Ampere/SM87) CUDA GPU, got sm_",
        prop->major,
        prop->minor
    );
}

template <auto KernelFn>
inline void ensure_max_dynamic_smem(int device_index, int smem_bytes) {
    if (smem_bytes <= 49152) {
        return;
    }
    static std::atomic<int> configured_bytes[16];
    if (device_index >= 0 && device_index < 16 &&
        configured_bytes[device_index].load(std::memory_order_acquire) >= smem_bytes) {
        return;
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes
    ));
    if (device_index >= 0 && device_index < 16) {
        configured_bytes[device_index].store(smem_bytes, std::memory_order_release);
    }
}

template <typename LaunchBf16, typename LaunchF32>
inline void dispatch_bias(
    const c10::optional<torch::Tensor> & bias_opt,
    int64_t N,
    int dev_idx,
    LaunchBf16 && launch_bf16,
    LaunchF32 && launch_f32
) {
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        const auto & bias = bias_opt.value();
        TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.numel() == N,
                    "bias must be contiguous CUDA 1D tensor of length N");
        TORCH_CHECK(bias.get_device() == dev_idx, "bias must be on the same CUDA device");
        if (bias.scalar_type() == torch::kBFloat16) {
            launch_bf16(reinterpret_cast<const __nv_bfloat16 *>(bias.data_ptr()));
        } else if (bias.scalar_type() == torch::kFloat32) {
            launch_f32(bias.data_ptr<float>());
        } else {
            TORCH_CHECK(false, "bias must be bfloat16 or float32");
        }
    } else {
        launch_bf16(nullptr);
    }
}

// ---------------------------------------------------------------------------
// Kernel 0: Per-Row Symmetric INT8 Activation Quantizer (BF16 -> INT8 + f32 scale)
//   Optional fused SmoothQuant per-channel multiplier (smooth_inv_scale [K] f32).
// ---------------------------------------------------------------------------

template <bool HAS_SMOOTH>
__launch_bounds__(256, 4)
__global__ void quantize_per_row_s8_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const float * __restrict__ smooth_inv_scale,
    int8_t * __restrict__ x_q8,
    float * __restrict__ x_scale,
    int64_t M,
    int64_t K
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const __nv_bfloat16 * x_row = x + row * K;
    int8_t * q_row = x_q8 + row * K;

    const bool vec8_aligned =
        ((K & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(q_row) & 7) == 0) &&
        (!HAS_SMOOTH || ((reinterpret_cast<uintptr_t>(smooth_inv_scale) & 15) == 0));
    const int64_t k_vec8 = vec8_aligned ? K : 0;

    auto load_vec8 = [&](int64_t k, float2 & f0, float2 & f1, float2 & f2, float2 & f3) {
        const uint4 v = *reinterpret_cast<const uint4 *>(x_row + k);
        const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
        f0 = __bfloat1622float2(b2[0]);
        f1 = __bfloat1622float2(b2[1]);
        f2 = __bfloat1622float2(b2[2]);
        f3 = __bfloat1622float2(b2[3]);
        if constexpr (HAS_SMOOTH) {
            const float4 s0 = *reinterpret_cast<const float4 *>(smooth_inv_scale + k);
            const float4 s1 = *reinterpret_cast<const float4 *>(smooth_inv_scale + k + 4);
            f0.x *= s0.x; f0.y *= s0.y;
            f1.x *= s0.z; f1.y *= s0.w;
            f2.x *= s1.x; f2.y *= s1.y;
            f3.x *= s1.z; f3.y *= s1.w;
        }
    };

    float local_amax = 0.0f;

    // Pass 1: vectorized 16B loads (8 bf16 per thread) for row amax.
    for (int64_t k = static_cast<int64_t>(tid) * 8; k < k_vec8; k += 256 * 8) {
        float2 f0, f1, f2, f3;
        load_vec8(k, f0, f1, f2, f3);
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    for (int64_t k = k_vec8 + tid; k < K; k += 256) {
        float fv = __bfloat162float(x_row[k]);
        if constexpr (HAS_SMOOTH) {
            fv *= smooth_inv_scale[k];
        }
        local_amax = fmaxf(local_amax, fabsf(fv));
    }

    __shared__ float smem_amax[8];
    float wmax = warp_reduce_max(local_amax);
    if (lane == 0) {
        smem_amax[warp_id] = wmax;
    }
    __syncthreads();

    float row_amax = (tid < 8) ? smem_amax[tid] : 0.0f;
    if (warp_id == 0) {
        row_amax = warp_reduce_max(row_amax);
        if (lane == 0) {
            smem_amax[0] = row_amax;
            x_scale[row] = row_amax * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float amax = smem_amax[0];
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    // Pass 2: quantize and store coalesced 8B (8 int8) vectors (L1/L2 hit on x_row).
    for (int64_t k = static_cast<int64_t>(tid) * 8; k < k_vec8; k += 256 * 8) {
        float2 f0, f1, f2, f3;
        load_vec8(k, f0, f1, f2, f3);
        uint2 packed;
        packed.x = pack_s8x4(
            quant_s8_sym(f0.x, inv_scale),
            quant_s8_sym(f0.y, inv_scale),
            quant_s8_sym(f1.x, inv_scale),
            quant_s8_sym(f1.y, inv_scale)
        );
        packed.y = pack_s8x4(
            quant_s8_sym(f2.x, inv_scale),
            quant_s8_sym(f2.y, inv_scale),
            quant_s8_sym(f3.x, inv_scale),
            quant_s8_sym(f3.y, inv_scale)
        );
        *reinterpret_cast<uint2 *>(q_row + k) = packed;
    }
    for (int64_t k = k_vec8 + tid; k < K; k += 256) {
        float fv = __bfloat162float(x_row[k]);
        if constexpr (HAS_SMOOTH) {
            fv *= smooth_inv_scale[k];
        }
        q_row[k] = static_cast<int8_t>(quant_s8_sym(fv, inv_scale));
    }
}

// ---------------------------------------------------------------------------
// Shared Epilogue Helpers (direct coalesced bf162 stores + safe odd-N / unaligned tail)
// ---------------------------------------------------------------------------

template <typename BiasT>
__device__ __forceinline__ float load_bias(const BiasT * bias, int col, int N) {
    if (bias == nullptr || col >= N) {
        return 0.0f;
    }
    return to_f32<BiasT>(bias[col]);
}

__device__ __forceinline__ void store_bf16_pair(
    __nv_bfloat16 * __restrict__ out,
    int row,
    int c0,
    int c1,
    int N,
    bool vec2_ok,
    float v0,
    float v1
) {
    __nv_bfloat16 * dst = out + static_cast<int64_t>(row) * N;
    if (vec2_ok && c1 < N) {
        *reinterpret_cast<__nv_bfloat162 *>(dst + c0) = __floats2bfloat162_rn(v0, v1);
    } else {
        if (c0 < N) dst[c0] = __float2bfloat16(v0);
        if (c1 < N) dst[c1] = __float2bfloat16(v1);
    }
}

template <int WM, int WN, bool HAS_W_SCALE, typename AccT, typename BiasT>
__device__ __forceinline__ void store_epilogue(
    const AccT (&acc)[WM][WN][4],
    const float * __restrict__ x_scale,
    const float * __restrict__ w_scale,
    const BiasT * __restrict__ bias,
    __nv_bfloat16 * __restrict__ out,
    int block_m,
    int block_n,
    int warp_m,
    int warp_n,
    int lane,
    int M,
    int N
) {
    const int group_id = lane >> 2;
    const int col_off = (lane & 3) * 2;
    const bool vec2_ok = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 3) == 0);

    float ws0[WN];
    float ws1[WN];
    float b0[WN];
    float b1[WN];
#pragma unroll
    for (int wn = 0; wn < WN; ++wn) {
        const int c0 = block_n + warp_n + wn * 8 + col_off;
        const int c1 = c0 + 1;
        if constexpr (HAS_W_SCALE) {
            ws0[wn] = (c0 < N) ? w_scale[c0] : 0.0f;
            ws1[wn] = (c1 < N) ? w_scale[c1] : 0.0f;
        }
        b0[wn] = load_bias<BiasT>(bias, c0, N);
        b1[wn] = load_bias<BiasT>(bias, c1, N);
    }

#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
        const int r0 = block_m + warp_m + wm * 16 + group_id;
        const int r1 = r0 + 8;
        const bool r0_ok = (r0 < M);
        const bool r1_ok = (r1 < M);
        const float xs0 = r0_ok ? x_scale[r0] : 0.0f;
        const float xs1 = r1_ok ? x_scale[r1] : 0.0f;

#pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            const int c0 = block_n + warp_n + wn * 8 + col_off;
            const int c1 = c0 + 1;
            float s00, s01, s10, s11;
            if constexpr (HAS_W_SCALE) {
                s00 = xs0 * ws0[wn];
                s01 = xs0 * ws1[wn];
                s10 = xs1 * ws0[wn];
                s11 = xs1 * ws1[wn];
            } else {
                s00 = xs0;
                s01 = xs0;
                s10 = xs1;
                s11 = xs1;
            }

            const float v0 = fmaf(static_cast<float>(acc[wm][wn][0]), s00, b0[wn]);
            const float v1 = fmaf(static_cast<float>(acc[wm][wn][1]), s01, b1[wn]);
            const float v2 = fmaf(static_cast<float>(acc[wm][wn][2]), s10, b0[wn]);
            const float v3 = fmaf(static_cast<float>(acc[wm][wn][3]), s11, b1[wn]);

            if (r0_ok) {
                store_bf16_pair(out, r0, c0, c1, N, vec2_ok, v0, v1);
            }
            if (r1_ok) {
                store_bf16_pair(out, r1, c0, c1, N, vec2_ok, v2, v3);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-Channel W8A8 INT8 Tensor Core GEMM (IMMA.16832.S8.S8)
//   - BM=128 or 64, BN=128, BK=64, 8 warps (2x4 warp grid), 3-stage cp.async.cg
//   - ZERO I2F, ZERO FFMA, ZERO FMUL inside the entire K loop!
//   - Hoisted GMEM row pointers + hoisted SMEM stage/LDSM base pointers
//   - Single epilogue scaling pass: float(acc_s32) * x_scale[m] * w_scale[n] + bias[n]
// ---------------------------------------------------------------------------

template <int BM, typename BiasT>
__launch_bounds__(256, 2)
__global__ void q8_pc_w8a8_gemm_bf16_kernel(
    const int8_t * __restrict__ x_q8,
    const float * __restrict__ x_scale,
    const int8_t * __restrict__ w_q8,
    const float * __restrict__ w_scale,
    const BiasT * __restrict__ bias,
    __nv_bfloat16 * __restrict__ out,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_STAGES = 3;
    constexpr int WM = (BM / 2) / 16;  // 4 for BM=128, 2 for BM=64
    constexpr int WN = (BN / 4) / 8;   // 4 (32 N-cols per warp)
    constexpr int STAGE_A_BYTES = BM * BK;
    constexpr int STAGE_B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    int pid_m, pid_n;
    swizzle_cta_pid(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    const int block_m = pid_m * BM;
    const int block_n = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 2) * (BM / 2);
    const int warp_n = (warp_id & 3) * (BN / 4);

    // Cooperative 16B async copy geometry (64B row = 4 chunks/row -> 256 threads cover 64 rows/iter).
    const int cp_row_in_64 = tid >> 2;
    const int cp_chunk = tid & 3;
    const int cp_k_lane = cp_chunk * 16;
    constexpr int A_ITERS = BM / 64;  // 2 for BM=128, 1 for BM=64
    constexpr int B_ITERS = BN / 64;  // 2 for BN=128

    // Hoist clamped GMEM row pointers and in-bounds predicates BEFORE the K loop.
    const int8_t * g_a_ptr[A_ITERS];
    int a_src_bytes[A_ITERS];
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int m_idx = block_m + i * 64 + cp_row_in_64;
        a_src_bytes[i] = (m_idx < M) ? 16 : 0;
        const int m_safe = min(m_idx, M - 1);
        g_a_ptr[i] = x_q8 + static_cast<int64_t>(m_safe) * K;
    }
    const int8_t * g_b_ptr[B_ITERS];
    int b_src_bytes[B_ITERS];
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
        const int n_idx = block_n + i * 64 + cp_row_in_64;
        b_src_bytes[i] = (n_idx < N) ? 16 : 0;
        const int n_safe = min(n_idx, N - 1);
        g_b_ptr[i] = w_q8 + static_cast<int64_t>(n_safe) * K;
    }

    // Hoist SMEM write offsets (i=1 is exact constant +4096B because 64 rows preserve ((row>>1)&3)!).
    const uint32_t cp_a_off0 = swizzle_64b(cp_row_in_64, cp_chunk);
    const uint32_t cp_b_off0 = STAGE_A_BYTES + swizzle_64b(cp_row_in_64, cp_chunk);

    // Hoist SMEM LDSM base offsets (wm/wp are exact +1024B immediates, ks=1 is exact ^ 0x20!).
    const uint32_t ld_a_off0 = swizzle_64b(warp_m + (lane & 15), lane >> 4);
    const uint32_t ld_b_off0 = STAGE_A_BYTES + swizzle_64b(
        warp_n + (lane & 7) + ((lane >> 4) << 3),
        (lane >> 3) & 1
    );

    const int num_k_tiles = (K + BK - 1) / BK;

    auto issue_stage = [&](uint32_t stage_base, int k_base) {
        if (k_base < K) {
            const int k_byte = k_base + cp_k_lane;
            const bool k_ok = (k_byte < K);
            const int k_safe = k_ok ? k_byte : 0;
#pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                cp_async_cg_16_z(
                    stage_base + cp_a_off0 + static_cast<uint32_t>(i * 4096),
                    g_a_ptr[i] + k_safe,
                    k_ok ? a_src_bytes[i] : 0
                );
            }
#pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                cp_async_cg_16_z(
                    stage_base + cp_b_off0 + static_cast<uint32_t>(i * 4096),
                    g_b_ptr[i] + k_safe,
                    k_ok ? b_src_bytes[i] : 0
                );
            }
        }
        cp_async_commit();
    };

    // Prologue: fill stages 0 and 1.
    issue_stage(smem_base, 0);
    issue_stage(smem_base + STAGE_BYTES, BK);
    cp_async_wait<1>();
    __syncthreads();

    int acc[WM][WN][4];
#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            acc[wm][wn][0] = 0;
            acc[wm][wn][1] = 0;
            acc[wm][wn][2] = 0;
            acc[wm][wn][3] = 0;
        }
    }

    const uint32_t smem_end = smem_base + static_cast<uint32_t>(NUM_STAGES * STAGE_BYTES);
    uint32_t sbase_r = smem_base;
    uint32_t sbase_w = smem_base + static_cast<uint32_t>(2 * STAGE_BYTES);
    int k_prefetch = 2 * BK;

    // Fast path for all full K tiles where k_prefetch + BK <= K (no k_ok check per LDGSTS!).
    const int full_k_tiles = (K >= 2 * BK) ? ((K / BK) - 2) : 0;

    auto compute_stage = [&](uint32_t sbase) {
        const uint32_t a_ks0 = sbase + ld_a_off0;
        const uint32_t a_ks1 = sbase + (ld_a_off0 ^ 0x20u);
        const uint32_t b_ks0 = sbase + ld_b_off0;
        const uint32_t b_ks1 = sbase + (ld_b_off0 ^ 0x20u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t a_base = (ks == 0) ? a_ks0 : a_ks1;
            const uint32_t b_base = (ks == 0) ? b_ks0 : b_ks1;
            uint32_t b_frag[WN][2];
            ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[1][0], b_frag[1][1], b_base);
            ldmatrix_x4(b_frag[2][0], b_frag[2][1], b_frag[3][0], b_frag[3][1], b_base + 1024u);

            uint32_t a_buf[2][4];
            ldmatrix_x4(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3], a_base);

#pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int cur = wm & 1;
                if (wm + 1 < WM) {
                    const int nxt = (wm + 1) & 1;
                    ldmatrix_x4(
                        a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                        a_base + static_cast<uint32_t>((wm + 1) * 1024)
                    );
                }
#pragma unroll
                for (int wn = 0; wn < WN; ++wn) {
                    mma_m16n8k32_s8(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_buf[cur][0], a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                        b_frag[wn][0], b_frag[wn][1]
                    );
                }
            }
        }
    };

    // Hot steady-state K loop unrolled across all 3 ring stages (3*BK = 192 K/iter).
    const int8_t * g_a_cur[A_ITERS];
    const int8_t * g_b_cur[B_ITERS];
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        g_a_cur[i] = g_a_ptr[i] + cp_k_lane + 2 * BK;
    }
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
        g_b_cur[i] = g_b_ptr[i] + cp_k_lane + 2 * BK;
    }

    const int full_k_triples = full_k_tiles / 3;
    for (int trip = 0; trip < full_k_triples; ++trip) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            constexpr uint32_t R_OFF[3] = {0u, static_cast<uint32_t>(STAGE_BYTES), static_cast<uint32_t>(2 * STAGE_BYTES)};
            constexpr uint32_t W_OFF[3] = {static_cast<uint32_t>(2 * STAGE_BYTES), 0u, static_cast<uint32_t>(STAGE_BYTES)};
            const uint32_t sw = smem_base + W_OFF[s];
            const uint32_t sr = smem_base + R_OFF[s];
#pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                cp_async_cg_16_z(sw + cp_a_off0 + static_cast<uint32_t>(i * 4096), g_a_cur[i] + s * BK, a_src_bytes[i]);
            }
#pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                cp_async_cg_16_z(sw + cp_b_off0 + static_cast<uint32_t>(i * 4096), g_b_cur[i] + s * BK, b_src_bytes[i]);
            }
            cp_async_commit();

            compute_stage(sr);

            cp_async_wait<1>();
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            g_a_cur[i] += 3 * BK;
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            g_b_cur[i] += 3 * BK;
        }
        k_prefetch += 3 * BK;
    }

    // Drain remaining <= 4 tiles (handles non-multiple-of-3 triples, K < 2*BK, and K % 64 == 32 cleanly).
    for (int kt = full_k_triples * 3; kt < num_k_tiles; ++kt) {
        issue_stage(sbase_w, k_prefetch);
        compute_stage(sbase_r);
        cp_async_wait<1>();
        __syncthreads();
        sbase_r += STAGE_BYTES;
        if (sbase_r == smem_end) sbase_r = smem_base;
        sbase_w += STAGE_BYTES;
        if (sbase_w == smem_end) sbase_w = smem_base;
        k_prefetch += BK;
    }

    store_epilogue<WM, WN, true, int, BiasT>(
        acc, x_scale, w_scale, bias, out,
        block_m, block_n, warp_m, warp_n, lane, M, N
    );
}

// ---------------------------------------------------------------------------
// Kernel 2: Group-128 W4A8 INT8 Tensor Core GEMM (IMMA.16832.S8.S8)
//   - BM=64, BN=128, BK=128 (exact 1 group per stage), 8 warps, 3-stage cp.async.cg
//   - Accumulates 4x K=32 IMMA.16832 slices (32 IMMAs/warp) in s32 (g_acc),
//     then 1 w_scale FMA pass per K=128 group (zero inner-loop FMUL)
//   - Single x_scale epilogue pass after K loop
//   - Supports fp16 and bf16 group scales via ScaleT template
// ---------------------------------------------------------------------------

template <typename ScaleT, typename BiasT>
__launch_bounds__(256, 2)
__global__ void q4_g128_w4a8_gemm_bf16_kernel(
    const int8_t * __restrict__ x_q8,
    const float * __restrict__ x_scale,
    const uint8_t * __restrict__ w_qs,
    const ScaleT * __restrict__ w_scales,
    const BiasT * __restrict__ bias,
    __nv_bfloat16 * __restrict__ out,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int NUM_STAGES = 3;
    constexpr int WM = 2;  // 32 M-rows per warp
    constexpr int WN = 4;  // 32 N-cols per warp
    constexpr int STAGE_A_BYTES = BM * BK;                // 8,192 B
    constexpr int STAGE_B_BYTES = BN * (BK / 2);          // 8,192 B
    constexpr int STAGE_S_BYTES = BN * sizeof(ScaleT);    // 256 B (16B aligned)
    constexpr int STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_S_BYTES;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    int pid_m, pid_n;
    swizzle_cta_pid(blockIdx.x, grid_m, grid_n, pid_m, pid_n);
    const int block_m = pid_m * BM;
    const int block_n = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 2) * (BM / 2);
    const int warp_n = (warp_id & 3) * (BN / 4);
    const int tid4 = lane & 3;

    const int cp_a_row32 = tid >> 3;
    const int cp_a_chunk = tid & 7;
    const int cp_b_row64 = tid >> 2;
    const int cp_b_chunk = tid & 3;

    const int K_half = K >> 1;
    const int num_groups = K >> 7;  // K % 128 == 0 validated on host

    const int m0 = block_m + cp_a_row32;
    const int m1 = m0 + 32;
    const int a_bytes0 = (m0 < M) ? 16 : 0;
    const int a_bytes1 = (m1 < M) ? 16 : 0;
    const int8_t * g_a0 = x_q8 + static_cast<int64_t>(min(m0, M - 1)) * K + cp_a_chunk * 16;
    const int8_t * g_a1 = x_q8 + static_cast<int64_t>(min(m1, M - 1)) * K + cp_a_chunk * 16;

    const int n0 = block_n + cp_b_row64;
    const int n1 = n0 + 64;
    const int b_bytes0 = (n0 < N) ? 16 : 0;
    const int b_bytes1 = (n1 < N) ? 16 : 0;
    const uint8_t * g_b0 = w_qs + static_cast<int64_t>(min(n0, N - 1)) * K_half + cp_b_chunk * 16;
    const uint8_t * g_b1 = w_qs + static_cast<int64_t>(min(n1, N - 1)) * K_half + cp_b_chunk * 16;

    const int ns = block_n + tid;
    const bool s_ok = (tid < BN) && (ns < N);
    const ScaleT * g_s = s_ok ? (w_scales + static_cast<int64_t>(ns) * num_groups) : nullptr;

    const uint32_t cp_a_off0 = swizzle_128b(cp_a_row32, cp_a_chunk);
    const uint32_t cp_b_off0 = STAGE_A_BYTES + swizzle_64b(cp_b_row64, cp_b_chunk);

    const uint32_t ld_a_off0 = swizzle_128b(warp_m + (lane & 15), lane >> 4);
    const uint32_t ld_b_off0 = STAGE_A_BYTES + swizzle_64b(warp_n + lane, 0);

    auto stage_scales_ptr = [&](uint32_t sbase) -> ScaleT * {
        return reinterpret_cast<ScaleT *>(
            smem_raw + (sbase - smem_base) + STAGE_A_BYTES + STAGE_B_BYTES
        );
    };

    auto issue_stage = [&](uint32_t stage_base, int g) {
        if (g < num_groups) {
            cp_async_cg_16_z(stage_base + cp_a_off0, g_a0 + g * BK, a_bytes0);
            cp_async_cg_16_z(stage_base + cp_a_off0 + 4096u, g_a1 + g * BK, a_bytes1);
            cp_async_cg_16_z(stage_base + cp_b_off0, g_b0 + g * (BK / 2), b_bytes0);
            cp_async_cg_16_z(stage_base + cp_b_off0 + 4096u, g_b1 + g * (BK / 2), b_bytes1);
            if (tid < BN) {
                stage_scales_ptr(stage_base)[tid] = s_ok ? g_s[g] : static_cast<ScaleT>(0.0f);
            }
        }
        cp_async_commit();
    };

    issue_stage(smem_base, 0);
    issue_stage(smem_base + STAGE_BYTES, 1);
    cp_async_wait<1>();
    __syncthreads();

    float f_acc[WM][WN][4];
#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            f_acc[wm][wn][0] = 0.0f;
            f_acc[wm][wn][1] = 0.0f;
            f_acc[wm][wn][2] = 0.0f;
            f_acc[wm][wn][3] = 0.0f;
        }
    }

    auto compute_group = [&](uint32_t sbase, const ScaleT * smem_s) {
        int g_acc[WM][WN][4];
#pragma unroll
        for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                g_acc[wm][wn][0] = 0;
                g_acc[wm][wn][1] = 0;
                g_acc[wm][wn][2] = 0;
                g_acc[wm][wn][3] = 0;
            }
        }

        // Accumulate 4x K=32 IMMA.16832 slices (= 128 K elements) in pure s32.
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t a_base = sbase + (ld_a_off0 ^ static_cast<uint32_t>(ks << 5));
            uint32_t a_frag[WM][4];
            ldmatrix_x4(a_frag[0][0], a_frag[0][1], a_frag[0][2], a_frag[0][3], a_base);
            ldmatrix_x4(a_frag[1][0], a_frag[1][1], a_frag[1][2], a_frag[1][3], a_base + 2048u);

            uint32_t bp[4];
            ldmatrix_x4(bp[0], bp[1], bp[2], bp[3], sbase + (ld_b_off0 ^ static_cast<uint32_t>(ks << 4)));

#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                uint32_t b0, b1;
                unpack_q4_u8_to_s8x4_pair(bp[wn], b0, b1);
#pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_m16n8k32_s8(
                        g_acc[wm][wn][0], g_acc[wm][wn][1], g_acc[wm][wn][2], g_acc[wm][wn][3],
                        a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                        b0, b1
                    );
                }
            }
        }

        // ONE group-128 weight-scale FMA pass (zero x_scale, zero inner FMUL).
#pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            const int sc_col = warp_n + wn * 8 + tid4 * 2;
            const float s0 = to_f32<ScaleT>(smem_s[sc_col]);
            const float s1 = to_f32<ScaleT>(smem_s[sc_col + 1]);
#pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                f_acc[wm][wn][0] = fmaf(static_cast<float>(g_acc[wm][wn][0]), s0, f_acc[wm][wn][0]);
                f_acc[wm][wn][1] = fmaf(static_cast<float>(g_acc[wm][wn][1]), s1, f_acc[wm][wn][1]);
                f_acc[wm][wn][2] = fmaf(static_cast<float>(g_acc[wm][wn][2]), s0, f_acc[wm][wn][2]);
                f_acc[wm][wn][3] = fmaf(static_cast<float>(g_acc[wm][wn][3]), s1, f_acc[wm][wn][3]);
            }
        }
    };

    const uint32_t smem_end = smem_base + static_cast<uint32_t>(NUM_STAGES * STAGE_BYTES);
    uint32_t sbase_r = smem_base;
    uint32_t sbase_w = smem_base + static_cast<uint32_t>(2 * STAGE_BYTES);

    const int8_t * g_a0_cur = g_a0 + 2 * BK;
    const int8_t * g_a1_cur = g_a1 + 2 * BK;
    const uint8_t * g_b0_cur = g_b0 + BK;
    const uint8_t * g_b1_cur = g_b1 + BK;
    const ScaleT * g_s_cur = s_ok ? (g_s + 2) : nullptr;

    // Unified 3-stage ring loop (prefetches g+2 while g+2 < num_groups, drains final <= 2 groups).
    for (int g = 0; g < num_groups; ++g) {
        if (g + 2 < num_groups) {
            cp_async_cg_16_z(sbase_w + cp_a_off0, g_a0_cur, a_bytes0);
            cp_async_cg_16_z(sbase_w + cp_a_off0 + 4096u, g_a1_cur, a_bytes1);
            cp_async_cg_16_z(sbase_w + cp_b_off0, g_b0_cur, b_bytes0);
            cp_async_cg_16_z(sbase_w + cp_b_off0 + 4096u, g_b1_cur, b_bytes1);
            g_a0_cur += BK;
            g_a1_cur += BK;
            g_b0_cur += (BK / 2);
            g_b1_cur += (BK / 2);
            if (tid < BN) {
                stage_scales_ptr(sbase_w)[tid] = s_ok ? (*g_s_cur++) : static_cast<ScaleT>(0.0f);
            }
        }
        cp_async_commit();

        compute_group(sbase_r, stage_scales_ptr(sbase_r));

        cp_async_wait<1>();
        __syncthreads();
        sbase_r += STAGE_BYTES;
        if (sbase_r == smem_end) sbase_r = smem_base;
        sbase_w += STAGE_BYTES;
        if (sbase_w == smem_end) sbase_w = smem_base;
    }

    store_epilogue<WM, WN, false, float, BiasT>(
        f_acc, x_scale, nullptr, bias, out,
        block_m, block_n, warp_m, warp_n, lane, M, N
    );
}

// ---------------------------------------------------------------------------
// Host C++ / PyTorch Entrypoints (in-place only; Python wraps custom_op + empty)
// ---------------------------------------------------------------------------

void launch_quantize_per_row_s8_bf16(
    torch::Tensor x_bf16,
    c10::optional<torch::Tensor> smooth_inv_scale_opt,
    torch::Tensor x_q8,
    torch::Tensor x_scale
) {
    TORCH_CHECK(x_bf16.defined() && x_bf16.is_cuda(), "x_bf16 must be a defined CUDA tensor");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16, "x_bf16 must be bfloat16");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.is_contiguous(), "x_bf16 must be contiguous 2D [M, K]");
    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    TORCH_CHECK(K > 0, "K must be positive");
    TORCH_CHECK(x_q8.defined() && x_q8.is_cuda() && x_q8.scalar_type() == torch::kInt8 &&
                x_q8.dim() == 2 && x_q8.is_contiguous(),
                "x_q8 must be contiguous CUDA 2D int8 [M, K]");
    TORCH_CHECK(x_q8.device() == x_bf16.device(), "x_q8 must be on the same CUDA device as x_bf16");
    TORCH_CHECK(x_q8.size(0) == M && x_q8.size(1) == K, "x_q8 shape mismatch");
    TORCH_CHECK(x_scale.defined() && x_scale.is_cuda() && x_scale.scalar_type() == torch::kFloat32 &&
                x_scale.is_contiguous(),
                "x_scale must be contiguous CUDA float32");
    TORCH_CHECK(x_scale.device() == x_bf16.device(), "x_scale must be on the same CUDA device as x_bf16");
    TORCH_CHECK(x_scale.numel() == M, "x_scale length must equal M");

    const float * smooth_ptr = nullptr;
    if (smooth_inv_scale_opt.has_value() && smooth_inv_scale_opt.value().defined()) {
        const auto & s = smooth_inv_scale_opt.value();
        TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kFloat32 && s.is_contiguous(),
                    "smooth_inv_scale must be contiguous CUDA float32");
        TORCH_CHECK(s.device() == x_bf16.device(), "smooth_inv_scale must be on the same CUDA device as x_bf16");
        TORCH_CHECK(s.numel() == K, "smooth_inv_scale length must equal K");
        smooth_ptr = s.data_ptr<float>();
    }

    if (M == 0) {
        return;
    }

    const int dev_idx = x_bf16.get_device();
    check_sm80_or_newer(dev_idx);
    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (smooth_ptr != nullptr) {
        quantize_per_row_s8_bf16_kernel<true><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x_bf16.data_ptr()),
            smooth_ptr,
            x_q8.data_ptr<int8_t>(),
            x_scale.data_ptr<float>(),
            M, K
        );
    } else {
        quantize_per_row_s8_bf16_kernel<false><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x_bf16.data_ptr()),
            nullptr,
            x_q8.data_ptr<int8_t>(),
            x_scale.data_ptr<float>(),
            M, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM>
void launch_q8_pc_tile(
    const int8_t * x_q8,
    const float * x_scale,
    const int8_t * w_q8,
    const float * w_scale,
    const c10::optional<torch::Tensor> & bias_opt,
    __nv_bfloat16 * out,
    int M, int N, int K,
    int dev_idx,
    cudaStream_t stream
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_STAGES = 3;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int smem_bytes = NUM_STAGES * (BM * BK + BN * BK);  // <= 49,152 B (fits static limit)

    dispatch_bias(
        bias_opt, N, dev_idx,
        [&](const __nv_bfloat16 * b_ptr) {
            q8_pc_w8a8_gemm_bf16_kernel<BM, __nv_bfloat16><<<grid_m * grid_n, 256, smem_bytes, stream>>>(
                x_q8, x_scale, w_q8, w_scale, b_ptr, out, M, N, K, grid_m, grid_n
            );
        },
        [&](const float * b_ptr) {
            q8_pc_w8a8_gemm_bf16_kernel<BM, float><<<grid_m * grid_n, 256, smem_bytes, stream>>>(
                x_q8, x_scale, w_q8, w_scale, b_ptr, out, M, N, K, grid_m, grid_n
            );
        }
    );
}

void q8_pc_w8a8_gemm_bf16_into(
    torch::Tensor x_q8,
    torch::Tensor x_scale,
    torch::Tensor w_q8,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor out
) {
    TORCH_CHECK(x_q8.defined() && x_q8.is_cuda() && x_q8.scalar_type() == torch::kInt8 &&
                x_q8.dim() == 2 && x_q8.is_contiguous(),
                "x_q8 must be contiguous CUDA int8 [M, K]");
    TORCH_CHECK(w_q8.defined() && w_q8.is_cuda() && w_q8.scalar_type() == torch::kInt8 &&
                w_q8.dim() == 2 && w_q8.is_contiguous(),
                "w_q8 must be contiguous CUDA int8 [N, K]");
    TORCH_CHECK(x_scale.defined() && x_scale.is_cuda() && x_scale.scalar_type() == torch::kFloat32 &&
                x_scale.is_contiguous(),
                "x_scale must be contiguous CUDA float32 [M]");
    TORCH_CHECK(w_scale.defined() && w_scale.is_cuda() && w_scale.scalar_type() == torch::kFloat32 &&
                w_scale.is_contiguous(),
                "w_scale must be contiguous CUDA float32 [N]");
    TORCH_CHECK(out.defined() && out.is_cuda() && out.scalar_type() == torch::kBFloat16 &&
                out.dim() == 2 && out.is_contiguous(),
                "out must be contiguous CUDA bfloat16 [M, N]");
    TORCH_CHECK(w_q8.device() == x_q8.device() && x_scale.device() == x_q8.device() &&
                w_scale.device() == x_q8.device() && out.device() == x_q8.device(),
                "All tensors must be on the same CUDA device");

    const int64_t M = x_q8.size(0);
    const int64_t K = x_q8.size(1);
    const int64_t N = w_q8.size(0);
    TORCH_CHECK(w_q8.size(1) == K, "w_q8 K mismatch");
    TORCH_CHECK(K > 0 && (K % 32 == 0), "K must be positive and divisible by 32");
    TORCH_CHECK(x_scale.numel() == M && w_scale.numel() == N, "scale length mismatch");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out shape mismatch");

    if (M == 0 || N == 0) {
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(x_q8.data_ptr()) & 15) == 0,
                "x_q8 data_ptr must be 16-byte aligned for cp.async.cg");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(w_q8.data_ptr()) & 15) == 0,
                "w_q8 data_ptr must be 16-byte aligned for cp.async.cg");

    const int dev_idx = x_q8.get_device();
    check_sm80_or_newer(dev_idx);
    const c10::cuda::CUDAGuard device_guard(x_q8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (M >= 96) {
        launch_q8_pc_tile<128>(
            x_q8.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
            w_q8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
            bias_opt, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), dev_idx, stream
        );
    } else {
        launch_q8_pc_tile<64>(
            x_q8.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
            w_q8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
            bias_opt, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), dev_idx, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename ScaleT>
void launch_q4_g128_typed(
    const int8_t * x_q8,
    const float * x_scale,
    const uint8_t * w_qs,
    const ScaleT * w_scales,
    const c10::optional<torch::Tensor> & bias_opt,
    __nv_bfloat16 * out,
    int M, int N, int K,
    int dev_idx,
    cudaStream_t stream
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 128;
    constexpr int NUM_STAGES = 3;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int smem_bytes = NUM_STAGES * (BM * BK + BN * (BK / 2) + BN * static_cast<int>(sizeof(ScaleT)));

    dispatch_bias(
        bias_opt, N, dev_idx,
        [&](const __nv_bfloat16 * b_ptr) {
            constexpr auto kfn = q4_g128_w4a8_gemm_bf16_kernel<ScaleT, __nv_bfloat16>;
            ensure_max_dynamic_smem<kfn>(dev_idx, smem_bytes);
            kfn<<<grid_m * grid_n, 256, smem_bytes, stream>>>(
                x_q8, x_scale, w_qs, w_scales, b_ptr, out, M, N, K, grid_m, grid_n
            );
        },
        [&](const float * b_ptr) {
            constexpr auto kfn = q4_g128_w4a8_gemm_bf16_kernel<ScaleT, float>;
            ensure_max_dynamic_smem<kfn>(dev_idx, smem_bytes);
            kfn<<<grid_m * grid_n, 256, smem_bytes, stream>>>(
                x_q8, x_scale, w_qs, w_scales, b_ptr, out, M, N, K, grid_m, grid_n
            );
        }
    );
}

void q4_g128_w4a8_gemm_bf16_into(
    torch::Tensor x_q8,
    torch::Tensor x_scale,
    torch::Tensor w_qs,
    torch::Tensor w_scales,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor out
) {
    TORCH_CHECK(x_q8.defined() && x_q8.is_cuda() && x_q8.scalar_type() == torch::kInt8 &&
                x_q8.dim() == 2 && x_q8.is_contiguous(),
                "x_q8 must be contiguous CUDA int8 [M, K]");
    TORCH_CHECK(w_qs.defined() && w_qs.is_cuda() && w_qs.scalar_type() == torch::kUInt8 &&
                w_qs.dim() == 2 && w_qs.is_contiguous(),
                "w_qs must be contiguous CUDA uint8 [N, K//2]");
    TORCH_CHECK(x_scale.defined() && x_scale.is_cuda() && x_scale.scalar_type() == torch::kFloat32 &&
                x_scale.is_contiguous(),
                "x_scale must be contiguous CUDA float32 [M]");
    TORCH_CHECK(w_scales.defined() && w_scales.is_cuda() && w_scales.dim() == 2 &&
                w_scales.is_contiguous(),
                "w_scales must be contiguous CUDA 2D [N, K//128]");
    TORCH_CHECK(out.defined() && out.is_cuda() && out.scalar_type() == torch::kBFloat16 &&
                out.dim() == 2 && out.is_contiguous(),
                "out must be contiguous CUDA bfloat16 [M, N]");
    TORCH_CHECK(w_qs.device() == x_q8.device() && x_scale.device() == x_q8.device() &&
                w_scales.device() == x_q8.device() && out.device() == x_q8.device(),
                "All tensors must be on the same CUDA device");

    const int64_t M = x_q8.size(0);
    const int64_t K = x_q8.size(1);
    const int64_t N = w_qs.size(0);
    TORCH_CHECK(K > 0 && (K % 128 == 0), "K must be positive and divisible by 128 for q4_g128");
    TORCH_CHECK(w_qs.size(1) == K / 2, "w_qs second dimension must equal K // 2");
    TORCH_CHECK(w_scales.size(0) == N && w_scales.size(1) == K / 128, "w_scales shape must be [N, K//128]");
    TORCH_CHECK(x_scale.numel() == M, "x_scale length mismatch");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out shape mismatch");

    if (M == 0 || N == 0) {
        return;
    }

    TORCH_CHECK((reinterpret_cast<uintptr_t>(x_q8.data_ptr()) & 15) == 0,
                "x_q8 data_ptr must be 16-byte aligned for cp.async.cg");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(w_qs.data_ptr()) & 15) == 0,
                "w_qs data_ptr must be 16-byte aligned for cp.async.cg");

    const int dev_idx = x_q8.get_device();
    check_sm80_or_newer(dev_idx);
    const c10::cuda::CUDAGuard device_guard(x_q8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (w_scales.scalar_type() == torch::kFloat16) {
        launch_q4_g128_typed<__half>(
            x_q8.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
            w_qs.data_ptr<uint8_t>(), reinterpret_cast<const __half *>(w_scales.data_ptr()),
            bias_opt, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), dev_idx, stream
        );
    } else if (w_scales.scalar_type() == torch::kBFloat16) {
        launch_q4_g128_typed<__nv_bfloat16>(
            x_q8.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
            w_qs.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16 *>(w_scales.data_ptr()),
            bias_opt, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), dev_idx, stream
        );
    } else {
        TORCH_CHECK(false, "w_scales must be float16 or bfloat16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef SM87_INT8TC_SOURCE_SHA256
    m.attr("SOURCE_SHA256") = SM87_INT8TC_SOURCE_SHA256;
#endif
    m.def("quantize_per_row_s8_bf16_into", &launch_quantize_per_row_s8_bf16,
          "In-place per-row symmetric INT8 activation quantizer");
    m.def("q8_pc_w8a8_gemm_bf16_into", &q8_pc_w8a8_gemm_bf16_into,
          "In-place SM87 per-channel W8A8 INT8 Tensor Core GEMM");
    m.def("q4_g128_w4a8_gemm_bf16_into", &q4_g128_w4a8_gemm_bf16_into,
          "In-place SM87 group-128 W4A8 INT8 Tensor Core GEMM");
}
