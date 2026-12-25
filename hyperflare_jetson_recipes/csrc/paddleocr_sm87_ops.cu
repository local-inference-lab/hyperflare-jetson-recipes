// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Zero-spill SM87 (ga10b) CUDA kernels and PyTorch bindings for PaddleOCR-VL-1.8
// (27-layer SigLIP/NaViT visual encoder + 18-layer ERNIE-4.5-0.3B language decoder).

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace paddleocr_sm87 {

// ---------------------------------------------------------------------------
// 1. Vision grid extent reduction: derive (grid_h, grid_w) from vision_position_ids
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void vision_grid_extent_kernel(
    const int64_t* __restrict__ pos_hw,      // [P, 2] (row, col)
    const int32_t* __restrict__ num_patches, // [1]
    int32_t* __restrict__ grid_hw_out,       // [2] (grid_h, grid_w)
    const int P
) {
    __shared__ int32_t sm_h[256];
    __shared__ int32_t sm_w[256];
    const int tid = threadIdx.x;
    const int n_raw = num_patches[0];
    const int n = (n_raw < 0) ? 0 : ((n_raw > P) ? P : n_raw);
    int32_t max_r = 0;
    int32_t max_c = 0;
    for (int i = tid; i < n; i += 256) {
        const int64_t r64 = pos_hw[static_cast<int64_t>(i) * 2 + 0];
        const int64_t c64 = pos_hw[static_cast<int64_t>(i) * 2 + 1];
        const int32_t r = (r64 < 0) ? 0 : ((r64 >= P) ? (P - 1) : static_cast<int32_t>(r64));
        const int32_t c = (c64 < 0) ? 0 : ((c64 >= P) ? (P - 1) : static_cast<int32_t>(c64));
        if (r > max_r) max_r = r;
        if (c > max_c) max_c = c;
    }
    sm_h[tid] = max_r;
    sm_w[tid] = max_c;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sm_h[tid + s] > sm_h[tid]) sm_h[tid] = sm_h[tid + s];
            if (sm_w[tid + s] > sm_w[tid]) sm_w[tid] = sm_w[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        grid_hw_out[0] = (n > 0) ? (sm_h[0] + 1) : 2;
        grid_hw_out[1] = (n > 0) ? (sm_w[0] + 1) : 2;
    }
}

// ---------------------------------------------------------------------------
// 2. Vision 27x27 bilinear position-embedding interpolation + add (align_corners=False)
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void vision_pos_interp_add_bf16_kernel(
    __nv_bfloat16* __restrict__ hidden,        // [P, 1152] in/out
    const __nv_bfloat16* __restrict__ pos_emb, // [729, 1152]
    const int64_t* __restrict__ pos_hw,        // [P, 2]
    const int32_t* __restrict__ grid_hw,       // [2]
    const int32_t* __restrict__ num_patches,   // [1]
    const int hidden_size,
    const int base_side
) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = num_patches[0];
    __nv_bfloat16* row_out = hidden + static_cast<int64_t>(p) * hidden_size;

    if (p >= n) {
        const __nv_bfloat16 zero = __float2bfloat16(0.0f);
        for (int d = tid; d < hidden_size; d += 256) {
            row_out[d] = zero;
        }
        return;
    }

    const int gh = grid_hw[0] > 0 ? grid_hw[0] : 1;
    const int gw = grid_hw[1] > 0 ? grid_hw[1] : 1;
    const float r = static_cast<float>(pos_hw[static_cast<int64_t>(p) * 2 + 0]);
    const float c = static_cast<float>(pos_hw[static_cast<int64_t>(p) * 2 + 1]);
    const float max_idx = static_cast<float>(base_side - 1);

    float fy = (r + 0.5f) * (static_cast<float>(base_side) / static_cast<float>(gh)) - 0.5f;
    float fx = (c + 0.5f) * (static_cast<float>(base_side) / static_cast<float>(gw)) - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), max_idx);
    fx = fminf(fmaxf(fx, 0.0f), max_idx);

    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = (y0 + 1 < base_side) ? (y0 + 1) : (base_side - 1);
    const int x1 = (x0 + 1 < base_side) ? (x0 + 1) : (base_side - 1);

    const float wy1 = fy - static_cast<float>(y0);
    const float wy0 = 1.0f - wy1;
    const float wx1 = fx - static_cast<float>(x0);
    const float wx0 = 1.0f - wx1;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx1;
    const float w10 = wy1 * wx0;
    const float w11 = wy1 * wx1;

    const __nv_bfloat16* e00 = pos_emb + static_cast<int64_t>(y0 * base_side + x0) * hidden_size;
    const __nv_bfloat16* e01 = pos_emb + static_cast<int64_t>(y0 * base_side + x1) * hidden_size;
    const __nv_bfloat16* e10 = pos_emb + static_cast<int64_t>(y1 * base_side + x0) * hidden_size;
    const __nv_bfloat16* e11 = pos_emb + static_cast<int64_t>(y1 * base_side + x1) * hidden_size;

    for (int d = tid; d < hidden_size; d += 256) {
        const float interp =
            w00 * __bfloat162float(e00[d]) +
            w01 * __bfloat162float(e01[d]) +
            w10 * __bfloat162float(e10[d]) +
            w11 * __bfloat162float(e11[d]);
        row_out[d] = __float2bfloat16(__bfloat162float(row_out[d]) + interp);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused ViT QKV bias + 2D split-half NeoX RoPE (dim=36, theta=10000) + D=72->128 pad
// ---------------------------------------------------------------------------
__launch_bounds__(128)
__global__ void vit_qkv_rope2d_pad_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [P, 3 * H * 72] = [P, 3456]
    const __nv_bfloat16* __restrict__ qkv_bias, // [3 * H * 72] = [3456]
    const int64_t* __restrict__ pos_hw,         // [P, 2]
    const float* __restrict__ inv_freq,         // [18] = theta^(-2k/36)
    const int32_t* __restrict__ num_patches,    // [1]
    __nv_bfloat16* __restrict__ q_pad,          // [P, H, D_pad]
    __nv_bfloat16* __restrict__ k_pad,          // [P, H, D_pad]
    __nv_bfloat16* __restrict__ v_pad,          // [P, H, D_pad]
    const int num_heads,
    const int head_dim_pad
) {
    constexpr int HD = 72;
    constexpr int HALF = 36;
    constexpr int QUARTER = 18;
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim_pad) return;

    const int64_t out_idx = (static_cast<int64_t>(p) * num_heads + h) * head_dim_pad + d;
    if (p >= num_patches[0] || d >= HD) {
        const __nv_bfloat16 zero = __float2bfloat16(0.0f);
        q_pad[out_idx] = zero;
        k_pad[out_idx] = zero;
        v_pad[out_idx] = zero;
        return;
    }

    const int hid = num_heads * HD;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(p) * (3 * hid);
    const int h_off = h * HD;

    const float v_val = __bfloat162float(row[2 * hid + h_off + d]) +
                        __bfloat162float(qkv_bias[2 * hid + h_off + d]);
    v_pad[out_idx] = __float2bfloat16(v_val);

    const int pair = (d < HALF) ? d : (d - HALF);
    const int axis = (pair < QUARTER) ? 0 : 1;
    const int freq_idx = (pair < QUARTER) ? pair : (pair - QUARTER);
    const float coord = static_cast<float>(pos_hw[static_cast<int64_t>(p) * 2 + axis]);
    const float angle = coord * inv_freq[freq_idx];
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    const float q0 = __bfloat162float(row[h_off + pair]) + __bfloat162float(qkv_bias[h_off + pair]);
    const float q1 = __bfloat162float(row[h_off + pair + HALF]) + __bfloat162float(qkv_bias[h_off + pair + HALF]);
    const float k0 = __bfloat162float(row[hid + h_off + pair]) + __bfloat162float(qkv_bias[hid + h_off + pair]);
    const float k1 = __bfloat162float(row[hid + h_off + pair + HALF]) + __bfloat162float(qkv_bias[hid + h_off + pair + HALF]);

    const float q_rot = (d < HALF) ? (q0 * c_val - q1 * s_val) : (q1 * c_val + q0 * s_val);
    const float k_rot = (d < HALF) ? (k0 * c_val - k1 * s_val) : (k1 * c_val + k0 * s_val);
    q_pad[out_idx] = __float2bfloat16(q_rot);
    k_pad[out_idx] = __float2bfloat16(k_rot);
}

// ---------------------------------------------------------------------------
// 4. Record merged feature (h_m, w_m, max_dim, is_start) for 3D MRoPE
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void vision_record_grid_meta_kernel(
    const int64_t* __restrict__ pos_hw,         // [P, 2] in 2x2 merge-block order
    const int32_t* __restrict__ grid_hw,        // [2]
    const int32_t* __restrict__ num_patches,    // [1]
    const int32_t* __restrict__ feature_slot,   // [1]
    const int32_t* __restrict__ feature_offset, // [1]
    const int32_t* __restrict__ errors,         // [1]
    int32_t* __restrict__ grid_meta,            // [S, F_max, 4]
    const int max_slots,
    const int max_features,
    const int capacity_features
) {
    if (errors[0] != 0) return;
    const int slot = feature_slot[0];
    const int offset = feature_offset[0];
    const int n_patches = num_patches[0];
    if (n_patches <= 0) return;
    const int n_feat = n_patches >> 2;
    if (n_feat <= 0 || n_feat > capacity_features) return;
    if (slot < 0 || slot >= max_slots || offset < 0) return;
    if (static_cast<int64_t>(offset) + n_feat > max_features) return;

    const int gh_m = grid_hw[0] >> 1;
    const int gw_m = grid_hw[1] >> 1;
    int max_dim = (gh_m > gw_m) ? gh_m : gw_m;
    if (max_dim < 1) max_dim = 1;

    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_feat) return;

    const int64_t p0 = static_cast<int64_t>(f) * 4;
    const int32_t h_m = static_cast<int32_t>(pos_hw[p0 * 2 + 0] >> 1);
    const int32_t w_m = static_cast<int32_t>(pos_hw[p0 * 2 + 1] >> 1);
    const int64_t dst = (static_cast<int64_t>(slot) * max_features + (offset + f)) * 4;
    grid_meta[dst + 0] = h_m;
    grid_meta[dst + 1] = w_m;
    grid_meta[dst + 2] = max_dim;
    grid_meta[dst + 3] = (f == 0) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 5. On-GPU 3D MRoPE (T, H, W) + stateful mrope_delta tracker inside state_pool
// ---------------------------------------------------------------------------
__launch_bounds__(1)
__global__ void compute_mrope_positions_kernel(
    const int32_t* __restrict__ vision_token_indices, // [M] (-1 for text, >=0 for image feature)
    const int32_t* __restrict__ vision_feature_slot,  // [1]
    const int32_t* __restrict__ grid_meta,            // [S, F_max, 4]
    const int32_t* __restrict__ query_length,         // [1]
    const int64_t* __restrict__ start_position,       // [1]
    const int64_t* __restrict__ state_row_ptr,        // [1]
    int64_t* __restrict__ mrope_state,                // [rows, 4]: pos_next, img_base, img_max_dim, rope_delta
    int64_t* __restrict__ pos_3d_out,                 // [3, M]
    const int M,
    const int max_slots,
    const int max_features,
    const int64_t max_rows,
    const int64_t mrope_row_stride
) {
    const int qlen_raw = query_length[0];
    const int qlen = (qlen_raw < 0) ? 0 : ((qlen_raw > M) ? M : qlen_raw);
    const int64_t row = state_row_ptr[0];
    if (qlen == 0 || row < 0 || row >= max_rows) {
        for (int t = 0; t < M; ++t) {
            pos_3d_out[0 * M + t] = 0;
            pos_3d_out[1 * M + t] = 0;
            pos_3d_out[2 * M + t] = 0;
        }
        return;
    }

    const int64_t start_pos = start_position[0];
    const int vslot = vision_feature_slot[0];
    int64_t* st = mrope_state + row * mrope_row_stride;

    int64_t pos_next = 0;
    int64_t img_base = 0;
    int64_t img_max_dim = 0;
    int64_t rope_delta = 0;
    if (start_pos > 0) {
        const int64_t s0 = st[0];
        const int64_t s1 = st[1];
        const int64_t s2 = st[2];
        const int64_t s3 = st[3];
        const int64_t prev_eff_next = (s2 > 0) ? (s1 + s2) : s0;
        if (start_pos == prev_eff_next - s3) {
            pos_next = s0;
            img_base = s1;
            img_max_dim = s2;
            rope_delta = s3;
        } else {
            pos_next = start_pos + s3;
            img_base = s1;
            img_max_dim = 0;
            rope_delta = s3;
        }
    }

    for (int t = 0; t < M; ++t) {
        if (t >= qlen) {
            pos_3d_out[0 * M + t] = 0;
            pos_3d_out[1 * M + t] = 0;
            pos_3d_out[2 * M + t] = 0;
            continue;
        }
        const int32_t vidx = vision_token_indices[t];
        if (vidx >= 0 && vslot >= 0 && vslot < max_slots && vidx < max_features) {
            const int64_t m_off = (static_cast<int64_t>(vslot) * max_features + vidx) * 4;
            const int64_t h_m = static_cast<int64_t>(grid_meta[m_off + 0]);
            const int64_t w_m = static_cast<int64_t>(grid_meta[m_off + 1]);
            const int64_t max_dim = static_cast<int64_t>(grid_meta[m_off + 2]);
            const int32_t is_start = grid_meta[m_off + 3];
            if (is_start != 0 || img_max_dim == 0) {
                if (img_max_dim > 0) {
                    pos_next = img_base + img_max_dim;
                }
                img_base = pos_next;
                img_max_dim = max_dim;
            }
            pos_3d_out[0 * M + t] = img_base;
            pos_3d_out[1 * M + t] = img_base + h_m;
            pos_3d_out[2 * M + t] = img_base + w_m;
        } else {
            if (img_max_dim > 0) {
                pos_next = img_base + img_max_dim;
                img_max_dim = 0;
            }
            pos_3d_out[0 * M + t] = pos_next;
            pos_3d_out[1 * M + t] = pos_next;
            pos_3d_out[2 * M + t] = pos_next;
            pos_next += 1;
        }
    }

    const int64_t eff_next = (img_max_dim > 0) ? (img_base + img_max_dim) : pos_next;
    rope_delta = eff_next - (start_pos + static_cast<int64_t>(qlen));
    st[0] = pos_next;
    st[1] = img_base;
    st[2] = img_max_dim;
    st[3] = rope_delta;
}

// ---------------------------------------------------------------------------
// 6. Fused ERNIE-4.5 Q/K contiguous [16,24,24] 3D MRoPE + FP8/BF16 paged KV write
// ---------------------------------------------------------------------------
template <typename KVType>
__launch_bounds__(64)
__global__ void llm_qkv_mrope3d_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [M, (Hq + 2*Hkv) * 128] = [M, 2560]
    const int64_t* __restrict__ pos_3d,    // [3, M]
    const float* __restrict__ inv_freq,    // [64] = 500000^(-2k/128)
    const int64_t* __restrict__ kv_slots,  // [M] linear slot = page*page_size + off (<0 skip)
    __nv_bfloat16* __restrict__ q_out,     // [M, Hq, 128]
    KVType* __restrict__ k_cache,          // [pages, page_size, Hkv, 128] (strided dim 0 allowed)
    KVType* __restrict__ v_cache,          // [pages, page_size, Hkv, 128] (strided dim 0 allowed)
    const int M,
    const int num_q_heads,
    const int num_kv_heads,
    const int page_size,
    const int64_t max_pages,
    const int64_t kv_page_stride
) {
    constexpr int HD = 128;
    constexpr int HALF = 64;
    const int m = blockIdx.x;
    const int blk = blockIdx.y;
    const int j = threadIdx.x; // 0..63

    const int axis = (j < 16) ? 0 : ((j < 40) ? 1 : 2);
    const float angle = static_cast<float>(pos_3d[static_cast<int64_t>(axis) * M + m]) * inv_freq[j];
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    const int q_dim = num_q_heads * HD;
    const int kv_dim = num_kv_heads * HD;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(m) * (q_dim + 2 * kv_dim);

    if (blk < num_q_heads) {
        const __nv_bfloat16* src = row + blk * HD;
        const float x0 = __bfloat162float(src[j]);
        const float x1 = __bfloat162float(src[j + HALF]);
        __nv_bfloat16* dst = q_out + (static_cast<int64_t>(m) * num_q_heads + blk) * HD;
        dst[j]        = __float2bfloat16(x0 * c_val - x1 * s_val);
        dst[j + HALF] = __float2bfloat16(x1 * c_val + x0 * s_val);
    } else {
        const int64_t slot = kv_slots[m];
        if (slot < 0) return;
        const int64_t page_id = slot / page_size;
        if (page_id >= max_pages) return;
        const int64_t tok_in_page = slot - page_id * page_size;
        const int hk = blk - num_q_heads;
        const __nv_bfloat16* k_src = row + q_dim + hk * HD;
        const __nv_bfloat16* v_src = row + q_dim + kv_dim + hk * HD;
        const float k0 = __bfloat162float(k_src[j]);
        const float k1 = __bfloat162float(k_src[j + HALF]);
        const float rk0 = k0 * c_val - k1 * s_val;
        const float rk1 = k1 * c_val + k0 * s_val;
        const float v0 = __bfloat162float(v_src[j]);
        const float v1 = __bfloat162float(v_src[j + HALF]);
        const int64_t cache_off = page_id * kv_page_stride + (tok_in_page * num_kv_heads + hk) * HD;
        if constexpr (sizeof(KVType) == 1) {
            k_cache[cache_off + j]        = __nv_fp8_e4m3(rk0);
            k_cache[cache_off + j + HALF] = __nv_fp8_e4m3(rk1);
            v_cache[cache_off + j]        = __nv_fp8_e4m3(v0);
            v_cache[cache_off + j + HALF] = __nv_fp8_e4m3(v1);
        } else {
            k_cache[cache_off + j]        = __float2bfloat16(rk0);
            k_cache[cache_off + j + HALF] = __float2bfloat16(rk1);
            v_cache[cache_off + j]        = __float2bfloat16(v0);
            v_cache[cache_off + j + HALF] = __float2bfloat16(v1);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fused ERNIE-4.5 Decode 1D NeoX RoPE (pos + mrope_delta) + FP8/BF16 KV write
// ---------------------------------------------------------------------------
template <typename KVType>
__launch_bounds__(64)
__global__ void llm_qkv_rope1d_delta_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv,        // [M, 2560]
    const int64_t* __restrict__ positions,        // [M]
    const int64_t* __restrict__ token_state_rows, // [M]
    const int64_t* __restrict__ mrope_state,      // [rows, 4] (col 3 = rope_delta)
    const float* __restrict__ inv_freq,           // [64]
    const int64_t* __restrict__ kv_slots,         // [M]
    __nv_bfloat16* __restrict__ q_out,            // [M, Hq, 128]
    KVType* __restrict__ k_cache,                 // [pages, page_size, Hkv, 128] (strided dim 0 allowed)
    KVType* __restrict__ v_cache,                 // [pages, page_size, Hkv, 128] (strided dim 0 allowed)
    const int num_q_heads,
    const int num_kv_heads,
    const int page_size,
    const int64_t max_pages,
    const int64_t kv_page_stride,
    const int64_t max_rows,
    const int64_t mrope_row_stride
) {
    constexpr int HD = 128;
    constexpr int HALF = 64;
    const int m = blockIdx.x;
    const int blk = blockIdx.y;
    const int j = threadIdx.x;

    const int64_t pos = positions[m];
    const int64_t row = token_state_rows[m];
    const int64_t delta = (row >= 0 && row < max_rows) ? mrope_state[row * mrope_row_stride + 3] : 0;
    const int64_t eff_pos = (pos >= 0) ? (pos + delta) : 0;
    const float angle = static_cast<float>(eff_pos) * inv_freq[j];
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    const int q_dim = num_q_heads * HD;
    const int kv_dim = num_kv_heads * HD;
    const __nv_bfloat16* row_ptr = qkv + static_cast<int64_t>(m) * (q_dim + 2 * kv_dim);

    if (blk < num_q_heads) {
        const __nv_bfloat16* src = row_ptr + blk * HD;
        const float x0 = __bfloat162float(src[j]);
        const float x1 = __bfloat162float(src[j + HALF]);
        __nv_bfloat16* dst = q_out + (static_cast<int64_t>(m) * num_q_heads + blk) * HD;
        dst[j]        = __float2bfloat16(x0 * c_val - x1 * s_val);
        dst[j + HALF] = __float2bfloat16(x1 * c_val + x0 * s_val);
    } else {
        const int64_t slot = kv_slots[m];
        if (slot < 0) return;
        const int64_t page_id = slot / page_size;
        if (page_id >= max_pages) return;
        const int64_t tok_in_page = slot - page_id * page_size;
        const int hk = blk - num_q_heads;
        const __nv_bfloat16* k_src = row_ptr + q_dim + hk * HD;
        const __nv_bfloat16* v_src = row_ptr + q_dim + kv_dim + hk * HD;
        const float k0 = __bfloat162float(k_src[j]);
        const float k1 = __bfloat162float(k_src[j + HALF]);
        const float rk0 = k0 * c_val - k1 * s_val;
        const float rk1 = k1 * c_val + k0 * s_val;
        const float v0 = __bfloat162float(v_src[j]);
        const float v1 = __bfloat162float(v_src[j + HALF]);
        const int64_t cache_off = page_id * kv_page_stride + (tok_in_page * num_kv_heads + hk) * HD;
        if constexpr (sizeof(KVType) == 1) {
            k_cache[cache_off + j]        = __nv_fp8_e4m3(rk0);
            k_cache[cache_off + j + HALF] = __nv_fp8_e4m3(rk1);
            v_cache[cache_off + j]        = __nv_fp8_e4m3(v0);
            v_cache[cache_off + j + HALF] = __nv_fp8_e4m3(v1);
        } else {
            k_cache[cache_off + j]        = __float2bfloat16(rk0);
            k_cache[cache_off + j + HALF] = __float2bfloat16(rk1);
            v_cache[cache_off + j]        = __float2bfloat16(v0);
            v_cache[cache_off + j + HALF] = __float2bfloat16(v1);
        }
    }
}

}  // namespace paddleocr_sm87

namespace {

void vision_pos_interp_add_bf16(
    torch::Tensor hidden,
    torch::Tensor pos_emb,
    torch::Tensor pos_hw,
    torch::Tensor grid_hw,
    torch::Tensor num_patches,
    int64_t base_side
) {
    TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous() && hidden.dim() == 2 && hidden.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(pos_emb.is_cuda() && pos_emb.is_contiguous() && pos_emb.dim() == 2 && pos_emb.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(pos_hw.is_cuda() && pos_hw.is_contiguous() && pos_hw.dim() == 2 && pos_hw.scalar_type() == torch::kInt64);
    TORCH_CHECK(grid_hw.is_cuda() && grid_hw.is_contiguous() && grid_hw.numel() >= 2 && grid_hw.scalar_type() == torch::kInt32);
    TORCH_CHECK(num_patches.is_cuda() && num_patches.is_contiguous() && num_patches.numel() >= 1 && num_patches.scalar_type() == torch::kInt32);
    const int P = static_cast<int>(hidden.size(0));
    const int H = static_cast<int>(hidden.size(1));
    TORCH_CHECK(P > 0 && H > 0 && base_side >= 2);
    TORCH_CHECK(pos_emb.size(0) == base_side * base_side && pos_emb.size(1) == H);
    TORCH_CHECK(pos_hw.size(0) >= P && pos_hw.size(1) == 2);
    auto stream = c10::cuda::getCurrentCUDAStream(hidden.device().index()).stream();
    paddleocr_sm87::vision_grid_extent_kernel<<<1, 256, 0, stream>>>(
        pos_hw.data_ptr<int64_t>(), num_patches.data_ptr<int32_t>(), grid_hw.data_ptr<int32_t>(), P
    );
    paddleocr_sm87::vision_pos_interp_add_bf16_kernel<<<static_cast<unsigned>(P), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(pos_emb.data_ptr()),
        pos_hw.data_ptr<int64_t>(), grid_hw.data_ptr<int32_t>(), num_patches.data_ptr<int32_t>(),
        H, static_cast<int>(base_side)
    );
}

void vit_qkv_rope2d_pad_bf16(
    torch::Tensor qkv,
    torch::Tensor qkv_bias,
    torch::Tensor pos_hw,
    torch::Tensor inv_freq,
    torch::Tensor num_patches,
    torch::Tensor q_pad,
    torch::Tensor k_pad,
    torch::Tensor v_pad
) {
    TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.dim() == 2 && qkv.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(qkv_bias.is_cuda() && qkv_bias.is_contiguous() && qkv_bias.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(pos_hw.is_cuda() && pos_hw.is_contiguous() && pos_hw.dim() == 2 && pos_hw.scalar_type() == torch::kInt64);
    TORCH_CHECK(inv_freq.is_cuda() && inv_freq.is_contiguous() && inv_freq.numel() >= 18 && inv_freq.scalar_type() == torch::kFloat32);
    TORCH_CHECK(num_patches.is_cuda() && num_patches.is_contiguous() && num_patches.numel() >= 1 && num_patches.scalar_type() == torch::kInt32);
    TORCH_CHECK(q_pad.is_cuda() && q_pad.is_contiguous() && q_pad.dim() == 3 && q_pad.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(k_pad.is_cuda() && k_pad.is_contiguous() && k_pad.sizes() == q_pad.sizes() && k_pad.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(v_pad.is_cuda() && v_pad.is_contiguous() && v_pad.sizes() == q_pad.sizes() && v_pad.scalar_type() == torch::kBFloat16);
    const int P = static_cast<int>(q_pad.size(0));
    const int H = static_cast<int>(q_pad.size(1));
    const int D_pad = static_cast<int>(q_pad.size(2));
    TORCH_CHECK(P > 0 && H > 0 && D_pad >= 72 && D_pad <= 128);
    TORCH_CHECK(qkv.size(0) == P && qkv.size(1) == 3 * H * 72 && qkv_bias.numel() == 3 * H * 72);
    TORCH_CHECK(pos_hw.size(0) >= P && pos_hw.size(1) == 2);
    auto stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();
    dim3 grid(static_cast<unsigned>(P), static_cast<unsigned>(H));
    paddleocr_sm87::vit_qkv_rope2d_pad_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qkv_bias.data_ptr()),
        pos_hw.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), num_patches.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(q_pad.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_pad.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_pad.data_ptr()),
        H, D_pad
    );
}

void vision_record_grid_meta(
    torch::Tensor pos_hw,
    torch::Tensor grid_hw,
    torch::Tensor num_patches,
    torch::Tensor feature_slot,
    torch::Tensor feature_offset,
    torch::Tensor errors,
    torch::Tensor grid_meta
) {
    TORCH_CHECK(pos_hw.is_cuda() && pos_hw.is_contiguous() && pos_hw.dim() == 2 && pos_hw.size(1) == 2 && pos_hw.scalar_type() == torch::kInt64);
    TORCH_CHECK(grid_hw.is_cuda() && grid_hw.is_contiguous() && grid_hw.numel() >= 2 && grid_hw.scalar_type() == torch::kInt32);
    TORCH_CHECK(num_patches.is_cuda() && num_patches.is_contiguous() && num_patches.numel() >= 1 && num_patches.scalar_type() == torch::kInt32);
    TORCH_CHECK(feature_slot.is_cuda() && feature_slot.is_contiguous() && feature_slot.numel() >= 1 && feature_slot.scalar_type() == torch::kInt32);
    TORCH_CHECK(feature_offset.is_cuda() && feature_offset.is_contiguous() && feature_offset.numel() >= 1 && feature_offset.scalar_type() == torch::kInt32);
    TORCH_CHECK(errors.is_cuda() && errors.is_contiguous() && errors.numel() >= 1 && errors.scalar_type() == torch::kInt32);
    TORCH_CHECK(grid_meta.is_cuda() && grid_meta.is_contiguous() && grid_meta.dim() == 3 && grid_meta.size(2) == 4 && grid_meta.scalar_type() == torch::kInt32);
    const int max_slots = static_cast<int>(grid_meta.size(0));
    const int max_features = static_cast<int>(grid_meta.size(1));
    const int capacity_features = static_cast<int>(pos_hw.size(0) / 4);
    TORCH_CHECK(capacity_features > 0);
    const int blocks = (capacity_features + 255) / 256;
    auto stream = c10::cuda::getCurrentCUDAStream(grid_meta.device().index()).stream();
    paddleocr_sm87::vision_record_grid_meta_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        pos_hw.data_ptr<int64_t>(), grid_hw.data_ptr<int32_t>(),
        num_patches.data_ptr<int32_t>(), feature_slot.data_ptr<int32_t>(),
        feature_offset.data_ptr<int32_t>(), errors.data_ptr<int32_t>(),
        grid_meta.data_ptr<int32_t>(), max_slots, max_features, capacity_features
    );
}

void compute_mrope_positions(
    torch::Tensor vision_token_indices,
    torch::Tensor vision_feature_slot,
    torch::Tensor grid_meta,
    torch::Tensor query_length,
    torch::Tensor start_position,
    torch::Tensor state_row,
    torch::Tensor mrope_state,
    torch::Tensor pos_3d_out
) {
    TORCH_CHECK(vision_token_indices.is_cuda() && vision_token_indices.is_contiguous() && vision_token_indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(vision_feature_slot.is_cuda() && vision_feature_slot.is_contiguous() && vision_feature_slot.numel() >= 1 && vision_feature_slot.scalar_type() == torch::kInt32);
    TORCH_CHECK(grid_meta.is_cuda() && grid_meta.is_contiguous() && grid_meta.dim() == 3 && grid_meta.size(2) == 4 && grid_meta.scalar_type() == torch::kInt32);
    TORCH_CHECK(query_length.is_cuda() && query_length.is_contiguous() && query_length.numel() >= 1 && query_length.scalar_type() == torch::kInt32);
    TORCH_CHECK(start_position.is_cuda() && start_position.is_contiguous() && start_position.numel() >= 1 && start_position.scalar_type() == torch::kInt64);
    TORCH_CHECK(state_row.is_cuda() && state_row.is_contiguous() && state_row.numel() >= 1 && state_row.scalar_type() == torch::kInt64);
    TORCH_CHECK(mrope_state.is_cuda() && mrope_state.dim() == 2 && mrope_state.size(1) == 4 && mrope_state.stride(1) == 1 && mrope_state.scalar_type() == torch::kInt64);
    TORCH_CHECK(pos_3d_out.is_cuda() && pos_3d_out.is_contiguous() && pos_3d_out.dim() == 2 && pos_3d_out.size(0) == 3 && pos_3d_out.scalar_type() == torch::kInt64);
    const int M = static_cast<int>(pos_3d_out.size(1));
    TORCH_CHECK(M > 0 && vision_token_indices.numel() >= M);
    const int max_slots = static_cast<int>(grid_meta.size(0));
    const int max_features = static_cast<int>(grid_meta.size(1));
    const int64_t max_rows = mrope_state.size(0);
    const int64_t mrope_row_stride = mrope_state.stride(0);
    auto stream = c10::cuda::getCurrentCUDAStream(pos_3d_out.device().index()).stream();
    paddleocr_sm87::compute_mrope_positions_kernel<<<1, 1, 0, stream>>>(
        vision_token_indices.data_ptr<int32_t>(),
        vision_feature_slot.data_ptr<int32_t>(),
        grid_meta.data_ptr<int32_t>(),
        query_length.data_ptr<int32_t>(),
        start_position.data_ptr<int64_t>(),
        state_row.data_ptr<int64_t>(),
        mrope_state.data_ptr<int64_t>(),
        pos_3d_out.data_ptr<int64_t>(),
        M, max_slots, max_features, max_rows, mrope_row_stride
    );
}

void llm_qkv_mrope3d_kv_write(
    torch::Tensor qkv,
    torch::Tensor pos_3d,
    torch::Tensor inv_freq,
    torch::Tensor kv_slots,
    torch::Tensor q_out,
    torch::Tensor k_cache,
    torch::Tensor v_cache
) {
    TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.dim() == 2 && qkv.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(pos_3d.is_cuda() && pos_3d.is_contiguous() && pos_3d.dim() == 2 && pos_3d.size(0) == 3 && pos_3d.scalar_type() == torch::kInt64);
    TORCH_CHECK(inv_freq.is_cuda() && inv_freq.is_contiguous() && inv_freq.numel() >= 64 && inv_freq.scalar_type() == torch::kFloat32);
    TORCH_CHECK(kv_slots.is_cuda() && kv_slots.is_contiguous() && kv_slots.scalar_type() == torch::kInt64);
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.dim() == 3 && q_out.size(2) == 128 && q_out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() && k_cache.size(3) == 128);
    TORCH_CHECK(k_cache.scalar_type() == v_cache.scalar_type());
    const bool is_fp8 = (k_cache.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(is_fp8 || k_cache.scalar_type() == torch::kBFloat16);
    const int M = static_cast<int>(q_out.size(0));
    const int Hq = static_cast<int>(q_out.size(1));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int Hkv = static_cast<int>(k_cache.size(2));
    const int64_t max_pages = k_cache.size(0);
    TORCH_CHECK(M > 0 && Hq > 0 && Hkv > 0 && page_size > 0);
    TORCH_CHECK(qkv.size(0) == M && qkv.size(1) == (Hq + 2 * Hkv) * 128);
    TORCH_CHECK(pos_3d.size(1) == M && kv_slots.numel() >= M);
    const int64_t kv_page_stride = k_cache.stride(0);
    TORCH_CHECK(v_cache.stride(0) == kv_page_stride && k_cache.stride(3) == 1 && k_cache.stride(2) == 128 && k_cache.stride(1) == Hkv * 128);
    TORCH_CHECK(v_cache.stride(3) == 1 && v_cache.stride(2) == 128 && v_cache.stride(1) == Hkv * 128);
    auto stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(Hq + Hkv));
    if (is_fp8) {
        paddleocr_sm87::llm_qkv_mrope3d_kv_write_kernel<__nv_fp8_e4m3><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
            pos_3d.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), kv_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(k_cache.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(v_cache.data_ptr()),
            M, Hq, Hkv, page_size, max_pages, kv_page_stride
        );
    } else {
        paddleocr_sm87::llm_qkv_mrope3d_kv_write_kernel<__nv_bfloat16><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
            pos_3d.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), kv_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr()),
            M, Hq, Hkv, page_size, max_pages, kv_page_stride
        );
    }
}

void llm_qkv_rope1d_delta_kv_write(
    torch::Tensor qkv,
    torch::Tensor positions,
    torch::Tensor token_state_rows,
    torch::Tensor mrope_state,
    torch::Tensor inv_freq,
    torch::Tensor kv_slots,
    torch::Tensor q_out,
    torch::Tensor k_cache,
    torch::Tensor v_cache
) {
    TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.dim() == 2 && qkv.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.scalar_type() == torch::kInt64);
    TORCH_CHECK(token_state_rows.is_cuda() && token_state_rows.is_contiguous() && token_state_rows.scalar_type() == torch::kInt64);
    TORCH_CHECK(mrope_state.is_cuda() && mrope_state.dim() == 2 && mrope_state.size(1) == 4 && mrope_state.stride(1) == 1 && mrope_state.scalar_type() == torch::kInt64);
    TORCH_CHECK(inv_freq.is_cuda() && inv_freq.is_contiguous() && inv_freq.numel() >= 64 && inv_freq.scalar_type() == torch::kFloat32);
    TORCH_CHECK(kv_slots.is_cuda() && kv_slots.is_contiguous() && kv_slots.scalar_type() == torch::kInt64);
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.dim() == 3 && q_out.size(2) == 128 && q_out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() && k_cache.size(3) == 128);
    TORCH_CHECK(k_cache.scalar_type() == v_cache.scalar_type());
    const bool is_fp8 = (k_cache.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(is_fp8 || k_cache.scalar_type() == torch::kBFloat16);
    const int M = static_cast<int>(q_out.size(0));
    const int Hq = static_cast<int>(q_out.size(1));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int Hkv = static_cast<int>(k_cache.size(2));
    const int64_t max_pages = k_cache.size(0);
    const int64_t max_rows = mrope_state.size(0);
    TORCH_CHECK(M > 0 && Hq > 0 && Hkv > 0 && page_size > 0);
    TORCH_CHECK(qkv.size(0) == M && qkv.size(1) == (Hq + 2 * Hkv) * 128);
    TORCH_CHECK(positions.numel() >= M && token_state_rows.numel() >= M && kv_slots.numel() >= M);
    const int64_t kv_page_stride = k_cache.stride(0);
    const int64_t mrope_row_stride = mrope_state.stride(0);
    TORCH_CHECK(v_cache.stride(0) == kv_page_stride && k_cache.stride(3) == 1 && k_cache.stride(2) == 128 && k_cache.stride(1) == Hkv * 128);
    TORCH_CHECK(v_cache.stride(3) == 1 && v_cache.stride(2) == 128 && v_cache.stride(1) == Hkv * 128);
    auto stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(Hq + Hkv));
    if (is_fp8) {
        paddleocr_sm87::llm_qkv_rope1d_delta_kv_write_kernel<__nv_fp8_e4m3><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
            positions.data_ptr<int64_t>(), token_state_rows.data_ptr<int64_t>(),
            mrope_state.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), kv_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(k_cache.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(v_cache.data_ptr()),
            Hq, Hkv, page_size, max_pages, kv_page_stride, max_rows, mrope_row_stride
        );
    } else {
        paddleocr_sm87::llm_qkv_rope1d_delta_kv_write_kernel<__nv_bfloat16><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
            positions.data_ptr<int64_t>(), token_state_rows.data_ptr<int64_t>(),
            mrope_state.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), kv_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr()),
            Hq, Hkv, page_size, max_pages, kv_page_stride, max_rows, mrope_row_stride
        );
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vision_pos_interp_add_bf16", &vision_pos_interp_add_bf16,
          "On-GPU 27x27 bilinear position embedding interpolation and residual add (align_corners=False)");
    m.def("vit_qkv_rope2d_pad_bf16", &vit_qkv_rope2d_pad_bf16,
          "Fused ViT QKV bias, 2D split-half NeoX RoPE (dim=36, theta=10000), and D=72->128 zero-pad");
    m.def("vision_record_grid_meta", &vision_record_grid_meta,
          "Record per-feature merged grid coordinates for 3D MRoPE");
    m.def("compute_mrope_positions", &compute_mrope_positions,
          "Compute contiguous 3D MRoPE (T, H, W) positions and stateful mrope_delta on GPU");
    m.def("llm_qkv_mrope3d_kv_write", &llm_qkv_mrope3d_kv_write,
          "Fused ERNIE-4.5 contiguous [16,24,24] 3D MRoPE and FP8/BF16 paged KV write");
    m.def("llm_qkv_rope1d_delta_kv_write", &llm_qkv_rope1d_delta_kv_write,
          "Fused ERNIE-4.5 decode 1D NeoX RoPE (pos + mrope_delta) and FP8/BF16 paged KV write");
}
