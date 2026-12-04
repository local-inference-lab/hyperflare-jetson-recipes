/*
 * SPDX-License-Identifier: Apache-2.0
 * PyTorch CUDA bindings for vendored SM87 FA2 attention (BF16, FP8, K4V8)
 * and fused QK-Norm + partial-RoPE + packed K4V8 KV-cache writer.
 */
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "dispatch_decl.cuh"

namespace {

using namespace fa2_sm87;

// KV cache mode codes shared with Python wrapper.
constexpr int64_t KV_MODE_BF16 = 0;
constexpr int64_t KV_MODE_FP8 = 1;
constexpr int64_t KV_MODE_K4_INT4_V8 = 2;
constexpr int64_t KV_MODE_K4_E2M1_V8 = 3;

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

template <typename T>
inline T* ptr_at(void* base, int64_t byte_offset) {
  return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + byte_offset);
}

// Compute workspace byte offsets matching FlashInfer's PrefillPlanInfo layout
// (15-element int64 vector) so our Triton GPU planner writes identical buffers.
std::vector<int64_t> fa2_sm87_plan_offsets(
    int64_t max_tokens, int64_t batch_size, int64_t num_qo_heads, int64_t num_kv_heads,
    int64_t head_dim, int64_t page_size, bool disable_split_kv) {
  TORCH_CHECK(num_qo_heads % num_kv_heads == 0, "num_qo_heads must be divisible by num_kv_heads");
  (void)page_size;

  int dev_id = 0, num_sm = 0;
  TORCH_CHECK(cudaGetDevice(&dev_id) == cudaSuccess);
  TORCH_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess);

  const int64_t gqa_group = num_qo_heads / num_kv_heads;
  const int64_t max_seq_len = max_tokens - batch_size + 1;
  const int64_t cta_tile_q =
      static_cast<int64_t>(determine_cta_tile_q(max_seq_len * gqa_group, static_cast<uint32_t>(head_dim)));
  const int64_t total_num_tiles_q =
      ((max_tokens * gqa_group + cta_tile_q - 1) / cta_tile_q) + batch_size - 1;

  const int64_t max_batch_if_split = std::max<int64_t>(1, (2 * num_sm) / num_kv_heads);
  const bool split_kv = (!disable_split_kv) && (max_batch_if_split > total_num_tiles_q);
  const int64_t padded_batch_size =
      disable_split_kv ? total_num_tiles_q : std::max<int64_t>(max_batch_if_split, total_num_tiles_q);

  size_t int_cur = 0;
  auto alloc_int = [&](size_t bytes) -> int64_t {
    int_cur = align16(int_cur);
    int64_t off = static_cast<int64_t>(int_cur);
    int_cur += bytes;
    return off;
  };

  const int64_t request_indices_offset = alloc_int(sizeof(int32_t) * padded_batch_size);
  const int64_t qo_tile_indices_offset = alloc_int(sizeof(int32_t) * padded_batch_size);
  const int64_t kv_tile_indices_offset = alloc_int(sizeof(int32_t) * padded_batch_size);
  const int64_t o_indptr_offset = alloc_int(sizeof(int32_t) * (batch_size + 1));
  const int64_t kv_chunk_size_ptr_offset = alloc_int(sizeof(int32_t));
  const int64_t total_num_rows_offset = alloc_int(sizeof(uint32_t));

  int64_t v_offset = 0;
  int64_t s_offset = 0;
  int64_t merge_indptr_offset = 0;
  if (split_kv) {
    const int64_t max_partial_rows = (padded_batch_size * cta_tile_q + gqa_group - 1) / gqa_group;
    size_t flt_cur = 0;
    auto alloc_flt = [&](size_t bytes) -> int64_t {
      flt_cur = align16(flt_cur);
      int64_t off = static_cast<int64_t>(flt_cur);
      flt_cur += bytes;
      return off;
    };
    v_offset = alloc_flt(static_cast<size_t>(num_qo_heads) * max_partial_rows * head_dim *
                         sizeof(nv_bfloat16));
    s_offset = alloc_flt(static_cast<size_t>(num_qo_heads) * max_partial_rows * sizeof(float));
    merge_indptr_offset = alloc_int(sizeof(int32_t) * (max_tokens + 1));
  }
  const int64_t block_valid_mask_offset = alloc_int(sizeof(bool) * padded_batch_size);

  return {
      padded_batch_size,
      max_tokens,
      total_num_rows_offset,
      cta_tile_q,
      request_indices_offset,
      qo_tile_indices_offset,
      kv_tile_indices_offset,
      merge_indptr_offset,
      o_indptr_offset,
      kv_chunk_size_ptr_offset,
      v_offset,
      s_offset,
      block_valid_mask_offset,
      1,  // enable_cuda_graph
      split_kv ? 1 : 0,
  };
}

template <typename DTypeK, typename DTypeV, bool SAME_KV_STRIDES>
void dispatch_paged_shapes(
    BatchPrefillPagedParams<nv_bfloat16, DTypeK, DTypeV, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream) {
  cudaError_t status = cudaErrorInvalidValue;
  if constexpr (std::is_same_v<DTypeK, nv_bfloat16>) {
    status = dispatch_paged_bf16(params, tmp_v, tmp_s, head_dim, cta_tile_q, causal,
                                 sliding_window, stream);
  } else if constexpr (std::is_same_v<DTypeK, __nv_fp8_e4m3>) {
    status = dispatch_paged_fp8(params, tmp_v, tmp_s, head_dim, cta_tile_q, causal,
                                sliding_window, stream);
  } else if constexpr (std::is_same_v<DTypeK, k4_int4_t>) {
    status = dispatch_paged_k4_int4(params, tmp_v, tmp_s, head_dim, cta_tile_q, causal,
                                    sliding_window, stream);
  } else if constexpr (std::is_same_v<DTypeK, k4_e2m1_t>) {
    status = dispatch_paged_k4_e2m1(params, tmp_v, tmp_s, head_dim, cta_tile_q, causal,
                                    sliding_window, stream);
  }
  TORCH_CHECK(status == cudaSuccess, "fa2_sm87 paged launch failed: ", cudaGetErrorString(status));
}

template <typename DTypeK, typename DTypeV, bool SAME_KV_STRIDES>
void launch_paged_common(
    torch::Tensor q, void* k_ptr, void* v_ptr, uint8_t* k_sf_ptr,
    size_t k_stride_p, size_t k_stride_n, size_t k_stride_h,
    size_t v_stride_p, size_t v_stride_n, size_t v_stride_h,
    size_t ksf_stride_p, size_t ksf_stride_n, size_t ksf_stride_h,
    int64_t num_kv_heads, int64_t page_size, int64_t head_dim,
    torch::Tensor qo_indptr, torch::Tensor kv_indptr, torch::Tensor kv_indices,
    torch::Tensor kv_last_len, torch::Tensor output, c10::optional<torch::Tensor> maybe_lse,
    torch::Tensor int_buf, torch::Tensor float_buf, const std::vector<int64_t>& plan_info,
    bool causal, int64_t window_left, double sm_scale) {
  TORCH_CHECK(plan_info.size() == 15, "plan_info must have 15 elements");
  const int64_t batch_size = kv_indptr.size(0) - 1;
  const int64_t num_qo_heads = q.size(1);

  void* ib = int_buf.data_ptr();
  void* fb = float_buf.data_ptr();

  BatchPrefillPagedParams<nv_bfloat16, DTypeK, DTypeV, nv_bfloat16, int32_t> params{};
  params.q = reinterpret_cast<nv_bfloat16*>(q.data_ptr());
  params.paged_kv = paged_kv_t<DTypeK, DTypeV, int32_t>(
      static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(page_size),
      static_cast<uint32_t>(batch_size), reinterpret_cast<DTypeK*>(k_ptr),
      reinterpret_cast<DTypeV*>(v_ptr), k_stride_p, k_stride_n, k_stride_h,
      v_stride_p, v_stride_n, v_stride_h, kv_indices.data_ptr<int32_t>(),
      kv_indptr.data_ptr<int32_t>(), kv_last_len.data_ptr<int32_t>());
  params.maybe_k_cache_sf = k_sf_ptr;
  params.k_sf_stride_page = ksf_stride_p;
  params.k_sf_stride_n = ksf_stride_n;
  params.k_sf_stride_h = ksf_stride_h;
  params.q_indptr = qo_indptr.data_ptr<int32_t>();
  params.o = reinterpret_cast<nv_bfloat16*>(output.data_ptr());
  params.lse = (maybe_lse.has_value() && maybe_lse.value().defined())
                   ? maybe_lse.value().data_ptr<float>()
                   : nullptr;
  params.group_size = uint_fastdiv(static_cast<uint32_t>(num_qo_heads / num_kv_heads));
  params.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  params.q_stride_n = static_cast<size_t>(q.stride(0));
  params.q_stride_h = static_cast<size_t>(q.stride(1));
  params.window_left = static_cast<int32_t>(window_left);
  params.sm_scale = static_cast<float>(sm_scale);

  params.padded_batch_size = static_cast<uint32_t>(plan_info[0]);
  params.max_total_num_rows = static_cast<uint32_t>(plan_info[1]);
  params.total_num_rows = ptr_at<uint32_t>(ib, plan_info[2]);
  const int64_t cta_tile_q = plan_info[3];
  params.request_indices = ptr_at<int32_t>(ib, plan_info[4]);
  params.qo_tile_indices = ptr_at<int32_t>(ib, plan_info[5]);
  params.kv_tile_indices = ptr_at<int32_t>(ib, plan_info[6]);
  params.o_indptr = ptr_at<int32_t>(ib, plan_info[8]);
  params.kv_chunk_size_ptr = ptr_at<int32_t>(ib, plan_info[9]);
  params.block_valid_mask = ptr_at<bool>(ib, plan_info[12]);

  nv_bfloat16* tmp_v = nullptr;
  float* tmp_s = nullptr;
  const bool split_kv = plan_info[14] != 0;
  if (split_kv) {
    params.merge_indptr = ptr_at<int32_t>(ib, plan_info[7]);
    tmp_v = ptr_at<nv_bfloat16>(fb, plan_info[10]);
    tmp_s = ptr_at<float>(fb, plan_info[11]);
  }

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dispatch_paged_shapes<DTypeK, DTypeV, SAME_KV_STRIDES>(
      params, tmp_v, tmp_s, head_dim, cta_tile_q, causal, window_left >= 0, stream);
}

// Run unpacked paged attention (BF16, FP8, or K4V8).
void fa2_sm87_paged_run(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> k_sf_cache, torch::Tensor output,
    c10::optional<torch::Tensor> maybe_lse, torch::Tensor int_buf, torch::Tensor float_buf,
    torch::Tensor qo_indptr, torch::Tensor kv_indptr, torch::Tensor kv_indices,
    torch::Tensor kv_last_len, std::vector<int64_t> plan_info, int64_t kv_mode, bool causal,
    int64_t window_left, double sm_scale) {
  const int64_t page_size = k_cache.size(1);
  const int64_t num_kv_heads = k_cache.size(2);
  const int64_t head_dim = q.size(2);

  const size_t k_sp = static_cast<size_t>(k_cache.stride(0));
  const size_t k_sn = static_cast<size_t>(k_cache.stride(1));
  const size_t k_sh = static_cast<size_t>(k_cache.stride(2));
  const size_t v_sp = static_cast<size_t>(v_cache.stride(0));
  const size_t v_sn = static_cast<size_t>(v_cache.stride(1));
  const size_t v_sh = static_cast<size_t>(v_cache.stride(2));

  uint8_t* ksf_ptr = nullptr;
  size_t ksf_sp = 0, ksf_sn = 0, ksf_sh = 0;
  if (k_sf_cache.has_value() && k_sf_cache.value().defined()) {
    const auto& sf = k_sf_cache.value();
    ksf_ptr = sf.data_ptr<uint8_t>();
    ksf_sp = static_cast<size_t>(sf.stride(0));
    ksf_sn = static_cast<size_t>(sf.stride(1));
    ksf_sh = static_cast<size_t>(sf.stride(2));
  }

  if (kv_mode == KV_MODE_BF16) {
    launch_paged_common<nv_bfloat16, nv_bfloat16, true>(
        q, k_cache.data_ptr(), v_cache.data_ptr(), nullptr, k_sp, k_sn, k_sh, v_sp, v_sn, v_sh,
        0, 0, 0, num_kv_heads, page_size, head_dim, qo_indptr, kv_indptr, kv_indices, kv_last_len,
        output, maybe_lse, int_buf, float_buf, plan_info, causal, window_left, sm_scale);
  } else if (kv_mode == KV_MODE_FP8) {
    launch_paged_common<__nv_fp8_e4m3, __nv_fp8_e4m3, true>(
        q, k_cache.data_ptr(), v_cache.data_ptr(), nullptr, k_sp, k_sn, k_sh, v_sp, v_sn, v_sh,
        0, 0, 0, num_kv_heads, page_size, head_dim, qo_indptr, kv_indptr, kv_indices, kv_last_len,
        output, maybe_lse, int_buf, float_buf, plan_info, causal, window_left, sm_scale);
  } else if (kv_mode == KV_MODE_K4_INT4_V8) {
    TORCH_CHECK(ksf_ptr != nullptr, "k_sf_cache is required for K4V8");
    launch_paged_common<k4_int4_t, __nv_fp8_e4m3, false>(
        q, k_cache.data_ptr(), v_cache.data_ptr(), ksf_ptr, k_sp, k_sn, k_sh, v_sp, v_sn, v_sh,
        ksf_sp, ksf_sn, ksf_sh, num_kv_heads, page_size, head_dim, qo_indptr, kv_indptr,
        kv_indices, kv_last_len, output, maybe_lse, int_buf, float_buf, plan_info, causal,
        window_left, sm_scale);
  } else if (kv_mode == KV_MODE_K4_E2M1_V8) {
    TORCH_CHECK(ksf_ptr != nullptr, "k_sf_cache is required for K4V8");
    launch_paged_common<k4_e2m1_t, __nv_fp8_e4m3, false>(
        q, k_cache.data_ptr(), v_cache.data_ptr(), ksf_ptr, k_sp, k_sn, k_sh, v_sp, v_sn, v_sh,
        ksf_sp, ksf_sn, ksf_sh, num_kv_heads, page_size, head_dim, qo_indptr, kv_indptr,
        kv_indices, kv_last_len, output, maybe_lse, int_buf, float_buf, plan_info, causal,
        window_left, sm_scale);
  } else {
    TORCH_CHECK(false, "Unknown kv_mode=", kv_mode);
  }
}

// Run paged attention directly on opaque Helios uint8 packed KV pool (FP8 or K4V8).
void fa2_sm87_paged_run_packed(
    torch::Tensor q, torch::Tensor kv_cache_u8, int64_t layer_idx, int64_t num_layers,
    int64_t page_size, int64_t num_kv_heads, int64_t head_dim, torch::Tensor output,
    c10::optional<torch::Tensor> maybe_lse, torch::Tensor int_buf, torch::Tensor float_buf,
    torch::Tensor qo_indptr, torch::Tensor kv_indptr, torch::Tensor kv_indices,
    torch::Tensor kv_last_len, std::vector<int64_t> plan_info, int64_t kv_mode, bool causal,
    int64_t window_left, double sm_scale) {
  uint8_t* base = kv_cache_u8.data_ptr<uint8_t>();

  if (kv_mode == KV_MODE_FP8) {
    const size_t plane_bytes = static_cast<size_t>(page_size) * num_kv_heads * head_dim;
    const size_t page_stride = static_cast<size_t>(num_layers) * 2 * plane_bytes;
    uint8_t* k_ptr = base + (static_cast<size_t>(layer_idx) * 2) * plane_bytes;
    uint8_t* v_ptr = base + (static_cast<size_t>(layer_idx) * 2 + 1) * plane_bytes;
    const size_t sn = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t sh = static_cast<size_t>(head_dim);
    launch_paged_common<__nv_fp8_e4m3, __nv_fp8_e4m3, true>(
        q, k_ptr, v_ptr, nullptr, page_stride, sn, sh, page_stride, sn, sh, 0, 0, 0, num_kv_heads,
        page_size, head_dim, qo_indptr, kv_indptr, kv_indices, kv_last_len, output, maybe_lse,
        int_buf, float_buf, plan_info, causal, window_left, sm_scale);
  } else if (kv_mode == KV_MODE_K4_INT4_V8 || kv_mode == KV_MODE_K4_E2M1_V8) {
    const size_t k_hd = static_cast<size_t>(head_dim / 2);
    const size_t ksf_hd = static_cast<size_t>(head_dim / 16);
    const size_t v_hd = static_cast<size_t>(head_dim);
    const size_t k_plane = static_cast<size_t>(page_size) * num_kv_heads * k_hd;
    const size_t ksf_plane = static_cast<size_t>(page_size) * num_kv_heads * ksf_hd;
    const size_t v_plane = static_cast<size_t>(page_size) * num_kv_heads * v_hd;
    const size_t layer_bytes = k_plane + ksf_plane + v_plane;
    const size_t page_stride = static_cast<size_t>(num_layers) * layer_bytes;

    uint8_t* layer_base = base + static_cast<size_t>(layer_idx) * layer_bytes;
    uint8_t* k_ptr = layer_base;
    uint8_t* ksf_ptr = layer_base + k_plane;
    uint8_t* v_ptr = layer_base + k_plane + ksf_plane;

    if (kv_mode == KV_MODE_K4_INT4_V8) {
      launch_paged_common<k4_int4_t, __nv_fp8_e4m3, false>(
          q, k_ptr, v_ptr, ksf_ptr, page_stride, num_kv_heads * k_hd, k_hd, page_stride,
          num_kv_heads * v_hd, v_hd, page_stride, num_kv_heads * ksf_hd, ksf_hd, num_kv_heads,
          page_size, head_dim, qo_indptr, kv_indptr, kv_indices, kv_last_len, output, maybe_lse,
          int_buf, float_buf, plan_info, causal, window_left, sm_scale);
    } else {
      launch_paged_common<k4_e2m1_t, __nv_fp8_e4m3, false>(
          q, k_ptr, v_ptr, ksf_ptr, page_stride, num_kv_heads * k_hd, k_hd, page_stride,
          num_kv_heads * v_hd, v_hd, page_stride, num_kv_heads * ksf_hd, ksf_hd, num_kv_heads,
          page_size, head_dim, qo_indptr, kv_indptr, kv_indices, kv_last_len, output, maybe_lse,
          int_buf, float_buf, plan_info, causal, window_left, sm_scale);
    }
  } else {
    TORCH_CHECK(false, "Unsupported packed kv_mode=", kv_mode);
  }
}

void fa2_sm87_ragged_bf16_run(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor output,
    torch::Tensor int_buf, torch::Tensor float_buf, torch::Tensor qo_indptr,
    torch::Tensor kv_indptr, std::vector<int64_t> plan_info, bool causal, double sm_scale) {
  TORCH_CHECK(plan_info.size() == 15);
  const int64_t num_qo_heads = q.size(1);
  const int64_t num_kv_heads = k.size(1);
  const int64_t head_dim = q.size(2);

  void* ib = int_buf.data_ptr();
  void* fb = float_buf.data_ptr();

  BatchPrefillRaggedParams<nv_bfloat16, nv_bfloat16, nv_bfloat16, int32_t> params{};
  params.q = reinterpret_cast<nv_bfloat16*>(q.data_ptr());
  params.k = reinterpret_cast<nv_bfloat16*>(k.data_ptr());
  params.v = reinterpret_cast<nv_bfloat16*>(v.data_ptr());
  params.q_indptr = qo_indptr.data_ptr<int32_t>();
  params.kv_indptr = kv_indptr.data_ptr<int32_t>();
  params.o = reinterpret_cast<nv_bfloat16*>(output.data_ptr());
  params.lse = nullptr;
  params.group_size = uint_fastdiv(static_cast<uint32_t>(num_qo_heads / num_kv_heads));
  params.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  params.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  params.q_stride_n = static_cast<size_t>(q.stride(0));
  params.q_stride_h = static_cast<size_t>(q.stride(1));
  params.k_stride_n = static_cast<size_t>(k.stride(0));
  params.k_stride_h = static_cast<size_t>(k.stride(1));
  params.v_stride_n = static_cast<size_t>(v.stride(0));
  params.v_stride_h = static_cast<size_t>(v.stride(1));
  params.window_left = -1;
  params.sm_scale = static_cast<float>(sm_scale);

  params.padded_batch_size = static_cast<uint32_t>(plan_info[0]);
  params.max_total_num_rows = static_cast<uint32_t>(plan_info[1]);
  params.total_num_rows = ptr_at<uint32_t>(ib, plan_info[2]);
  const int64_t cta_tile_q = plan_info[3];
  params.request_indices = ptr_at<int32_t>(ib, plan_info[4]);
  params.qo_tile_indices = ptr_at<int32_t>(ib, plan_info[5]);
  params.kv_tile_indices = ptr_at<int32_t>(ib, plan_info[6]);
  params.o_indptr = ptr_at<int32_t>(ib, plan_info[8]);
  params.kv_chunk_size_ptr = ptr_at<int32_t>(ib, plan_info[9]);
  params.block_valid_mask = ptr_at<bool>(ib, plan_info[12]);

  nv_bfloat16* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan_info[14] != 0) {
    params.merge_indptr = ptr_at<int32_t>(ib, plan_info[7]);
    tmp_v = ptr_at<nv_bfloat16>(fb, plan_info[10]);
    tmp_s = ptr_at<float>(fb, plan_info[11]);
  }

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaError_t status =
      dispatch_ragged_bf16(params, tmp_v, tmp_s, head_dim, cta_tile_q, causal, stream);
  TORCH_CHECK(status == cudaSuccess, "fa2_sm87 ragged launch failed: ", cudaGetErrorString(status));
}

// ===========================================================================
// K4 quantizers + Fused QK-Norm / Partial-RoPE / Packed K4V8 KV-Cache Writer
// ===========================================================================

__device__ __forceinline__ uint8_t quantize_k4_int4_val(float v, float inv_sf) {
  const uint8_t sign = signbit(v) ? 0x8u : 0x0u;
  const int mag = min(7, static_cast<int>(fabsf(v) * inv_sf));
  return static_cast<uint8_t>(sign | static_cast<uint8_t>(mag));
}

__device__ __forceinline__ uint8_t quantize_k4_e2m1_val(float v, float inv_sf) {
  const uint8_t sign = signbit(v) ? 0x8u : 0x0u;
  const float mag = fabsf(v) * inv_sf;
  uint8_t code;
  if (!(mag > 0.25f)) code = 0;
  else if (mag < 0.75f) code = 1;
  else if (mag <= 1.25f) code = 2;
  else if (mag < 1.75f) code = 3;
  else if (mag <= 2.5f) code = 4;
  else if (mag < 3.5f) code = 5;
  else if (mag <= 5.0f) code = 6;
  else code = 7;
  return static_cast<uint8_t>(sign | code);
}

template <bool USE_E2M1>
__device__ __forceinline__ void quantize_store_group16_warp(
    float val, int group_idx, uint8_t* __restrict__ k_dst, uint8_t* __restrict__ ksf_dst) {
  const int lane = threadIdx.x;
  float amax = fabsf(val);
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
  }
  constexpr float kMaxCode = USE_E2M1 ? 6.0f : 7.5f;
  const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(amax * (1.0f / kMaxCode));
  const float sf_q = static_cast<float>(sf_fp8);
  const float inv_sf = (sf_q > 0.0f) ? (1.0f / sf_q) : 0.0f;
  const uint8_t nib =
      USE_E2M1 ? quantize_k4_e2m1_val(val, inv_sf) : quantize_k4_int4_val(val, inv_sf);
  const uint8_t hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<int>(nib), 1));
  if ((lane & 1) == 0) {
    k_dst[group_idx * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
  }
  if ((lane & 15) == 0) {
    ksf_dst[group_idx * 2 + (lane >> 4)] = sf_fp8.__x;
  }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Standalone group-16 K4 quantizer for unit tests: [N, D] BF16 -> ([N, D/2] u8, [N, D/16] u8).
template <bool USE_E2M1>
__global__ void quantize_k4_rows_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_k,
    uint8_t* __restrict__ dst_sf, int64_t num_rows, int head_dim) {
  const int64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const int lane = threadIdx.x;
  const __nv_bfloat16* s = src + row * head_dim;
  uint8_t* dk = dst_k + row * (head_dim / 2);
  uint8_t* dsf = dst_sf + row * (head_dim / 16);
  const int num_chunks32 = head_dim / 32;
  for (int c = 0; c < num_chunks32; ++c) {
    float v = __bfloat162float(s[c * 32 + lane]);
    quantize_store_group16_warp<USE_E2M1>(v, c, dk, dsf);
  }
}

void quantize_k4_pack(torch::Tensor src_bf16, torch::Tensor dst_k, torch::Tensor dst_sf,
                      bool use_e2m1) {
  TORCH_CHECK(src_bf16.is_cuda() && src_bf16.dtype() == torch::kBFloat16 && src_bf16.is_contiguous());
  const int head_dim = static_cast<int>(src_bf16.size(-1));
  TORCH_CHECK(head_dim % 32 == 0, "head_dim must be a multiple of 32");
  const int64_t num_rows = src_bf16.numel() / head_dim;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (use_e2m1) {
    quantize_k4_rows_kernel<true><<<static_cast<unsigned>(num_rows), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16.data_ptr()), dst_k.data_ptr<uint8_t>(),
        dst_sf.data_ptr<uint8_t>(), num_rows, head_dim);
  } else {
    quantize_k4_rows_kernel<false><<<static_cast<unsigned>(num_rows), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16.data_ptr()), dst_k.data_ptr<uint8_t>(),
        dst_sf.data_ptr<uint8_t>(), num_rows, head_dim);
  }
}

// Fused QK-Norm + Partial-RoPE (64/256) + Packed K4V8 KV-Cache Writer for Bonsai 27B/9B trunk & MTP.
// Grid: (num_heads + num_kv_heads, T), Block: 32 threads (1 warp per head).
template <bool USE_E2M1>
__launch_bounds__(32, 8)
__global__ void fused_qk_norm_rope_kv_write_packed_k4v8_kernel(
    const __nv_bfloat16* __restrict__ qkv_all,  // [T, num_heads*512 + 2*num_kv_heads*256]
    const float* __restrict__ q_norm_w,         // [256]
    const float* __restrict__ k_norm_w,         // [256]
    const float* __restrict__ cos_buf,          // [T, 32]
    const float* __restrict__ sin_buf,          // [T, 32]
    const int64_t* __restrict__ slots,          // [T]
    __nv_bfloat16* __restrict__ q_out,          // [T, num_heads, 256]
    __nv_bfloat16* __restrict__ gate_out,       // [T, num_heads * 256]
    uint8_t* __restrict__ k_cache_layer,        // base + layer * layer_bytes
    uint8_t* __restrict__ ksf_cache_layer,      // base + layer * layer_bytes + k_plane
    __nv_fp8_e4m3* __restrict__ v_cache_layer,  // base + layer * layer_bytes + k_plane + ksf_plane
    int num_heads, int num_kv_heads, int page_size, size_t page_stride_bytes, float eps) {
  constexpr int HD = 256;
  const int h = blockIdx.x;
  const int tok = blockIdx.y;
  const int lane = threadIdx.x;

  const int q_w = num_heads * HD * 2;
  const int kv_w = num_kv_heads * HD;
  const int total_w = q_w + 2 * kv_w;
  const __nv_bfloat16* row = qkv_all + static_cast<int64_t>(tok) * total_w;

  const float c = __ldg(cos_buf + static_cast<int64_t>(tok) * 32 + lane);
  const float s = __ldg(sin_buf + static_cast<int64_t>(tok) * 32 + lane);

  if (h < num_heads) {
    const __nv_bfloat16* q_src = row + h * (2 * HD);
    const __nv_bfloat16* g_src = q_src + HD;
    __nv_bfloat16* q_dst = q_out + (static_cast<int64_t>(tok) * num_heads + h) * HD;
    __nv_bfloat16* g_dst = gate_out + (static_cast<int64_t>(tok) * num_heads + h) * HD;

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
    sq = warp_reduce_sum_f32(sq);
    const float rrms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      qv[k] = qv[k] * rrms * __ldg(q_norm_w + idx);
    }
    const float x1 = qv[0];
    const float x2 = qv[1];
    qv[0] = x1 * c - x2 * s;
    qv[1] = x2 * c + x1 * s;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      q_dst[k * 32 + lane] = __float2bfloat16(qv[k]);
    }
  } else {
    const int64_t slot = slots[tok];
    if (slot < 0) return;
    const int hkv = h - num_heads;
    const __nv_bfloat16* k_src = row + q_w + hkv * HD;
    const __nv_bfloat16* v_src = row + q_w + kv_w + hkv * HD;

    const size_t page = static_cast<size_t>(slot / page_size);
    const size_t off = static_cast<size_t>(slot - static_cast<int64_t>(page) * page_size);
    const size_t page_off = page * page_stride_bytes;
    const size_t tok_head = off * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(hkv);

    uint8_t* kc_dst = k_cache_layer + page_off + tok_head * 128u;
    uint8_t* ksf_dst = ksf_cache_layer + page_off + tok_head * 16u;
    __nv_fp8_e4m3* vc_dst =
        reinterpret_cast<__nv_fp8_e4m3*>(reinterpret_cast<uint8_t*>(v_cache_layer) + page_off) +
        tok_head * 256u;

    float kv[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      const float x = __bfloat162float(__ldg(k_src + idx));
      kv[k] = x;
      sq += x * x;
      vc_dst[idx] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + idx)));
    }
    sq = warp_reduce_sum_f32(sq);
    const float rrms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      kv[k] = kv[k] * rrms * __ldg(k_norm_w + idx);
    }
    const float k1 = kv[0];
    const float k2 = kv[1];
    kv[0] = k1 * c - k2 * s;
    kv[1] = k2 * c + k1 * s;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      quantize_store_group16_warp<USE_E2M1>(kv[k], k, kc_dst, ksf_dst);
    }
  }
}

void fused_qk_norm_rope_kv_write_packed_k4v8(
    torch::Tensor qkv_all, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor cos_buf,
    torch::Tensor sin_buf, torch::Tensor slots, torch::Tensor q_out, torch::Tensor gate_out,
    torch::Tensor kv_cache_u8, int64_t layer_idx, int64_t num_layers, int64_t page_size,
    int64_t num_heads, int64_t num_kv_heads, double eps, bool use_e2m1) {
  const int T = static_cast<int>(qkv_all.size(0));
  const size_t k_plane = static_cast<size_t>(page_size) * num_kv_heads * 128u;
  const size_t ksf_plane = static_cast<size_t>(page_size) * num_kv_heads * 16u;
  const size_t v_plane = static_cast<size_t>(page_size) * num_kv_heads * 256u;
  const size_t layer_bytes = k_plane + ksf_plane + v_plane;
  const size_t page_stride = static_cast<size_t>(num_layers) * layer_bytes;

  uint8_t* base = kv_cache_u8.data_ptr<uint8_t>() + static_cast<size_t>(layer_idx) * layer_bytes;
  uint8_t* k_layer = base;
  uint8_t* ksf_layer = base + k_plane;
  auto* v_layer = reinterpret_cast<__nv_fp8_e4m3*>(base + k_plane + ksf_plane);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(static_cast<unsigned>(num_heads + num_kv_heads), static_cast<unsigned>(T));
  if (use_e2m1) {
    fused_qk_norm_rope_kv_write_packed_k4v8_kernel<true><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_all.data_ptr()), q_norm_w.data_ptr<float>(),
        k_norm_w.data_ptr<float>(), cos_buf.data_ptr<float>(), sin_buf.data_ptr<float>(),
        slots.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(gate_out.data_ptr()), k_layer, ksf_layer, v_layer,
        static_cast<int>(num_heads), static_cast<int>(num_kv_heads), static_cast<int>(page_size),
        page_stride, static_cast<float>(eps));
  } else {
    fused_qk_norm_rope_kv_write_packed_k4v8_kernel<false><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_all.data_ptr()), q_norm_w.data_ptr<float>(),
        k_norm_w.data_ptr<float>(), cos_buf.data_ptr<float>(), sin_buf.data_ptr<float>(),
        slots.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(gate_out.data_ptr()), k_layer, ksf_layer, v_layer,
        static_cast<int>(num_heads), static_cast<int>(num_kv_heads), static_cast<int>(page_size),
        page_stride, static_cast<float>(eps));
  }
}

// Fused DFlash2 context K/V norm + full-128 YaRN RoPE + packed K4V8 KV-cache writer (all layers in one launch).
// Grid: (num_layers * num_kv_heads, T), Block: 32 threads (1 warp per layer-head).
template <bool USE_E2M1>
__launch_bounds__(32, 8)
__global__ void fused_dflash_context_kv_write_packed_k4v8_kernel(
    const __nv_bfloat16* __restrict__ kv_all,   // [T, num_layers * 2 * num_kv_heads * 128]
    const float* __restrict__ k_norm_all,       // [num_layers, 128]
    const float* __restrict__ cos_buf,          // [T, 64]
    const float* __restrict__ sin_buf,          // [T, 64]
    const int64_t* __restrict__ slots,          // [T]
    uint8_t* __restrict__ kv_cache_base,        // [pages, num_layers * (k_plane + ksf_plane + v_plane)]
    int num_layers, int num_kv_heads, int page_size, float eps) {
  constexpr int HD = 128;
  const int lh = blockIdx.x;
  const int tok = blockIdx.y;
  const int lane = threadIdx.x;

  const int64_t slot = slots[tok];
  if (slot < 0) return;

  const int layer = lh / num_kv_heads;
  const int hkv = lh - layer * num_kv_heads;

  const int kv_w = num_kv_heads * HD;
  const int layer_in_w = 2 * kv_w;
  const __nv_bfloat16* k_src =
      kv_all + (static_cast<int64_t>(tok) * num_layers + layer) * layer_in_w + hkv * HD;
  const __nv_bfloat16* v_src = k_src + kv_w;
  const float* knw = k_norm_all + static_cast<int64_t>(layer) * HD;

  const size_t k_plane = static_cast<size_t>(page_size) * num_kv_heads * 64u;
  const size_t ksf_plane = static_cast<size_t>(page_size) * num_kv_heads * 8u;
  const size_t v_plane = static_cast<size_t>(page_size) * num_kv_heads * 128u;
  const size_t layer_bytes = k_plane + ksf_plane + v_plane;
  const size_t page_stride = static_cast<size_t>(num_layers) * layer_bytes;

  const size_t page = static_cast<size_t>(slot / page_size);
  const size_t off = static_cast<size_t>(slot - static_cast<int64_t>(page) * page_size);
  const size_t tok_head = off * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(hkv);

  uint8_t* layer_base = kv_cache_base + page * page_stride + static_cast<size_t>(layer) * layer_bytes;
  uint8_t* kc_dst = layer_base + tok_head * 64u;
  uint8_t* ksf_dst = layer_base + k_plane + tok_head * 8u;
  auto* vc_dst = reinterpret_cast<__nv_fp8_e4m3*>(layer_base + k_plane + ksf_plane) + tok_head * 128u;

  const float k0 = __bfloat162float(__ldg(k_src + lane));
  const float k1 = __bfloat162float(__ldg(k_src + lane + 32));
  const float k2 = __bfloat162float(__ldg(k_src + lane + 64));
  const float k3 = __bfloat162float(__ldg(k_src + lane + 96));

  vc_dst[lane]      = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane)));
  vc_dst[lane + 32] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 32)));
  vc_dst[lane + 64] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 64)));
  vc_dst[lane + 96] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 96)));

  float sq = warp_reduce_sum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
  const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const float n0 = k0 * rrms * __ldg(knw + lane);
  const float n1 = k1 * rrms * __ldg(knw + lane + 32);
  const float n2 = k2 * rrms * __ldg(knw + lane + 64);
  const float n3 = k3 * rrms * __ldg(knw + lane + 96);

  const float c0 = __ldg(cos_buf + static_cast<int64_t>(tok) * 64 + lane);
  const float s0 = __ldg(sin_buf + static_cast<int64_t>(tok) * 64 + lane);
  const float c1 = __ldg(cos_buf + static_cast<int64_t>(tok) * 64 + lane + 32);
  const float s1 = __ldg(sin_buf + static_cast<int64_t>(tok) * 64 + lane + 32);

  quantize_store_group16_warp<USE_E2M1>(n0 * c0 - n2 * s0, 0, kc_dst, ksf_dst);
  quantize_store_group16_warp<USE_E2M1>(n1 * c1 - n3 * s1, 1, kc_dst, ksf_dst);
  quantize_store_group16_warp<USE_E2M1>(n2 * c0 + n0 * s0, 2, kc_dst, ksf_dst);
  quantize_store_group16_warp<USE_E2M1>(n3 * c1 + n1 * s1, 3, kc_dst, ksf_dst);
}

void fused_dflash_context_kv_write_packed_k4v8(
    torch::Tensor kv_all, torch::Tensor k_norm_all, torch::Tensor cos_buf, torch::Tensor sin_buf,
    torch::Tensor slots, torch::Tensor kv_cache_u8, int64_t num_layers, int64_t num_kv_heads,
    int64_t page_size, double eps, bool use_e2m1) {
  const int T = static_cast<int>(kv_all.size(0));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(static_cast<unsigned>(num_layers * num_kv_heads), static_cast<unsigned>(T));
  if (use_e2m1) {
    fused_dflash_context_kv_write_packed_k4v8_kernel<true><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_all.data_ptr()), k_norm_all.data_ptr<float>(),
        cos_buf.data_ptr<float>(), sin_buf.data_ptr<float>(), slots.data_ptr<int64_t>(),
        kv_cache_u8.data_ptr<uint8_t>(), static_cast<int>(num_layers),
        static_cast<int>(num_kv_heads), static_cast<int>(page_size), static_cast<float>(eps));
  } else {
    fused_dflash_context_kv_write_packed_k4v8_kernel<false><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_all.data_ptr()), k_norm_all.data_ptr<float>(),
        cos_buf.data_ptr<float>(), sin_buf.data_ptr<float>(), slots.data_ptr<int64_t>(),
        kv_cache_u8.data_ptr<uint8_t>(), static_cast<int>(num_layers),
        static_cast<int>(num_kv_heads), static_cast<int>(page_size), static_cast<float>(eps));
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan_offsets", &fa2_sm87_plan_offsets, "Compute FA2 SM87 workspace plan offsets");
  m.def("paged_run", &fa2_sm87_paged_run, "Run SM87 FA2 paged attention (BF16/FP8/K4V8)");
  m.def("paged_run_packed", &fa2_sm87_paged_run_packed,
        "Run SM87 FA2 paged attention on packed uint8 KV pool (FP8/K4V8)");
  m.def("ragged_bf16_run", &fa2_sm87_ragged_bf16_run,
        "Run SM87 FA2 ragged BF16 self-attention");
  m.def("quantize_k4_pack", &quantize_k4_pack, "Quantize BF16 rows to packed group-16 K4 + UE4M3 SF");
  m.def("fused_qk_norm_rope_kv_write_packed_k4v8", &fused_qk_norm_rope_kv_write_packed_k4v8,
        "Fused QK-Norm + partial-RoPE + packed K4V8 KV-cache writer (head_dim=256)");
  m.def("fused_dflash_context_kv_write_packed_k4v8", &fused_dflash_context_kv_write_packed_k4v8,
        "Fused DFlash2 context K/V norm + YaRN RoPE + packed K4V8 writer (head_dim=128)");
}
