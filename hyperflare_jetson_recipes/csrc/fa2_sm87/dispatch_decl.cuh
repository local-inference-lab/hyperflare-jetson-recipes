/*
 * SPDX-License-Identifier: Apache-2.0
 * Internal launcher declarations for parallel multi-TU compilation of SM87 FA2 kernels.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "prefill.cuh"

namespace fa2_sm87 {

cudaError_t dispatch_paged_bf16(
    BatchPrefillPagedParams<nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream);

cudaError_t dispatch_paged_fp8(
    BatchPrefillPagedParams<nv_bfloat16, __nv_fp8_e4m3, __nv_fp8_e4m3, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream);

cudaError_t dispatch_paged_k4_int4(
    BatchPrefillPagedParams<nv_bfloat16, k4_int4_t, __nv_fp8_e4m3, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream);

cudaError_t dispatch_paged_k4_e2m1(
    BatchPrefillPagedParams<nv_bfloat16, k4_e2m1_t, __nv_fp8_e4m3, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream);

cudaError_t dispatch_ragged_bf16(
    BatchPrefillRaggedParams<nv_bfloat16, nv_bfloat16, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    cudaStream_t stream);

template <typename DTypeK, typename DTypeV, bool SAME_KV_STRIDES, uint32_t HD, uint32_t QT>
inline cudaError_t dispatch_paged_mask_swa(
    BatchPrefillPagedParams<nv_bfloat16, DTypeK, DTypeV, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, bool causal, bool sliding_window, cudaStream_t stream) {
  if (causal) {
    if (sliding_window) {
      return launch_paged_fa2<SAME_KV_STRIDES, QT, HD, MaskMode::kCausal, true>(
          params, tmp_v, tmp_s, stream);
    }
    return launch_paged_fa2<SAME_KV_STRIDES, QT, HD, MaskMode::kCausal, false>(
        params, tmp_v, tmp_s, stream);
  }
  if (sliding_window) {
    return launch_paged_fa2<SAME_KV_STRIDES, QT, HD, MaskMode::kNone, true>(
        params, tmp_v, tmp_s, stream);
  }
  return launch_paged_fa2<SAME_KV_STRIDES, QT, HD, MaskMode::kNone, false>(
      params, tmp_v, tmp_s, stream);
}

template <typename DTypeK, typename DTypeV, bool SAME_KV_STRIDES>
inline cudaError_t dispatch_paged_impl(
    BatchPrefillPagedParams<nv_bfloat16, DTypeK, DTypeV, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream) {
  if (head_dim == 128) {
    if (cta_tile_q == 16) {
      return dispatch_paged_mask_swa<DTypeK, DTypeV, SAME_KV_STRIDES, 128, 16>(
          params, tmp_v, tmp_s, causal, sliding_window, stream);
    }
    if (cta_tile_q == 64) {
      return dispatch_paged_mask_swa<DTypeK, DTypeV, SAME_KV_STRIDES, 128, 64>(
          params, tmp_v, tmp_s, causal, sliding_window, stream);
    }
    if (cta_tile_q == 128) {
      return dispatch_paged_mask_swa<DTypeK, DTypeV, SAME_KV_STRIDES, 128, 128>(
          params, tmp_v, tmp_s, causal, sliding_window, stream);
    }
    return cudaErrorInvalidValue;
  }
  if (head_dim == 256) {
    if (cta_tile_q == 16) {
      return dispatch_paged_mask_swa<DTypeK, DTypeV, SAME_KV_STRIDES, 256, 16>(
          params, tmp_v, tmp_s, causal, sliding_window, stream);
    }
    if (cta_tile_q == 64) {
      return dispatch_paged_mask_swa<DTypeK, DTypeV, SAME_KV_STRIDES, 256, 64>(
          params, tmp_v, tmp_s, causal, sliding_window, stream);
    }
    return cudaErrorInvalidValue;
  }
  return cudaErrorInvalidValue;
}

}  // namespace fa2_sm87
