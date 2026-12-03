// SPDX-License-Identifier: Apache-2.0
#include "dispatch_decl.cuh"

namespace fa2_sm87 {
template <uint32_t HD, uint32_t QT>
static cudaError_t dispatch_ragged_mask(
    BatchPrefillRaggedParams<nv_bfloat16, nv_bfloat16, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, bool causal, cudaStream_t stream) {
  return causal ? launch_ragged_fa2<QT, HD, MaskMode::kCausal>(params, tmp_v, tmp_s, stream)
                : launch_ragged_fa2<QT, HD, MaskMode::kNone>(params, tmp_v, tmp_s, stream);
}

cudaError_t dispatch_ragged_bf16(
    BatchPrefillRaggedParams<nv_bfloat16, nv_bfloat16, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    cudaStream_t stream) {
  if (head_dim == 64) {
    if (cta_tile_q == 16) return dispatch_ragged_mask<64, 16>(params, tmp_v, tmp_s, causal, stream);
    if (cta_tile_q == 64) return dispatch_ragged_mask<64, 64>(params, tmp_v, tmp_s, causal, stream);
    if (cta_tile_q == 128) return dispatch_ragged_mask<64, 128>(params, tmp_v, tmp_s, causal, stream);
    return cudaErrorInvalidValue;
  }
  if (head_dim == 128) {
    if (cta_tile_q == 16) return dispatch_ragged_mask<128, 16>(params, tmp_v, tmp_s, causal, stream);
    if (cta_tile_q == 64) return dispatch_ragged_mask<128, 64>(params, tmp_v, tmp_s, causal, stream);
    if (cta_tile_q == 128) return dispatch_ragged_mask<128, 128>(params, tmp_v, tmp_s, causal, stream);
    return cudaErrorInvalidValue;
  }
  if (head_dim == 256) {
    if (cta_tile_q == 16) return dispatch_ragged_mask<256, 16>(params, tmp_v, tmp_s, causal, stream);
    if (cta_tile_q == 64) return dispatch_ragged_mask<256, 64>(params, tmp_v, tmp_s, causal, stream);
    return cudaErrorInvalidValue;
  }
  return cudaErrorInvalidValue;
}
}  // namespace fa2_sm87
