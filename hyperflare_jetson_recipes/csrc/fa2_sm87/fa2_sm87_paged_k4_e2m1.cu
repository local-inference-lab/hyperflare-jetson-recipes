// SPDX-License-Identifier: Apache-2.0
#include "dispatch_decl.cuh"

namespace fa2_sm87 {
cudaError_t dispatch_paged_k4_e2m1(
    BatchPrefillPagedParams<nv_bfloat16, k4_e2m1_t, __nv_fp8_e4m3, nv_bfloat16, int32_t>& params,
    nv_bfloat16* tmp_v, float* tmp_s, int64_t head_dim, int64_t cta_tile_q, bool causal,
    bool sliding_window, cudaStream_t stream) {
  return dispatch_paged_impl<k4_e2m1_t, __nv_fp8_e4m3, false>(
      params, tmp_v, tmp_s, head_dim, cta_tile_q, causal, sliding_window, stream);
}
}  // namespace fa2_sm87
