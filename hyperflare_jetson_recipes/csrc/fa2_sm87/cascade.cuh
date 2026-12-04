/*
 * Copyright (c) 2023 by FlashInfer team.
 * Adapted for SM87 vendored FA2 (Apache-2.0).
 */
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "cp_async.cuh"
#include "math.cuh"
#include "vec_dtypes.cuh"

namespace fa2_sm87 {

template <size_t vec_size>
struct state_t {
  vec_t<float, vec_size> o;
  float m;
  float d;

  __device__ __forceinline__ void init() {
    o.fill(0.f);
    m = -math::inf;
    d = 1.f;
  }

  __device__ __forceinline__ state_t() { init(); }

  __device__ __forceinline__ float get_lse() const { return m + math::ptx_log2(d); }

  __device__ __forceinline__ void merge(const vec_t<float, vec_size>& other_o, float other_m,
                                        float other_d) {
    float m_prev = m, d_prev = d;
    m = max(m_prev, other_m);
    float f1 = math::ptx_exp2(max(m_prev - m, -math::inf));
    float f2 = math::ptx_exp2(max(other_m - m, -math::inf));
    d = d_prev * f1 + other_d * f2;
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      o[i] = o[i] * f1 + other_o[i] * f2;
    }
  }

  __device__ __forceinline__ void normalize() {
    float d_rcp = (d > 0.f) ? __fdividef(1.f, d) : 0.f;
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      o[i] = o[i] * d_rcp;
    }
  }
};

template <uint32_t bdx, uint32_t bdy, uint32_t vec_size, typename DTypeIn>
__device__ __forceinline__ void threadblock_sync_state(state_t<vec_size>& st, DTypeIn* v_smem,
                                                       float* s_smem) {
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t head_dim = vec_size * bdx;
  st.o.cast_store(v_smem + ty * head_dim + tx * vec_size);
  if (tx == 0) {
    s_smem[ty] = st.get_lse();
  }
  st.init();
  __syncthreads();
#pragma unroll
  for (uint32_t iter = 0; iter < bdy; ++iter) {
    float s = s_smem[iter];
    vec_t<float, vec_size> v;
    v.cast_load(v_smem + iter * head_dim + tx * vec_size);
    st.merge(v, s, 1.f);
  }
}

template <uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t num_smem_stages, typename DTypeIn,
          typename DTypeO, typename IdType>
__global__ void PersistentVariableLengthMergeStatesKernel(
    DTypeIn* __restrict__ V, float* __restrict__ S, IdType* __restrict__ indptr,
    DTypeO* __restrict__ v_merged, float* __restrict__ s_merged, uint32_t max_seq_len,
    uint32_t* __restrict__ seq_len_ptr, uint32_t num_heads) {
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t cta_id = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t seq_len = seq_len_ptr ? *seq_len_ptr : max_seq_len;
  constexpr uint32_t vec_bits = sizeof(DTypeIn) * vec_size * 8;
  constexpr uint32_t head_dim = vec_size * bdx;
  extern __shared__ uint8_t smem[];
  DTypeIn* v_smem = reinterpret_cast<DTypeIn*>(smem);
  float* s_smem = reinterpret_cast<float*>(smem + num_smem_stages * bdy * head_dim * sizeof(DTypeIn));

#pragma unroll 1
  for (uint32_t i = cta_id; i < seq_len * num_heads; i += num_ctas) {
    __syncthreads();
    const uint32_t pos = i / num_heads;
    const uint32_t head_idx = i % num_heads;
    state_t<vec_size> st;
    const uint32_t num_index_sets = indptr[pos + 1] - indptr[pos];

    if (num_index_sets == 0) {
      vec_t<float, vec_size> v;
      v.fill(0.f);
      v.cast_store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
      if (tx == 0 && ty == 0 && s_merged != nullptr) {
        s_merged[pos * num_heads + head_idx] = -math::inf;
      }
      continue;
    }

    if (num_index_sets == 1) {
      vec_t<DTypeO, vec_size> v;
      v.cast_load(V + (indptr[pos] * num_heads + head_idx) * head_dim + tx * vec_size);
      v.store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
      if (tx == 0 && ty == 0 && s_merged != nullptr) {
        s_merged[pos * num_heads + head_idx] = S[indptr[pos] * num_heads + head_idx];
      }
      continue;
    }

#pragma unroll
    for (uint32_t iter = 0; iter < num_smem_stages; ++iter) {
      cp_async::pred_load<vec_bits, cp_async::PrefetchMode::kPrefetch,
                          cp_async::SharedMemFillMode::kNoFill>(
          v_smem + (iter * bdy + ty) * head_dim + tx * vec_size,
          V + ((indptr[pos] + (iter * bdy + ty)) * num_heads + head_idx) * head_dim + tx * vec_size,
          (iter * bdy + ty) < num_index_sets);
      cp_async::commit_group();
    }
#pragma unroll 4
    for (uint32_t iter = 0; iter < ceil_div(num_index_sets, bdy); ++iter) {
      if (iter % bdx == 0) {
        s_smem[ty * bdx + tx] =
            iter * bdy + (ty * bdx + tx) < num_index_sets
                ? S[(indptr[pos] + (iter * bdy + ty * bdx + tx)) * num_heads + head_idx]
                : 0.f;
        __syncthreads();
      }
      cp_async::wait_group<num_smem_stages - 1>();
      __syncthreads();
      vec_t<float, vec_size> v;
      v.cast_load(v_smem + ((iter % num_smem_stages) * bdy + ty) * head_dim + tx * vec_size);
      if (iter * bdy + ty < num_index_sets) {
        float s = s_smem[(iter % bdx) * bdy + ty];
        st.merge(v, s, 1.f);
      }
      __syncthreads();
      cp_async::pred_load<vec_bits, cp_async::PrefetchMode::kPrefetch,
                          cp_async::SharedMemFillMode::kNoFill>(
          v_smem + ((iter % num_smem_stages) * bdy + ty) * head_dim + tx * vec_size,
          V + ((indptr[pos] + ((iter + num_smem_stages) * bdy + ty)) * num_heads + head_idx) *
                  head_dim +
              tx * vec_size,
          (iter + num_smem_stages) * bdy + ty < num_index_sets);
      cp_async::commit_group();
    }
    cp_async::wait_group<0>();
    __syncthreads();

    st.normalize();
    threadblock_sync_state<bdx, bdy, vec_size>(st, v_smem, s_smem);
    st.normalize();

    st.o.cast_store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
    if (tx == 0 && ty == 0 && s_merged != nullptr) {
      s_merged[pos * num_heads + head_idx] = st.get_lse();
    }
  }
}

template <uint32_t HEAD_DIM, typename DTypeIn, typename DTypeO, typename IdType>
cudaError_t VariableLengthMergeStates(DTypeIn* v, float* s, IdType* indptr, DTypeO* v_merged,
                                      float* s_merged, uint32_t max_seq_len, uint32_t* seq_len,
                                      uint32_t num_heads, cudaStream_t stream) {
  int dev_id = 0, num_sms = 0, num_blocks_per_sm = 0;
  cudaError_t err = cudaGetDevice(&dev_id);
  if (err != cudaSuccess) return err;
  err = cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev_id);
  if (err != cudaSuccess) return err;

  constexpr uint32_t vec_size =
      (16u / sizeof(DTypeIn) > HEAD_DIM / 32u) ? (16u / sizeof(DTypeIn)) : (HEAD_DIM / 32u);
  constexpr uint32_t bdx = HEAD_DIM / vec_size;
  constexpr uint32_t num_threads = 128;
  constexpr uint32_t bdy = num_threads / bdx;
  constexpr uint32_t num_smem_stages = 4;
  uint32_t smem_size =
      num_smem_stages * bdy * HEAD_DIM * sizeof(DTypeIn) + num_threads * sizeof(float);
  auto kernel = PersistentVariableLengthMergeStatesKernel<vec_size, bdx, bdy, num_smem_stages,
                                                          DTypeIn, DTypeO, IdType>;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks_per_sm, kernel, num_threads,
                                                      smem_size);
  if (err != cudaSuccess) return err;
  int blocks_needed = static_cast<int>(ceil_div(max_seq_len * num_heads, static_cast<uint32_t>(num_sms)));
  num_blocks_per_sm = std::max(1, std::min(num_blocks_per_sm, blocks_needed));

  dim3 nblks(num_sms * num_blocks_per_sm);
  dim3 nthrs(bdx, bdy);
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
  if (err != cudaSuccess) return err;
  void* args[] = {&v, &s, &indptr, &v_merged, &s_merged, &max_seq_len, &seq_len, &num_heads};
  return cudaLaunchKernel(reinterpret_cast<void*>(kernel), nblks, nthrs, args, smem_size, stream);
}

}  // namespace fa2_sm87
