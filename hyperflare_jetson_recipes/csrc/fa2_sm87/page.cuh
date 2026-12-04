/*
 * Copyright (c) 2023 by FlashInfer team.
 * Adapted for SM87 vendored FA2 + K4V8 (Apache-2.0).
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "fastdiv.cuh"

namespace fa2_sm87 {

enum class QKVLayout {
  kNHD = 0U,
  kHND = 1U,
};

enum class MaskMode {
  kNone = 0U,
  kCausal = 1U,
};

// Paged KV cache descriptor supporting independent K and V element types & strides
// (e.g. DTypeK = k4_int4_t / k4_e2m1_t with DTypeV = __nv_fp8_e4m3).
template <typename DTypeK_, typename DTypeV_, typename IdType_>
struct paged_kv_t {
  using DTypeK = DTypeK_;
  using DTypeV = DTypeV_;
  using IdType = IdType_;

  uint_fastdiv page_size;
  uint32_t num_heads;
  uint32_t batch_size;
  size_t k_stride_page;
  size_t k_stride_n;
  size_t k_stride_h;
  size_t v_stride_page;
  size_t v_stride_n;
  size_t v_stride_h;

  DTypeK* k_data;
  DTypeV* v_data;
  IdType* indices;
  IdType* indptr;
  IdType* last_page_len;

  __host__ __device__ __forceinline__ paged_kv_t()
      : page_size(),
        num_heads(0),
        batch_size(0),
        k_stride_page(0),
        k_stride_n(0),
        k_stride_h(0),
        v_stride_page(0),
        v_stride_n(0),
        v_stride_h(0),
        k_data(nullptr),
        v_data(nullptr),
        indices(nullptr),
        indptr(nullptr),
        last_page_len(nullptr) {}

  __host__ __forceinline__ paged_kv_t(uint32_t num_heads, uint32_t page_size, uint32_t batch_size,
                                      DTypeK* k_data, DTypeV* v_data, size_t k_stride_page,
                                      size_t k_stride_n, size_t k_stride_h, size_t v_stride_page,
                                      size_t v_stride_n, size_t v_stride_h, IdType* indices,
                                      IdType* indptr, IdType* last_page_len)
      : page_size(page_size),
        num_heads(num_heads),
        batch_size(batch_size),
        k_stride_page(k_stride_page),
        k_stride_n(k_stride_n),
        k_stride_h(k_stride_h),
        v_stride_page(v_stride_page),
        v_stride_n(v_stride_n),
        v_stride_h(v_stride_h),
        k_data(k_data),
        v_data(v_data),
        indices(indices),
        indptr(indptr),
        last_page_len(last_page_len) {}

  __host__ __device__ __forceinline__ uint32_t get_length(uint32_t batch_idx) const {
    if (indptr[batch_idx + 1] == indptr[batch_idx]) {
      return 0u;
    }
    return (indptr[batch_idx + 1] - indptr[batch_idx] - 1u) * static_cast<uint32_t>(page_size) +
           last_page_len[batch_idx];
  }

  __device__ __forceinline__ size_t protective_get_k_offset(IdType page_iter, uint32_t head_idx,
                                                            uint32_t entry_idx, uint32_t feat_idx,
                                                            IdType last_indptr) const {
    if (page_iter < last_indptr) {
      size_t page_idx = static_cast<size_t>(__ldg(indices + page_iter));
      return page_idx * k_stride_page + entry_idx * k_stride_n + head_idx * k_stride_h + feat_idx;
    }
    return 0;
  }

  __device__ __forceinline__ size_t protective_get_v_offset(IdType page_iter, uint32_t head_idx,
                                                            uint32_t entry_idx, uint32_t feat_idx,
                                                            IdType last_indptr) const {
    if (page_iter < last_indptr) {
      size_t page_idx = static_cast<size_t>(__ldg(indices + page_iter));
      return page_idx * v_stride_page + entry_idx * v_stride_n + head_idx * v_stride_h + feat_idx;
    }
    return 0;
  }
};

}  // namespace fa2_sm87
