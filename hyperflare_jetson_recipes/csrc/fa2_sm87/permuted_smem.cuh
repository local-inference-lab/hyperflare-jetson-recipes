/*
 * Copyright (c) 2023 by FlashInfer team.
 * Adapted for SM87 vendored FA2 (Apache-2.0).
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "cp_async.cuh"
#include "mma.cuh"

namespace fa2_sm87 {

enum class SwizzleMode {
  k64B,
  k128B,
};

using b128_t = uint4;

template <typename T>
constexpr __host__ __device__ __forceinline__ uint32_t upcast_size() {
  return sizeof(b128_t) / sizeof(T);
}

template <SwizzleMode swizzle_mode, uint32_t stride>
__device__ __forceinline__ uint32_t get_permuted_offset(uint32_t i, uint32_t j) {
  if constexpr (swizzle_mode == SwizzleMode::k128B) {
    return i * stride + (j ^ (i % 8));
  } else {
    return i * stride + (j ^ ((i / 2) % 4));
  }
}

template <SwizzleMode swizzle_mode>
struct smem_t {
  b128_t* base;
  __device__ __forceinline__ smem_t() : base(nullptr) {}
  template <typename T>
  __device__ __forceinline__ smem_t(T* base) : base(reinterpret_cast<b128_t*>(base)) {}

  template <uint32_t stride>
  static __device__ __forceinline__ uint32_t get_permuted_offset(uint32_t i, uint32_t j) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      return i * stride + (j ^ (i % 8));
    } else {
      static_assert(stride == 4);
      return i * stride + (j ^ ((i / 2) % 4));
    }
  }

  template <uint32_t step_size>
  static __device__ __forceinline__ uint32_t advance_offset_by_column(uint32_t offset,
                                                                      uint32_t step_idx) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      static_assert(step_size == 2 || step_size == 4 || step_size % 8 == 0,
                    "Unsupported step size");
      if constexpr (step_size == 2) {
        return (offset ^ (0x2u + (0x4u * (step_idx % 2 == 1)))) + (step_idx % 4 == 3) * 8u;
      } else if constexpr (step_size == 4) {
        return (offset ^ 0x4u) + (step_idx % 2 == 1) * 8u;
      } else {
        return offset + step_size;
      }
    } else {
      static_assert(step_size == 2, "Unsupported step size");
      return (offset ^ 0x2u) + (step_idx % 2 == 1) * 4u;
    }
  }

  template <uint32_t step_size, uint32_t row_stride>
  static __device__ __forceinline__ uint32_t advance_offset_by_row(uint32_t offset) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      static_assert(step_size == 4 || step_size % 8 == 0, "Unsupported step size");
      if constexpr (step_size == 4) {
        return (offset ^ 0x4u) + step_size * row_stride;
      } else {
        return offset + step_size * row_stride;
      }
    } else {
      static_assert(step_size == 4 || step_size % 8 == 0, "Unsupported step size");
      if constexpr (step_size == 4) {
        return (offset ^ 0x2u) + step_size * row_stride;
      } else {
        return offset + step_size * row_stride;
      }
    }
  }

  __device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4(R, base + offset);
  }
  __device__ __forceinline__ void ldmatrix_m8n8x4_left_half(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4_left_half(R, base + offset);
  }
  __device__ __forceinline__ void ldmatrix_m8n8x4_right_half(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4_right_half(R, base + offset);
  }
  __device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4_trans(R, base + offset);
  }
  __device__ __forceinline__ void ldmatrix_m8n8x4_trans_left_half(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4_trans_left_half(R, base + offset);
  }
  __device__ __forceinline__ void ldmatrix_m8n8x4_trans_right_half(uint32_t offset, uint32_t* R) {
    mma::ldmatrix_m8n8x4_trans_right_half(R, base + offset);
  }

  template <cp_async::SharedMemFillMode fill_mode, typename T>
  __device__ __forceinline__ void load_128b_async(uint32_t offset, const T* gptr, bool predicate) {
    cp_async::pred_load_128b<cp_async::PrefetchMode::kPrefetch, fill_mode>(
        base + offset, reinterpret_cast<const b128_t*>(gptr), predicate);
  }

  template <cp_async::SharedMemFillMode fill_mode, typename T>
  __device__ __forceinline__ void load_64b_async(uint32_t offset, const T* gptr, bool predicate) {
    cp_async::pred_load_128b_from_64b<cp_async::PrefetchMode::kPrefetch, fill_mode>(
        base + offset, reinterpret_cast<const b128_t*>(gptr), predicate);
  }

  template <typename T>
  __device__ __forceinline__ void store_128b(uint32_t offset, T* gptr) {
    *reinterpret_cast<b128_t*>(gptr) = *(base + offset);
  }
};

}  // namespace fa2_sm87
