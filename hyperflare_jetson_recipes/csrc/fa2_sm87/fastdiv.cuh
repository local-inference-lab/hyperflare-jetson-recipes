/*
 * SPDX-License-Identifier: Apache-2.0
 * Self-contained unsigned 32-bit fast divider (Hacker's Delight Fig. 10-2)
 * for CUDA 12.6 / SM87 without CCCL <cuda/cmath> dependency.
 */
#pragma once

#include <cstdint>

namespace fa2_sm87 {

struct uint_fastdiv {
  uint32_t d_;
  uint32_t mul_;
  uint32_t shr_;

  __host__ __device__ __forceinline__ uint_fastdiv() : d_(0), mul_(0), shr_(0) {}

  __host__ __forceinline__ explicit uint_fastdiv(uint32_t d) : d_(d), mul_(0), shr_(0) {
    if (d <= 1u) {
      mul_ = 0u;
      shr_ = 0u;
      return;
    }
    uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(d - 1u));
    unsigned __int128 num = (static_cast<unsigned __int128>(1u) << 32) *
                            ((static_cast<unsigned __int128>(1u) << l) - d);
    mul_ = static_cast<uint32_t>(num / d + 1u);
    shr_ = l - 1u;
  }

  __host__ __device__ __forceinline__ operator uint32_t() const { return d_; }

  __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (d_ == 1u) {
      q = n;
      r = 0u;
      return;
    }
#ifdef __CUDA_ARCH__
    uint32_t t = __umulhi(n, mul_);
#else
    uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(n) * mul_) >> 32);
#endif
    q = (t + ((n - t) >> 1)) >> shr_;
    r = n - q * d_;
  }
};

__host__ __device__ __forceinline__ uint32_t operator/(uint32_t n, const uint_fastdiv& div) {
  uint32_t q, r;
  div.divmod(n, q, r);
  return q;
}

__host__ __device__ __forceinline__ uint32_t operator%(uint32_t n, const uint_fastdiv& div) {
  uint32_t q, r;
  div.divmod(n, q, r);
  return r;
}

}  // namespace fa2_sm87
