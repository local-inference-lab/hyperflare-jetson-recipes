/*
 * Copyright (c) 2023 by FlashInfer team.
 * Adapted for SM87 vendored FA2 + K4V8 (Apache-2.0).
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fa2_sm87 {

// Packed 4-bit K container types (2 nibbles per byte, CUDA 12.6 compatible).
// Bit 3 = sign (1 => negative), bits [2:0] = magnitude index 0..7.
struct k4_int4_t {
  uint8_t __x;
};  // Symmetric mid-riser INT4: +-{0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5}

struct k4_e2m1_t {
  uint8_t __x;
};  // NVFP4 E2M1: +-{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

template <typename T>
struct is_4bit_type : std::false_type {};
template <>
struct is_4bit_type<k4_int4_t> : std::true_type {};
template <>
struct is_4bit_type<k4_e2m1_t> : std::true_type {};
template <typename T>
inline constexpr bool is_4bit_v = is_4bit_type<T>::value;

// Number of 4-bit elements sharing one UE4M3 scale-factor byte.
constexpr uint32_t K4_SF_VEC_SIZE = 16;

// --- PTX byte-permute helpers for pure-ALU SM87 FP8 / 4-bit decode ---

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ uint32_t nibble_sign_bytes(uint32_t packed, uint32_t sel) {
  return prmt_b32(packed << 4, packed, sel) & 0x80808080u;
}

template <typename K4T>
__device__ __forceinline__ void k4x8_to_bf16x8(uint32_t packed, uint32_t* d) {
  // 8 positive BF16 magnitudes indexed by 3-bit mag code [0..7].
  constexpr uint32_t kHi0 = std::is_same_v<K4T, k4_int4_t> ? 0x40403F3Fu : 0x3F3F3F00u;
  constexpr uint32_t kHi1 = 0x40404040u;
  constexpr uint32_t kLo0 = std::is_same_v<K4T, k4_int4_t> ? 0x6020C000u : 0xC0800000u;
  constexpr uint32_t kLo1 = std::is_same_v<K4T, k4_int4_t> ? 0xF0D0B090u : 0xC0804000u;
  const uint32_t mag = packed & 0x77777777u;
  const uint32_t mag_a = mag, mag_b = mag >> 16;
  uint32_t hi_a = __byte_perm(kHi0, kHi1, mag_a);
  uint32_t hi_b = __byte_perm(kHi0, kHi1, mag_b);
  const uint32_t lo_a = __byte_perm(kLo0, kLo1, mag_a);
  const uint32_t lo_b = __byte_perm(kLo0, kLo1, mag_b);
  hi_a |= nibble_sign_bytes(packed, 0xD9C8u);
  hi_b |= nibble_sign_bytes(packed, 0xFBEAu);
  d[0] = __byte_perm(lo_a, hi_a, 0x5140u);
  d[1] = __byte_perm(lo_a, hi_a, 0x7362u);
  d[2] = __byte_perm(lo_b, hi_b, 0x5140u);
  d[3] = __byte_perm(lo_b, hi_b, 0x7362u);
}

template <typename K4T>
__device__ __forceinline__ void k4x8_to_f16x8(uint32_t packed, uint32_t* d) {
  if constexpr (std::is_same_v<K4T, k4_e2m1_t>) {
    constexpr uint32_t kHi0 = 0x3E3C3800u;
    constexpr uint32_t kHi1 = 0x46444240u;
    const uint32_t mag = packed & 0x77777777u;
    uint32_t hi_a = __byte_perm(kHi0, kHi1, mag);
    uint32_t hi_b = __byte_perm(kHi0, kHi1, mag >> 16);
    hi_a |= nibble_sign_bytes(packed, 0xD9C8u);
    hi_b |= nibble_sign_bytes(packed, 0xFBEAu);
    d[0] = __byte_perm(hi_a, 0u, 0x1404u);
    d[1] = __byte_perm(hi_a, 0u, 0x3424u);
    d[2] = __byte_perm(hi_b, 0u, 0x1404u);
    d[3] = __byte_perm(hi_b, 0u, 0x3424u);
  } else {
    // INT4 sym16 in FP16: {0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5}
    // = {0x3800, 0x3E00, 0x4100, 0x4300, 0x4480, 0x4580, 0x4680, 0x4780}
    constexpr uint32_t kHi0 = 0x43413E38u;
    constexpr uint32_t kHi1 = 0x47464544u;
    constexpr uint32_t kLo0 = 0x00000000u;
    constexpr uint32_t kLo1 = 0x80808080u;
    const uint32_t mag = packed & 0x77777777u;
    const uint32_t mag_a = mag, mag_b = mag >> 16;
    uint32_t hi_a = __byte_perm(kHi0, kHi1, mag_a);
    uint32_t hi_b = __byte_perm(kHi0, kHi1, mag_b);
    const uint32_t lo_a = __byte_perm(kLo0, kLo1, mag_a);
    const uint32_t lo_b = __byte_perm(kLo0, kLo1, mag_b);
    hi_a |= nibble_sign_bytes(packed, 0xD9C8u);
    hi_b |= nibble_sign_bytes(packed, 0xFBEAu);
    d[0] = __byte_perm(lo_a, hi_a, 0x5140u);
    d[1] = __byte_perm(lo_a, hi_a, 0x7362u);
    d[2] = __byte_perm(lo_b, hi_b, 0x5140u);
    d[3] = __byte_perm(lo_b, hi_b, 0x7362u);
  }
}

template <typename DType16, typename K4T>
__device__ __forceinline__ void k4x8_to_16bx8(uint32_t packed, uint32_t* d) {
  if constexpr (std::is_same_v<DType16, half>) {
    k4x8_to_f16x8<K4T>(packed, d);
  } else {
    k4x8_to_bf16x8<K4T>(packed, d);
  }
}

// Branch-free SM87 FP8 E4M3 -> BF16/FP16 software dequant (4 elements per call).
template <typename fp16_dtype>
__device__ __forceinline__ void fast_dequant_e4m3_to_16bx4(const uint32_t* input, uint2* output) {
  uint32_t q = *input;
  constexpr int FP8_EXPONENT = 4;
  constexpr int FP8_MANTISSA = 3;
  constexpr int FP16_EXPONENT = std::is_same_v<fp16_dtype, half> ? 5 : 8;
  constexpr int RIGHT_SHIFT = FP16_EXPONENT - FP8_EXPONENT;
  constexpr int MASK1 = 0x80000000;
  constexpr int MASK2 = MASK1 >> (FP8_EXPONENT + FP8_MANTISSA);
  constexpr int MASK3 = MASK2 & 0x7fffffff;
  constexpr int MASK = MASK3 | (MASK3 >> 16);
  q = __byte_perm(q, q, 0x1302);
  uint32_t Out1 = (q & 0x80008000u) | ((q & MASK) >> RIGHT_SHIFT);
  uint32_t Out2 = ((q << 8) & 0x80008000u) | (((q << 8) & MASK) >> RIGHT_SHIFT);
  constexpr int BIAS_OFFSET = (1 << (FP16_EXPONENT - 1)) - (1 << (FP8_EXPONENT - 1));
  if constexpr (std::is_same_v<fp16_dtype, half>) {
    const half2 bias_reg = __float2half2_rn(float(1 << BIAS_OFFSET));
    *reinterpret_cast<half2*>(&output->x) = __hmul2(*reinterpret_cast<const half2*>(&Out1), bias_reg);
    *reinterpret_cast<half2*>(&output->y) = __hmul2(*reinterpret_cast<const half2*>(&Out2), bias_reg);
  } else {
    constexpr uint32_t BIAS = (BIAS_OFFSET + 127) << 23;
    const __nv_bfloat162 bias_reg = __float2bfloat162_rn(*reinterpret_cast<const float*>(&BIAS));
    *reinterpret_cast<__nv_bfloat162*>(&output->x) =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&Out1), bias_reg);
    *reinterpret_cast<__nv_bfloat162*>(&output->y) =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&Out2), bias_reg);
  }
}

template <typename DTypeQ>
__device__ __forceinline__ void sf4_to_packed2x2(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
                                                 uint2* out) {
  uint32_t packed = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
  fast_dequant_e4m3_to_16bx4<DTypeQ>(&packed, out);
}

// --- vec_cast specializations ---

template <typename dst_t, typename src_t>
struct vec_cast {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(dst_t* dst, const src_t* src) {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      dst[i] = static_cast<dst_t>(src[i]);
    }
  }
};

template <>
struct vec_cast<float, nv_bfloat16> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(float* dst, const nv_bfloat16* src) {
    if constexpr (vec_size == 1) {
      dst[0] = __bfloat162float(src[0]);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 2; ++i) {
        reinterpret_cast<float2*>(dst)[i] =
            __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src)[i]);
      }
    }
  }
};

template <>
struct vec_cast<nv_bfloat16, float> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(nv_bfloat16* dst, const float* src) {
    if constexpr (vec_size == 1) {
      dst[0] = __float2bfloat16(src[0]);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 2; ++i) {
        reinterpret_cast<__nv_bfloat162*>(dst)[i] =
            __float22bfloat162_rn(reinterpret_cast<const float2*>(src)[i]);
      }
    }
  }
};

template <>
struct vec_cast<float, half> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(float* dst, const half* src) {
    if constexpr (vec_size == 1) {
      dst[0] = __half2float(src[0]);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 2; ++i) {
        reinterpret_cast<float2*>(dst)[i] = __half22float2(reinterpret_cast<const half2*>(src)[i]);
      }
    }
  }
};

template <>
struct vec_cast<half, float> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(half* dst, const float* src) {
    if constexpr (vec_size == 1) {
      dst[0] = __float2half(src[0]);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 2; ++i) {
        reinterpret_cast<half2*>(dst)[i] =
            __float22half2_rn(reinterpret_cast<const float2*>(src)[i]);
      }
    }
  }
};

template <>
struct vec_cast<nv_bfloat16, __nv_fp8_e4m3> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(nv_bfloat16* dst, const __nv_fp8_e4m3* src) {
    static_assert(vec_size % 4 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      fast_dequant_e4m3_to_16bx4<nv_bfloat16>(
          reinterpret_cast<const uint32_t*>(src) + i, reinterpret_cast<uint2*>(dst) + i);
    }
  }
};

template <>
struct vec_cast<half, __nv_fp8_e4m3> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(half* dst, const __nv_fp8_e4m3* src) {
    static_assert(vec_size % 4 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      fast_dequant_e4m3_to_16bx4<half>(
          reinterpret_cast<const uint32_t*>(src) + i, reinterpret_cast<uint2*>(dst) + i);
    }
  }
};

// In-loop 4-bit fragment cast: valid packed bytes sit at even byte positions (stride 2)
// after frag_layout_swizzle_16b_to_4b.
template <typename DType16, typename K4T>
__device__ __forceinline__ void cast_k4_stride2_x8(DType16* dst, const K4T* src) {
  const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
  k4x8_to_16bx8<DType16, K4T>(__byte_perm(s[0], s[1], 0x6420u), reinterpret_cast<uint32_t*>(dst));
}

template <>
struct vec_cast<nv_bfloat16, k4_int4_t> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(nv_bfloat16* dst, const k4_int4_t* src) {
    static_assert(vec_size % 8 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      cast_k4_stride2_x8(dst + i * 8, src + i * 8);
    }
  }
};

template <>
struct vec_cast<nv_bfloat16, k4_e2m1_t> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(nv_bfloat16* dst, const k4_e2m1_t* src) {
    static_assert(vec_size % 8 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      cast_k4_stride2_x8(dst + i * 8, src + i * 8);
    }
  }
};

template <>
struct vec_cast<half, k4_int4_t> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(half* dst, const k4_int4_t* src) {
    static_assert(vec_size % 8 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      cast_k4_stride2_x8(dst + i * 8, src + i * 8);
    }
  }
};

template <>
struct vec_cast<half, k4_e2m1_t> {
  template <size_t vec_size>
  __device__ __forceinline__ static void cast(half* dst, const k4_e2m1_t* src) {
    static_assert(vec_size % 8 == 0);
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      cast_k4_stride2_x8(dst + i * 8, src + i * 8);
    }
  }
};

// --- Minimal aligned vec_t<T, N> for float, nv_bfloat16, half ---

template <typename T, size_t vec_size>
struct alignas(sizeof(T) * vec_size > 16 ? 16 : sizeof(T) * vec_size) vec_t {
  T data[vec_size];

  __device__ __forceinline__ T& operator[](size_t i) { return data[i]; }
  __device__ __forceinline__ const T& operator[](size_t i) const { return data[i]; }
  __device__ __forceinline__ T* ptr() { return data; }
  __device__ __forceinline__ const T* ptr() const { return data; }

  __device__ __forceinline__ void fill(T val) {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) data[i] = val;
  }

  __device__ __forceinline__ void load(const T* src) {
    constexpr size_t bytes = sizeof(T) * vec_size;
    if constexpr (bytes == 32) {
      reinterpret_cast<uint4*>(data)[0] = reinterpret_cast<const uint4*>(src)[0];
      reinterpret_cast<uint4*>(data)[1] = reinterpret_cast<const uint4*>(src)[1];
    } else if constexpr (bytes == 16) {
      *reinterpret_cast<uint4*>(data) = *reinterpret_cast<const uint4*>(src);
    } else if constexpr (bytes == 8) {
      *reinterpret_cast<uint2*>(data) = *reinterpret_cast<const uint2*>(src);
    } else if constexpr (bytes == 4) {
      *reinterpret_cast<uint32_t*>(data) = *reinterpret_cast<const uint32_t*>(src);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size; ++i) data[i] = src[i];
    }
  }

  __device__ __forceinline__ void store(T* dst) const {
    constexpr size_t bytes = sizeof(T) * vec_size;
    if constexpr (bytes == 32) {
      reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(data)[0];
      reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(data)[1];
    } else if constexpr (bytes == 16) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(data);
    } else if constexpr (bytes == 8) {
      *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(data);
    } else if constexpr (bytes == 4) {
      *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(data);
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size; ++i) dst[i] = data[i];
    }
  }

  template <typename SrcT>
  __device__ __forceinline__ void cast_load(const SrcT* src) {
    if constexpr (std::is_same_v<SrcT, T>) {
      load(src);
    } else {
      vec_t<SrcT, vec_size> tmp;
      tmp.load(src);
      vec_cast<T, SrcT>::template cast<vec_size>(data, tmp.data);
    }
  }

  template <typename DstT>
  __device__ __forceinline__ void cast_store(DstT* dst) const {
    if constexpr (std::is_same_v<DstT, T>) {
      store(dst);
    } else {
      vec_t<DstT, vec_size> tmp;
      vec_cast<DstT, T>::template cast<vec_size>(tmp.data, data);
      tmp.store(dst);
    }
  }

  __device__ __forceinline__ static void memcpy(T* dst, const T* src) {
    vec_t<T, vec_size> tmp;
    tmp.load(src);
    tmp.store(dst);
  }
};

}  // namespace fa2_sm87
