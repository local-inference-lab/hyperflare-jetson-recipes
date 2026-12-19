/*
 * Copyright (c) 2023 by FlashInfer team.
 * Adapted for SM87 vendored FA2 with split (DTypeK, DTypeV) for K4V8 (Apache-2.0).
 */
#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "cascade.cuh"
#include "cp_async.cuh"
#include "fastdiv.cuh"
#include "frag_layout_swizzle.cuh"
#include "math.cuh"
#include "mma.cuh"
#include "page.cuh"
#include "permuted_smem.cuh"
#include "vec_dtypes.cuh"

namespace fa2_sm87 {

namespace cg = cooperative_groups;
using cp_async::SharedMemFillMode;
using mma::MMAMode;

constexpr uint32_t WARP_SIZE = 32;

constexpr uint32_t get_num_warps_q(uint32_t cta_tile_q) { return (cta_tile_q > 16) ? 4u : 1u; }
constexpr uint32_t get_num_warps_kv(uint32_t cta_tile_q) { return 4u / get_num_warps_q(cta_tile_q); }
constexpr uint32_t get_num_mma_q(uint32_t cta_tile_q) { return (cta_tile_q > 64) ? 2u : 1u; }

template <typename DTypeK, typename DTypeV, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM>
constexpr bool use_kv_repack() {
  return (sizeof(DTypeK) == 1 || sizeof(DTypeV) == 1) && (HEAD_DIM != 64) && (HEAD_DIM <= 256) &&
         (CTA_TILE_Q > 16);
}

// Empty-base scale-factor SMEM staging: K-only for K4V8 (0 bytes for V8 / FP8 / BF16).
template <uint32_t CTA_TILE_KV, uint32_t HEAD_DIM, bool HAS_K_SF>
struct KScaleFactorSmem {};
template <uint32_t CTA_TILE_KV, uint32_t HEAD_DIM>
struct KScaleFactorSmem<CTA_TILE_KV, HEAD_DIM, true> {
  alignas(16) uint8_t k_sf_smem[CTA_TILE_KV * HEAD_DIM / K4_SF_VEC_SIZE];
};

template <typename DTypeQ, uint32_t CTA_TILE_KV, uint32_t HEAD_DIM, bool USE_REPACK>
struct KVRepackSmem {};
template <typename DTypeQ, uint32_t CTA_TILE_KV, uint32_t HEAD_DIM>
struct KVRepackSmem<DTypeQ, CTA_TILE_KV, HEAD_DIM, true> {
  alignas(16) DTypeQ kv_smem_repack[CTA_TILE_KV * HEAD_DIM];
};

template <uint32_t NUM_WARPS_KV, uint32_t CTA_TILE_Q, uint32_t CTA_TILE_KV, uint32_t HEAD_DIM,
          typename DTypeQ, typename DTypeK, typename DTypeV, typename DTypeO>
struct SharedStorageQKVO
    : KScaleFactorSmem<CTA_TILE_KV, HEAD_DIM, is_4bit_v<DTypeK>>,
      KVRepackSmem<DTypeQ, CTA_TILE_KV, HEAD_DIM,
                   use_kv_repack<DTypeK, DTypeV, CTA_TILE_Q, HEAD_DIM>()> {
  static constexpr bool HAS_K_SF = is_4bit_v<DTypeK>;
  static constexpr bool USE_KV_REPACK = use_kv_repack<DTypeK, DTypeV, CTA_TILE_Q, HEAD_DIM>();

  union {
    struct {
      alignas(16) DTypeQ q_smem[CTA_TILE_Q * HEAD_DIM];
      alignas(16) DTypeK k_smem[CTA_TILE_KV * HEAD_DIM];
      alignas(16) DTypeV v_smem[CTA_TILE_KV * HEAD_DIM];
    };
    struct {
      alignas(16)
          std::conditional_t<NUM_WARPS_KV == 1, float[1], float[NUM_WARPS_KV * CTA_TILE_Q * HEAD_DIM]>
              cta_sync_o_smem;
      alignas(16)
          std::conditional_t<NUM_WARPS_KV == 1, float2[1], float2[NUM_WARPS_KV * CTA_TILE_Q]>
              cta_sync_md_smem;
    };
    alignas(16) DTypeO smem_o[CTA_TILE_Q * HEAD_DIM];
  };

  __device__ __forceinline__ uint8_t* k_sf_smem_ptr(uint32_t offset = 0) {
    if constexpr (HAS_K_SF) {
      return static_cast<KScaleFactorSmem<CTA_TILE_KV, HEAD_DIM, true>*>(this)->k_sf_smem + offset;
    } else {
      return nullptr;
    }
  }

  __device__ __forceinline__ DTypeQ* kv_smem_repack_ptr() {
    if constexpr (USE_KV_REPACK) {
      return static_cast<KVRepackSmem<DTypeQ, CTA_TILE_KV, HEAD_DIM, true>*>(this)->kv_smem_repack;
    } else {
      return nullptr;
    }
  }
};

template <MaskMode MASK_MODE_, bool USE_SLIDING_WINDOW_, uint32_t CTA_TILE_Q_, uint32_t NUM_MMA_Q_,
          uint32_t NUM_MMA_KV_, uint32_t NUM_MMA_D_, uint32_t NUM_WARPS_Q_, uint32_t NUM_WARPS_KV_,
          typename DTypeQ_, typename DTypeK_, typename DTypeV_, typename DTypeO_, typename IdType_>
struct KernelTraits {
  static constexpr MaskMode MASK_MODE = MASK_MODE_;
  static constexpr bool USE_SLIDING_WINDOW = USE_SLIDING_WINDOW_;
  static constexpr uint32_t CTA_TILE_Q = CTA_TILE_Q_;
  static constexpr uint32_t NUM_MMA_Q = NUM_MMA_Q_;
  static constexpr uint32_t NUM_MMA_KV = NUM_MMA_KV_;
  static constexpr uint32_t NUM_MMA_D = NUM_MMA_D_;
  static constexpr uint32_t NUM_WARPS_Q = NUM_WARPS_Q_;
  static constexpr uint32_t NUM_WARPS_KV = NUM_WARPS_KV_;
  static constexpr uint32_t NUM_WARPS = NUM_WARPS_Q * NUM_WARPS_KV;
  static constexpr uint32_t NUM_THREADS = NUM_WARPS * WARP_SIZE;
  static constexpr uint32_t HEAD_DIM = NUM_MMA_D * 16;
  static constexpr uint32_t CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16;

  using DTypeQ = DTypeQ_;
  using DTypeK = DTypeK_;
  using DTypeV = DTypeV_;
  using DTypeO = DTypeO_;
  using IdType = IdType_;

  static_assert(sizeof(DTypeK) == sizeof(DTypeV),
                "DTypeK and DTypeV must have equal SMEM container byte width (both 1B or both 2B)");

  static constexpr uint32_t UPCAST_STRIDE_Q = HEAD_DIM / upcast_size<DTypeQ>();
  static constexpr uint32_t UPCAST_STRIDE_K = HEAD_DIM / upcast_size<DTypeK>();
  static constexpr uint32_t UPCAST_STRIDE_V = HEAD_DIM / upcast_size<DTypeV>();
  static constexpr uint32_t UPCAST_STRIDE_O = HEAD_DIM / upcast_size<DTypeO>();
  static constexpr uint32_t REPACK_STRIDE = HEAD_DIM / upcast_size<DTypeQ>();

  static constexpr SwizzleMode SWIZZLE_MODE_Q = SwizzleMode::k128B;
  static constexpr SwizzleMode SWIZZLE_MODE_KV =
      (sizeof(DTypeK) == 1 && HEAD_DIM == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  static constexpr uint32_t KV_THR_LAYOUT_ROW = SWIZZLE_MODE_KV == SwizzleMode::k128B ? 4u : 8u;
  static constexpr uint32_t KV_THR_LAYOUT_COL = SWIZZLE_MODE_KV == SwizzleMode::k128B ? 8u : 4u;

  static constexpr bool USE_KV_REPACK = use_kv_repack<DTypeK, DTypeV, CTA_TILE_Q, HEAD_DIM>();

  using SharedStorage =
      SharedStorageQKVO<NUM_WARPS_KV, CTA_TILE_Q, CTA_TILE_KV, HEAD_DIM, DTypeQ, DTypeK, DTypeV,
                        DTypeO>;

  static constexpr bool IsInvalid() {
    return (NUM_MMA_D < 4) || (NUM_MMA_D == 4 && NUM_MMA_KV % 2 == 1) ||
           (NUM_MMA_Q * (8 * NUM_MMA_D + 8 * NUM_MMA_KV) >= 256) ||
           (sizeof(DTypeK) == 1 && (NUM_MMA_KV * 2) % NUM_WARPS_Q != 0) ||
           (sizeof(SharedStorage) > 166912u);
  }
};

template <typename DTypeQ_, typename DTypeK_, typename DTypeV_, typename DTypeO_,
          typename IdType_ = int32_t>
struct BatchPrefillPagedParams {
  using DTypeQ = DTypeQ_;
  using DTypeK = DTypeK_;
  using DTypeV = DTypeV_;
  using DTypeO = DTypeO_;
  using IdType = IdType_;

  DTypeQ* q;
  paged_kv_t<DTypeK, DTypeV, IdType> paged_kv;
  uint8_t* maybe_k_cache_sf;
  size_t k_sf_stride_page;
  size_t k_sf_stride_n;
  size_t k_sf_stride_h;
  IdType* q_indptr;
  DTypeO* o;
  float* lse;
  uint_fastdiv group_size;
  uint32_t num_qo_heads;
  size_t q_stride_n;
  size_t q_stride_h;
  int32_t window_left;
  float sm_scale;

  IdType* request_indices;
  IdType* qo_tile_indices;
  IdType* kv_tile_indices;
  IdType* merge_indptr;
  IdType* o_indptr;
  bool* block_valid_mask;
  IdType* kv_chunk_size_ptr;
  uint32_t max_total_num_rows;
  uint32_t* total_num_rows;
  uint32_t padded_batch_size;
  bool partition_kv;

  __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const {
    return q_indptr[batch_idx + 1] - q_indptr[batch_idx];
  }

  __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
    return paged_kv.get_length(batch_idx);
  }
};

template <typename DTypeQ_, typename DTypeKV_, typename DTypeO_, typename IdType_ = int32_t>
struct BatchPrefillRaggedParams {
  using DTypeQ = DTypeQ_;
  using DTypeK = DTypeKV_;
  using DTypeV = DTypeKV_;
  using DTypeO = DTypeO_;
  using IdType = IdType_;

  DTypeQ* q;
  DTypeKV_* k;
  DTypeKV_* v;
  IdType* q_indptr;
  IdType* kv_indptr;
  DTypeO* o;
  float* lse;
  uint_fastdiv group_size;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  size_t q_stride_n;
  size_t q_stride_h;
  size_t k_stride_n;
  size_t k_stride_h;
  size_t v_stride_n;
  size_t v_stride_h;
  int32_t window_left;
  float sm_scale;

  IdType* request_indices;
  IdType* qo_tile_indices;
  IdType* kv_tile_indices;
  IdType* merge_indptr;
  IdType* o_indptr;
  bool* block_valid_mask;
  IdType* kv_chunk_size_ptr;
  uint32_t max_total_num_rows;
  uint32_t* total_num_rows;
  uint32_t padded_batch_size;
  bool partition_kv;

  __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const {
    return q_indptr[batch_idx + 1] - q_indptr[batch_idx];
  }

  __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
    return kv_indptr[batch_idx + 1] - kv_indptr[batch_idx];
  }
};

namespace detail {

template <typename KTraits>
__device__ __forceinline__ uint32_t get_warp_idx_q(uint32_t tid_y = threadIdx.y) {
  if constexpr (KTraits::NUM_WARPS_Q == 1) return 0u;
  return tid_y;
}

template <typename KTraits>
__device__ __forceinline__ uint32_t get_warp_idx_kv(uint32_t tid_z = threadIdx.z) {
  if constexpr (KTraits::NUM_WARPS_KV == 1) return 0u;
  return tid_z;
}

template <typename KTraits>
__device__ __forceinline__ uint32_t get_warp_idx(uint32_t tid_y = threadIdx.y,
                                                 uint32_t tid_z = threadIdx.z) {
  return get_warp_idx_kv<KTraits>(tid_z) * KTraits::NUM_WARPS_Q + get_warp_idx_q<KTraits>(tid_y);
}

template <typename KTraits>
__device__ __forceinline__ void init_states(float (*o_frag)[KTraits::NUM_MMA_D][8],
                                            float (*m)[2], float (*d)[2]) {
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
#pragma unroll
      for (uint32_t reg_id = 0; reg_id < 8; ++reg_id) {
        o_frag[mma_q][mma_d][reg_id] = 0.f;
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      m[mma_q][j] = -math::inf;
      d[mma_q][j] = 1.f;
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void load_q_global_smem(
    uint32_t packed_offset, uint32_t qo_upper_bound, typename KTraits::DTypeQ* q_ptr_base,
    size_t q_stride_n, size_t q_stride_h, const uint_fastdiv& group_size,
    smem_t<KTraits::SWIZZLE_MODE_Q>* q_smem) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warp_idx_x = get_warp_idx_q<KTraits>(threadIdx.y);

  if (get_warp_idx_kv<KTraits>(threadIdx.z) == 0) {
    uint32_t q_smem_offset_w = q_smem->template get_permuted_offset<UPCAST_STRIDE_Q>(
        warp_idx_x * KTraits::NUM_MMA_Q * 16 + lane_idx / 8, lane_idx % 8);
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        uint32_t q_idx, r;
        group_size.divmod(packed_offset + lane_idx / 8 + mma_q * 16 + j * 4, q_idx, r);
        DTypeQ* q_ptr =
            q_ptr_base + q_idx * q_stride_n + r * q_stride_h + (lane_idx % 8) * upcast_size<DTypeQ>();
#pragma unroll
        for (uint32_t mma_do = 0; mma_do < UPCAST_STRIDE_Q / 8; ++mma_do) {
          q_smem->template load_128b_async<SharedMemFillMode::kNoFill>(q_smem_offset_w, q_ptr,
                                                                       q_idx < qo_upper_bound);
          q_smem_offset_w = q_smem->template advance_offset_by_column<8>(q_smem_offset_w, mma_do);
          q_ptr += 8 * upcast_size<DTypeQ>();
        }
        q_smem_offset_w =
            q_smem->template advance_offset_by_row<4, UPCAST_STRIDE_Q>(q_smem_offset_w) -
            UPCAST_STRIDE_Q;
      }
    }
  }
}

template <bool produce_v, typename KTraits, typename SmemStorage>
__device__ __forceinline__ void page_produce_kv(
    SmemStorage* smem_storage, uint32_t* smem_offset,
    std::conditional_t<produce_v, typename KTraits::DTypeV, typename KTraits::DTypeK>* kv_ptr,
    uint32_t kv_idx_base, const size_t* thr_local_kv_offset, uint32_t kv_len, uint32_t warp_idx,
    uint32_t lane_idx) {
  using DType = std::conditional_t<produce_v, typename KTraits::DTypeV, typename KTraits::DTypeK>;
  smem_t<KTraits::SWIZZLE_MODE_KV> smem(
      produce_v ? reinterpret_cast<void*>(smem_storage->v_smem)
                : reinterpret_cast<void*>(smem_storage->k_smem));
  constexpr SharedMemFillMode fill_mode =
      produce_v ? SharedMemFillMode::kFillZero : SharedMemFillMode::kNoFill;
  constexpr uint32_t NUM_WARPS = KTraits::NUM_WARPS;
  constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D;
  constexpr uint32_t UPCAST_STRIDE =
      produce_v ? KTraits::UPCAST_STRIDE_V : KTraits::UPCAST_STRIDE_K;
  constexpr bool IS_4BIT = is_4bit_v<DType>;

  if constexpr (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B) {
    uint32_t kv_idx = kv_idx_base + warp_idx * 4 + lane_idx / 8;
    static_assert((NUM_MMA_KV * 4) % NUM_WARPS_Q == 0);
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 4 / NUM_WARPS_Q; ++i) {
      DType* gptr = kv_ptr + thr_local_kv_offset[i];
#pragma unroll
      for (uint32_t j = 0; j < NUM_MMA_D / (8 / sizeof(DType)); ++j) {
        if constexpr (IS_4BIT) {
          smem.template load_64b_async<fill_mode>(*smem_offset, gptr, kv_idx < kv_len);
        } else {
          smem.template load_128b_async<fill_mode>(*smem_offset, gptr, kv_idx < kv_len);
        }
        *smem_offset = smem.template advance_offset_by_column<8>(*smem_offset, j);
        gptr += (IS_4BIT ? 4u : 8u) * upcast_size<DType>();
      }
      kv_idx += NUM_WARPS * 4;
      *smem_offset =
          smem.template advance_offset_by_row<NUM_WARPS * 4, UPCAST_STRIDE>(*smem_offset) -
          sizeof(DType) * NUM_MMA_D;
    }
    *smem_offset -= KTraits::CTA_TILE_KV * UPCAST_STRIDE;
  } else {
    uint32_t kv_idx = kv_idx_base + warp_idx * 8 + lane_idx / 4;
    static_assert((NUM_MMA_KV * 2) % NUM_WARPS_Q == 0);
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 2 / NUM_WARPS_Q; ++i) {
      DType* gptr = kv_ptr + thr_local_kv_offset[i];
      if constexpr (IS_4BIT) {
        smem.template load_64b_async<fill_mode>(*smem_offset, gptr, kv_idx < kv_len);
      } else {
        smem.template load_128b_async<fill_mode>(*smem_offset, gptr, kv_idx < kv_len);
      }
      kv_idx += NUM_WARPS * 8;
      *smem_offset =
          smem.template advance_offset_by_row<NUM_WARPS * 8, UPCAST_STRIDE>(*smem_offset);
    }
    *smem_offset -= KTraits::CTA_TILE_KV * UPCAST_STRIDE;
  }
}

template <typename KTraits, typename SmemStorage, typename IdType>
__device__ __forceinline__ void page_produce_k_sf(
    SmemStorage* smem_storage, const uint8_t* sf_ptr, uint32_t packed_page_iter_base,
    uint32_t packed_kv_bound, uint32_t kv_head_idx, size_t sf_stride_page, size_t sf_stride_h,
    size_t sf_stride_n, const uint_fastdiv& page_size, const IdType* indices, uint32_t kv_idx_base,
    uint32_t kv_len, uint32_t warp_idx, uint32_t lane_idx) {
  if constexpr (is_4bit_v<typename KTraits::DTypeK>) {
    constexpr uint32_t SF_COLS = KTraits::HEAD_DIM / K4_SF_VEC_SIZE;
    constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
    constexpr uint32_t SF_TOTAL_BYTES = CTA_TILE_KV * SF_COLS;
    constexpr uint32_t THREADS_PER_CTA = KTraits::NUM_THREADS;
    constexpr uint32_t NUM_SF_ITERS = (SF_TOTAL_BYTES / 4 + THREADS_PER_CTA - 1) / THREADS_PER_CTA;
    static_assert(SF_TOTAL_BYTES % 4 == 0);

    uint8_t* sf_smem = smem_storage->k_sf_smem_ptr();
    const uint32_t thread_id = warp_idx * 32 + lane_idx;
#pragma unroll
    for (uint32_t k = 0; k < NUM_SF_ITERS; ++k) {
      const uint32_t flat_byte = (thread_id + k * THREADS_PER_CTA) * 4;
      if (SF_TOTAL_BYTES % (THREADS_PER_CTA * 4) != 0 && flat_byte >= SF_TOTAL_BYTES) break;
      const uint32_t sf_smem_row = flat_byte / SF_COLS;
      const uint32_t sf_smem_col = flat_byte % SF_COLS;
      const bool in_bounds = (flat_byte < SF_TOTAL_BYTES) && (kv_idx_base + sf_smem_row < kv_len);

      uint32_t page_iter, entry_idx;
      const uint32_t packed_block_iter = packed_page_iter_base + sf_smem_row;
      page_size.divmod(packed_block_iter, page_iter, entry_idx);
      const size_t page_idx =
          static_cast<size_t>(packed_block_iter < packed_kv_bound ? __ldg(indices + page_iter) : 0);
      const size_t sf_gmem_offset =
          page_idx * sf_stride_page + entry_idx * sf_stride_n + kv_head_idx * sf_stride_h + sf_smem_col;
      cp_async::pred_load_32b<SharedMemFillMode::kNoFill>(
          reinterpret_cast<uint32_t*>(sf_smem + flat_byte),
          reinterpret_cast<const uint32_t*>(sf_ptr + sf_gmem_offset), in_bounds);
    }
  }
}

template <bool produce_v, SharedMemFillMode fill_mode, typename KTraits>
__device__ __forceinline__ void produce_kv_ragged(
    smem_t<KTraits::SWIZZLE_MODE_KV> smem, uint32_t* smem_offset,
    std::conditional_t<produce_v, typename KTraits::DTypeV, typename KTraits::DTypeK>** gptr,
    size_t stride_n, uint32_t kv_idx_base, uint32_t kv_len) {
  using DType = std::conditional_t<produce_v, typename KTraits::DTypeV, typename KTraits::DTypeK>;
  static_assert(!is_4bit_v<DType>, "Ragged path is BF16/FP8 only");
  constexpr uint32_t NUM_WARPS = KTraits::NUM_WARPS;
  constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t UPCAST_STRIDE =
      produce_v ? KTraits::UPCAST_STRIDE_V : KTraits::UPCAST_STRIDE_K;
  const uint32_t warp_idx = get_warp_idx<KTraits>();
  const uint32_t lane_idx = threadIdx.x;

  if constexpr (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B) {
    uint32_t kv_idx = kv_idx_base + warp_idx * 4 + lane_idx / 8;
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 4 / NUM_WARPS_Q; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < NUM_MMA_D / (8 / sizeof(DType)); ++j) {
        smem.template load_128b_async<fill_mode>(*smem_offset, *gptr, kv_idx < kv_len);
        *smem_offset = smem.template advance_offset_by_column<8>(*smem_offset, j);
        *gptr += 8 * upcast_size<DType>();
      }
      kv_idx += NUM_WARPS * 4;
      *smem_offset =
          smem.template advance_offset_by_row<NUM_WARPS * 4, UPCAST_STRIDE>(*smem_offset) -
          sizeof(DType) * NUM_MMA_D;
      *gptr += NUM_WARPS * 4 * stride_n - 8 * upcast_size<DType>() * (NUM_MMA_D / (8 / sizeof(DType)));
    }
    *smem_offset -= KTraits::CTA_TILE_KV * UPCAST_STRIDE;
  } else {
    uint32_t kv_idx = kv_idx_base + warp_idx * 8 + lane_idx / 4;
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 2 / NUM_WARPS_Q; ++i) {
      smem.template load_128b_async<fill_mode>(*smem_offset, *gptr, kv_idx < kv_len);
      *smem_offset =
          smem.template advance_offset_by_row<NUM_WARPS * 8, UPCAST_STRIDE>(*smem_offset);
      kv_idx += NUM_WARPS * 8;
      *gptr += NUM_WARPS * 8 * stride_n;
    }
    *smem_offset -= KTraits::CTA_TILE_KV * UPCAST_STRIDE;
  }
}

// Tile repack for 1-byte FP8 -> BF16/FP16 staging (used when CTA_TILE_Q > 16).
template <typename KTraits, typename DTypeSrc>
__device__ __forceinline__ void repack_fp8_tile_to_16b(DTypeSrc* smem_fp8,
                                                       typename KTraits::DTypeQ* smem_16b,
                                                       uint32_t thread_id) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr SwizzleMode SWIZZLE = KTraits::SWIZZLE_MODE_KV;
  constexpr uint32_t NUM_THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t FP8_COLS = KTraits::HEAD_DIM / upcast_size<DTypeSrc>();
  constexpr uint32_t OUT_COLS = KTraits::HEAD_DIM / upcast_size<DTypeQ>();
  constexpr uint32_t NUM_B128 = CTA_TILE_KV * FP8_COLS;

  b128_t* src = reinterpret_cast<b128_t*>(smem_fp8);
  b128_t* dst = reinterpret_cast<b128_t*>(smem_16b);
#pragma unroll
  for (uint32_t idx = thread_id; idx < NUM_B128; idx += NUM_THREADS) {
    uint32_t row = idx / FP8_COLS, col = idx % FP8_COLS;
    b128_t packed = src[get_permuted_offset<SWIZZLE, FP8_COLS>(row, col)];
    alignas(16) DTypeQ conv[16];
    vec_cast<DTypeQ, DTypeSrc>::template cast<16>(conv, reinterpret_cast<const DTypeSrc*>(&packed));
    dst[get_permuted_offset<SWIZZLE, OUT_COLS>(row, 2 * col)] = *reinterpret_cast<b128_t*>(&conv[0]);
    dst[get_permuted_offset<SWIZZLE, OUT_COLS>(row, 2 * col + 1)] =
        *reinterpret_cast<b128_t*>(&conv[8]);
  }
}

// Tile repack for 4-bit group-16 K -> BF16/FP16 staging (used when CTA_TILE_Q > 16).
template <typename KTraits, typename K4T>
__device__ __forceinline__ void repack_k4_tile_to_16b(K4T* smem_k4, const uint8_t* sf_smem,
                                                      typename KTraits::DTypeQ* smem_16b,
                                                      uint32_t thread_id) {
  using DTypeQ = typename KTraits::DTypeQ;
  using packed2 = std::conditional_t<std::is_same_v<DTypeQ, half>, half2, __nv_bfloat162>;
  constexpr SwizzleMode SWIZZLE = KTraits::SWIZZLE_MODE_KV;
  constexpr uint32_t NUM_THREADS = KTraits::NUM_THREADS;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t K4_COLS = KTraits::HEAD_DIM / upcast_size<K4T>();
  constexpr uint32_t OUT_COLS = KTraits::HEAD_DIM / upcast_size<DTypeQ>();
  constexpr uint32_t SF_COLS = KTraits::HEAD_DIM / K4_SF_VEC_SIZE;
  constexpr uint32_t NUM_B128 = CTA_TILE_KV * K4_COLS;
  static_assert(K4_COLS == SF_COLS);

  b128_t* src = reinterpret_cast<b128_t*>(smem_k4);
  b128_t* dst = reinterpret_cast<b128_t*>(smem_16b);
#pragma unroll
  for (uint32_t idx = thread_id; idx < NUM_B128; idx += NUM_THREADS) {
    const uint32_t row = idx / K4_COLS, col = idx % K4_COLS;
    b128_t packed = src[get_permuted_offset<SWIZZLE, K4_COLS>(row, col)];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&packed);
    alignas(16) DTypeQ conv[16];
    uint32_t* c = reinterpret_cast<uint32_t*>(conv);
    k4x8_to_16bx8<DTypeQ, K4T>(w[0], c);
    k4x8_to_16bx8<DTypeQ, K4T>(w[1], c + 4);
    uint2 sf_pair;
    const uint8_t sf = sf_smem[row * SF_COLS + col];
    sf4_to_packed2x2<DTypeQ>(sf, sf, sf, sf, &sf_pair);
    const packed2 scale = *reinterpret_cast<const packed2*>(&sf_pair.x);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      *reinterpret_cast<packed2*>(&c[j]) = __hmul2(*reinterpret_cast<packed2*>(&c[j]), scale);
    }
    dst[get_permuted_offset<SWIZZLE, OUT_COLS>(row, 2 * col)] = *reinterpret_cast<b128_t*>(&conv[0]);
    dst[get_permuted_offset<SWIZZLE, OUT_COLS>(row, 2 * col + 1)] =
        *reinterpret_cast<b128_t*>(&conv[8]);
  }
}

template <typename KTraits, typename DTypeSrc>
__device__ __forceinline__ void repack_tile_to_16b(DTypeSrc* smem_src, const uint8_t* sf_smem,
                                                   typename KTraits::DTypeQ* smem_16b,
                                                   uint32_t thread_id) {
  if constexpr (is_4bit_v<DTypeSrc>) {
    repack_k4_tile_to_16b<KTraits, DTypeSrc>(smem_src, sf_smem, smem_16b, thread_id);
  } else {
    repack_fp8_tile_to_16b<KTraits, DTypeSrc>(smem_src, smem_16b, thread_id);
  }
}

template <typename KTraits, bool REPACK_16B = false>
__device__ __forceinline__ void compute_qk(
    smem_t<KTraits::SWIZZLE_MODE_Q>* q_smem, uint32_t* q_smem_offset_r,
    smem_t<KTraits::SWIZZLE_MODE_KV>* k_smem, uint32_t* k_smem_offset_r, const uint8_t* k_sf_smem,
    uint32_t lane_idx, float (*s_frag)[KTraits::NUM_MMA_KV][8]) {
  using DTypeQ = typename KTraits::DTypeQ;
  using DTypeK = typename KTraits::DTypeK;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  constexpr uint32_t KV_STRIDE = REPACK_16B ? KTraits::REPACK_STRIDE : KTraits::UPCAST_STRIDE_K;
  constexpr uint32_t KV_ESIZE = REPACK_16B ? sizeof(DTypeQ) : sizeof(DTypeK);
  uint32_t a_frag[KTraits::NUM_MMA_Q][4], b_frag[4];

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
      q_smem->ldmatrix_m8n8x4(*q_smem_offset_r, a_frag[mma_q]);
      *q_smem_offset_r =
          q_smem->template advance_offset_by_row<16, UPCAST_STRIDE_Q>(*q_smem_offset_r);
    }
    *q_smem_offset_r = q_smem->template advance_offset_by_column<2>(*q_smem_offset_r, mma_d) -
                       KTraits::NUM_MMA_Q * 16 * UPCAST_STRIDE_Q;

#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
      if constexpr (sizeof(DTypeK) == 1 && !REPACK_16B) {
        uint32_t b_frag_quant[2];
        if (mma_d % 2 == 0) {
          k_smem->ldmatrix_m8n8x4_left_half(*k_smem_offset_r, b_frag_quant);
        } else {
          k_smem->ldmatrix_m8n8x4_right_half(*k_smem_offset_r, b_frag_quant);
        }
        if constexpr (is_4bit_v<DTypeK>) {
          b_frag_quant[0] = frag_layout_swizzle_16b_to_4b(b_frag_quant[0]);
          b_frag_quant[1] = frag_layout_swizzle_16b_to_4b(b_frag_quant[1]);
        } else {
          b_frag_quant[0] = frag_layout_swizzle_16b_to_8b(b_frag_quant[0]);
          b_frag_quant[1] = frag_layout_swizzle_16b_to_8b(b_frag_quant[1]);
        }
        vec_cast<DTypeQ, DTypeK>::template cast<8>(
            reinterpret_cast<DTypeQ*>(b_frag), reinterpret_cast<const DTypeK*>(b_frag_quant));
        if constexpr (is_4bit_v<DTypeK>) {
          using packed2 = std::conditional_t<std::is_same_v<DTypeQ, half>, half2, __nv_bfloat162>;
          constexpr uint32_t SF_COLS_K = KTraits::NUM_MMA_D;
          const uint32_t sf_base = (mma_kv * 16 + lane_idx / 4) * SF_COLS_K + mma_d;
          const uint8_t sf_a = k_sf_smem[sf_base];
          const uint8_t sf_b = k_sf_smem[sf_base + 8 * SF_COLS_K];
          uint2 sf_pair;
          sf4_to_packed2x2<DTypeQ>(sf_a, sf_a, sf_b, sf_b, &sf_pair);
          const packed2 scale_a = *reinterpret_cast<const packed2*>(&sf_pair.x);
          const packed2 scale_b = *reinterpret_cast<const packed2*>(&sf_pair.y);
          *reinterpret_cast<packed2*>(&b_frag[0]) =
              __hmul2(*reinterpret_cast<packed2*>(&b_frag[0]), scale_a);
          *reinterpret_cast<packed2*>(&b_frag[1]) =
              __hmul2(*reinterpret_cast<packed2*>(&b_frag[1]), scale_a);
          *reinterpret_cast<packed2*>(&b_frag[2]) =
              __hmul2(*reinterpret_cast<packed2*>(&b_frag[2]), scale_b);
          *reinterpret_cast<packed2*>(&b_frag[3]) =
              __hmul2(*reinterpret_cast<packed2*>(&b_frag[3]), scale_b);
        }
      } else {
        k_smem->ldmatrix_m8n8x4(*k_smem_offset_r, b_frag);
      }
      *k_smem_offset_r = k_smem->template advance_offset_by_row<16, KV_STRIDE>(*k_smem_offset_r);

#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
        if (mma_d == 0) {
          mma::mma_sync_m16n16k16_row_col_f16f16f32<DTypeQ, MMAMode::kInit>(
              s_frag[mma_q][mma_kv], a_frag[mma_q], b_frag);
        } else {
          mma::mma_sync_m16n16k16_row_col_f16f16f32<DTypeQ>(
              s_frag[mma_q][mma_kv], a_frag[mma_q], b_frag);
        }
      }
    }
    if constexpr (sizeof(DTypeK) == 1 && !REPACK_16B) {
      if (mma_d % 2 == 1) {
        *k_smem_offset_r =
            k_smem->template advance_offset_by_column<2>(*k_smem_offset_r, mma_d / 2);
      }
      *k_smem_offset_r -= KTraits::NUM_MMA_KV * 16 * KV_STRIDE;
    } else {
      *k_smem_offset_r = k_smem->template advance_offset_by_column<2>(*k_smem_offset_r, mma_d) -
                         KTraits::NUM_MMA_KV * 16 * KV_STRIDE;
    }
  }
  *q_smem_offset_r -= KTraits::NUM_MMA_D * 2;
  *k_smem_offset_r -= KTraits::NUM_MMA_D * KV_ESIZE;
}

template <typename KTraits>
__device__ __forceinline__ void logits_mask(
    uint32_t qo_packed_idx_base, uint32_t kv_idx_base, uint32_t qo_len, uint32_t kv_len,
    uint32_t chunk_end, uint32_t window_left, const uint_fastdiv& group_size,
    float (*s_frag)[KTraits::NUM_MMA_KV][8]) {
  const uint32_t lane_idx = threadIdx.x;
  constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  uint32_t q_arr[NUM_MMA_Q][2], r_arr[NUM_MMA_Q][2];
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      group_size.divmod(qo_packed_idx_base + mma_q * 16 + lane_idx / 4 + 8 * j, q_arr[mma_q][j],
                        r_arr[mma_q][j]);
    }
  }

#pragma unroll
  for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
#pragma unroll
      for (uint32_t reg_id = 0; reg_id < 8; ++reg_id) {
        const uint32_t q_idx = q_arr[mma_q][(reg_id % 4) / 2];
        const uint32_t kv_idx =
            kv_idx_base + mma_kv * 16 + 2 * (lane_idx % 4) + 8 * (reg_id / 4) + (reg_id % 2);
        bool mask = (KTraits::MASK_MODE == MaskMode::kCausal)
                        ? !(kv_idx + qo_len > kv_len + q_idx || kv_idx >= chunk_end)
                        : (kv_idx < chunk_end);
        if constexpr (KTraits::USE_SLIDING_WINDOW) {
          mask = mask && (kv_idx + qo_len + window_left >= kv_len + q_idx);
        }
        s_frag[mma_q][mma_kv][reg_id] = mask ? s_frag[mma_q][mma_kv][reg_id] : -math::inf;
      }
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void update_mdo_states(
    float sm_scale_log2, float (*s_frag)[KTraits::NUM_MMA_KV][8],
    float (*o_frag)[KTraits::NUM_MMA_D][8], float (*m)[2], float (*d)[2]) {
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      float m_prev = m[mma_q][j];
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
        float m_local =
            max(max(s_frag[mma_q][mma_kv][j * 2 + 0], s_frag[mma_q][mma_kv][j * 2 + 1]),
                max(s_frag[mma_q][mma_kv][j * 2 + 4], s_frag[mma_q][mma_kv][j * 2 + 5]));
        m[mma_q][j] = max(m[mma_q][j], m_local);
      }
      m[mma_q][j] = max(m[mma_q][j], math::shfl_xor_sync(m[mma_q][j], 0x2));
      m[mma_q][j] = max(m[mma_q][j], math::shfl_xor_sync(m[mma_q][j], 0x1));

      const float m_scaled = max(m[mma_q][j] * sm_scale_log2, -3.402823466e+38f);
      float o_scale =
          (m_prev == -math::inf) ? 0.f : math::ptx_exp2((m_prev - m[mma_q][j]) * sm_scale_log2);
      d[mma_q][j] *= o_scale;
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
        o_frag[mma_q][mma_d][j * 2 + 0] *= o_scale;
        o_frag[mma_q][mma_d][j * 2 + 1] *= o_scale;
        o_frag[mma_q][mma_d][j * 2 + 4] *= o_scale;
        o_frag[mma_q][mma_d][j * 2 + 5] *= o_scale;
      }
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
        s_frag[mma_q][mma_kv][j * 2 + 0] =
            math::ptx_exp2(s_frag[mma_q][mma_kv][j * 2 + 0] * sm_scale_log2 - m_scaled);
        s_frag[mma_q][mma_kv][j * 2 + 1] =
            math::ptx_exp2(s_frag[mma_q][mma_kv][j * 2 + 1] * sm_scale_log2 - m_scaled);
        s_frag[mma_q][mma_kv][j * 2 + 4] =
            math::ptx_exp2(s_frag[mma_q][mma_kv][j * 2 + 4] * sm_scale_log2 - m_scaled);
        s_frag[mma_q][mma_kv][j * 2 + 5] =
            math::ptx_exp2(s_frag[mma_q][mma_kv][j * 2 + 5] * sm_scale_log2 - m_scaled);
      }
    }
  }
}

template <typename KTraits, bool REPACK_16B = false>
__device__ __forceinline__ void compute_sfm_v(
    smem_t<KTraits::SWIZZLE_MODE_KV>* v_smem, uint32_t* v_smem_offset_r,
    float (*s_frag)[KTraits::NUM_MMA_KV][8], float (*o_frag)[KTraits::NUM_MMA_D][8], float (*d)[2]) {
  using DTypeQ = typename KTraits::DTypeQ;
  using DTypeV = typename KTraits::DTypeV;
  static_assert(!is_4bit_v<DTypeV>, "V8 path expects 16-bit or FP8 V");
  constexpr uint32_t VV_STRIDE = REPACK_16B ? KTraits::REPACK_STRIDE : KTraits::UPCAST_STRIDE_V;
  constexpr uint32_t VV_ESIZE = REPACK_16B ? sizeof(DTypeQ) : sizeof(DTypeV);

  DTypeQ s_frag_f16[KTraits::NUM_MMA_Q][KTraits::NUM_MMA_KV][8];
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
      vec_cast<DTypeQ, float>::template cast<8>(s_frag_f16[mma_q][mma_kv], s_frag[mma_q][mma_kv]);
      mma::m16k16_rowsum_f16f16f32(d[mma_q], s_frag_f16[mma_q][mma_kv]);
    }
  }

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
      uint32_t b_frag[4];
      if constexpr (sizeof(DTypeV) == 1 && !REPACK_16B) {
        uint32_t b_frag_quant[2];
        if (mma_d % 2 == 0) {
          v_smem->ldmatrix_m8n8x4_trans_left_half(*v_smem_offset_r, b_frag_quant);
        } else {
          v_smem->ldmatrix_m8n8x4_trans_right_half(*v_smem_offset_r, b_frag_quant);
        }
        b_frag_quant[0] = frag_layout_swizzle_16b_to_8b_trans(b_frag_quant[0]);
        b_frag_quant[1] = frag_layout_swizzle_16b_to_8b_trans(b_frag_quant[1]);
        vec_cast<DTypeQ, DTypeV>::template cast<8>(
            reinterpret_cast<DTypeQ*>(b_frag), reinterpret_cast<const DTypeV*>(b_frag_quant));
        swap_u32(b_frag[1], b_frag[2]);
      } else {
        v_smem->ldmatrix_m8n8x4_trans(*v_smem_offset_r, b_frag);
      }
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
        mma::mma_sync_m16n16k16_row_col_f16f16f32<DTypeQ>(
            o_frag[mma_q][mma_d], reinterpret_cast<uint32_t*>(s_frag_f16[mma_q][mma_kv]), b_frag);
      }
      if constexpr (sizeof(DTypeV) == 1 && !REPACK_16B) {
        if (mma_d % 2 == 1) {
          *v_smem_offset_r =
              v_smem->template advance_offset_by_column<2>(*v_smem_offset_r, mma_d / 2);
        }
      } else {
        *v_smem_offset_r = v_smem->template advance_offset_by_column<2>(*v_smem_offset_r, mma_d);
      }
    }
    *v_smem_offset_r = v_smem->template advance_offset_by_row<16, VV_STRIDE>(*v_smem_offset_r) -
                       VV_ESIZE * KTraits::NUM_MMA_D;
  }
  *v_smem_offset_r -= 16 * KTraits::NUM_MMA_KV * VV_STRIDE;
}

template <typename KTraits>
__device__ __forceinline__ void finalize_m(float sm_scale_log2, float (*m)[2]) {
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      if (m[mma_q][j] != -math::inf) {
        m[mma_q][j] *= sm_scale_log2;
      }
    }
  }
}

template <typename KTraits, typename SmemStorage>
__device__ __forceinline__ void threadblock_sync_mdo_states(
    float (*o_frag)[KTraits::NUM_MMA_D][8], SmemStorage* smem_storage, float (*m)[2], float (*d)[2],
    uint32_t warp_idx, uint32_t lane_idx) {
  if constexpr (KTraits::NUM_WARPS_KV > 1) {
    float* smem_o = smem_storage->cta_sync_o_smem;
    float2* smem_md = smem_storage->cta_sync_md_smem;
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
        vec_t<float, 8>::memcpy(
            smem_o + (((warp_idx * KTraits::NUM_MMA_Q + mma_q) * KTraits::NUM_MMA_D + mma_d) *
                          WARP_SIZE +
                      lane_idx) *
                         8,
            o_frag[mma_q][mma_d]);
      }
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        smem_md[((warp_idx * KTraits::NUM_MMA_Q + mma_q) * 2 + j) * 8 + lane_idx / 4] =
            make_float2(m[mma_q][j], d[mma_q][j]);
      }
    }
    __syncthreads();

    const uint32_t wq = get_warp_idx_q<KTraits>(threadIdx.y);
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
      float o_scale[2][KTraits::NUM_WARPS_KV];
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        float m_new = -math::inf, d_new = 1.f;
#pragma unroll
        for (uint32_t i = 0; i < KTraits::NUM_WARPS_KV; ++i) {
          float2 md =
              smem_md[(((i * KTraits::NUM_WARPS_Q + wq) * KTraits::NUM_MMA_Q + mma_q) * 2 + j) * 8 +
                      lane_idx / 4];
          float m_prev = m_new, d_prev = d_new;
          m_new = max(m_new, md.x);
          d_new = d_prev * math::ptx_exp2(max(m_prev - m_new, -math::inf)) +
                  md.y * math::ptx_exp2(max(md.x - m_new, -math::inf));
        }
#pragma unroll
        for (uint32_t i = 0; i < KTraits::NUM_WARPS_KV; ++i) {
          float2 md =
              smem_md[(((i * KTraits::NUM_WARPS_Q + wq) * KTraits::NUM_MMA_Q + mma_q) * 2 + j) * 8 +
                      lane_idx / 4];
          o_scale[j][i] = math::ptx_exp2(max(md.x - m_new, -math::inf));
        }
        m[mma_q][j] = m_new;
        d[mma_q][j] = d_new;
      }
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
        vec_t<float, 8> o_new;
        o_new.fill(0.f);
#pragma unroll
        for (uint32_t i = 0; i < KTraits::NUM_WARPS_KV; ++i) {
          vec_t<float, 8> oi;
          oi.load(smem_o +
                  ((((i * KTraits::NUM_WARPS_Q + wq) * KTraits::NUM_MMA_Q + mma_q) *
                        KTraits::NUM_MMA_D +
                    mma_d) *
                       WARP_SIZE +
                   lane_idx) *
                      8);
#pragma unroll
          for (uint32_t reg_id = 0; reg_id < 8; ++reg_id) {
            o_new[reg_id] += oi[reg_id] * o_scale[(reg_id % 4) / 2][i];
          }
        }
        o_new.store(o_frag[mma_q][mma_d]);
      }
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void normalize_output(float (*o_frag)[KTraits::NUM_MMA_D][8],
                                                 float (*m)[2], float (*d)[2]) {
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
    float rcp0 = (m[mma_q][0] != -math::inf) ? math::ptx_rcp(d[mma_q][0]) : 0.f;
    float rcp1 = (m[mma_q][1] != -math::inf) ? math::ptx_rcp(d[mma_q][1]) : 0.f;
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
      o_frag[mma_q][mma_d][0] *= rcp0;
      o_frag[mma_q][mma_d][1] *= rcp0;
      o_frag[mma_q][mma_d][2] *= rcp1;
      o_frag[mma_q][mma_d][3] *= rcp1;
      o_frag[mma_q][mma_d][4] *= rcp0;
      o_frag[mma_q][mma_d][5] *= rcp0;
      o_frag[mma_q][mma_d][6] *= rcp1;
      o_frag[mma_q][mma_d][7] *= rcp1;
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void write_o_reg_gmem(
    float (*o_frag)[KTraits::NUM_MMA_D][8], smem_t<KTraits::SWIZZLE_MODE_Q>* o_smem,
    typename KTraits::DTypeO* o_ptr_base, uint32_t o_packed_idx_base, uint32_t qo_upper_bound,
    size_t o_stride_n, size_t o_stride_h, const uint_fastdiv& group_size) {
  using DTypeO = typename KTraits::DTypeO;
  constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
  const uint32_t warp_idx_x = get_warp_idx_q<KTraits>(threadIdx.y);
  const uint32_t lane_idx = threadIdx.x;

  if (get_warp_idx_kv<KTraits>(threadIdx.z) == 0) {
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D; ++mma_d) {
        uint32_t o_frag_f16[4];
        vec_cast<DTypeO, float>::template cast<8>(reinterpret_cast<DTypeO*>(o_frag_f16),
                                                  o_frag[mma_q][mma_d]);
        uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
            (warp_idx_x * KTraits::NUM_MMA_Q + mma_q) * 16 + lane_idx / 4, mma_d * 2);
        reinterpret_cast<uint32_t*>(o_smem->base + o_smem_offset_w)[lane_idx % 4] = o_frag_f16[0];
        reinterpret_cast<uint32_t*>(o_smem->base + o_smem_offset_w +
                                    8 * UPCAST_STRIDE_O)[lane_idx % 4] = o_frag_f16[1];
        reinterpret_cast<uint32_t*>(o_smem->base + (o_smem_offset_w ^ 0x1u))[lane_idx % 4] =
            o_frag_f16[2];
        reinterpret_cast<uint32_t*>(o_smem->base + (o_smem_offset_w ^ 0x1u) +
                                    8 * UPCAST_STRIDE_O)[lane_idx % 4] = o_frag_f16[3];
      }
    }

    uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
        warp_idx_x * KTraits::NUM_MMA_Q * 16 + lane_idx / 8, lane_idx % 8);
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        uint32_t o_idx, r;
        group_size.divmod(o_packed_idx_base + lane_idx / 8 + mma_q * 16 + j * 4, o_idx, r);
        DTypeO* o_ptr =
            o_ptr_base + o_idx * o_stride_n + r * o_stride_h + (lane_idx % 8) * upcast_size<DTypeO>();
#pragma unroll
        for (uint32_t mma_do = 0; mma_do < KTraits::NUM_MMA_D / 4; ++mma_do) {
          if (o_idx < qo_upper_bound) {
            o_smem->store_128b(o_smem_offset_w, o_ptr);
          }
          o_ptr += 8 * upcast_size<DTypeO>();
          o_smem_offset_w = o_smem->template advance_offset_by_column<8>(o_smem_offset_w, mma_do);
        }
        o_smem_offset_w =
            o_smem->template advance_offset_by_row<4, UPCAST_STRIDE_O>(o_smem_offset_w) -
            2 * KTraits::NUM_MMA_D;
      }
    }
  }
}

}  // namespace detail

template <bool SAME_KV_STRIDES, typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchPrefillWithPagedKVCacheKernel(
    const __grid_constant__ Params params) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeK = typename Params::DTypeK;
  using DTypeV = typename Params::DTypeV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;

  constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D;
  constexpr uint32_t HEAD_DIM = KTraits::HEAD_DIM;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
  constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
  constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
  constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
  constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t KV_THR_LAYOUT_ROW = KTraits::KV_THR_LAYOUT_ROW;
  constexpr uint32_t KV_THR_LAYOUT_COL = KTraits::KV_THR_LAYOUT_COL;
  constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;

  const uint32_t bx = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.z;
  const uint32_t num_kv_heads = gridDim.z;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warp_idx = detail::get_warp_idx<KTraits>();

  if (params.block_valid_mask && !params.block_valid_mask[bx]) {
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem_raw);
  auto block = cg::this_thread_block();

  const auto& paged_kv = params.paged_kv;
  const auto& group_size = params.group_size;
  const uint32_t num_qo_heads = num_kv_heads * static_cast<uint32_t>(group_size);
  const uint32_t request_idx = params.request_indices[bx];
  const uint32_t qo_tile_idx = params.qo_tile_indices[bx];
  const uint32_t kv_tile_idx = params.kv_tile_indices[bx];
  const uint32_t qo_len = params.get_qo_len(request_idx);
  const uint32_t kv_len = params.get_kv_len(request_idx);
  const uint32_t kv_len_safe = kv_len > 0 ? kv_len : 1u;
  const uint32_t window_left = (params.window_left >= 0) ? static_cast<uint32_t>(params.window_left) : kv_len;
  const float sm_scale_log2 = params.sm_scale * math::log2e;
  const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);

  const uint32_t qo_upper_bound = min(qo_len, ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size));
  const uint32_t kv_start_idx =
      sub_if_greater_or_zero(kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size, qo_len + window_left);
  const uint32_t max_chunk_size = params.partition_kv ? kv_chunk_size : (kv_len - kv_start_idx);
  const uint32_t chunk_start =
      params.partition_kv ? min(kv_tile_idx * max_chunk_size + kv_start_idx, kv_len) : kv_start_idx;
  const uint32_t chunk_end =
      params.partition_kv ? min((kv_tile_idx + 1u) * max_chunk_size + kv_start_idx, kv_len) : kv_len;
  const uint32_t chunk_size = chunk_end - chunk_start;

  float s_frag[NUM_MMA_Q][NUM_MMA_KV][8];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D][8];
  float m[NUM_MMA_Q][2];
  float d[NUM_MMA_Q][2];
  detail::init_states<KTraits>(o_frag, m, d);

  const uint32_t qo_packed_idx_base =
      (qo_tile_idx * NUM_WARPS_Q + detail::get_warp_idx_q<KTraits>()) * NUM_MMA_Q * 16;
  smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
  const size_t o_stride_n = static_cast<size_t>(num_qo_heads) * HEAD_DIM;
  const size_t o_stride_h = HEAD_DIM;

  DTypeQ* q_ptr_base = params.q + params.q_indptr[request_idx] * params.q_stride_n +
                       (kv_head_idx * static_cast<uint32_t>(group_size)) * params.q_stride_h;
  DTypeO* o_ptr_base =
      params.partition_kv
          ? params.o + (params.o_indptr[request_idx] + kv_tile_idx) * o_stride_n +
                (kv_head_idx * static_cast<uint32_t>(group_size)) * o_stride_h
          : params.o + params.o_indptr[request_idx] * o_stride_n +
                (kv_head_idx * static_cast<uint32_t>(group_size)) * o_stride_h;

  uint32_t q_smem_offset_r = qo_smem.template get_permuted_offset<UPCAST_STRIDE_Q>(
      detail::get_warp_idx_q<KTraits>() * NUM_MMA_Q * 16 + lane_idx % 16, lane_idx / 16);
  detail::load_q_global_smem<KTraits>(qo_packed_idx_base, qo_upper_bound, q_ptr_base,
                                      params.q_stride_n, params.q_stride_h, group_size, &qo_smem);
  cp_async::commit_group();

  smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem), v_smem(smem_storage.v_smem);
  constexpr uint32_t NUM_PAGED_KV_OFFSETS = NUM_MMA_KV * KV_THR_LAYOUT_COL / 2 / NUM_WARPS_Q;
  size_t thr_local_kv_offset_k[NUM_PAGED_KV_OFFSETS];
  [[maybe_unused]] size_t thr_local_kv_offset_v[SAME_KV_STRIDES ? 1 : NUM_PAGED_KV_OFFSETS];

  uint32_t k_smem_offset_r = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
      detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) + lane_idx % 8,
      (lane_idx % 16) / 8);
  uint32_t k_smem_offset_w = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
      warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL, lane_idx % KV_THR_LAYOUT_COL);
  uint32_t v_smem_offset_w = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
      warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL, lane_idx % KV_THR_LAYOUT_COL);
  uint32_t v_smem_offset_r = 0;
  if constexpr (!KTraits::USE_KV_REPACK) {
    v_smem_offset_r = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
        detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + lane_idx % 16, lane_idx / 16);
  }

  smem_t<SWIZZLE_MODE_KV> kv_smem_repack(smem_storage.kv_smem_repack_ptr());
  uint32_t k_smem_offset_r_16b = 0, v_smem_offset_r_16b = 0;
  if constexpr (KTraits::USE_KV_REPACK) {
    k_smem_offset_r_16b = kv_smem_repack.template get_permuted_offset<KTraits::REPACK_STRIDE>(
        detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) + lane_idx % 8,
        (lane_idx % 16) / 8);
    v_smem_offset_r_16b = kv_smem_repack.template get_permuted_offset<KTraits::REPACK_STRIDE>(
        detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + lane_idx % 16, lane_idx / 16);
  }

  const IdType last_indptr = paged_kv.indptr[paged_kv.batch_size];
  const uint32_t packed_kv_bound = static_cast<uint32_t>(last_indptr) * static_cast<uint32_t>(paged_kv.page_size);
  uint32_t packed_page_iter_base =
      paged_kv.indptr[request_idx] * static_cast<uint32_t>(paged_kv.page_size) + chunk_start;

  constexpr uint32_t k_pack = is_4bit_v<DTypeK> ? 2u : 1u;
  constexpr uint32_t v_pack = is_4bit_v<DTypeV> ? 2u : 1u;
  const uint32_t feat_idx_k = (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeK>() / k_pack;
  const uint32_t feat_idx_v = (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeV>() / v_pack;

  auto compute_page_offsets = [&](uint32_t base) {
#pragma unroll
    for (uint32_t i = 0; i < NUM_PAGED_KV_OFFSETS; ++i) {
      uint32_t page_iter, entry_idx;
      paged_kv.page_size.divmod(
          base + warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL +
              KV_THR_LAYOUT_ROW * NUM_WARPS_Q * NUM_WARPS_KV * i,
          page_iter, entry_idx);
      thr_local_kv_offset_k[i] =
          paged_kv.protective_get_k_offset(page_iter, kv_head_idx, entry_idx, feat_idx_k, last_indptr);
      if constexpr (!SAME_KV_STRIDES) {
        thr_local_kv_offset_v[i] = paged_kv.protective_get_v_offset(
            page_iter, kv_head_idx, entry_idx, feat_idx_v, last_indptr);
      }
    }
  };

  compute_page_offsets(packed_page_iter_base);
  detail::page_produce_kv<false, KTraits>(&smem_storage, &k_smem_offset_w, paged_kv.k_data, 0,
                                          thr_local_kv_offset_k, chunk_size, warp_idx, lane_idx);
  detail::page_produce_k_sf<KTraits>(&smem_storage, params.maybe_k_cache_sf, packed_page_iter_base,
                                     packed_kv_bound, kv_head_idx, params.k_sf_stride_page,
                                     params.k_sf_stride_h, params.k_sf_stride_n, paged_kv.page_size,
                                     paged_kv.indices, 0, chunk_size, warp_idx, lane_idx);
  cp_async::commit_group();

  if constexpr (SAME_KV_STRIDES) {
    detail::page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data, 0,
                                           thr_local_kv_offset_k, chunk_size, warp_idx, lane_idx);
  } else {
    detail::page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data, 0,
                                           thr_local_kv_offset_v, chunk_size, warp_idx, lane_idx);
  }
  cp_async::commit_group();

  const uint32_t num_iterations = ceil_div(
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len - qo_len + ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size),
                     chunk_start))
           : chunk_size),
      CTA_TILE_KV);
  const uint32_t window_iteration = ceil_div(
      sub_if_greater_or_zero(kv_len + ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size),
                             qo_len + window_left + chunk_start),
      CTA_TILE_KV);
  const uint32_t mask_iteration =
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len + ceil_div(qo_tile_idx * CTA_TILE_Q, group_size) - qo_len, chunk_start))
           : chunk_size) /
      CTA_TILE_KV;

#pragma unroll 1
  for (uint32_t iter = 0; iter < num_iterations; ++iter) {
    packed_page_iter_base += CTA_TILE_KV;
    compute_page_offsets(packed_page_iter_base);
    cp_async::wait_group<1>();
    block.sync();

    const uint32_t kv_idx_base =
        chunk_start + (iter * NUM_WARPS_KV + detail::get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16;

    if constexpr (KTraits::USE_KV_REPACK) {
      detail::repack_tile_to_16b<KTraits>(smem_storage.k_smem, smem_storage.k_sf_smem_ptr(),
                                          smem_storage.kv_smem_repack_ptr(),
                                          warp_idx * WARP_SIZE + lane_idx);
      block.sync();
      detail::compute_qk<KTraits, true>(&qo_smem, &q_smem_offset_r, &kv_smem_repack,
                                        &k_smem_offset_r_16b, nullptr, lane_idx, s_frag);
    } else {
      detail::compute_qk<KTraits, false>(
          &qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
          smem_storage.k_sf_smem_ptr(detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 * NUM_MMA_D),
          lane_idx, s_frag);
    }

    if (iter >= mask_iteration || iter < window_iteration) {
      detail::logits_mask<KTraits>(qo_packed_idx_base, kv_idx_base, qo_len, kv_len, chunk_end,
                                   window_left, group_size, s_frag);
    }
    detail::update_mdo_states<KTraits>(sm_scale_log2, s_frag, o_frag, m, d);
    block.sync();

    detail::page_produce_kv<false, KTraits>(&smem_storage, &k_smem_offset_w, paged_kv.k_data,
                                            (iter + 1u) * CTA_TILE_KV, thr_local_kv_offset_k,
                                            chunk_size, warp_idx, lane_idx);
    detail::page_produce_k_sf<KTraits>(&smem_storage, params.maybe_k_cache_sf, packed_page_iter_base,
                                       packed_kv_bound, kv_head_idx, params.k_sf_stride_page,
                                       params.k_sf_stride_h, params.k_sf_stride_n, paged_kv.page_size,
                                       paged_kv.indices, (iter + 1u) * CTA_TILE_KV, chunk_size,
                                       warp_idx, lane_idx);
    cp_async::commit_group();
    cp_async::wait_group<1>();
    block.sync();

    if constexpr (KTraits::USE_KV_REPACK) {
      detail::repack_tile_to_16b<KTraits>(smem_storage.v_smem, nullptr,
                                          smem_storage.kv_smem_repack_ptr(),
                                          warp_idx * WARP_SIZE + lane_idx);
      block.sync();
      detail::compute_sfm_v<KTraits, true>(&kv_smem_repack, &v_smem_offset_r_16b, s_frag, o_frag, d);
    } else {
      detail::compute_sfm_v<KTraits, false>(&v_smem, &v_smem_offset_r, s_frag, o_frag, d);
    }
    block.sync();

    if constexpr (SAME_KV_STRIDES) {
      detail::page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data,
                                             (iter + 1u) * CTA_TILE_KV, thr_local_kv_offset_k,
                                             chunk_size, warp_idx, lane_idx);
    } else {
      detail::page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data,
                                             (iter + 1u) * CTA_TILE_KV, thr_local_kv_offset_v,
                                             chunk_size, warp_idx, lane_idx);
    }
    cp_async::commit_group();
  }

  cp_async::wait_group<0>();
  block.sync();

  detail::finalize_m<KTraits>(sm_scale_log2, m);
  detail::threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx);
  if constexpr (NUM_WARPS_KV > 1) {
    block.sync();
  }
  detail::normalize_output<KTraits>(o_frag, m, d);

  const uint32_t num_kv_chunks = ceil_div(min(kv_len_safe, window_left + CTA_TILE_Q), kv_chunk_size);
  detail::write_o_reg_gmem<KTraits>(o_frag, &qo_smem, o_ptr_base, qo_packed_idx_base, qo_len,
                                    params.partition_kv ? num_kv_chunks * o_stride_n : o_stride_n,
                                    o_stride_h, group_size);

  if (params.lse != nullptr && detail::get_warp_idx_kv<KTraits>() == 0) {
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        uint32_t qo_idx, r;
        group_size.divmod(qo_packed_idx_base + lane_idx / 4 + j * 8 + mma_q * 16, qo_idx, r);
        const uint32_t qo_head_idx = kv_head_idx * static_cast<uint32_t>(group_size) + r;
        if (qo_idx < qo_upper_bound) {
          const float lse_val = math::ptx_log2(d[mma_q][j]) + m[mma_q][j];
          if (params.partition_kv) {
            params.lse[(params.o_indptr[request_idx] + qo_idx * num_kv_chunks + kv_tile_idx) *
                           num_qo_heads +
                       qo_head_idx] = lse_val;
          } else {
            params.lse[(params.o_indptr[request_idx] + qo_idx) * num_qo_heads + qo_head_idx] =
                lse_val;
          }
        }
      }
    }
  }
}

template <typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchPrefillWithRaggedKVCacheKernel(
    const __grid_constant__ Params params) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeK;
  using DTypeO = typename Params::DTypeO;

  constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D;
  constexpr uint32_t HEAD_DIM = KTraits::HEAD_DIM;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
  constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
  constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
  constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
  constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t KV_THR_LAYOUT_ROW = KTraits::KV_THR_LAYOUT_ROW;
  constexpr uint32_t KV_THR_LAYOUT_COL = KTraits::KV_THR_LAYOUT_COL;
  constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;

  const uint32_t bx = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.z;
  const uint32_t num_kv_heads = gridDim.z;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warp_idx = detail::get_warp_idx<KTraits>();

  if (params.block_valid_mask && !params.block_valid_mask[bx]) {
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem_raw);
  auto block = cg::this_thread_block();

  const auto& group_size = params.group_size;
  const uint32_t num_qo_heads = num_kv_heads * static_cast<uint32_t>(group_size);
  const uint32_t request_idx = params.request_indices[bx];
  const uint32_t qo_tile_idx = params.qo_tile_indices[bx];
  const uint32_t kv_tile_idx = params.kv_tile_indices[bx];
  const uint32_t qo_len = params.get_qo_len(request_idx);
  const uint32_t kv_len = params.get_kv_len(request_idx);
  const uint32_t kv_len_safe = kv_len > 0 ? kv_len : 1u;
  const uint32_t window_left = (params.window_left >= 0) ? static_cast<uint32_t>(params.window_left) : kv_len;
  const float sm_scale_log2 = params.sm_scale * math::log2e;
  const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);

  const uint32_t qo_upper_bound = min(qo_len, ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size));
  const uint32_t kv_start_idx =
      sub_if_greater_or_zero(kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size, qo_len + window_left);
  const uint32_t max_chunk_size = params.partition_kv ? kv_chunk_size : (kv_len - kv_start_idx);
  const uint32_t chunk_start =
      params.partition_kv ? min(kv_tile_idx * max_chunk_size + kv_start_idx, kv_len) : kv_start_idx;
  const uint32_t chunk_end =
      params.partition_kv ? min((kv_tile_idx + 1u) * max_chunk_size + kv_start_idx, kv_len) : kv_len;
  const uint32_t chunk_size = chunk_end - chunk_start;

  float s_frag[NUM_MMA_Q][NUM_MMA_KV][8];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D][8];
  float m[NUM_MMA_Q][2];
  float d[NUM_MMA_Q][2];
  detail::init_states<KTraits>(o_frag, m, d);

  const uint32_t qo_packed_idx_base =
      (qo_tile_idx * NUM_WARPS_Q + detail::get_warp_idx_q<KTraits>()) * NUM_MMA_Q * 16;
  smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
  const size_t o_stride_n = static_cast<size_t>(num_qo_heads) * HEAD_DIM;
  const size_t o_stride_h = HEAD_DIM;

  DTypeQ* q_ptr_base = params.q + params.q_indptr[request_idx] * params.q_stride_n +
                       (kv_head_idx * static_cast<uint32_t>(group_size)) * params.q_stride_h;
  DTypeO* o_ptr_base =
      params.partition_kv
          ? params.o + (params.o_indptr[request_idx] + kv_tile_idx) * o_stride_n +
                (kv_head_idx * static_cast<uint32_t>(group_size)) * o_stride_h
          : params.o + params.o_indptr[request_idx] * o_stride_n +
                (kv_head_idx * static_cast<uint32_t>(group_size)) * o_stride_h;

  uint32_t q_smem_offset_r = qo_smem.template get_permuted_offset<UPCAST_STRIDE_Q>(
      detail::get_warp_idx_q<KTraits>() * NUM_MMA_Q * 16 + lane_idx % 16, lane_idx / 16);
  detail::load_q_global_smem<KTraits>(qo_packed_idx_base, qo_upper_bound, q_ptr_base,
                                      params.q_stride_n, params.q_stride_h, group_size, &qo_smem);
  cp_async::commit_group();

  smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem), v_smem(smem_storage.v_smem);
  uint32_t k_smem_offset_r = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
      detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) + lane_idx % 8,
      (lane_idx % 16) / 8);
  uint32_t v_smem_offset_r = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
      detail::get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + lane_idx % 16, lane_idx / 16);
  uint32_t k_smem_offset_w = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
      warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL, lane_idx % KV_THR_LAYOUT_COL);
  uint32_t v_smem_offset_w = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
      warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL, lane_idx % KV_THR_LAYOUT_COL);

  DTypeKV* k_ptr = params.k +
                   (params.kv_indptr[request_idx] + chunk_start + warp_idx * KV_THR_LAYOUT_ROW +
                    lane_idx / KV_THR_LAYOUT_COL) *
                       params.k_stride_n +
                   kv_head_idx * params.k_stride_h +
                   (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeKV>();
  DTypeKV* v_ptr = params.v +
                   (params.kv_indptr[request_idx] + chunk_start + warp_idx * KV_THR_LAYOUT_ROW +
                    lane_idx / KV_THR_LAYOUT_COL) *
                       params.v_stride_n +
                   kv_head_idx * params.v_stride_h +
                   (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeKV>();

  detail::produce_kv_ragged<false, SharedMemFillMode::kNoFill, KTraits>(
      k_smem, &k_smem_offset_w, &k_ptr, params.k_stride_n, 0, chunk_size);
  cp_async::commit_group();
  detail::produce_kv_ragged<true, SharedMemFillMode::kFillZero, KTraits>(
      v_smem, &v_smem_offset_w, &v_ptr, params.v_stride_n, 0, chunk_size);
  cp_async::commit_group();

  const uint32_t num_iterations = ceil_div(
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len - qo_len + ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size),
                     chunk_start))
           : chunk_size),
      CTA_TILE_KV);
  const uint32_t window_iteration = ceil_div(
      sub_if_greater_or_zero(kv_len + ceil_div((qo_tile_idx + 1u) * CTA_TILE_Q, group_size),
                             qo_len + window_left + chunk_start),
      CTA_TILE_KV);
  const uint32_t mask_iteration =
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len + ceil_div(qo_tile_idx * CTA_TILE_Q, group_size) - qo_len, chunk_start))
           : chunk_size) /
      CTA_TILE_KV;

#pragma unroll 1
  for (uint32_t iter = 0; iter < num_iterations; ++iter) {
    cp_async::wait_group<1>();
    block.sync();
    const uint32_t kv_idx_base =
        chunk_start + (iter * NUM_WARPS_KV + detail::get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16;

    detail::compute_qk<KTraits, false>(&qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
                                       nullptr, lane_idx, s_frag);
    if (iter >= mask_iteration || iter < window_iteration) {
      detail::logits_mask<KTraits>(qo_packed_idx_base, kv_idx_base, qo_len, kv_len, chunk_end,
                                   window_left, group_size, s_frag);
    }
    detail::update_mdo_states<KTraits>(sm_scale_log2, s_frag, o_frag, m, d);
    block.sync();

    detail::produce_kv_ragged<false, SharedMemFillMode::kNoFill, KTraits>(
        k_smem, &k_smem_offset_w, &k_ptr, params.k_stride_n, (iter + 1u) * CTA_TILE_KV, chunk_size);
    cp_async::commit_group();
    cp_async::wait_group<1>();
    block.sync();

    detail::compute_sfm_v<KTraits, false>(&v_smem, &v_smem_offset_r, s_frag, o_frag, d);
    block.sync();

    detail::produce_kv_ragged<true, SharedMemFillMode::kFillZero, KTraits>(
        v_smem, &v_smem_offset_w, &v_ptr, params.v_stride_n, (iter + 1u) * CTA_TILE_KV, chunk_size);
    cp_async::commit_group();
  }

  cp_async::wait_group<0>();
  block.sync();

  detail::finalize_m<KTraits>(sm_scale_log2, m);
  detail::threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx);
  if constexpr (NUM_WARPS_KV > 1) {
    block.sync();
  }
  detail::normalize_output<KTraits>(o_frag, m, d);

  const uint32_t num_kv_chunks = ceil_div(min(kv_len_safe, window_left + CTA_TILE_Q), kv_chunk_size);
  detail::write_o_reg_gmem<KTraits>(o_frag, &qo_smem, o_ptr_base, qo_packed_idx_base, qo_len,
                                    params.partition_kv ? num_kv_chunks * o_stride_n : o_stride_n,
                                    o_stride_h, group_size);
}

// --- Dispatch helpers ---

inline uint32_t determine_cta_tile_q(int64_t packed_qo_len, uint32_t head_dim) {
  if (packed_qo_len > 64 && head_dim < 256) return 128u;
  if (packed_qo_len > 16) return 64u;
  return 16u;
}

template <bool SAME_KV_STRIDES, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, MaskMode MASK_MODE,
          bool USE_SLIDING_WINDOW, uint32_t NUM_MMA_KV, typename Params>
cudaError_t launch_paged_fa2_mma_kv(Params params, typename Params::DTypeO* tmp_v, float* tmp_s,
                                    int max_smem_per_block_optin, cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeK = typename Params::DTypeK;
  using DTypeV = typename Params::DTypeV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  constexpr uint32_t NUM_MMA_Q = get_num_mma_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_Q = get_num_warps_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_KV = get_num_warps_kv(CTA_TILE_Q);
  constexpr uint32_t NUM_MMA_D = HEAD_DIM / 16;
  using KTraits = KernelTraits<MASK_MODE, USE_SLIDING_WINDOW, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV,
                               NUM_MMA_D, NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeK, DTypeV, DTypeO,
                               IdType>;
  if constexpr (KTraits::IsInvalid()) {
    return cudaErrorInvalidConfiguration;
  } else {
    const size_t smem_size = sizeof(typename KTraits::SharedStorage);
    if (smem_size > static_cast<size_t>(max_smem_per_block_optin)) {
      return cudaErrorInvalidConfiguration;
    }
    auto kernel = BatchPrefillWithPagedKVCacheKernel<SAME_KV_STRIDES, KTraits, Params>;
    cudaError_t e =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    if (e != cudaSuccess) return e;

    dim3 nblks(params.padded_batch_size, 1, params.paged_kv.num_heads);
    dim3 nthrs(32, NUM_WARPS_Q, NUM_WARPS_KV);
    if (tmp_v == nullptr) {
      params.partition_kv = false;
      void* args[] = {&params};
      return cudaLaunchKernel(reinterpret_cast<void*>(kernel), nblks, nthrs, args, smem_size,
                              stream);
    } else {
      params.partition_kv = true;
      auto orig_o = params.o;
      auto orig_lse = params.lse;
      params.o = tmp_v;
      params.lse = tmp_s;
      void* args[] = {&params};
      e = cudaLaunchKernel(reinterpret_cast<void*>(kernel), nblks, nthrs, args, smem_size, stream);
      if (e != cudaSuccess) return e;
      return VariableLengthMergeStates<HEAD_DIM>(
          tmp_v, tmp_s, params.merge_indptr, orig_o, orig_lse, params.max_total_num_rows,
          params.total_num_rows, params.num_qo_heads, stream);
    }
  }
}

template <bool SAME_KV_STRIDES, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, MaskMode MASK_MODE,
          bool USE_SLIDING_WINDOW, typename Params>
cudaError_t launch_paged_fa2(Params params, typename Params::DTypeO* tmp_v, float* tmp_s,
                             cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeK = typename Params::DTypeK;
  using DTypeV = typename Params::DTypeV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;

  if (params.padded_batch_size == 0) return cudaSuccess;

  constexpr uint32_t NUM_MMA_Q = get_num_mma_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_Q = get_num_warps_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_KV = get_num_warps_kv(CTA_TILE_Q);
  constexpr uint32_t NUM_MMA_D = HEAD_DIM / 16;

  int dev_id = 0, max_smem_per_sm = 0, max_smem_per_block_optin = 0;
  cudaError_t err = cudaGetDevice(&dev_id);
  if (err != cudaSuccess) return err;
  cudaDeviceGetAttribute(&max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev_id);
  cudaDeviceGetAttribute(&max_smem_per_block_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id);

  constexpr bool kUseRepack = use_kv_repack<DTypeK, DTypeV, CTA_TILE_Q, HEAD_DIM>();
  constexpr uint32_t kFixedSmem = CTA_TILE_Q * HEAD_DIM * sizeof(DTypeQ);
  constexpr uint32_t kKVSmemPerMmaKV =
      (2u * HEAD_DIM * 16u * NUM_WARPS_KV * sizeof(DTypeK)) +
      (kUseRepack ? (HEAD_DIM * 16u * NUM_WARPS_KV * sizeof(DTypeQ)) : 0u) +
      (is_4bit_v<DTypeK> ? (HEAD_DIM * 16u * NUM_WARPS_KV / K4_SF_VEC_SIZE) : 0u);
  constexpr uint32_t kMinValidMmaKV = (sizeof(DTypeK) == 1 && NUM_WARPS_Q > 2) ? (NUM_WARPS_Q / 2) : 1u;

  const int num_ctas_per_sm =
      (max_smem_per_sm >= static_cast<int>(2 * (kFixedSmem + kMinValidMmaKV * kKVSmemPerMmaKV))) ? 2 : 1;
  const int max_smem_per_tb = std::min(max_smem_per_sm / num_ctas_per_sm, max_smem_per_block_optin);
  const uint32_t max_mma_kv_reg = 8u / NUM_MMA_Q;
  const int max_mma_kv_smem = (max_smem_per_tb - static_cast<int>(kFixedSmem)) /
                              static_cast<int>(kKVSmemPerMmaKV);
  if (max_mma_kv_smem < 1) return cudaErrorInvalidConfiguration;
  const uint32_t max_mma_kv = std::min(static_cast<uint32_t>(max_mma_kv_smem), max_mma_kv_reg);
  constexpr uint32_t kMaxMmaKV = (HEAD_DIM == 256u) ? ((CTA_TILE_Q == 16u) ? 1u : 2u) : 8u;

  constexpr bool kValid8 = (kMaxMmaKV >= 8u) &&
                           !KernelTraits<MASK_MODE, USE_SLIDING_WINDOW, CTA_TILE_Q, NUM_MMA_Q, 8u,
                                         NUM_MMA_D, NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeK,
                                         DTypeV, DTypeO, IdType>::IsInvalid();
  constexpr bool kValid4 = (kMaxMmaKV >= 4u) &&
                           !KernelTraits<MASK_MODE, USE_SLIDING_WINDOW, CTA_TILE_Q, NUM_MMA_Q, 4u,
                                         NUM_MMA_D, NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeK,
                                         DTypeV, DTypeO, IdType>::IsInvalid();
  constexpr bool kValid2 = (kMaxMmaKV >= 2u) &&
                           !KernelTraits<MASK_MODE, USE_SLIDING_WINDOW, CTA_TILE_Q, NUM_MMA_Q, 2u,
                                         NUM_MMA_D, NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeK,
                                         DTypeV, DTypeO, IdType>::IsInvalid();
  constexpr bool kValid1 = !KernelTraits<MASK_MODE, USE_SLIDING_WINDOW, CTA_TILE_Q, NUM_MMA_Q, 1u,
                                         NUM_MMA_D, NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeK,
                                         DTypeV, DTypeO, IdType>::IsInvalid();

  if constexpr (kValid8) {
    if (max_mma_kv >= 8u) {
      return launch_paged_fa2_mma_kv<SAME_KV_STRIDES, CTA_TILE_Q, HEAD_DIM, MASK_MODE,
                                     USE_SLIDING_WINDOW, 8u>(params, tmp_v, tmp_s,
                                                             max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid4) {
    if (max_mma_kv >= 4u) {
      return launch_paged_fa2_mma_kv<SAME_KV_STRIDES, CTA_TILE_Q, HEAD_DIM, MASK_MODE,
                                     USE_SLIDING_WINDOW, 4u>(params, tmp_v, tmp_s,
                                                             max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid2) {
    if (max_mma_kv >= 2u) {
      return launch_paged_fa2_mma_kv<SAME_KV_STRIDES, CTA_TILE_Q, HEAD_DIM, MASK_MODE,
                                     USE_SLIDING_WINDOW, 2u>(params, tmp_v, tmp_s,
                                                             max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid1) {
    return launch_paged_fa2_mma_kv<SAME_KV_STRIDES, CTA_TILE_Q, HEAD_DIM, MASK_MODE,
                                   USE_SLIDING_WINDOW, 1u>(params, tmp_v, tmp_s,
                                                           max_smem_per_block_optin, stream);
  }
  return cudaErrorInvalidConfiguration;
}

template <uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, MaskMode MASK_MODE, uint32_t NUM_MMA_KV,
          typename Params>
cudaError_t launch_ragged_fa2_mma_kv(Params params, typename Params::DTypeO* tmp_v, float* tmp_s,
                                     int max_smem_per_block_optin, cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeK;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  constexpr uint32_t NUM_MMA_Q = get_num_mma_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_Q = get_num_warps_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_KV = get_num_warps_kv(CTA_TILE_Q);
  constexpr uint32_t NUM_MMA_D = HEAD_DIM / 16;
  using KTraits = KernelTraits<MASK_MODE, false, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, NUM_MMA_D,
                               NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeKV, DTypeKV, DTypeO, IdType>;
  if constexpr (KTraits::IsInvalid()) {
    return cudaErrorInvalidConfiguration;
  } else {
    const size_t smem_size = sizeof(typename KTraits::SharedStorage);
    if (smem_size > static_cast<size_t>(max_smem_per_block_optin)) {
      return cudaErrorInvalidConfiguration;
    }
    auto kernel = BatchPrefillWithRaggedKVCacheKernel<KTraits, Params>;
    cudaError_t e =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    if (e != cudaSuccess) return e;

    dim3 nblks(params.padded_batch_size, 1, params.num_kv_heads);
    dim3 nthrs(32, NUM_WARPS_Q, NUM_WARPS_KV);
    if (tmp_v == nullptr) {
      params.partition_kv = false;
      void* args[] = {&params};
      return cudaLaunchKernel(reinterpret_cast<void*>(kernel), nblks, nthrs, args, smem_size,
                              stream);
    } else {
      params.partition_kv = true;
      auto orig_o = params.o;
      auto orig_lse = params.lse;
      params.o = tmp_v;
      params.lse = tmp_s;
      void* args[] = {&params};
      e = cudaLaunchKernel(reinterpret_cast<void*>(kernel), nblks, nthrs, args, smem_size, stream);
      if (e != cudaSuccess) return e;
      return VariableLengthMergeStates<HEAD_DIM>(
          tmp_v, tmp_s, params.merge_indptr, orig_o, orig_lse, params.max_total_num_rows,
          params.total_num_rows, params.num_qo_heads, stream);
    }
  }
}

template <uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, MaskMode MASK_MODE, typename Params>
cudaError_t launch_ragged_fa2(Params params, typename Params::DTypeO* tmp_v, float* tmp_s,
                              cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeK;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;

  if (params.padded_batch_size == 0) return cudaSuccess;

  constexpr uint32_t NUM_MMA_Q = get_num_mma_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_Q = get_num_warps_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_KV = get_num_warps_kv(CTA_TILE_Q);
  constexpr uint32_t NUM_MMA_D = HEAD_DIM / 16;

  int dev_id = 0, max_smem_per_sm = 0, max_smem_per_block_optin = 0;
  cudaError_t err = cudaGetDevice(&dev_id);
  if (err != cudaSuccess) return err;
  cudaDeviceGetAttribute(&max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev_id);
  cudaDeviceGetAttribute(&max_smem_per_block_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id);

  constexpr uint32_t kFixedSmem = CTA_TILE_Q * HEAD_DIM * sizeof(DTypeQ);
  constexpr uint32_t kKVSmemPerMmaKV = 2u * HEAD_DIM * 16u * NUM_WARPS_KV * sizeof(DTypeKV);
  const int num_ctas_per_sm =
      (max_smem_per_sm >= static_cast<int>(2 * (kFixedSmem + kKVSmemPerMmaKV))) ? 2 : 1;
  const int max_smem_per_tb = std::min(max_smem_per_sm / num_ctas_per_sm, max_smem_per_block_optin);
  const uint32_t max_mma_kv_reg = 8u / NUM_MMA_Q;
  const int max_mma_kv_smem = (max_smem_per_tb - static_cast<int>(kFixedSmem)) /
                              static_cast<int>(kKVSmemPerMmaKV);
  if (max_mma_kv_smem < 1) return cudaErrorInvalidConfiguration;
  const uint32_t max_mma_kv = std::min(static_cast<uint32_t>(max_mma_kv_smem), max_mma_kv_reg);
  constexpr uint32_t kMaxMmaKV = (HEAD_DIM == 256u) ? ((CTA_TILE_Q == 16u) ? 1u : 2u) : 8u;

  constexpr bool kValid8 = (kMaxMmaKV >= 8u) &&
                           !KernelTraits<MASK_MODE, false, CTA_TILE_Q, NUM_MMA_Q, 8u, NUM_MMA_D,
                                         NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeKV, DTypeKV,
                                         DTypeO, IdType>::IsInvalid();
  constexpr bool kValid4 = (kMaxMmaKV >= 4u) &&
                           !KernelTraits<MASK_MODE, false, CTA_TILE_Q, NUM_MMA_Q, 4u, NUM_MMA_D,
                                         NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeKV, DTypeKV,
                                         DTypeO, IdType>::IsInvalid();
  constexpr bool kValid2 = (kMaxMmaKV >= 2u) &&
                           !KernelTraits<MASK_MODE, false, CTA_TILE_Q, NUM_MMA_Q, 2u, NUM_MMA_D,
                                         NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeKV, DTypeKV,
                                         DTypeO, IdType>::IsInvalid();
  constexpr bool kValid1 = !KernelTraits<MASK_MODE, false, CTA_TILE_Q, NUM_MMA_Q, 1u, NUM_MMA_D,
                                         NUM_WARPS_Q, NUM_WARPS_KV, DTypeQ, DTypeKV, DTypeKV,
                                         DTypeO, IdType>::IsInvalid();

  if constexpr (kValid8) {
    if (max_mma_kv >= 8u) {
      return launch_ragged_fa2_mma_kv<CTA_TILE_Q, HEAD_DIM, MASK_MODE, 8u>(
          params, tmp_v, tmp_s, max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid4) {
    if (max_mma_kv >= 4u) {
      return launch_ragged_fa2_mma_kv<CTA_TILE_Q, HEAD_DIM, MASK_MODE, 4u>(
          params, tmp_v, tmp_s, max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid2) {
    if (max_mma_kv >= 2u) {
      return launch_ragged_fa2_mma_kv<CTA_TILE_Q, HEAD_DIM, MASK_MODE, 2u>(
          params, tmp_v, tmp_s, max_smem_per_block_optin, stream);
    }
  }
  if constexpr (kValid1) {
    return launch_ragged_fa2_mma_kv<CTA_TILE_Q, HEAD_DIM, MASK_MODE, 1u>(
        params, tmp_v, tmp_s, max_smem_per_block_optin, stream);
  }
  return cudaErrorInvalidConfiguration;
}

}  // namespace fa2_sm87
