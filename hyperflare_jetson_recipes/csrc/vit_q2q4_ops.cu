// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 vectorized packing and BF16 dequantization kernels for minimal Q2_K16 (2.625 bpp)
// and Q4_A64 (4.50 bpp) asymmetric vision-tower projections.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {

// ---------------------------------------------------------------------------
// 1. Q2_K16 (2.625 bpp): 256-weight superblocks = 16 groups of 16 2-bit codes
//    qs:        int32[N * n_sb * 16]      (1 uint32 = 16 x 2-bit unsigned codes)
//    sc_m:      uint8[N * n_sb * 16]      (low nibble: d_q in [0..15]; high nibble: m_q+7 in [0..14])
//    sb_scales: float16[N * n_sb * 2]     (pairs [d_sb, m_sb] per 256-weight superblock)
// ---------------------------------------------------------------------------

__global__ void pack_q2_k16_kernel(
    const uint8_t * __restrict__ q_u8,
    const uint8_t * __restrict__ dq_u8,
    const int8_t  * __restrict__ mq_s8,
    uint32_t      * __restrict__ qs_out,
    uint8_t       * __restrict__ sc_m_out,
    const int64_t total_g16
) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_g16) return;

    const uint8_t * src = q_u8 + g * 16;
    uint32_t packed = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        packed |= ((uint32_t)(src[k] & 3u)) << (2 * k);
    }
    qs_out[g] = packed;

    const uint32_t dq = (uint32_t)(dq_u8[g] & 0xFu);
    const uint32_t mq = (uint32_t)((mq_s8[g] + 7) & 0xFu);
    sc_m_out[g] = (uint8_t)(dq | (mq << 4));
}

__launch_bounds__(256)
__global__ void q2_k16_dequant_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const uint8_t  * __restrict__ sc_m,
    const __half2  * __restrict__ sb_scales,
    __nv_bfloat16  * __restrict__ out,
    const int64_t N,
    const int64_t K_out,
    const int64_t n_sb
) {
    const int64_t n_g16_pad = n_sb * 16;
    const int64_t total = N * n_g16_pad;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int64_t row = tid / n_g16_pad;
    const int64_t g16 = tid - row * n_g16_pad;
    const int64_t col = g16 * 16;
    if (col >= K_out) return;

    const uint32_t w = __ldg(qs + tid);
    const uint8_t sm = __ldg(sc_m + tid);
    const __half2 sbm = __ldg(sb_scales + row * n_sb + (g16 >> 4));
    const float d_sb = __low2float(sbm);
    const float m_sb = __high2float(sbm);
    const float d = (float)(sm & 0xFu) * d_sb;
    const float m = (float)((int)(sm >> 4) - 7) * m_sb;

    const __nv_bfloat16 lut[4] = {
        __float2bfloat16(m),
        __float2bfloat16(m + d),
        __float2bfloat16(m + 2.0f * d),
        __float2bfloat16(m + 3.0f * d),
    };

    __nv_bfloat16 * dst = out + row * K_out + col;
    if (col + 16 <= K_out && (((uintptr_t)dst & 15u) == 0u)) {
        uint4 v0, v1;
        __nv_bfloat16 * p0 = reinterpret_cast<__nv_bfloat16 *>(&v0);
        __nv_bfloat16 * p1 = reinterpret_cast<__nv_bfloat16 *>(&v1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p0[k] = lut[(w >> (2 * k)) & 3u];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p1[k] = lut[(w >> (16 + 2 * k)) & 3u];
        }
        uint4 * dst_u4 = reinterpret_cast<uint4 *>(dst);
        dst_u4[0] = v0;
        dst_u4[1] = v1;
    } else {
        const int rem = (int)min((int64_t)16, K_out - col);
        for (int k = 0; k < rem; ++k) {
            dst[k] = lut[(w >> (2 * k)) & 3u];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q4_A64 (4.50 bpp): 64-weight asymmetric blocks ({0..15}*d + m, FP16 d & m)
//    qs: int32[N * n_b64 * 8]   (1 uint32 = 8 x 4-bit unsigned codes)
//    dm: float16[N * n_b64 * 2] (pairs [d, m] per 64-weight block)
// ---------------------------------------------------------------------------

__global__ void pack_q4_a64_kernel(
    const uint8_t * __restrict__ q_u8,
    uint32_t      * __restrict__ qs_out,
    const int64_t total_g8
) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_g8) return;

    const uint8_t * src = q_u8 + g * 8;
    uint32_t packed = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed |= ((uint32_t)(src[k] & 0xFu)) << (4 * k);
    }
    qs_out[g] = packed;
}

__launch_bounds__(256)
__global__ void q4_a64_dequant_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const __half2  * __restrict__ dm,
    __nv_bfloat16  * __restrict__ out,
    const int64_t N,
    const int64_t K_out,
    const int64_t n_b64
) {
    const int64_t n_g8_pad = n_b64 * 8;
    const int64_t total = N * n_g8_pad;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int64_t row = tid / n_g8_pad;
    const int64_t g8 = tid - row * n_g8_pad;
    const int64_t col = g8 * 8;
    if (col >= K_out) return;

    const uint32_t w = __ldg(qs + tid);
    const __half2 dm_v = __ldg(dm + row * n_b64 + (g8 >> 3));
    const float d = __low2float(dm_v);
    const float m = __high2float(dm_v);

    __nv_bfloat16 * dst = out + row * K_out + col;
    if (col + 8 <= K_out && (((uintptr_t)dst & 15u) == 0u)) {
        uint4 v0;
        __nv_bfloat16 * p0 = reinterpret_cast<__nv_bfloat16 *>(&v0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p0[k] = __float2bfloat16(fmaf((float)((w >> (4 * k)) & 0xFu), d, m));
        }
        *reinterpret_cast<uint4 *>(dst) = v0;
    } else {
        const int rem = (int)min((int64_t)8, K_out - col);
        for (int k = 0; k < rem; ++k) {
            dst[k] = __float2bfloat16(fmaf((float)((w >> (4 * k)) & 0xFu), d, m));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. In-place BF16 row bias add (avoids cuBLASLt addmm workspace retention)
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void vit_bias_add_inplace_bf16_kernel(
    __nv_bfloat16 * __restrict__ x,
    const __nv_bfloat16 * __restrict__ bias,
    const int64_t M,
    const int64_t N
) {
    const int64_t n_vec = N >> 3;
    const int64_t total = M * n_vec;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t row = idx / n_vec;
    const int64_t col_v = idx - row * n_vec;
    uint4 * xv = reinterpret_cast<uint4 *>(x + row * N) + col_v;
    const uint4 * bv = reinterpret_cast<const uint4 *>(bias) + col_v;

    uint4 x4 = *xv;
    const uint4 b4 = __ldg(bv);
    __nv_bfloat162 * x2 = reinterpret_cast<__nv_bfloat162 *>(&x4);
    const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&b4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(x2[k]);
        const float2 bf = __bfloat1622float2(b2[k]);
        x2[k] = __float22bfloat162_rn(make_float2(xf.x + bf.x, xf.y + bf.y));
    }
    *xv = x4;
}

// ---------------------------------------------------------------------------
// 4. Fused ViT bias + 2D RoPE + 72 -> 128 head-dim zero-padding (0 B temp)
// ---------------------------------------------------------------------------
__launch_bounds__(128)
__global__ void vit_rope_pad_72_to_128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,     // [N, H * 72]
    const __nv_bfloat16 * __restrict__ bias,    // [H * 72]
    const float * __restrict__ cos_buf,         // [N, 72]
    const float * __restrict__ sin_buf,         // [N, 72]
    __nv_bfloat16 * __restrict__ dst_pad,       // [N, H, 128]
    const int H,
    const bool apply_rope
) {
    constexpr int D = 72;
    constexpr int HALF = 36;
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127

    __nv_bfloat16 * out_row = dst_pad + ((int64_t)n * H + h) * 128;
    if (d >= D) {
        out_row[d] = __float2bfloat16(0.0f);
        return;
    }

    const int64_t hd_off = (int64_t)h * D;
    const __nv_bfloat16 * s_row = src + (int64_t)n * (H * D) + hd_off;
    float v = __bfloat162float(__ldg(s_row + d)) + __bfloat162float(__ldg(bias + hd_off + d));
    if (apply_rope) {
        const int mate = (d < HALF) ? (d + HALF) : (d - HALF);
        const float vm = __bfloat162float(__ldg(s_row + mate)) + __bfloat162float(__ldg(bias + hd_off + mate));
        const float c = __ldg(cos_buf + (int64_t)n * D + d);
        const float s = __ldg(sin_buf + (int64_t)n * D + d);
        v = (d < HALF) ? (v * c - vm * s) : (v * c + vm * s);
    }
    out_row[d] = __float2bfloat16(v);
}

}  // namespace

void pack_q2_k16(
    torch::Tensor q_u8,
    torch::Tensor dq_u8,
    torch::Tensor mq_s8,
    torch::Tensor qs_out,
    torch::Tensor sc_m_out
) {
    TORCH_CHECK(q_u8.is_cuda() && q_u8.is_contiguous() && q_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(dq_u8.is_cuda() && dq_u8.is_contiguous() && dq_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(mq_s8.is_cuda() && mq_s8.is_contiguous() && mq_s8.scalar_type() == torch::kInt8);
    TORCH_CHECK(qs_out.is_cuda() && qs_out.is_contiguous() && qs_out.scalar_type() == torch::kInt32);
    TORCH_CHECK(sc_m_out.is_cuda() && sc_m_out.is_contiguous() && sc_m_out.scalar_type() == torch::kUInt8);

    const int64_t total_g16 = dq_u8.numel();
    TORCH_CHECK(q_u8.numel() == total_g16 * 16);
    TORCH_CHECK(mq_s8.numel() == total_g16);
    TORCH_CHECK(qs_out.numel() == total_g16);
    TORCH_CHECK(sc_m_out.numel() == total_g16);

    const int threads = 256;
    const int blocks = (int)((total_g16 + threads - 1) / threads);
    auto stream = c10::cuda::getCurrentCUDAStream(q_u8.device().index()).stream();
    pack_q2_k16_kernel<<<blocks, threads, 0, stream>>>(
        q_u8.data_ptr<uint8_t>(),
        dq_u8.data_ptr<uint8_t>(),
        mq_s8.data_ptr<int8_t>(),
        reinterpret_cast<uint32_t *>(qs_out.data_ptr<int32_t>()),
        sc_m_out.data_ptr<uint8_t>(),
        total_g16
    );
}

void q2_k16_dequant_bf16(
    torch::Tensor qs,
    torch::Tensor sc_m,
    torch::Tensor sb_scales,
    torch::Tensor out,
    int64_t n_sb
) {
    TORCH_CHECK(qs.is_cuda() && qs.is_contiguous() && qs.scalar_type() == torch::kInt32);
    TORCH_CHECK(sc_m.is_cuda() && sc_m.is_contiguous() && sc_m.scalar_type() == torch::kUInt8);
    TORCH_CHECK(sb_scales.is_cuda() && sb_scales.is_contiguous() && sb_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 && out.dim() == 2);

    const int64_t N = out.size(0);
    const int64_t K_out = out.size(1);
    TORCH_CHECK(n_sb > 0 && n_sb * 256 >= K_out);
    TORCH_CHECK(qs.numel() >= N * n_sb * 16);
    TORCH_CHECK(sc_m.numel() >= N * n_sb * 16);
    TORCH_CHECK(sb_scales.numel() >= N * n_sb * 2);

    const int64_t total = N * n_sb * 16;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = c10::cuda::getCurrentCUDAStream(out.device().index()).stream();
    q2_k16_dequant_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr<int32_t>()),
        sc_m.data_ptr<uint8_t>(),
        reinterpret_cast<const __half2 *>(sb_scales.data_ptr<at::Half>()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()),
        N, K_out, n_sb
    );
}

void pack_q4_a64(torch::Tensor q_u8, torch::Tensor qs_out) {
    TORCH_CHECK(q_u8.is_cuda() && q_u8.is_contiguous() && q_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(qs_out.is_cuda() && qs_out.is_contiguous() && qs_out.scalar_type() == torch::kInt32);

    const int64_t total_g8 = qs_out.numel();
    TORCH_CHECK(q_u8.numel() == total_g8 * 8);

    const int threads = 256;
    const int blocks = (int)((total_g8 + threads - 1) / threads);
    auto stream = c10::cuda::getCurrentCUDAStream(q_u8.device().index()).stream();
    pack_q4_a64_kernel<<<blocks, threads, 0, stream>>>(
        q_u8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(qs_out.data_ptr<int32_t>()),
        total_g8
    );
}

void q4_a64_dequant_bf16(
    torch::Tensor qs,
    torch::Tensor dm,
    torch::Tensor out,
    int64_t n_b64
) {
    TORCH_CHECK(qs.is_cuda() && qs.is_contiguous() && qs.scalar_type() == torch::kInt32);
    TORCH_CHECK(dm.is_cuda() && dm.is_contiguous() && dm.scalar_type() == torch::kFloat16);
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 && out.dim() == 2);

    const int64_t N = out.size(0);
    const int64_t K_out = out.size(1);
    TORCH_CHECK(n_b64 > 0 && n_b64 * 64 >= K_out);
    TORCH_CHECK(qs.numel() >= N * n_b64 * 8);
    TORCH_CHECK(dm.numel() >= N * n_b64 * 2);

    const int64_t total = N * n_b64 * 8;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = c10::cuda::getCurrentCUDAStream(out.device().index()).stream();
    q4_a64_dequant_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr<int32_t>()),
        reinterpret_cast<const __half2 *>(dm.data_ptr<at::Half>()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()),
        N, K_out, n_b64
    );
}

void vit_bias_add_inplace_bf16(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16 && bias.dim() == 1);
    const int64_t M = x.size(0);
    const int64_t N = x.size(1);
    TORCH_CHECK(bias.size(0) == N && (N & 7) == 0);
    const int64_t total = M * (N >> 3);
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    vit_bias_add_inplace_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(bias.data_ptr<at::BFloat16>()),
        M, N
    );
}

void vit_rope_pad_72_to_128_bf16(
    torch::Tensor src,
    torch::Tensor bias,
    torch::Tensor cos_buf,
    torch::Tensor sin_buf,
    torch::Tensor dst_pad,
    bool apply_rope
) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.scalar_type() == torch::kBFloat16 && src.dim() == 2);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(cos_buf.is_cuda() && cos_buf.is_contiguous() && cos_buf.scalar_type() == torch::kFloat32);
    TORCH_CHECK(sin_buf.is_cuda() && sin_buf.is_contiguous() && sin_buf.scalar_type() == torch::kFloat32);
    TORCH_CHECK(dst_pad.is_cuda() && dst_pad.is_contiguous() && dst_pad.scalar_type() == torch::kBFloat16 && dst_pad.dim() == 3);
    const int N = (int)src.size(0);
    const int H = (int)dst_pad.size(1);
    TORCH_CHECK(src.size(1) == H * 72 && dst_pad.size(0) == N && dst_pad.size(2) == 128);
    auto stream = c10::cuda::getCurrentCUDAStream(src.device().index()).stream();
    dim3 grid((unsigned)N, (unsigned)H);
    vit_rope_pad_72_to_128_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(bias.data_ptr<at::BFloat16>()),
        cos_buf.data_ptr<float>(),
        sin_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(dst_pad.data_ptr<at::BFloat16>()),
        H,
        apply_rope
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_q2_k16", &pack_q2_k16, "Pack group-16 asymmetric Q2_K16 weights");
    m.def("q2_k16_dequant_bf16", &q2_k16_dequant_bf16, "Vectorized Q2_K16 -> BF16 dequantization");
    m.def("pack_q4_a64", &pack_q4_a64, "Pack group-64 asymmetric Q4_A64 weights");
    m.def("q4_a64_dequant_bf16", &q4_a64_dequant_bf16, "Vectorized Q4_A64 -> BF16 dequantization");
    m.def("vit_bias_add_inplace_bf16", &vit_bias_add_inplace_bf16, "In-place BF16 row bias add");
    m.def("vit_rope_pad_72_to_128_bf16", &vit_rope_pad_72_to_128_bf16, "Fused ViT bias + 2D RoPE + 72->128 pad");
}
