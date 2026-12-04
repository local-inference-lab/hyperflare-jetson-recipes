# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native packed PTQ1_0 (1.75 bpp, 28 B / 128) + FWHT-1024 + fused RMSNorm kernels."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension

from ignition.preparation.persistent import persistent_empty


@lru_cache(maxsize=1)
def _ptq1_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "ptq1_0_ops.cu"
    return load_cpp_extension(
        name="hyperflare_ptq1_0_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


@torch.library.custom_op("bonsai::fwht_1024_bf16", mutates_args=("dst",))
def op_fwht_1024_bf16(src: torch.Tensor, signs: torch.Tensor | None, inverse: bool, dst: torch.Tensor) -> None:
    _ptq1_ext().fwht_1024_bf16(src, signs, inverse, dst)


@torch.library.custom_op("bonsai::quantize_q8_1_pt_bf16", mutates_args=("out_q8",))
def op_quantize_q8_1_pt_bf16(x: torch.Tensor, out_q8: torch.Tensor) -> None:
    _ptq1_ext().quantize_q8_1_pt_bf16(x, out_q8)


@torch.library.custom_op("bonsai::quantize_q8_128_pt_bf16", mutates_args=("out_q8",))
def op_quantize_q8_128_pt_bf16(x: torch.Tensor, out_q8: torch.Tensor) -> None:
    _ptq1_ext().quantize_q8_128_pt_bf16(x, out_q8)


@torch.library.custom_op("bonsai::fused_fwht_1024_q8_pt_bf16", mutates_args=("out_q8",))
def op_fused_fwht_1024_q8_pt_bf16(src: torch.Tensor, signs: torch.Tensor | None, out_q8: torch.Tensor) -> None:
    _ptq1_ext().fused_fwht_1024_q8_pt_bf16(src, signs, out_q8)


@torch.library.custom_op("bonsai::ptq1_0_mmvq_bf16", mutates_args=("out",))
def op_ptq1_0_mmvq_bf16(w_ptq1: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _ptq1_ext().ptq1_0_mmvq_bf16(w_ptq1, q8, out, K)


@torch.library.custom_op("bonsai::ptq1_0_mmvq_swiglu_bf16", mutates_args=("out",))
def op_ptq1_0_mmvq_swiglu_bf16(
    up_ptq1: torch.Tensor, gate_ptq1: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int
) -> None:
    _ptq1_ext().ptq1_0_mmvq_swiglu_bf16(up_ptq1, gate_ptq1, q8, out, K)


@torch.library.custom_op("bonsai::ptq1_0_mmvq_swiglu_packed_bf16", mutates_args=("out",))
def op_ptq1_0_mmvq_swiglu_packed_bf16(
    up_gate_ptq1: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int
) -> None:
    _ptq1_ext().ptq1_0_mmvq_swiglu_packed_bf16(up_gate_ptq1, q8, out, K)


@torch.library.custom_op("bonsai::ptq1_0_dequant_bf16", mutates_args=("out",))
def op_ptq1_0_dequant_bf16(w_ptq1: torch.Tensor, out: torch.Tensor) -> None:
    _ptq1_ext().ptq1_0_dequant_bf16(w_ptq1, out)


@torch.library.custom_op("bonsai::ptq2_mmvq_bf16", mutates_args=("out",))
def op_ptq2_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _ptq1_ext().ptq2_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai::ptq2_mmvq_swiglu_bf16", mutates_args=("out",))
def op_ptq2_mmvq_swiglu_bf16(
    up_qs: torch.Tensor, up_scales: torch.Tensor,
    gate_qs: torch.Tensor, gate_scales: torch.Tensor,
    q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _ptq1_ext().ptq2_mmvq_swiglu_bf16(up_qs, up_scales, gate_qs, gate_scales, q8, out, K)


@torch.library.custom_op("bonsai::ptq2_dequant_bf16", mutates_args=("out",))
def op_ptq2_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _ptq1_ext().ptq2_dequant_bf16(qs, scales, out)


@torch.library.custom_op("bonsai::ptq1_0_embedding_bf16", mutates_args=("out",))
def op_ptq1_0_embedding_bf16(w_ptq1: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, vocab_size: int) -> None:
    _ptq1_ext().ptq1_0_embedding_bf16(w_ptq1, ids, out, vocab_size)


@torch.library.custom_op("bonsai::fused_add_rmsnorm_bf16", mutates_args=("hidden", "out"))
def op_fused_add_rmsnorm_bf16(
    hidden: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    _ptq1_ext().fused_add_rmsnorm_bf16(hidden, delta, weight, out, eps)


@torch.library.custom_op("bonsai::fused_add_rrms_bf16", mutates_args=("hidden", "rrms_out"))
def op_fused_add_rrms_bf16(
    hidden: torch.Tensor, delta: torch.Tensor | None, rrms_out: torch.Tensor, eps: float
) -> None:
    _ptq1_ext().fused_add_rrms_bf16(hidden, delta, rrms_out, eps)


@torch.library.custom_op("bonsai::fused_norm_fwht_q8_bf16", mutates_args=("out_q8",))
def op_fused_norm_fwht_q8_bf16(
    hidden: torch.Tensor, rrms_in: torch.Tensor, norm_w: torch.Tensor,
    signs: torch.Tensor | None, out_q8: torch.Tensor,
) -> None:
    _ptq1_ext().fused_norm_fwht_q8_bf16(hidden, rrms_in, norm_w, signs, out_q8)


def q8_pt_bytes(M: int, K: int) -> int:
    """Byte size of v6 odd-padded transposed Q8_1_PT buffer (zero L1 bank conflicts)."""
    cpad = M if (M & 1) else (M + 1)
    return 11 * (K // 128) * cpad * 16


def q8_128_bytes(M: int, K: int) -> int:
    """Byte size of unified Q8_128 buffer (128B data + 8B float2 {d, bias} per 128-elem block)."""
    cpad = M if (M & 1) else (M + 1)
    return (K // 128) * cpad * 136


@torch.library.custom_op("bonsai::fused_gdn_norm_gate_perm_bf16", mutates_args=("out",))
def op_fused_gdn_norm_gate_perm_bf16(
    gdn_out: torch.Tensor, z: torch.Tensor, ssm_norm_w: torch.Tensor, out: torch.Tensor,
    eps: float, num_v_heads: int, num_k_heads: int, permute_grouped: bool,
) -> None:
    _ptq1_ext().fused_gdn_norm_gate_perm_bf16(gdn_out, z, ssm_norm_w, out, eps, num_v_heads, num_k_heads, permute_grouped)


@torch.library.custom_op("bonsai::fused_gdn_norm_gate_perm_fwht_q8", mutates_args=("out_q8",))
def op_fused_gdn_norm_gate_perm_fwht_q8(
    gdn_out: torch.Tensor, z: torch.Tensor, ssm_norm_w: torch.Tensor, signs: torch.Tensor | None,
    out_q8: torch.Tensor, eps: float, num_v_heads: int, num_k_heads: int, permute_grouped: bool,
) -> None:
    _ptq1_ext().fused_gdn_norm_gate_perm_fwht_q8(
        gdn_out, z, ssm_norm_w, signs, out_q8, eps, num_v_heads, num_k_heads, permute_grouped
    )


@torch.library.custom_op("bonsai::fused_attn_sigmoid_gate_fwht_q8", mutates_args=("out_q8",))
def op_fused_attn_sigmoid_gate_fwht_q8(
    attn_out: torch.Tensor, gate: torch.Tensor, signs: torch.Tensor | None, out_q8: torch.Tensor,
) -> None:
    _ptq1_ext().fused_attn_sigmoid_gate_fwht_q8(attn_out, gate, signs, out_q8)


@torch.library.custom_op("bonsai::gdn_recurrent_spec_cuda", mutates_args=("gdn_out", "rec_k", "rec_d", "rec_y"))
def op_gdn_recurrent_spec_cuda(
    conv_out: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
    dt_bias: torch.Tensor, ssm_a: torch.Tensor, ssm_state: torch.Tensor,
    gdn_out: torch.Tensor, rec_k: torch.Tensor, rec_d: torch.Tensor, rec_y: torch.Tensor,
    cu_seqlens_q: torch.Tensor, state_indices: torch.Tensor,
    num_k_heads: int, num_v_heads: int, q_scale: float, eps: float, layer_slot: int = 0,
) -> None:
    _ptq1_ext().gdn_recurrent_spec_cuda(
        conv_out, alpha, beta, dt_bias, ssm_a, ssm_state,
        gdn_out, rec_k, rec_d, rec_y, cu_seqlens_q, state_indices,
        num_k_heads, num_v_heads, q_scale, eps, layer_slot,
    )


@torch.library.custom_op("bonsai::gdn_recurrent_nonspec_cuda", mutates_args=("ssm_state", "gdn_out"))
def op_gdn_recurrent_nonspec_cuda(
    conv_out: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
    dt_bias: torch.Tensor, ssm_a: torch.Tensor, ssm_state: torch.Tensor,
    gdn_out: torch.Tensor, cu_seqlens_q: torch.Tensor, state_indices: torch.Tensor,
    num_k_heads: int, num_v_heads: int, q_scale: float, eps: float,
) -> None:
    _ptq1_ext().gdn_recurrent_nonspec_cuda(
        conv_out, alpha, beta, dt_bias, ssm_a, ssm_state,
        gdn_out, cu_seqlens_q, state_indices, num_k_heads, num_v_heads, q_scale, eps,
    )


@torch.library.custom_op("bonsai::gdn_conv1d_silu_spec_cuda", mutates_args=("out", "rec_x"))
def op_gdn_conv1d_silu_spec_cuda(
    qkv: torch.Tensor, conv_w: torch.Tensor, conv_state: torch.Tensor,
    out: torch.Tensor, rec_x: torch.Tensor,
    cu_seqlens_q: torch.Tensor, state_indices: torch.Tensor, layer_slot: int = 0,
) -> None:
    _ptq1_ext().gdn_conv1d_silu_spec_cuda(qkv, conv_w, conv_state, out, rec_x, cu_seqlens_q, state_indices, layer_slot)


@torch.library.custom_op("bonsai::gdn_conv1d_silu_nonspec_cuda", mutates_args=("conv_state", "out"))
def op_gdn_conv1d_silu_nonspec_cuda(
    qkv: torch.Tensor, conv_w: torch.Tensor, conv_state: torch.Tensor,
    out: torch.Tensor, cu_seqlens_q: torch.Tensor, state_indices: torch.Tensor,
) -> None:
    _ptq1_ext().gdn_conv1d_silu_nonspec_cuda(qkv, conv_w, conv_state, out, cu_seqlens_q, state_indices)


@torch.library.custom_op("bonsai::gdn_commit_conv_cuda", mutates_args=("conv_state",))
def op_gdn_commit_conv_cuda(
    conv_state: torch.Tensor, rec_x: torch.Tensor,
    state_indices: torch.Tensor, emitted_counts: torch.Tensor,
) -> None:
    _ptq1_ext().gdn_commit_conv_cuda(conv_state, rec_x, state_indices, emitted_counts)


@torch.library.custom_op("bonsai::gdn_commit_recurrent_cuda", mutates_args=("ssm_state",))
def op_gdn_commit_recurrent_cuda(
    ssm_state: torch.Tensor, rec_k: torch.Tensor, rec_d: torch.Tensor, rec_y: torch.Tensor,
    state_indices: torch.Tensor, emitted_counts: torch.Tensor,
    num_k_heads: int, num_v_heads: int,
) -> None:
    _ptq1_ext().gdn_commit_recurrent_cuda(
        ssm_state, rec_k, rec_d, rec_y, state_indices, emitted_counts, num_k_heads, num_v_heads,
    )


@torch.library.custom_op("bonsai::gdn_commit_conv_all_cuda", mutates_args=("state_backing",))
def op_gdn_commit_conv_all_cuda(
    state_backing: torch.Tensor, rec_x_all: torch.Tensor,
    state_indices: torch.Tensor, emitted_counts: torch.Tensor,
    conv0_off_b: int, layer_stride_b: int, num_layers: int,
) -> None:
    _ptq1_ext().gdn_commit_conv_all_cuda(
        state_backing, rec_x_all, state_indices, emitted_counts, conv0_off_b, layer_stride_b, num_layers,
    )


@torch.library.custom_op("bonsai::gdn_commit_recurrent_all_cuda", mutates_args=("state_backing",))
def op_gdn_commit_recurrent_all_cuda(
    state_backing: torch.Tensor, rec_k_all: torch.Tensor, rec_d_all: torch.Tensor, rec_y_all: torch.Tensor,
    state_indices: torch.Tensor, emitted_counts: torch.Tensor,
    rec0_off_b: int, layer_stride_b: int, num_layers: int,
    num_k_heads: int, num_v_heads: int,
) -> None:
    _ptq1_ext().gdn_commit_recurrent_all_cuda(
        state_backing, rec_k_all, rec_d_all, rec_y_all, state_indices, emitted_counts,
        rec0_off_b, layer_stride_b, num_layers, num_k_heads, num_v_heads,
    )


@torch.library.custom_op("bonsai::small_bf16_gemv", mutates_args=("out",))
def op_small_bf16_gemv(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    _ptq1_ext().small_bf16_gemv(x, w, out)


@torch.library.custom_op("bonsai::small_bf16_gemv_norm", mutates_args=("out",))
def op_small_bf16_gemv_norm(
    hidden: torch.Tensor, rrms: torch.Tensor, norm_w: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    _ptq1_ext().small_bf16_gemv_norm(hidden, rrms, norm_w, w, out)


@torch.library.custom_op("bonsai::small_q8_g128_gemv", mutates_args=("out",))
def op_small_q8_g128_gemv(
    x: torch.Tensor, w_qs: torch.Tensor, w_scales: torch.Tensor, out: torch.Tensor
) -> None:
    _ptq1_ext().small_q8_g128_gemv(x, w_qs, w_scales, out)


@torch.library.custom_op("bonsai::small_q8_g128_gemv_norm", mutates_args=("out",))
def op_small_q8_g128_gemv_norm(
    hidden: torch.Tensor, rrms: torch.Tensor, norm_w: torch.Tensor,
    w_qs: torch.Tensor, w_scales: torch.Tensor, out: torch.Tensor,
) -> None:
    _ptq1_ext().small_q8_g128_gemv_norm(hidden, rrms, norm_w, w_qs, w_scales, out)


@torch.library.custom_op("bonsai::fused_qk_norm_rope_kv_write_bf16", mutates_args=("q_out", "gate_out", "k_cache", "v_cache"))
def op_fused_qk_norm_rope_kv_write_bf16(
    qkv_all: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    cos_buf: torch.Tensor, sin_buf: torch.Tensor, slots: torch.Tensor,
    q_out: torch.Tensor, gate_out: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    num_heads: int, num_kv_heads: int, eps: float,
) -> None:
    _ptq1_ext().fused_qk_norm_rope_kv_write_bf16(
        qkv_all, q_norm_w, k_norm_w, cos_buf, sin_buf, slots,
        q_out, gate_out, k_cache, v_cache, num_heads, num_kv_heads, eps,
    )


@torch.library.custom_op("bonsai::fused_qk_norm_rope_kv_write_packed_fp8", mutates_args=("q_out", "gate_out", "kv_cache_u8"))
def op_fused_qk_norm_rope_kv_write_packed_fp8(
    qkv_all: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    cos_buf: torch.Tensor, sin_buf: torch.Tensor, slots: torch.Tensor,
    q_out: torch.Tensor, gate_out: torch.Tensor, kv_cache_u8: torch.Tensor,
    layer_idx: int, num_layers: int, page_size: int,
    num_heads: int, num_kv_heads: int, eps: float,
) -> None:
    _ptq1_ext().fused_qk_norm_rope_kv_write_packed_fp8(
        qkv_all, q_norm_w, k_norm_w, cos_buf, sin_buf, slots,
        q_out, gate_out, kv_cache_u8, layer_idx, num_layers, page_size,
        num_heads, num_kv_heads, eps,
    )


@torch.library.custom_op("bonsai::fused_attn_sigmoid_gate_bf16", mutates_args=("out",))
def op_fused_attn_sigmoid_gate_bf16(attn_out: torch.Tensor, gate: torch.Tensor, out: torch.Tensor) -> None:
    _ptq1_ext().fused_attn_sigmoid_gate_bf16(attn_out, gate, out)


@torch.library.custom_op("bonsai::q4_0_mmvq_bf16", mutates_args=("out",))
def op_q4_0_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _ptq1_ext().q4_0_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai::q4_0_mmvq_bf16_guarded", mutates_args=("out",))
def op_q4_0_mmvq_bf16_guarded(
    qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, live_count: torch.Tensor, K: int
) -> None:
    _ptq1_ext().q4_0_mmvq_bf16_guarded(qs, scales, q8, out, live_count, K)


@torch.library.custom_op("bonsai::q4_0_mmvq_swiglu_bf16", mutates_args=("out",))
def op_q4_0_mmvq_swiglu_bf16(
    up_qs: torch.Tensor, up_scales: torch.Tensor,
    gate_qs: torch.Tensor, gate_scales: torch.Tensor,
    q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _ptq1_ext().q4_0_mmvq_swiglu_bf16(up_qs, up_scales, gate_qs, gate_scales, q8, out, K)


@torch.library.custom_op("bonsai::q4_0_dequant_bf16", mutates_args=("out",))
def op_q4_0_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _ptq1_ext().q4_0_dequant_bf16(qs, scales, out)


@torch.library.custom_op("bonsai::fused_mtp_eh_norm_concat_bf16", mutates_args=("out",))
def op_fused_mtp_eh_norm_concat_bf16(
    emb: torch.Tensor, h: torch.Tensor, enorm_w: torch.Tensor, hnorm_w: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    _ptq1_ext().fused_mtp_eh_norm_concat_bf16(emb, h, enorm_w, hnorm_w, out, eps)


class PTQ1Workspace:
    """Configuration for chunked prefill dequantization; all temporaries are allocated in-forward for Inductor."""

    def __init__(self, device: torch.device, *, max_tokens: int, max_k: int, max_dequant_elems: int):
        self.device = device
        self.max_dequant_elems = max_dequant_elems

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return ()


def fwht_1024(
    x: torch.Tensor,
    signs: torch.Tensor | None,
    *,
    inverse: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    op_fwht_1024_bf16(x.contiguous(), signs, inverse, out)
    return out


def fused_add_rmsnorm(
    hidden: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    op_fused_add_rmsnorm_bf16(hidden, delta, weight, out, float(eps))
    return out


def ptq1_0_embedding(
    w_ptq1: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    hidden_size: int,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((ids.numel(), hidden_size), dtype=torch.bfloat16, device=w_ptq1.device)
    op_ptq1_0_embedding_bf16(w_ptq1, ids.contiguous(), out, vocab_size)
    if signs is not None:
        fwht_1024(out, signs, inverse=True, out=out)
    return out


def repack_ptq1_to_ptq2_persistent(w_ptq1_gpu: torch.Tensor, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack a PTQ1_0 GPU tensor into persistent 16B-aligned PTQ2 (qs, scales)."""
    nb = out_features * (in_features // 128)
    qs = persistent_empty((nb * 8,), torch.int32, w_ptq1_gpu.device)
    scales = persistent_empty((nb,), torch.float16, w_ptq1_gpu.device)
    _ptq1_ext().repack_ptq1_to_ptq2(w_ptq1_gpu, qs, scales)
    return qs, scales


def repack_q4_0_persistent(w_q4_gpu: torch.Tensor, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack a GGUF Q4_0 GPU tensor into persistent 16B-aligned Q4_0 (qs, scales)."""
    nb32 = out_features * (in_features // 32)
    qs = persistent_empty((nb32 * 4,), torch.int32, w_q4_gpu.device)
    scales = persistent_empty((nb32,), torch.float16, w_q4_gpu.device)
    _ptq1_ext().repack_q4_0_aligned(w_q4_gpu, qs, scales)
    return qs, scales


class Q4Linear:
    """Aligned Q4_0 linear (zero-SMEM sw8 MMVQ for M <= 8, vectorized dequant + cuBLAS for M > 8)."""

    def __init__(self, qs: torch.Tensor, scales: torch.Tensor, out_features: int, in_features: int, *, workspace: PTQ1Workspace):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_q8: torch.Tensor | None = None,
        live_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        if M <= 8:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_q8
            if q8 is None:
                q8 = torch.empty((q8_pt_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_quantize_q8_1_pt_bf16(x.contiguous(), q8)
            if live_count is not None:
                op_q4_0_mmvq_bf16_guarded(self.qs, self.scales, q8, out, live_count, K)
            else:
                op_q4_0_mmvq_bf16(self.qs, self.scales, q8, out, K)
            return out
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_q4_0_dequant_bf16(self.qs, self.scales, w_bf16)
            return torch.mm(x, w_bf16.t())
        bpr32 = K // 32
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q4_0_dequant_bf16(self.qs[start * bpr32 * 4 : end * bpr32 * 4], self.scales[start * bpr32 : end * bpr32], w_view)
            chunks.append(torch.mm(x, w_view.t()))
        return torch.cat(chunks, dim=1)


class Q4SwiGLU:
    """Fused FFN gate + up + SiLU in one aligned Q4_0 sw8 MMVQ kernel for M <= 8."""

    def __init__(
        self, up_qs: torch.Tensor, up_scales: torch.Tensor,
        gate_qs: torch.Tensor, gate_scales: torch.Tensor,
        out_features: int, in_features: int, *, workspace: PTQ1Workspace,
    ):
        self.up_qs = up_qs
        self.up_scales = up_scales
        self.gate_qs = gate_qs
        self.gate_scales = gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(self, x: torch.Tensor, *, pre_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        if M <= 8:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_q8
            if q8 is None:
                q8 = torch.empty((q8_pt_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_quantize_q8_1_pt_bf16(x.contiguous(), q8)
            op_q4_0_mmvq_swiglu_bf16(self.up_qs, self.up_scales, self.gate_qs, self.gate_scales, q8, out, K)
            return out
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        bpr32 = K // 32
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q4_0_dequant_bf16(self.gate_qs[start * bpr32 * 4 : end * bpr32 * 4], self.gate_scales[start * bpr32 : end * bpr32], w_view)
            gate = torch.mm(x, w_view.t())
            op_q4_0_dequant_bf16(self.up_qs[start * bpr32 * 4 : end * bpr32 * 4], self.up_scales[start * bpr32 : end * bpr32], w_view)
            up = torch.mm(x, w_view.t())
            chunks.append(torch.nn.functional.silu(gate) * up)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


class PTQ1Linear:
    """Native 1.625-bit PTQ1_0 linear (zero-SMEM sw8 MMVQ for M <= 8, LUT+STG128 dequant + cuBLAS for M > 8)."""

    def __init__(
        self,
        data: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
        gdn_v_perm: tuple[int, int, int] | None = None,
    ):
        self.data = data
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace
        self.gdn_v_perm = gdn_v_perm

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 8 or (K % 512 == 0 and K >= 512):
            if out is None:
                out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            if pre_rotated_q8 is not None:
                q8 = pre_rotated_q8
            else:
                src = x
                if self.gdn_v_perm is not None:
                    rep, nk, hd = self.gdn_v_perm
                    src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
                q8 = torch.empty((q8_128_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_1024_q8_pt_bf16(src.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_128_pt_bf16(src.contiguous(), q8)
            op_ptq1_0_mmvq_bf16(self.data, q8, out, K)
            return out

        if pre_rotated_bf16 is not None:
            src = pre_rotated_bf16
        else:
            src = x
            if self.gdn_v_perm is not None:
                rep, nk, hd = self.gdn_v_perm
                src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_1024_bf16(src.contiguous(), self.signs, False, rot)
                src = rot

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_ptq1_0_dequant_bf16(self.data, w_bf16)
            return torch.mm(src, w_bf16.t())
        row_bytes = (K // 128) * 28
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_ptq1_0_dequant_bf16(self.data[start * row_bytes : end * row_bytes], w_view)
            chunks.append(torch.mm(src, w_view.t()))
        return torch.cat(chunks, dim=1)


class PTQ1SwiGLU:
    """Fused FFN gate + up + SiLU projection in one native 1.625-bit row-interleaved PTQ1_0 kernel."""

    def __init__(
        self,
        up_gate_data: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
    ):
        self.up_gate_data = up_gate_data
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 8 or (K % 512 == 0 and K >= 512):
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_rotated_q8
            if q8 is None:
                q8 = torch.empty((q8_128_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_1024_q8_pt_bf16(x.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_128_pt_bf16(x.contiguous(), q8)
            op_ptq1_0_mmvq_swiglu_packed_bf16(self.up_gate_data, q8, out, K)
            return out

        src = pre_rotated_bf16
        if src is None:
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_1024_bf16(x.contiguous(), self.signs, False, rot)
                src = rot
            else:
                src = x
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(32, (max_elems // (2 * K)) & ~31)
        pair_bytes = 2 * (K // 128) * 28
        w_bf16 = torch.empty((2 * min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[: 2 * rows]
            op_ptq1_0_dequant_bf16(self.up_gate_data[start * pair_bytes : end * pair_bytes], w_view)
            ug = torch.mm(src, w_view.t()).view(M, rows, 2)
            chunks.append(torch.nn.functional.silu(ug[:, :, 1]) * ug[:, :, 0])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


class PTQ2Linear:
    """Aligned 2-bit ternary (PTQ2) linear with fused FWHT-1024 + planar Q8_1 decode."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
        gdn_v_perm: tuple[int, int, int] | None = None,
    ):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace
        self.gdn_v_perm = gdn_v_perm

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 8:
            if out is None:
                out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            if pre_rotated_q8 is not None:
                q8 = pre_rotated_q8
            else:
                src = x
                if self.gdn_v_perm is not None:
                    rep, nk, hd = self.gdn_v_perm
                    src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
                q8 = torch.empty((q8_pt_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_1024_q8_pt_bf16(src.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_1_pt_bf16(src.contiguous(), q8)
            op_ptq2_mmvq_bf16(self.qs, self.scales, q8, out, K)
            return out

        # Prefill (M > 8): chunked PTQ2 -> BF16 dequant + cuBLAS Tensor Core GEMM (Inductor-planned temporaries).
        if pre_rotated_bf16 is not None:
            src = pre_rotated_bf16
        else:
            src = x
            if self.gdn_v_perm is not None:
                rep, nk, hd = self.gdn_v_perm
                src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_1024_bf16(src.contiguous(), self.signs, False, rot)
                src = rot

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_ptq2_dequant_bf16(self.qs, self.scales, w_bf16)
            return torch.mm(src, w_bf16.t())
        bpr = K // 128
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_ptq2_dequant_bf16(self.qs[start * bpr * 8 : end * bpr * 8], self.scales[start * bpr : end * bpr], w_view)
            chunks.append(torch.mm(src, w_view.t()))
        return torch.cat(chunks, dim=1)


class PTQ2SwiGLU:
    """Fused FFN gate + up + SiLU projection in one PTQ2 MMVQ kernel for M <= 8."""

    def __init__(
        self,
        up_qs: torch.Tensor,
        up_scales: torch.Tensor,
        gate_qs: torch.Tensor,
        gate_scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
    ):
        self.up_qs = up_qs
        self.up_scales = up_scales
        self.gate_qs = gate_qs
        self.gate_scales = gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
        gate_buf: torch.Tensor | None = None,
        up_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 8:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_rotated_q8
            if q8 is None:
                q8 = torch.empty((q8_pt_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_1024_q8_pt_bf16(x.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_1_pt_bf16(x.contiguous(), q8)
            op_ptq2_mmvq_swiglu_bf16(
                self.up_qs, self.up_scales, self.gate_qs, self.gate_scales, q8, out, K
            )
            return out

        src = pre_rotated_bf16
        if src is None:
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_1024_bf16(x.contiguous(), self.signs, False, rot)
                src = rot
            else:
                src = x
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        bpr = K // 128
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_ptq2_dequant_bf16(self.gate_qs[start * bpr * 8 : end * bpr * 8], self.gate_scales[start * bpr : end * bpr], w_view)
            gate = torch.mm(src, w_view.t())
            op_ptq2_dequant_bf16(self.up_qs[start * bpr * 8 : end * bpr * 8], self.up_scales[start * bpr : end * bpr], w_view)
            up = torch.mm(src, w_view.t())
            chunks.append(torch.nn.functional.silu(gate) * up)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
