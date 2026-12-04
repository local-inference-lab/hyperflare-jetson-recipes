# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton execution kernels for Gemma 4 decoder and Assistant shortlist."""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl

from hyperflare_jetson_recipes.components.draft_sampling import _candidate_positions, _orderable
from hyperflare_jetson_recipes.components.sparse_verification import _kth_radix256_bf16


def _require_bf16_contiguous(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous BF16, got {tensor.dtype} stride={tensor.stride()}")


@triton.jit
def _fused_rmsnorm_add_norm_kernel(
    X, Residual, WPost, Scalar, WNext, OutHidden, OutNormed,
    eps, HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
    HAS_SCALAR: tl.constexpr, HAS_NEXT_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < HIDDEN
    off = row.to(tl.int64) * HIDDEN + col

    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(WPost + col, mask=mask, other=0.0).to(tl.float32)
    rstd1 = tl.math.rsqrt(tl.sum(x * x, 0) / HIDDEN + eps)
    normed_post = (x * rstd1 * w_post).to(tl.bfloat16)

    res = tl.load(Residual + off, mask=mask, other=0.0).to(tl.bfloat16)
    hidden = (res.to(tl.float32) + normed_post.to(tl.float32)).to(tl.bfloat16)
    if HAS_SCALAR:
        sc = tl.load(Scalar).to(tl.bfloat16).to(tl.float32)
        hidden = (hidden.to(tl.float32) * sc).to(tl.bfloat16)
    tl.store(OutHidden + off, hidden, mask=mask)

    if HAS_NEXT_NORM:
        h_f32 = tl.where(mask, hidden.to(tl.float32), 0.0)
        w_next = tl.load(WNext + col, mask=mask, other=0.0).to(tl.float32)
        rstd2 = tl.math.rsqrt(tl.sum(h_f32 * h_f32, 0) / HIDDEN + eps)
        normed_next = (h_f32 * rstd2 * w_next).to(tl.bfloat16)
        tl.store(OutNormed + off, normed_next, mask=mask)


def fused_rmsnorm_add(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps: float,
    *,
    scalar: torch.Tensor | None = None,
    w_next: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused ``hidden = (residual + rmsnorm(x, w_post)) * scalar`` and optional ``rmsnorm(hidden, w_next)``."""
    _require_bf16_contiguous(x, "x")
    _require_bf16_contiguous(residual, "residual")
    _require_bf16_contiguous(w_post, "w_post")
    if x.ndim != 2 or x.shape[1] <= 0 or residual.shape != x.shape or w_post.shape != (x.shape[1],):
        raise ValueError("fused_rmsnorm_add requires matching 2D [tokens, hidden] tensors and 1D weight")
    if residual.device != x.device or w_post.device != x.device:
        raise ValueError("fused_rmsnorm_add requires all tensors on the same device")
    if scalar is not None:
        if scalar.numel() != 1 or scalar.dtype not in (torch.bfloat16, torch.float32) or scalar.device != x.device:
            raise ValueError("scalar must be a 1-element BF16/FP32 tensor on the same device as x")
    if w_next is not None:
        _require_bf16_contiguous(w_next, "w_next")
        if w_next.shape != (x.shape[1],) or w_next.device != x.device:
            raise ValueError("w_next shape and device must match x")
    tokens, hidden = x.shape
    block = triton.next_power_of_2(hidden)
    out_hidden = torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device)
    # Use a distinct 1-element dummy buffer when w_next is None so wrap_triton never sees OutHidden/OutNormed alias.
    out_normed = (
        torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device)
        if w_next is not None
        else torch.empty((1,), dtype=residual.dtype, device=residual.device)
    )
    scalar_arg = w_post if scalar is None else scalar
    wnext_arg = w_post if w_next is None else w_next
    warps = 8 if block >= 2048 else 4
    torch.library.wrap_triton(_fused_rmsnorm_add_norm_kernel)[(tokens,)](
        x, residual, w_post, scalar_arg, wnext_arg, out_hidden, out_normed,
        float(eps), HIDDEN=hidden, BLOCK=block,
        HAS_SCALAR=scalar is not None, HAS_NEXT_NORM=w_next is not None,
        num_warps=warps,
    )
    return out_hidden, (out_normed if w_next is not None else None)


@triton.jit
def _draft_topk_clusters_kernel(
    CentroidLogits, TopClusters,
    NUM_CENTROIDS: tl.constexpr, TOP_C: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    inside = idx < NUM_CENTROIDS
    s = tl.load(CentroidLogits + row.to(tl.int64) * NUM_CENTROIDS + idx, mask=inside, other=-float("inf")).to(tl.float32)
    ordered = tl.where(inside, _orderable(s), -2147483648)
    pivot = _kth_radix256_bf16(ordered, TOP_C)
    pos, take, _ = _candidate_positions(ordered, pivot, inside, TOP_C)
    tl.store(TopClusters + row.to(tl.int64) * TOP_C + pos, idx.to(tl.int64), mask=take)


@triton.jit
def _draft_cluster_gemv_kernel(
    HeadIn, TopClusters, HeadWeight, ClusterScores,
    TOP_C: tl.constexpr, CLUSTER_SIZE: tl.constexpr,
    H: tl.constexpr, H_BLOCK: tl.constexpr, TILE_R: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    cluster = tl.load(TopClusters + row.to(tl.int64) * TOP_C + cid).to(tl.int64)
    col = tl.arange(0, H_BLOCK)
    col_mask = col < H
    x = tl.load(HeadIn + row.to(tl.int64) * H + col, mask=col_mask, other=0.0).to(tl.float32)

    r_base = cluster * CLUSTER_SIZE
    out_base = (row.to(tl.int64) * TOP_C + cid) * CLUSTER_SIZE
    for r0 in tl.static_range(0, CLUSTER_SIZE, TILE_R):
        r = r0 + tl.arange(0, TILE_R)
        r_mask = r < CLUSTER_SIZE
        w = tl.load(
            HeadWeight + (r_base + r[:, None]) * H + col[None, :],
            mask=r_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1).to(tl.bfloat16)
        tl.store(ClusterScores + out_base + r, acc, mask=r_mask)


@triton.jit
def _draft_shortlist_topk64_kernel(
    ClusterScores, TopClusters, TokenOrdering, OutScores, OutIds,
    softcap, TOP_C: tl.constexpr, CLUSTER_SIZE: tl.constexpr,
    TOTAL: tl.constexpr, TOTAL_BLOCK: tl.constexpr, K: tl.constexpr, HAS_SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, TOTAL_BLOCK)
    inside = idx < TOTAL
    s = tl.load(ClusterScores + row.to(tl.int64) * TOTAL + idx, mask=inside, other=-float("inf")).to(tl.float32)
    ordered = tl.where(inside, _orderable(s), -2147483648)
    pivot = _kth_radix256_bf16(ordered, K)
    pos, take, _ = _candidate_positions(ordered, pivot, inside, K)

    cid = tl.where(take, idx // CLUSTER_SIZE, 0)
    local_r = tl.where(take, idx % CLUSTER_SIZE, 0)
    cluster = tl.load(TopClusters + row.to(tl.int64) * TOP_C + cid, mask=take, other=0)
    orig_id = tl.load(TokenOrdering + cluster * CLUSTER_SIZE + local_r, mask=take, other=0)
    if HAS_SOFTCAP:
        s = tl.where(take, softcap * tl.extra.cuda.libdevice.tanh(s / softcap), s)

    tl.store(OutScores + row.to(tl.int64) * K + pos, s, mask=take)
    tl.store(OutIds + row.to(tl.int64) * K + pos, orig_id.to(tl.int64), mask=take)


def fused_draft_shortlist(
    head_in: torch.Tensor,
    centroid_logits: torch.Tensor,
    head_weight: torch.Tensor,
    token_ordering: torch.Tensor,
    *,
    softcap: float,
    num_centroids: int,
    cluster_size: int,
    top_clusters_k: int,
    shortlist_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused centroid top-K + direct cluster GEMV + 2-pass BF16 radix top-64 shortlist + softcap."""
    _require_bf16_contiguous(head_in, "head_in")
    _require_bf16_contiguous(centroid_logits, "centroid_logits")
    _require_bf16_contiguous(head_weight, "head_weight")
    if not token_ordering.is_contiguous() or token_ordering.dtype != torch.int64:
        raise ValueError("token_ordering must be contiguous int64")
    if head_in.ndim != 2:
        raise ValueError("head_in must be 2D [batch, hidden]")
    batch, hidden = head_in.shape
    if batch <= 0 or hidden <= 0 or cluster_size <= 0:
        raise ValueError("batch, hidden, and cluster_size must be positive")
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError(f"softcap must be finite and non-negative, got {softcap}")
    device = head_in.device
    if centroid_logits.device != device or head_weight.device != device or token_ordering.device != device:
        raise ValueError("fused_draft_shortlist requires all tensors on the same device")
    total = top_clusters_k * cluster_size
    if not (0 < top_clusters_k <= num_centroids) or not (0 < shortlist_k <= total):
        raise ValueError("invalid shortlist geometry")
    if centroid_logits.shape != (batch, num_centroids):
        raise ValueError("centroid_logits shape mismatch")
    if head_weight.shape != (num_centroids * cluster_size, hidden) or token_ordering.shape != (num_centroids * cluster_size,):
        raise ValueError("head_weight or token_ordering shape mismatch")
    top_clusters = torch.empty((batch, top_clusters_k), dtype=torch.int64, device=device)
    cluster_scores = torch.empty((batch, total), dtype=torch.bfloat16, device=device)
    out_scores = torch.empty((batch, shortlist_k), dtype=torch.float32, device=device)
    out_ids = torch.empty((batch, shortlist_k), dtype=torch.int64, device=device)

    torch.library.wrap_triton(_draft_topk_clusters_kernel)[(batch,)](
        centroid_logits, top_clusters,
        NUM_CENTROIDS=num_centroids, TOP_C=top_clusters_k, BLOCK=triton.next_power_of_2(num_centroids),
        num_warps=4,
    )
    torch.library.wrap_triton(_draft_cluster_gemv_kernel)[(batch, top_clusters_k)](
        head_in, top_clusters, head_weight, cluster_scores,
        TOP_C=top_clusters_k, CLUSTER_SIZE=cluster_size,
        H=hidden, H_BLOCK=triton.next_power_of_2(hidden), TILE_R=16,
        num_warps=4,
    )
    torch.library.wrap_triton(_draft_shortlist_topk64_kernel)[(batch,)](
        cluster_scores, top_clusters, token_ordering, out_scores, out_ids,
        float(softcap), TOP_C=top_clusters_k, CLUSTER_SIZE=cluster_size,
        TOTAL=total, TOTAL_BLOCK=triton.next_power_of_2(total), K=shortlist_k, HAS_SOFTCAP=softcap > 0.0,
        num_warps=4,
    )
    return out_scores, out_ids
