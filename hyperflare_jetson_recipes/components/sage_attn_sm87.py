# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 SageAttention v1 (INT8 QK / BF16 V, HEAD_DIM=128) for bidirectional attention.

Provides:
  - CUDA-graph-capturable and Ignition-export-clean `@torch.library.custom_op`
    `flare_sm87::sage_attn_hd128_bf16_out` operating on caller-allocated scratch
  - `SageAttnSM87Workspace` backed by `ignition.preparation.persistent.persistent_empty`
  - Allocating convenience wrapper `sage_attn_hd128_bf16` allocating output and
    scratch tensors in Python so TorchInductor can pool temporaries.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import math
from pathlib import Path
import sys

import torch
from torch.utils.cpp_extension import load as load_cpp_extension

from ignition.preparation.persistent import persistent_empty

SAGE_HEAD_DIM = 128
SAGE_BK = 64
_EXT_NAME = "hyperflare_sage_sm87_cuda"


@lru_cache(maxsize=1)
def _sage_sm87_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "sage_attn_sm87.cu"
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    try:
        mod = importlib.import_module(_EXT_NAME)
        if getattr(mod, "SOURCE_SHA256", None) == src_sha:
            return mod
        sys.modules.pop(_EXT_NAME, None)
    except ImportError:
        pass
    return load_cpp_extension(
        name=_EXT_NAME,
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )


@torch.library.custom_op(
    "flare_sm87::sage_attn_hd128_bf16_out",
    mutates_args=("out", "q_q8", "k_q8", "q_scale", "k_scale", "k_mean"),
)
def op_sage_attn_hd128_bf16_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    q_q8: torch.Tensor,
    k_q8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    k_mean: torch.Tensor,
    valid_k_len: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> None:
    _sage_sm87_ext().sage_attn_hd128_bf16_out(
        q,
        k,
        v,
        out,
        q_q8,
        k_q8,
        q_scale,
        k_scale,
        k_mean,
        valid_k_len,
        (1.0 / math.sqrt(SAGE_HEAD_DIM)) if sm_scale is None else float(sm_scale),
    )


@op_sage_attn_hd128_bf16_out.register_fake
def _fake_sage_attn_hd128_bf16_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    q_q8: torch.Tensor,
    k_q8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    k_mean: torch.Tensor,
    valid_k_len: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> None:
    return None


def sage_attn_hd128_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    valid_k_len: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """SM87 SageAttention v1 (INT8 QK / BF16 V, HEAD_DIM=128) bidirectional attention.

    Args:
        q: Query tensor `[B, H, Sq, 128]` (bfloat16, CUDA).
        k: Key tensor `[B, H, Sk, 128]` (bfloat16, CUDA).
        v: Value tensor `[B, H, Sk, 128]` (bfloat16, CUDA).
        valid_k_len: Optional 0D/1D single-element int32/int64 CUDA tensor specifying the active
            key prefix length `[0, valid_k_len)` (CUDA-graph-capturable, zero host sync).
        sm_scale: Optional attention scale; defaults to `1 / sqrt(128)`.
    """
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    B, H, Sq, _ = q_c.shape
    Sk = k_c.shape[2]
    num_k_tiles = (Sk + SAGE_BK - 1) // SAGE_BK
    device = q_c.device

    out = torch.empty(q_c.shape, dtype=torch.bfloat16, device=device)
    q_q8 = torch.empty(q_c.shape, dtype=torch.int8, device=device)
    k_q8 = torch.empty(k_c.shape, dtype=torch.int8, device=device)
    q_scale = torch.empty((B, H, Sq), dtype=torch.float32, device=device)
    k_scale = torch.empty((B, H, num_k_tiles), dtype=torch.float32, device=device)
    k_mean = torch.empty((B, H, SAGE_HEAD_DIM), dtype=torch.float32, device=device)

    op_sage_attn_hd128_bf16_out(
        q_c,
        k_c,
        v_c,
        out,
        q_q8,
        k_q8,
        q_scale,
        k_scale,
        k_mean,
        valid_k_len,
        sm_scale,
    )
    return out


class SageAttnSM87Workspace:
    """Reusable persistent scratch buffers for zero-allocation SM87 SageAttention calls.

    Backed by flat 1D allocations from `persistent_empty` so sub-capacity `(B, H, Sq, Sk)`
    views remain contiguous and accounted for in Ignition's persistent arena budget.
    """

    def __init__(
        self,
        batch_size: int,
        num_heads: int,
        max_sq: int,
        max_sk: int,
        device: torch.device,
    ) -> None:
        max_bh = batch_size * num_heads
        max_k_tiles = (max_sk + SAGE_BK - 1) // SAGE_BK
        self.max_bh = max_bh
        self.max_sq = max_sq
        self.max_sk = max_sk
        self._q_q8_buf = persistent_empty((max_bh * max_sq * SAGE_HEAD_DIM,), torch.int8, device)
        self._k_q8_buf = persistent_empty((max_bh * max_sk * SAGE_HEAD_DIM,), torch.int8, device)
        self._q_scale_buf = persistent_empty((max_bh * max_sq,), torch.float32, device)
        self._k_scale_buf = persistent_empty((max_bh * max_k_tiles,), torch.float32, device)
        self._k_mean_buf = persistent_empty((max_bh * SAGE_HEAD_DIM,), torch.float32, device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self._q_q8_buf,
            self._k_q8_buf,
            self._q_scale_buf,
            self._k_scale_buf,
            self._k_mean_buf,
        )

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        *,
        valid_k_len: torch.Tensor | None = None,
        sm_scale: float | None = None,
    ) -> torch.Tensor:
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        B, H, Sq, _ = q.shape
        Sk = k.shape[2]
        bh = B * H
        num_k_tiles = (Sk + SAGE_BK - 1) // SAGE_BK
        if bh > self.max_bh or Sq > self.max_sq or Sk > self.max_sk:
            raise ValueError(
                f"Input (B*H={bh}, Sq={Sq}, Sk={Sk}) exceeds workspace capacity "
                f"(max_bh={self.max_bh}, max_sq={self.max_sq}, max_sk={self.max_sk})"
            )
        q_q8 = self._q_q8_buf[: bh * Sq * SAGE_HEAD_DIM].view(B, H, Sq, SAGE_HEAD_DIM)
        k_q8 = self._k_q8_buf[: bh * Sk * SAGE_HEAD_DIM].view(B, H, Sk, SAGE_HEAD_DIM)
        q_scale = self._q_scale_buf[: bh * Sq].view(B, H, Sq)
        k_scale = self._k_scale_buf[: bh * num_k_tiles].view(B, H, num_k_tiles)
        k_mean = self._k_mean_buf[: bh * SAGE_HEAD_DIM].view(B, H, SAGE_HEAD_DIM)
        op_sage_attn_hd128_bf16_out(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            out,
            q_q8,
            k_q8,
            q_scale,
            k_scale,
            k_mean,
            valid_k_len,
            sm_scale,
        )
        return out
