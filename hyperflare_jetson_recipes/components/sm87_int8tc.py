# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 INT8 Tensor Core GEMM custom ops, convenience wrappers, and weight packers.

Provides:
  - In-place `@torch.library.custom_op` registrations (`sm87_int8tc::*`) for
    CUDA-graph capture and `torch.compile` / `torch.export` compatibility:
      * `quantize_per_row_s8_bf16_into` (optional fused SmoothQuant per-channel scale)
      * `q8_pc_w8a8_gemm_bf16_into` (per-channel W8A8 IMMA.16832 GEMM)
      * `q4_g128_w4a8_gemm_bf16_into` (group-128 W4A8 IMMA.16832 GEMM)
  - Python allocating convenience wrappers (`quantize_per_row_s8_bf16`,
    `q8_pc_w8a8_gemm_bf16`, `q4_g128_w4a8_gemm_bf16`)
  - Bounded-RAM row-chunked weight packers and unpackers (`pack_q8_pc`,
    `pack_q4_g128` with MSE clipping, `unpack_q4_nibbles`).

Packed Q4 layout `[N, K // 2]` uint8 (`K % 32 == 0`):
  Inside each 32-element K-block (`kb = k // 32`) of row `n`, byte `j` (`0..15`) packs:
    - low  nibble (bits 0..3): `u[n, kb*32 + j]      = q + 8` (`q in [-8, 7]`)
    - high nibble (bits 4..7): `u[n, kb*32 + j + 16] = q + 8` (`q in [-8, 7]`)
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import math
from pathlib import Path
import sys
from typing import Any, Callable

import torch
from torch.utils.cpp_extension import load as load_cpp_extension

_Q4_GROUP_SIZE = 128
_Q4_BLOCK_K = 32
_PACK_ROW_CHUNK = 512
_MSE_MIN_ALPHA = 0.55
_EXT_NAME = "hyperflare_sm87_int8tc_cuda"


@lru_cache(maxsize=1)
def _sm87_int8tc_ext() -> Any:
    src = Path(__file__).resolve().parents[1] / "csrc" / "sm87_int8tc_ops.cu"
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


# ---------------------------------------------------------------------------
# Row-Chunked Weight Packers & Unpackers (bounded FP32 RAM on 8 GiB Jetson)
# ---------------------------------------------------------------------------


def _search_mse_scale(
    blocks: torch.Tensor,
    amax: torch.Tensor,
    *,
    scale_dtype: torch.dtype,
    grid_steps: int,
) -> torch.Tensor:
    """Grid-search per-group symmetric Q4 clipping factor minimizing L2 error."""
    best_err = torch.full_like(amax, float("inf"))
    best_scale = amax * (1.0 / 7.0)
    steps = max(2, int(grid_steps))
    for idx in range(steps):
        alpha = _MSE_MIN_ALPHA + (1.0 - _MSE_MIN_ALPHA) * (idx / (steps - 1))
        cand = amax * (alpha / 7.0)
        cand_eval = cand.to(scale_dtype).float()
        inv = torch.where(cand_eval > 0.0, 1.0 / cand_eval, torch.zeros_like(cand_eval))
        q = torch.round(blocks * inv.unsqueeze(-1)).clamp_(-8.0, 7.0)
        err = ((q * cand_eval.unsqueeze(-1) - blocks) ** 2).mean(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand, best_scale)
    return best_scale


def _pack_s4_split_half(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack int8 values in [-8, 7] of shape [N, K] into split-half uint8 [N, K // 2].

    Every 32-element K-block stores elements [0..15] in low nibbles and [16..31] in high nibbles,
    biased by +8 into [0..15].
    """
    if q_int8.dim() != 2:
        raise ValueError(f"Expected 2D weight tensor [N, K], got shape {tuple(q_int8.shape)}")
    n, k = q_int8.shape
    if k == 0 or (k % _Q4_BLOCK_K) != 0:
        raise ValueError(f"K must be a positive multiple of {_Q4_BLOCK_K}, got {k}")
    u = (q_int8.to(torch.int16) + 8).clamp_(0, 15).to(torch.uint8)
    u_blocks = u.reshape(n, k // _Q4_BLOCK_K, _Q4_BLOCK_K)
    packed = u_blocks[..., :16] | (u_blocks[..., 16:] << 4)
    return packed.reshape(n, k // 2).contiguous()


def unpack_q4_nibbles(w_qs: torch.Tensor) -> torch.Tensor:
    """Unpack split-half Q4 uint8 [N, K // 2] back into signed int8 [N, K] in [-8, 7]."""
    if w_qs.dim() != 2 or w_qs.dtype != torch.uint8:
        raise ValueError(f"Expected 2D uint8 tensor [N, K//2], got {w_qs.dtype} {tuple(w_qs.shape)}")
    n, k_half = w_qs.shape
    if k_half == 0 or (k_half % 16) != 0:
        raise ValueError(f"w_qs second dimension must be a positive multiple of 16, got {k_half}")
    blocks = w_qs.reshape(n, k_half // 16, 16)
    lo = (blocks & 0x0F).to(torch.int16) - 8
    hi = ((blocks >> 4) & 0x0F).to(torch.int16) - 8
    return torch.cat([lo, hi], dim=-1).reshape(n, k_half * 2).to(torch.int8).contiguous()


def pack_q8_pc(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D weight [N, K] to per-channel symmetric INT8 (`w_q8 [N, K] int8, w_scale [N] f32`)."""
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    if k == 0 or (k % _Q4_BLOCK_K) != 0:
        raise ValueError(f"K must be a positive multiple of {_Q4_BLOCK_K}, got {k}")
    w_src = weight.detach()
    w_q8 = torch.empty((n, k), dtype=torch.int8, device=w_src.device)
    w_scale = torch.empty((n,), dtype=torch.float32, device=w_src.device)
    for row0 in range(0, n, _PACK_ROW_CHUNK):
        row1 = min(row0 + _PACK_ROW_CHUNK, n)
        chunk = w_src[row0:row1].to(torch.float32)
        amax = chunk.abs().amax(dim=-1)
        w_scale[row0:row1] = amax * (1.0 / 127.0)
        inv = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
        w_q8[row0:row1] = torch.round(chunk * inv.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8)
    return w_q8, w_scale


def pack_q4_g128(
    weight: torch.Tensor,
    *,
    scale_dtype: torch.dtype = torch.float16,
    mse_clip: bool = True,
    mse_grid_steps: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D weight [N, K] to group-128 packed Q4 (`w_qs [N, K//2] uint8, w_scales [N, K//128]`)."""
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    if scale_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"scale_dtype must be float16 or bfloat16, got {scale_dtype}")
    n, k = weight.shape
    if k == 0 or (k % _Q4_GROUP_SIZE) != 0:
        raise ValueError(f"K must be a positive multiple of {_Q4_GROUP_SIZE}, got {k}")
    num_groups = k // _Q4_GROUP_SIZE
    w_src = weight.detach()
    w_qs = torch.empty((n, k // 2), dtype=torch.uint8, device=w_src.device)
    w_scales = torch.empty((n, num_groups), dtype=scale_dtype, device=w_src.device)
    for row0 in range(0, n, _PACK_ROW_CHUNK):
        row1 = min(row0 + _PACK_ROW_CHUNK, n)
        chunk_rows = row1 - row0
        blocks = w_src[row0:row1].to(torch.float32).reshape(chunk_rows, num_groups, _Q4_GROUP_SIZE)
        amax = blocks.abs().amax(dim=-1)
        if mse_clip:
            raw_scales = _search_mse_scale(
                blocks, amax, scale_dtype=scale_dtype, grid_steps=mse_grid_steps
            )
        else:
            raw_scales = amax * (1.0 / 7.0)
        sc = raw_scales.to(scale_dtype)
        w_scales[row0:row1] = sc
        sf = sc.to(torch.float32)
        inv = torch.where(sf > 0.0, 1.0 / sf, torch.zeros_like(sf))
        q = torch.round(blocks * inv.unsqueeze(-1)).clamp_(-8.0, 7.0).to(torch.int8).reshape(chunk_rows, k)
        w_qs[row0:row1] = _pack_s4_split_half(q)
    return w_qs, w_scales


# ---------------------------------------------------------------------------
# In-Place Custom Ops (CUDA-graph & torch.export clean)
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "sm87_int8tc::quantize_per_row_s8_bf16_into",
    mutates_args=("x_q8", "x_scale"),
)
def op_quantize_per_row_s8_bf16_into(
    x_bf16: torch.Tensor,
    smooth_inv_scale: torch.Tensor | None,
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
) -> None:
    _sm87_int8tc_ext().quantize_per_row_s8_bf16_into(x_bf16, smooth_inv_scale, x_q8, x_scale)


@op_quantize_per_row_s8_bf16_into.register_fake
def _fake_quantize_per_row_s8_bf16_into(
    x_bf16: torch.Tensor,
    smooth_inv_scale: torch.Tensor | None,
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op("sm87_int8tc::q8_pc_w8a8_gemm_bf16_into", mutates_args=("out",))
def op_q8_pc_w8a8_gemm_bf16_into(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_q8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    _sm87_int8tc_ext().q8_pc_w8a8_gemm_bf16_into(x_q8, x_scale, w_q8, w_scale, bias, out)


@op_q8_pc_w8a8_gemm_bf16_into.register_fake
def _fake_q8_pc_w8a8_gemm_bf16_into(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_q8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op("sm87_int8tc::q4_g128_w4a8_gemm_bf16_into", mutates_args=("out",))
def op_q4_g128_w4a8_gemm_bf16_into(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_qs: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    _sm87_int8tc_ext().q4_g128_w4a8_gemm_bf16_into(x_q8, x_scale, w_qs, w_scales, bias, out)


@op_q4_g128_w4a8_gemm_bf16_into.register_fake
def _fake_q4_g128_w4a8_gemm_bf16_into(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_qs: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Allocating Convenience Wrappers (CUDA)
# ---------------------------------------------------------------------------


def quantize_per_row_s8_bf16(
    x_bf16: torch.Tensor,
    *,
    smooth_inv_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize CUDA BF16 activations `[..., K]` to symmetric per-row INT8 + f32 scales."""
    lead_shape = x_bf16.shape[:-1]
    k = x_bf16.shape[-1]
    m = math.prod(lead_shape)
    x2d = x_bf16.reshape(m, k).contiguous()
    x_q8 = torch.empty((m, k), dtype=torch.int8, device=x2d.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x2d.device)
    s_opt = smooth_inv_scale.contiguous() if smooth_inv_scale is not None else None
    op_quantize_per_row_s8_bf16_into(x2d, s_opt, x_q8, x_scale)
    return x_q8.reshape(*lead_shape, k), x_scale.reshape(*lead_shape)


def _run_gemm_bf16(
    op: Callable[..., None],
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    lead_shape = x_q8.shape[:-1]
    k = x_q8.shape[-1]
    m = math.prod(lead_shape)
    x2d = x_q8.reshape(m, k).contiguous()
    xs1d = x_scale.reshape(m).contiguous()
    n = w_q.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
    op(
        x2d,
        xs1d,
        w_q.contiguous(),
        w_scale.contiguous(),
        bias.contiguous() if bias is not None else None,
        out,
    )
    return out.reshape(*lead_shape, n)


def q8_pc_w8a8_gemm_bf16(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_q8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-channel W8A8 INT8 Tensor Core GEMM -> BF16 `[..., N]`."""
    return _run_gemm_bf16(op_q8_pc_w8a8_gemm_bf16_into, x_q8, x_scale, w_q8, w_scale, bias)


def q4_g128_w4a8_gemm_bf16(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_qs: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Group-128 W4A8 INT8 Tensor Core GEMM -> BF16 `[..., N]`."""
    return _run_gemm_bf16(op_q4_g128_w4a8_gemm_bf16_into, x_q8, x_scale, w_qs, w_scales, bias)
