# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 CUDA custom operations and CPU reference implementations for PaddleOCR-VL-1.8."""

from __future__ import annotations

from functools import lru_cache
import importlib
import os
from pathlib import Path
import platform
import sys

import torch
from torch.utils.cpp_extension import load as load_cpp_extension


def _is_linux_aarch64_build() -> bool:
    return (
        sys.platform.startswith("linux")
        and platform.machine().lower() in ("aarch64", "arm64")
    ) or "aarch64" in os.environ.get("CXX", "").lower()


def build_cuda_cflags() -> list[str]:
    flags = ["-O3", "--use_fast_math", "-std=c++20", "--expt-relaxed-constexpr"]
    if _is_linux_aarch64_build():
        flags.append("-Xcompiler=-mno-outline-atomics")
    return flags


def build_cpp_cflags() -> list[str]:
    flags = ["-O3", "-std=c++20"]
    if _is_linux_aarch64_build():
        flags.append("-mno-outline-atomics")
    return flags


@lru_cache(maxsize=1)
def _paddleocr_ext():
    try:
        return importlib.import_module("hyperflare_paddleocr_sm87_cuda")
    except ImportError:
        pass
    src = Path(__file__).resolve().parents[1] / "csrc" / "paddleocr_sm87_ops.cu"
    return load_cpp_extension(
        name="hyperflare_paddleocr_sm87_cuda",
        sources=[str(src)],
        extra_cflags=build_cpp_cflags(),
        extra_cuda_cflags=build_cuda_cflags(),
        verbose=False,
    )


def vision_pos_interp_add_cpu(
    hidden: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_hw: torch.Tensor,
    grid_hw: torch.Tensor,
    num_patches: torch.Tensor,
    base_side: int = 27,
) -> None:
    p_cap = hidden.shape[0]
    n = max(0, min(int(num_patches.item()), p_cap))
    if n > 0:
        max_coord = max(0, p_cap - 1)
        gh = int(pos_hw[:n, 0].clamp(0, max_coord).max().item()) + 1
        gw = int(pos_hw[:n, 1].clamp(0, max_coord).max().item()) + 1
    else:
        gh, gw = 2, 2
    grid_hw[0] = gh
    grid_hw[1] = gw

    if n < p_cap:
        hidden[n:].zero_()
    if n == 0:
        return

    r = pos_hw[:n, 0].float()
    c = pos_hw[:n, 1].float()
    fy = ((r + 0.5) * (base_side / gh) - 0.5).clamp(0.0, float(base_side - 1))
    fx = ((c + 0.5) * (base_side / gw) - 0.5).clamp(0.0, float(base_side - 1))
    y0 = fy.floor().long()
    x0 = fx.floor().long()
    y1 = (y0 + 1).clamp(max=base_side - 1)
    x1 = (x0 + 1).clamp(max=base_side - 1)
    wy1 = fy - y0.float()
    wy0 = 1.0 - wy1
    wx1 = fx - x0.float()
    wx0 = 1.0 - wx1

    pe = pos_emb.float()
    interp = (
        (wy0 * wx0)[:, None] * pe[y0 * base_side + x0]
        + (wy0 * wx1)[:, None] * pe[y0 * base_side + x1]
        + (wy1 * wx0)[:, None] * pe[y1 * base_side + x0]
        + (wy1 * wx1)[:, None] * pe[y1 * base_side + x1]
    )
    hidden[:n].copy_((hidden[:n].float() + interp).to(hidden.dtype))


def vit_qkv_rope2d_pad_cpu(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor,
    pos_hw: torch.Tensor,
    inv_freq: torch.Tensor,
    num_patches: torch.Tensor,
    q_pad: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
) -> None:
    p_cap, num_heads, _ = q_pad.shape
    hd = 72
    half = 36
    hid = num_heads * hd
    n = max(0, min(int(num_patches.item()), p_cap))

    q_pad.zero_()
    k_pad.zero_()
    v_pad.zero_()
    if n == 0:
        return

    biased = qkv[:n].float() + qkv_bias.float()[None, :]
    q = biased[:, :hid].view(n, num_heads, hd)
    k = biased[:, hid : 2 * hid].view(n, num_heads, hd)
    v = biased[:, 2 * hid : 3 * hid].view(n, num_heads, hd)

    angles_h = pos_hw[:n, 0:1].float() * inv_freq[None, :].float()
    angles_w = pos_hw[:n, 1:2].float() * inv_freq[None, :].float()
    angles = torch.cat([angles_h, angles_w], dim=-1)
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    q0, q1 = q[..., :half], q[..., half:]
    k0, k1 = k[..., :half], k[..., half:]
    q_rot = torch.cat([q0 * cos - q1 * sin, q1 * cos + q0 * sin], dim=-1)
    k_rot = torch.cat([k0 * cos - k1 * sin, k1 * cos + k0 * sin], dim=-1)

    q_pad[:n, :, :hd].copy_(q_rot.to(q_pad.dtype))
    k_pad[:n, :, :hd].copy_(k_rot.to(k_pad.dtype))
    v_pad[:n, :, :hd].copy_(v.to(v_pad.dtype))


def vision_record_grid_meta_cpu(
    pos_hw: torch.Tensor,
    grid_hw: torch.Tensor,
    num_patches: torch.Tensor,
    feature_slot: torch.Tensor,
    feature_offset: torch.Tensor,
    errors: torch.Tensor,
    grid_meta: torch.Tensor,
) -> None:
    if int(errors.item()) != 0:
        return
    slot = int(feature_slot.item())
    offset = int(feature_offset.item())
    n_patches = int(num_patches.item())
    if n_patches <= 0:
        return
    n_feat = n_patches // 4
    capacity_features = pos_hw.shape[0] // 4
    if n_feat <= 0 or n_feat > capacity_features:
        return
    if slot < 0 or slot >= grid_meta.shape[0] or offset < 0 or offset + n_feat > grid_meta.shape[1]:
        return
    gh_m = int(grid_hw[0].item()) // 2
    gw_m = int(grid_hw[1].item()) // 2
    max_dim = max(1, gh_m, gw_m)
    for f in range(n_feat):
        p0 = f * 4
        h_m = int(pos_hw[p0, 0].item()) // 2
        w_m = int(pos_hw[p0, 1].item()) // 2
        grid_meta[slot, offset + f, 0] = h_m
        grid_meta[slot, offset + f, 1] = w_m
        grid_meta[slot, offset + f, 2] = max_dim
        grid_meta[slot, offset + f, 3] = 1 if f == 0 else 0


def compute_mrope_positions_cpu(
    vision_token_indices: torch.Tensor,
    vision_feature_slot: torch.Tensor,
    grid_meta: torch.Tensor,
    query_length: torch.Tensor,
    start_position: torch.Tensor,
    state_row: torch.Tensor,
    mrope_state: torch.Tensor,
    pos_3d_out: torch.Tensor,
) -> None:
    m_cap = pos_3d_out.shape[1]
    qlen = max(0, min(int(query_length.item()), m_cap))
    row = int(state_row.item())
    max_rows = mrope_state.shape[0]
    if qlen == 0 or row < 0 or row >= max_rows:
        pos_3d_out.zero_()
        return

    start_pos = int(start_position.item())
    vslot = int(vision_feature_slot.item())
    max_slots, max_features, _ = grid_meta.shape

    pos_next = 0
    img_base = 0
    img_max_dim = 0
    rope_delta = 0
    if start_pos > 0:
        s0 = int(mrope_state[row, 0].item())
        s1 = int(mrope_state[row, 1].item())
        s2 = int(mrope_state[row, 2].item())
        s3 = int(mrope_state[row, 3].item())
        prev_eff_next = (s1 + s2) if s2 > 0 else s0
        if start_pos == prev_eff_next - s3:
            pos_next = s0
            img_base = s1
            img_max_dim = s2
            rope_delta = s3
        else:
            pos_next = start_pos + s3
            img_base = s1
            img_max_dim = 0
            rope_delta = s3

    for t in range(m_cap):
        if t >= qlen:
            pos_3d_out[:, t] = 0
            continue
        vidx = int(vision_token_indices[t].item())
        if vidx >= 0 and 0 <= vslot < max_slots and vidx < max_features:
            h_m = int(grid_meta[vslot, vidx, 0].item())
            w_m = int(grid_meta[vslot, vidx, 1].item())
            max_dim = int(grid_meta[vslot, vidx, 2].item())
            is_start = int(grid_meta[vslot, vidx, 3].item())
            if is_start != 0 or img_max_dim == 0:
                if img_max_dim > 0:
                    pos_next = img_base + img_max_dim
                img_base = pos_next
                img_max_dim = max_dim
            pos_3d_out[0, t] = img_base
            pos_3d_out[1, t] = img_base + h_m
            pos_3d_out[2, t] = img_base + w_m
        else:
            if img_max_dim > 0:
                pos_next = img_base + img_max_dim
                img_max_dim = 0
            pos_3d_out[0, t] = pos_next
            pos_3d_out[1, t] = pos_next
            pos_3d_out[2, t] = pos_next
            pos_next += 1

    eff_next = (img_base + img_max_dim) if img_max_dim > 0 else pos_next
    rope_delta = eff_next - (start_pos + qlen)
    mrope_state[row, 0] = pos_next
    mrope_state[row, 1] = img_base
    mrope_state[row, 2] = img_max_dim
    mrope_state[row, 3] = rope_delta


def llm_qkv_mrope3d_kv_write_cpu(
    qkv: torch.Tensor,
    pos_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    m_cap, hq, hd = q_out.shape
    half = hd // 2
    max_pages, page_size, hkv, _ = k_cache.shape
    q_dim = hq * hd
    kv_dim = hkv * hd

    pos_t = pos_3d[0, :, None].float() * inv_freq[None, :16].float()
    pos_h = pos_3d[1, :, None].float() * inv_freq[None, 16:40].float()
    pos_w = pos_3d[2, :, None].float() * inv_freq[None, 40:64].float()
    angles = torch.cat([pos_t, pos_h, pos_w], dim=-1)
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    q = qkv[:, :q_dim].float().view(m_cap, hq, hd)
    k = qkv[:, q_dim : q_dim + kv_dim].float().view(m_cap, hkv, hd)
    v = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim].float().view(m_cap, hkv, hd)

    q_rot = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
    k_rot = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
    q_out.copy_(q_rot.to(q_out.dtype))

    for m in range(m_cap):
        slot = int(kv_slots[m].item())
        if slot >= 0:
            pid = slot // page_size
            if pid < max_pages:
                off = slot % page_size
                k_cache[pid, off].copy_(k_rot[m].to(k_cache.dtype))
                v_cache[pid, off].copy_(v[m].to(v_cache.dtype))


def llm_qkv_rope1d_delta_kv_write_cpu(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    token_state_rows: torch.Tensor,
    mrope_state: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    m_cap = q_out.shape[0]
    pos = positions[:m_cap]
    rows = token_state_rows[:m_cap]
    max_rows = mrope_state.shape[0]
    valid_row = (rows >= 0) & (rows < max_rows)
    safe_rows = torch.where(valid_row, rows, 0)
    deltas = torch.where(valid_row, mrope_state[safe_rows, 3], torch.zeros_like(pos))
    eff_pos = torch.where(pos >= 0, pos + deltas, torch.zeros_like(pos))
    pos_3d = eff_pos.unsqueeze(0).expand(3, m_cap).contiguous()
    llm_qkv_mrope3d_kv_write_cpu(qkv, pos_3d, inv_freq, kv_slots[:m_cap], q_out, k_cache, v_cache)


@torch.library.custom_op("paddleocr::vision_pos_interp_add_bf16", mutates_args=("hidden", "grid_hw"))
def op_vision_pos_interp_add_bf16(
    hidden: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_hw: torch.Tensor,
    grid_hw: torch.Tensor,
    num_patches: torch.Tensor,
    base_side: int = 27,
) -> None:
    if hidden.is_cuda:
        _paddleocr_ext().vision_pos_interp_add_bf16(hidden, pos_emb, pos_hw, grid_hw, num_patches, base_side)
    else:
        vision_pos_interp_add_cpu(hidden, pos_emb, pos_hw, grid_hw, num_patches, base_side)


@torch.library.custom_op("paddleocr::vit_qkv_rope2d_pad_bf16", mutates_args=("q_pad", "k_pad", "v_pad"))
def op_vit_qkv_rope2d_pad_bf16(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor,
    pos_hw: torch.Tensor,
    inv_freq: torch.Tensor,
    num_patches: torch.Tensor,
    q_pad: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
) -> None:
    if qkv.is_cuda:
        _paddleocr_ext().vit_qkv_rope2d_pad_bf16(qkv, qkv_bias, pos_hw, inv_freq, num_patches, q_pad, k_pad, v_pad)
    else:
        vit_qkv_rope2d_pad_cpu(qkv, qkv_bias, pos_hw, inv_freq, num_patches, q_pad, k_pad, v_pad)


@torch.library.custom_op("paddleocr::vision_record_grid_meta", mutates_args=("grid_meta",))
def op_vision_record_grid_meta(
    pos_hw: torch.Tensor,
    grid_hw: torch.Tensor,
    num_patches: torch.Tensor,
    feature_slot: torch.Tensor,
    feature_offset: torch.Tensor,
    errors: torch.Tensor,
    grid_meta: torch.Tensor,
) -> None:
    if grid_meta.is_cuda:
        _paddleocr_ext().vision_record_grid_meta(
            pos_hw, grid_hw, num_patches, feature_slot, feature_offset, errors, grid_meta
        )
    else:
        vision_record_grid_meta_cpu(
            pos_hw, grid_hw, num_patches, feature_slot, feature_offset, errors, grid_meta
        )


@torch.library.custom_op("paddleocr::compute_mrope_positions", mutates_args=("mrope_state", "pos_3d_out"))
def op_compute_mrope_positions(
    vision_token_indices: torch.Tensor,
    vision_feature_slot: torch.Tensor,
    grid_meta: torch.Tensor,
    query_length: torch.Tensor,
    start_position: torch.Tensor,
    state_row: torch.Tensor,
    mrope_state: torch.Tensor,
    pos_3d_out: torch.Tensor,
) -> None:
    if pos_3d_out.is_cuda:
        _paddleocr_ext().compute_mrope_positions(
            vision_token_indices,
            vision_feature_slot,
            grid_meta,
            query_length,
            start_position,
            state_row,
            mrope_state,
            pos_3d_out,
        )
    else:
        compute_mrope_positions_cpu(
            vision_token_indices,
            vision_feature_slot,
            grid_meta,
            query_length,
            start_position,
            state_row,
            mrope_state,
            pos_3d_out,
        )


@torch.library.custom_op("paddleocr::llm_qkv_mrope3d_kv_write", mutates_args=("q_out", "k_cache", "v_cache"))
def op_llm_qkv_mrope3d_kv_write(
    qkv: torch.Tensor,
    pos_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    if qkv.is_cuda:
        _paddleocr_ext().llm_qkv_mrope3d_kv_write(qkv, pos_3d, inv_freq, kv_slots, q_out, k_cache, v_cache)
    else:
        llm_qkv_mrope3d_kv_write_cpu(qkv, pos_3d, inv_freq, kv_slots, q_out, k_cache, v_cache)


@torch.library.custom_op("paddleocr::llm_qkv_rope1d_delta_kv_write", mutates_args=("q_out", "k_cache", "v_cache"))
def op_llm_qkv_rope1d_delta_kv_write(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    token_state_rows: torch.Tensor,
    mrope_state: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    if qkv.is_cuda:
        _paddleocr_ext().llm_qkv_rope1d_delta_kv_write(
            qkv, positions, token_state_rows, mrope_state, inv_freq, kv_slots, q_out, k_cache, v_cache
        )
    else:
        llm_qkv_rope1d_delta_kv_write_cpu(
            qkv, positions, token_state_rows, mrope_state, inv_freq, kv_slots, q_out, k_cache, v_cache
        )
