# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 sliding-window (hd=256), global (hd=512), and KV-shared Breeze paged attention."""

from __future__ import annotations

from typing import NamedTuple
import torch

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.breeze_ops import (
    BreezeLinear,
    BreezePagedAttention,
    BreezePagedKVWriter,
    BreezeRMSNorm,
)
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .config import ModelConfig, PAGE_TOKENS


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x * cos[:, None, :]) + (rotated * sin[:, None, :])


class CacheBindings(NamedTuple):
    slots: torch.Tensor
    lengths: torch.Tensor


def cache_bindings(metadata) -> CacheBindings:
    m = metadata
    columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
    rows = torch.arange(m.positions.numel(), device=m.positions.device)
    pages = m.token_page_table[rows, columns]
    slots = torch.where(
        (m.positions >= 0) & (pages >= 0),
        pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
        -1,
    )
    lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
    return CacheBindings(slots, lengths)


class PreparedAttention:
    def __init__(
        self,
        layer: int,
        weights: dict,
        config: ModelConfig,
        source: torch.Tensor,
        batch: int,
        pool,
        *,
        mode: str,
        session: BreezeSession,
        name: str,
        examples: dict,
        linear_max_rows: int | None = None,
    ) -> None:
        self.layer = layer
        self.eps = config.rms_norm_eps
        self.is_sliding = config.is_sliding(layer)
        self.shared_kv = config.is_kv_shared(layer)
        self.heads = config.heads
        self.kv_heads = config.layer_kv_heads(layer)
        self.dim = config.layer_head_dim(layer)
        self.tokens = int(source.shape[0])
        device = source.device

        def ex(role: str, shape: tuple[int, ...]) -> torch.Tensor:
            return declaration_tensor(examples, f"attention.{role}", shape, torch.bfloat16, device)

        q_out = ex("q_out", (self.tokens, self.heads * self.dim))
        o_out = ex("o_out", (self.tokens, config.hidden))

        self.q_norm = BreezeRMSNorm(
            q_out, weights["q_norm"], q_out,
            eps=self.eps, session=session, name=f"{name}.q_norm",
            zero_centered=False, group=self.dim,
        )
        self.k_norm: BreezeRMSNorm | None = None
        self.v_norm: BreezeRMSNorm | None = None

        self.qkv_proj: BreezeLinear | None = None
        self.qkv_has_v: bool = True
        self.q_proj: BreezeLinear | None = None
        self.k_proj: BreezeLinear | None = None
        self.v_proj: BreezeLinear | None = None
        self.writer: BreezePagedKVWriter | None = None

        k_cache, v_cache = pool.attention(layer, config)
        kv_out: torch.Tensor | None = None
        v_proj_out: torch.Tensor | None = None
        if not self.shared_kv:
            kv_cols = self.kv_heads * self.dim
            kv_out = ex("kv_out", (self.tokens, kv_cols))
            v_proj_out = (
                ex("v_out", (self.tokens, kv_cols))
                if ("qkv_proj" not in weights and "v_proj" in weights)
                else kv_out
            )
            k_norm_out = ex("k_norm_out", (self.tokens, kv_cols))
            v_norm_out = ex("v_norm_out", (self.tokens, kv_cols))
            self.writer = BreezePagedKVWriter(k_cache, v_cache, session=session)
            # Keep k_norm_out and v_norm_out disjoint from kv_out/v_proj_out so bound execution
            # never overwrites live raw K or V before normalization reads it.
            self.k_norm = BreezeRMSNorm(
                kv_out, weights["k_norm"], k_norm_out,
                eps=self.eps, session=session, name=f"{name}.k_norm",
                zero_centered=False, group=self.dim,
            )
            v_ones = session.get_or_prepare(
                ("gemma4.v_norm_ones", self.dim, str(device)),
                lambda: persistent_copy(torch.ones((self.dim,), dtype=torch.bfloat16, device=device)),
            )
            self.v_norm = BreezeRMSNorm(
                v_proj_out, v_ones, v_norm_out,
                eps=self.eps, session=session, name=f"{name}.v_norm",
                zero_centered=False, group=self.dim,
            )

        if not self.shared_kv and "qkv_proj" in weights:
            self.qkv_has_v = bool(weights.get("qkv_has_v", True))
            qkv_cols = (self.heads + (2 if self.qkv_has_v else 1) * self.kv_heads) * self.dim
            qkv_out = ex("qkv_out", (self.tokens, qkv_cols))
            self.qkv_proj = BreezeLinear(
                source, weights["qkv_proj"], qkv_out,
                session=session, name=f"{name}.qkv_proj", max_rows=linear_max_rows,
            )
        else:
            self.q_proj = BreezeLinear(
                source, weights["q_proj"], q_out,
                session=session, name=f"{name}.q_proj", max_rows=linear_max_rows,
            )
            if not self.shared_kv:
                self.k_proj = BreezeLinear(
                    source, weights["k_proj"], kv_out,
                    session=session, name=f"{name}.k_proj", max_rows=linear_max_rows,
                )
                if "v_proj" in weights:
                    self.v_proj = BreezeLinear(
                        source, weights["v_proj"], v_proj_out,
                        session=session, name=f"{name}.v_proj", max_rows=linear_max_rows,
                    )

        self.o_proj = BreezeLinear(
            q_out, weights["o_proj"], o_out,
            session=session, name=f"{name}.o_proj", max_rows=linear_max_rows,
        )

        # Breeze window counts visible keys including the query (first key = pos - window + 1),
        # and window=0 selects full causal attention. Gemma 4 uses unit attention scale (1.0).
        window = config.sliding_window if self.is_sliding else 0
        q_3d = q_out.view(self.tokens, self.heads, self.dim)
        self.attention = BreezePagedAttention(
            q_3d,
            k_cache,
            v_cache,
            batch=batch,
            mode=mode,
            session=session,
            window=window,
            scale=1.0,
            name=f"{name}.attention",
            zero_inactive=False,
        )

    def functional(self, *, session=None) -> PreparedAttention:
        for op in (
            self.qkv_proj, self.q_proj, self.k_proj, self.v_proj, self.o_proj,
            self.q_norm, self.k_norm, self.v_norm, self.writer, self.attention,
        ):
            if op is not None:
                op.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, metadata, cache_metadata: CacheBindings) -> torch.Tensor:
        tokens = source.shape[0]
        q_cols = self.heads * self.dim
        kv_cols = self.kv_heads * self.dim
        if self.qkv_proj is not None:
            qkv = self.qkv_proj(source)
            if self.qkv_has_v:
                q_raw, k_raw, v_raw = qkv.split((q_cols, kv_cols, kv_cols), dim=-1)
            else:
                q_raw, k_raw = qkv.split((q_cols, kv_cols), dim=-1)
                v_raw = k_raw
        else:
            assert self.q_proj is not None
            q_raw = self.q_proj(source)
            k_raw = v_raw = None
            if not self.shared_kv:
                assert self.k_proj is not None
                k_raw = self.k_proj(source)
                v_raw = k_raw if self.v_proj is None else self.v_proj(source)

        q = self.q_norm(q_raw).unflatten(-1, (self.heads, self.dim))
        query = apply_rotary_pos_emb(q, cos, sin)
        if not self.shared_kv:
            assert k_raw is not None and v_raw is not None and self.k_norm is not None and self.v_norm is not None and self.writer is not None
            k = self.k_norm(k_raw).unflatten(-1, (self.kv_heads, self.dim))
            key = apply_rotary_pos_emb(k, cos, sin)
            value = self.v_norm(v_raw).unflatten(-1, (self.kv_heads, self.dim))
            self.writer(key, value, cache_metadata.slots)

        attended = self.attention(query, metadata.page_table, cache_metadata.lengths, metadata.query_start_loc)
        return self.o_proj(attended.reshape(tokens, q_cols))
