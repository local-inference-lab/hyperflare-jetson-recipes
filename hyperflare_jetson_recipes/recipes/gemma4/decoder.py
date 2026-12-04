# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Gemma 4 E2B/E4B decoder layers, SSD-staged PLE overlap, and softcapped head."""

from __future__ import annotations

import math
import torch

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.breeze_ops import (
    BreezeEmbedding,
    BreezeLinear,
    BreezeRMSNorm,
    BreezeVocabularyProjection,
)
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .attention import CacheBindings, PreparedAttention, cache_bindings
from .config import ModelConfig
from .fused_ops import fused_rmsnorm_add
from .ple import Gemma4PLELookup, Gemma4PLETable, LookaheadInputs
from .weights import ModelWeights


def softcap_logits(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    if softcap is None:
        return logits
    return (torch.tanh(logits.float() / softcap) * softcap).to(logits.dtype)


class PreparedLayer:
    def __init__(
        self,
        index: int,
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
        self.index = index
        self.eps = config.rms_norm_eps
        self.is_sliding = config.is_sliding(index)
        self.layer_scalar = weights["layer_scalar"]

        tokens = int(source.shape[0])
        inter = config.layer_intermediate_size(index)
        device = source.device

        def ex(role: str, shape: tuple[int, ...]) -> torch.Tensor:
            return declaration_tensor(examples, f"layer.{role}", shape, torch.bfloat16, device)

        hidden_buf = ex("hidden", (tokens, config.hidden))
        inter_buf = ex("inter", (tokens, inter))

        self.input_layernorm_w = weights["input_layernorm"]
        self.post_attn_norm_w = weights["post_attention_layernorm"]
        self.pre_ff_norm_w = weights["pre_feedforward_layernorm"]
        self.post_ff_norm_w = weights["post_feedforward_layernorm"]
        self.post_ple_norm_w = weights.get("post_per_layer_input_norm")

        # Layers > 0 receive their input RMSNorm fused into the previous layer's post-residual fused_rmsnorm_add.
        self.input_layernorm: BreezeRMSNorm | None = (
            BreezeRMSNorm(
                source, weights["input_layernorm"], hidden_buf,
                eps=self.eps, session=session, name=f"{name}.input_layernorm", zero_centered=False,
            )
            if index == 0
            else None
        )
        self.self_attn = PreparedAttention(
            index, weights, config, hidden_buf, batch, pool,
            mode=mode, session=session, name=f"{name}.self_attn", examples=examples,
            linear_max_rows=linear_max_rows,
        )
        self.gate_up_proj: BreezeLinear | None = None
        self.gate_proj: BreezeLinear | None = None
        self.up_proj: BreezeLinear | None = None
        if "gate_up_proj" in weights:
            gate_up_buf = ex("gate_up", (tokens, 2 * inter))
            self.gate_up_proj = BreezeLinear(
                hidden_buf, weights["gate_up_proj"], gate_up_buf,
                session=session, name=f"{name}.gate_up_proj", max_rows=linear_max_rows,
            )
        else:
            up_buf = ex("up", (tokens, inter))
            self.gate_proj = BreezeLinear(
                hidden_buf, weights["gate_proj"], inter_buf,
                session=session, name=f"{name}.gate_proj", max_rows=linear_max_rows,
            )
            self.up_proj = BreezeLinear(
                hidden_buf, weights["up_proj"], up_buf,
                session=session, name=f"{name}.up_proj", max_rows=linear_max_rows,
            )
        self.down_proj = BreezeLinear(
            inter_buf, weights["down_proj"], hidden_buf,
            session=session, name=f"{name}.down_proj", max_rows=linear_max_rows,
        )

        self.ple_gate: BreezeLinear | None = None
        self.ple_proj: BreezeLinear | None = None
        if config.ple_dim > 0:
            ple_buf = ex("ple", (tokens, config.ple_dim))
            self.ple_gate = BreezeLinear(
                hidden_buf, weights["per_layer_input_gate"], ple_buf,
                session=session, name=f"{name}.ple_gate", max_rows=linear_max_rows,
            )
            self.ple_proj = BreezeLinear(
                ple_buf, weights["per_layer_projection"], hidden_buf,
                session=session, name=f"{name}.ple_proj", max_rows=linear_max_rows,
            )

    def functional(self, *, session=None) -> PreparedLayer:
        for op in (
            self.input_layernorm,
            self.self_attn,
            self.gate_up_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
            self.ple_gate,
            self.ple_proj,
        ):
            if op is not None:
                op.functional(session=session)
        return self

    def _mlp_activation(self, normalized: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is not None:
            gate, up = self.gate_up_proj(normalized).chunk(2, dim=-1)
        else:
            assert self.gate_proj is not None and self.up_proj is not None
            gate = self.gate_proj(normalized)
            up = self.up_proj(normalized)
        return torch.nn.functional.gelu(gate, approximate="tanh") * up

    def forward_body(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        metadata,
        cache_metadata: CacheBindings,
        normed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if normed is None:
            assert self.input_layernorm is not None
            normalized = self.input_layernorm(hidden_states)
        else:
            normalized = normed
        attn_out = self.self_attn(normalized, cos, sin, metadata=metadata, cache_metadata=cache_metadata)
        hidden_states, normalized = fused_rmsnorm_add(
            attn_out, hidden_states, self.post_attn_norm_w, self.eps, w_next=self.pre_ff_norm_w
        )
        assert normalized is not None
        mlp_out = self.down_proj(self._mlp_activation(normalized))
        hidden_states, _ = fused_rmsnorm_add(mlp_out, hidden_states, self.post_ff_norm_w, self.eps)
        return hidden_states

    def forward_body_and_scale(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        metadata,
        cache_metadata: CacheBindings,
        normed: torch.Tensor | None = None,
        next_norm_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused no-PLE layer path (Assistant draft layers): fuses post-FF norm + residual + scalar + next norm."""
        if normed is None:
            assert self.input_layernorm is not None
            normalized = self.input_layernorm(hidden_states)
        else:
            normalized = normed
        attn_out = self.self_attn(normalized, cos, sin, metadata=metadata, cache_metadata=cache_metadata)
        hidden_states, normalized = fused_rmsnorm_add(
            attn_out, hidden_states, self.post_attn_norm_w, self.eps, w_next=self.pre_ff_norm_w
        )
        assert normalized is not None
        mlp_out = self.down_proj(self._mlp_activation(normalized))
        return fused_rmsnorm_add(
            mlp_out, hidden_states, self.post_ff_norm_w, self.eps,
            scalar=self.layer_scalar, w_next=next_norm_w,
        )

    def forward_ple_and_scale(
        self,
        hidden_states: torch.Tensor,
        ple_input: torch.Tensor,
        *,
        next_norm_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.ple_gate is None or self.ple_proj is None or self.post_ple_norm_w is None:
            raise RuntimeError("forward_ple_and_scale requires prepared PLE projections")
        activation = torch.nn.functional.gelu(self.ple_gate(hidden_states), approximate="tanh") * ple_input
        ple_out = self.ple_proj(activation)
        return fused_rmsnorm_add(
            ple_out, hidden_states, self.post_ple_norm_w, self.eps,
            scalar=self.layer_scalar, w_next=next_norm_w,
        )


class PreparedDecoder:
    def __init__(
        self,
        weights: ModelWeights,
        tokens: int,
        rows: int,
        pool,
        table: Gemma4PLETable | None,
        *,
        mode: str,
        session: BreezeSession,
        name: str,
        examples: dict,
        inv_freqs: tuple[torch.Tensor, torch.Tensor],
        scoring=None,
        lookahead_inputs: LookaheadInputs | None = None,
        batch: int | None = None,
        head_max_rows: int | None = None,
    ) -> None:
        self.pool = pool
        self.config = weights.config
        config = weights.config
        self.tokens = int(tokens)
        self.rows = int(rows)
        self.batch = self.rows if batch is None else int(batch)
        self.eps = config.rms_norm_eps
        self.softcap = config.final_logit_softcapping
        self.lookahead_inputs = lookahead_inputs
        device = weights.embedding.device

        def ex(role: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return declaration_tensor(examples, f"decoder.{role}", shape, dtype, device)

        token_ids_ex = ex("token_ids", (self.tokens,), torch.int64)
        live_rows_ex = ex("live_rows", (1,), torch.int32)
        activations = ex("activations", (self.tokens, config.hidden))
        sample_hidden = ex("sample_hidden", (self.rows, config.hidden))
        logits_out = ex("logits", (self.rows, config.vocabulary))

        self.embedding = BreezeEmbedding(
            weights.embedding,
            token_ids_ex,
            activations,
            num_rows=live_rows_ex,
            session=session,
            name=f"{name}.embedding",
        )
        self.embed_scale = persistent_copy(torch.tensor(config.hidden**0.5, dtype=torch.bfloat16, device=device))

        self.ple_lookup: Gemma4PLELookup | None = None
        self.ple_model_proj: BreezeLinear | None = None
        self.ple_proj_norm: BreezeRMSNorm | None = None
        if config.ple_dim > 0:
            if weights.ple is None or table is None:
                raise ValueError("Gemma 4 PLE model requires PLE projections and SSD table")
            total_ple = config.num_layers * config.ple_dim
            ple_proj_raw = ex("ple_proj_raw", (self.tokens, total_ple))
            ple_norm_in = ex("ple_norm_in", (self.tokens * config.num_layers, config.ple_dim))
            self.ple_lookup = Gemma4PLELookup(table, self.tokens)
            self.ple_model_proj = BreezeLinear(
                activations, weights.ple.projection, ple_proj_raw, session=session, name=f"{name}.ple_model_proj"
            )
            self.ple_proj_norm = BreezeRMSNorm(
                ple_norm_in, weights.ple.norm, ple_norm_in,
                eps=self.eps, session=session, name=f"{name}.ple_proj_norm", zero_centered=False,
            )
            self.ple_embed_scale = persistent_copy(torch.tensor(config.ple_dim**0.5, dtype=torch.bfloat16, device=device))
            self.ple_input_scale = persistent_copy(torch.tensor(config.hidden**-0.5, dtype=torch.bfloat16, device=device))
            self.ple_combine_scale = persistent_copy(torch.tensor(math.sqrt(2.0) ** -1, dtype=torch.bfloat16, device=device))

        self.sliding_inv_freq, self.full_inv_freq = inv_freqs

        self.layers = [
            PreparedLayer(
                index,
                layer_weights,
                config,
                activations,
                self.batch,
                pool,
                mode=mode,
                session=session,
                name=f"{name}.layer{index}",
                examples=examples,
            )
            for index, layer_weights in enumerate(weights.layers)
        ]

        self.final_norm_w = weights.norm
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                activations,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                name=f"{name}.prompt",
                max_rows=head_max_rows,
            )
        )
        self.head = BreezeVocabularyProjection(
            sample_hidden,
            weights.head,
            logits_out,
            session=session,
            name=f"{name}.head",
            max_rows=head_max_rows,
        )

    def functional(self, *, session=None) -> PreparedDecoder:
        self.embedding.functional(session=session, dynamic_inputs=True)
        if self.ple_lookup is not None:
            self.ple_lookup.functional(session=session)
            self.ple_model_proj.functional(session=session)
            self.ple_proj_norm.functional(session=session)
        for layer in self.layers:
            layer.functional(session=session)
        self.head.functional(session=session)
        return self

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return softcap_logits(self.head(hidden), self.softcap)

    def __call__(self, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        m = metadata
        if self.ple_lookup is not None:
            # Publish advisory lookahead before synchronous request so Helios snapshots
            # lookahead before signaling readiness.
            self.ple_lookup.publish_lookahead(self.lookahead_inputs, m.lengths)
            self.ple_lookup.publish(m.token_ids, m.live_counts[0])

        cache_metadata = cache_bindings(m)
        tokens = m.token_ids.numel()
        pos = m.positions.clamp_min(0).float()[:, None]

        s_freq = pos * self.sliding_inv_freq[None, :]
        s_emb = torch.cat((s_freq, s_freq), dim=-1)
        sliding_cos, sliding_sin = s_emb.cos().bfloat16(), s_emb.sin().bfloat16()

        f_freq = pos * self.full_inv_freq[None, :]
        f_emb = torch.cat((f_freq, f_freq), dim=-1)
        full_cos, full_sin = f_emb.cos().bfloat16(), f_emb.sin().bfloat16()

        hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]) * self.embed_scale

        ple_proj = None
        if self.ple_lookup is not None:
            raw_proj = (self.ple_model_proj(hidden) * self.ple_input_scale).view(
                tokens * self.config.num_layers, self.config.ple_dim
            )
            ple_proj = self.ple_proj_norm(raw_proj).view(tokens, self.config.num_layers, self.config.ple_dim)

        ple_all = None
        normed: torch.Tensor | None = None
        num_layers = len(self.layers)
        for index, layer in enumerate(self.layers):
            cos, sin = (sliding_cos, sliding_sin) if layer.is_sliding else (full_cos, full_sin)
            next_w = self.layers[index + 1].input_layernorm_w if index + 1 < num_layers else self.final_norm_w
            if self.ple_lookup is not None:
                hidden = layer.forward_body(hidden, cos, sin, metadata=m, cache_metadata=cache_metadata, normed=normed)
                if index == 0:
                    # Overlap SSD/RowCache PLE gather with embed_tokens + ple_model_proj + Layer 0 body,
                    # then combine all layers once instead of separate per-layer slice kernels.
                    ple_tok = self.ple_lookup.wait_and_read(hidden)
                    assert ple_proj is not None and ple_tok is not None
                    ple_all = (ple_proj + ple_tok * self.ple_embed_scale) * self.ple_combine_scale
                assert ple_all is not None
                hidden, normed = layer.forward_ple_and_scale(hidden, ple_all[:, index, :], next_norm_w=next_w)
            else:
                hidden, normed = layer.forward_body_and_scale(
                    hidden, cos, sin, metadata=m, cache_metadata=cache_metadata, normed=normed, next_norm_w=next_w
                )

        assert normed is not None
        normalized = normed
        if self.scoring is not None:
            for start, count, projection, reduction in self.scoring.parts:
                scores = softcap_logits(projection(normalized[start : start + count]), self.softcap)
                reduction(scores)
        sampled = normalized[m.sample_indices]
        logits = self.project_logits(sampled)
        return sampled, logits
