# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze single-layer MTP feedback, sparse attention, and NVFP4 routed experts (TP1)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from hyperflare_jetson_recipes.components.breeze_ops import BreezeEmbedding, BreezeLinear, BreezeRMSNorm
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .attention import PreparedQSA, QSAScratch
from .hyperconnection import HyperconnectionScratch, PreparedHyperconnection
from .moe import PreparedQwenMoe, QwenMoeScratch
from .mtp_weights import MTPWeights


@dataclass(frozen=True)
class MTPScratch:
    """Tensor examples used to declare and tune MTP operations."""

    embedding_ids: torch.Tensor
    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    selected_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: HyperconnectionScratch
    qsa: QSAScratch
    moe: QwenMoeScratch

    @classmethod
    def allocate(cls, tokens: int, output_rows: int, device) -> MTPScratch:
        if type(tokens) is not int or type(output_rows) is not int or not 0 < output_rows <= tokens:
            raise ValueError("MTP requires positive output rows no greater than token capacity")

        def zeros(rows, width):
            return torch.zeros((rows, width), dtype=torch.bfloat16, device=device)

        ids = torch.zeros(tokens, dtype=torch.int64, device=device)
        embedding, residual, hidden = zeros(tokens, 2560), zeros(tokens, 10240), zeros(tokens, 2560)
        selected, logits = zeros(output_rows, 2560), zeros(output_rows, 248320)
        block_input, block_output = zeros(tokens, 2560), zeros(tokens, 2560)
        qsa = QSAScratch.allocate(tokens, device, output=block_output)
        moe = QwenMoeScratch.allocate(tokens, device, intermediate=640, output=block_output)
        hc = HyperconnectionScratch.allocate(tokens, device, block_input=block_input)
        return cls(ids, embedding, residual, hidden, selected, logits, hc, qsa, moe)

    def rows(self, tokens: int, output_rows: int) -> MTPScratch:
        if (type(tokens) is not int or type(output_rows) is not int
                or not 0 < output_rows <= min(tokens, self.logits.shape[0])
                or not tokens <= self.residual.shape[0]):
            raise ValueError("MTP view exceeds persistent token/output capacity")
        return type(self)(
            self.embedding_ids[:tokens], self.embedding[:tokens], self.residual[:tokens],
            self.hidden[:tokens], self.selected_hidden[:output_rows], self.logits[:output_rows],
            self.hyperconnection.rows(tokens), self.qsa.rows(tokens), self.moe.rows(tokens),
        )


@dataclass(frozen=True)
class MTPOutput:
    residual: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor


torch.utils._pytree.register_dataclass(MTPOutput)


class PreparedMTPFeedback:
    """Pure-Breeze flattened-state normalization and shared-stream BF16 projection."""

    def __init__(self, module, token_embedding, target_hidden, output, *, session: BreezeSession, name: str):
        self.eps = float(module.config.rms_norm_eps)
        tokens = int(target_hidden.shape[0])
        max_tokens = max(tokens, session.default_max_rows)
        self.tokens = tokens
        self.token_norm = BreezeRMSNorm(
            token_embedding, module.pre_fc_norm_embedding.weight.detach(), token_embedding,
            eps=self.eps, session=session, name=f"{name}.token_norm", zero_centered=True, rows=tokens,
        )
        self.state_norm = BreezeRMSNorm(
            target_hidden, module.pre_fc_norm_hidden.weight.detach(), target_hidden,
            eps=self.eps, session=session, name=f"{name}.state_norm", zero_centered=True, rows=tokens,
        )
        self.fc_embedding = BreezeLinear(
            token_embedding, module.fc_embedding.weight.detach(), token_embedding,
            session=session, name=f"{name}.fc_embedding", max_rows=max_tokens,
        )
        self.fc_hidden = BreezeLinear(
            target_hidden.view(tokens * 4, 2560), module.fc_hidden.weight.detach(), output.view(tokens * 4, 2560),
            session=session, name=f"{name}.fc_hidden", max_rows=max_tokens * 4,
        )

    def functional(self, *, session=None) -> PreparedMTPFeedback:
        self.token_norm.functional(session=session)
        self.state_norm.functional(session=session)
        self.fc_embedding.functional(session=session)
        self.fc_hidden.functional(session=session)
        return self

    def __call__(self, token_embedding: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        tokens = self.tokens
        tok_path = self.fc_embedding(self.token_norm(token_embedding)).view(tokens, 1, 2560)
        state_path = self.fc_hidden(self.state_norm(target_hidden).view(tokens * 4, 2560)).view(tokens, 4, 2560)
        return (state_path + tok_path).flatten(1)


class PreparedMTP:
    """Single-GPU Breeze MTP absorption and recursive proposal graph."""

    def __init__(
        self,
        weights: MTPWeights,
        scratch: MTPScratch,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        qsa_state,
        metadata,
        rotary,
        *,
        output_indices: torch.Tensor,
        session: BreezeSession,
        name: str,
        max_cache_pages: int | None = None,
        cache_only: bool = False,
    ) -> None:
        tokens, device = scratch.residual.shape[0], scratch.residual.device
        if (target_hidden.shape != (tokens, 10240) or target_hidden.dtype != torch.bfloat16
                or target_hidden.device != device or not target_hidden.is_contiguous()):
            raise ValueError("MTP feedback requires contiguous BF16 [tokens, 10240] residuals")
        if (token_ids.shape != (tokens,) or token_ids.dtype != torch.int64
                or token_ids.device != device or not token_ids.is_contiguous()):
            raise ValueError("MTP token IDs require contiguous int64 [tokens] on the model device")
        if (output_indices.shape != (scratch.logits.shape[0],) or output_indices.dtype != torch.int64
                or output_indices.device != device or not output_indices.is_contiguous()):
            raise ValueError("MTP output indices require contiguous int64 [output_rows]")
        if metadata.request_ids.shape != (tokens,) or metadata.request_ids.device != device:
            raise ValueError("MTP QSA row metadata must match feedback capacity and device")
        source_ptr, output_ptr = target_hidden.data_ptr(), scratch.residual.data_ptr()
        if source_ptr < output_ptr + scratch.residual.nbytes and output_ptr < source_ptr + target_hidden.nbytes:
            raise ValueError("MTP feedback input must not alias its residual output")

        self.cache_only = bool(cache_only)
        self.scratch: MTPScratch | None = scratch
        self.embedding = BreezeEmbedding(weights.embedding, scratch.embedding_ids, scratch.embedding, session=session, name=f"{name}.embedding")
        self.feedback = PreparedMTPFeedback(weights.module, scratch.embedding, target_hidden, scratch.residual, session=session, name=f"{name}.feedback")
        layer = weights.module.layers[0]
        source = scratch.hyperconnection.block_input
        self.attn_hc = PreparedHyperconnection(layer.attn_hyper_connection, scratch.hyperconnection, session=session, name=f"{name}.attn_hc")
        attn_weights = (
            {k: weights.attention[k] for k in ("qkv_proj", "indexer.index_qk_proj")}
            if cache_only else weights.attention
        )
        self.attention = PreparedQSA(
            layer.self_attn, attn_weights, source, scratch.qsa, qsa_state, metadata, rotary,
            session=session, name=f"{name}.qsa", cache_page_capacity=max_cache_pages, cache_only=cache_only,
        )
        if cache_only:
            return
        self.mlp_hc = PreparedHyperconnection(layer.mlp_hyper_connection, scratch.hyperconnection, session=session, name=f"{name}.mlp_hc")
        self.moe = PreparedQwenMoe(source, weights.moe, session=session, name=f"{name}.moe", scratch=scratch.moe)
        self.final_mixer = PreparedHyperconnection(
            weights.module.hyper_connection_mixer,
            replace(scratch.hyperconnection, block_input=scratch.hidden),
            session=session, name=f"{name}.final_mixer",
        )
        self.attn_hc.prepare_combine_norm(self.mlp_hc, priming_state=scratch.residual, session=session, name=f"{name}.attn_combine_norm")
        head_weight = weights.draft_head if weights.draft_head is not None else weights.lm_head
        self.lm_head = BreezeLinear(scratch.selected_hidden, head_weight, scratch.logits, session=session, name=f"{name}.lm_head")

    def rebind_pages_for_preparation(self, state) -> None:
        self.attention.rebind_pages_for_preparation(state)

    def functional(self, *, session=None) -> PreparedMTP:
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self.embedding.functional(session=session, dynamic_inputs=True)
        self.feedback.functional(session=session)
        self.attn_hc.functional(session=session)
        self.attention.functional(session=session)
        if not self.cache_only:
            self.mlp_hc.functional(session=session)
            self.moe.functional(session=session)
            self.final_mixer.functional(session=session)
            self.lm_head.functional(session=session)
        return self

    def release_outputs(self) -> None:
        self.scratch = None

    def __call__(self, token_ids, target_hidden, metadata, output_indices):
        active = metadata.request_ids >= 0
        embedding_ids = torch.where(active, token_ids, 0)
        embedding = self.embedding(token_ids=embedding_ids)
        residual = self.feedback(embedding, target_hidden)
        residual.masked_fill_(~active[:, None], 0)
        mixed, injection = self.attn_hc.mix_runtime(residual)
        block = self.attention(mixed, metadata)
        if self.cache_only:
            return None
        residual, normalized = self.attn_hc.combine_norm_runtime(residual, block, injection)
        mixed, injection = self.mlp_hc.mix_runtime(residual, normalized)
        block = self.moe(mixed)
        residual = self.mlp_hc.combine_runtime(residual, block, injection)
        residual.masked_fill_(~active[:, None], 0)
        hidden, _ = self.final_mixer.mix_runtime(residual)
        return MTPOutput(residual, hidden, self.lm_head(torch.index_select(hidden, 0, output_indices)))
