# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 Assistant frozen-KV multi-token proposals and stochastic verification (Breeze)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.breeze_ops import (
    BreezeEmbedding,
    BreezeLinear,
    BreezeVocabularyProjection,
)
from hyperflare_jetson_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftDistribution
from hyperflare_jetson_recipes.components.runtime_helpers import Metadata
from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
)
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .attention import CacheBindings, cache_bindings
from .config import PAGE_TOKENS
from .decoder import PreparedDecoder, PreparedLayer, softcap_logits
from .fused_ops import fused_draft_shortlist
from .weights import ModelWeights


class AssistantRoundContext(NamedTuple):
    """Frozen-KV geometry and constant RoPE tables shared across every draft step of a round."""

    metadata: Metadata
    cache_metadata: CacheBindings
    sliding_cos: torch.Tensor
    sliding_sin: torch.Tensor
    full_cos: torch.Tensor
    full_sin: torch.Tensor


class PreparedAssistant:
    """Single-position recurrent Gemma 4 Assistant reading from the target's frozen donor KV cache."""

    def __init__(
        self,
        weights: ModelWeights,
        pool,
        batch: int,
        *,
        session: BreezeSession,
        name: str,
        examples: dict,
        max_rows: int | None = None,
    ) -> None:
        if weights.draft is None or weights.config.draft is None:
            raise ValueError("PreparedAssistant requires loaded Gemma 4 Assistant weights")
        self.batch = int(batch)
        draft_max_rows = self.batch if max_rows is None else max(self.batch, int(max_rows))
        target_config = weights.config
        draft_config = weights.config.draft
        draft = weights.draft
        self.target_vocab = target_config.vocabulary
        self.draft_hidden = draft_config.hidden
        self.eps = draft_config.rms_norm_eps
        self.softcap = draft_config.final_logit_softcapping
        device = weights.embedding.device

        def ex(role: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return declaration_tensor(examples, f"assistant.{role}", shape, dtype, device)

        token_ids_ex = ex("token_ids", (self.batch,), torch.int64)
        live_rows_ex = ex("live_rows", (1,), torch.int32)
        token_embed = ex("token_embed", (self.batch, target_config.hidden))
        concat_in = ex("concat_in", (self.batch, 2 * target_config.hidden))
        hidden_states = ex("hidden_states", (self.batch, draft_config.hidden))
        sampled_normed = ex("sampled_normed", (self.batch, draft_config.hidden))
        projected = ex("projected", (self.batch, target_config.hidden))

        self.embedding = BreezeEmbedding(
            weights.embedding,
            token_ids_ex,
            token_embed,
            num_rows=live_rows_ex,
            session=session,
            name=f"{name}.embedding",
        )
        self.embed_scale = persistent_copy(torch.tensor(target_config.hidden**0.5, dtype=torch.bfloat16, device=device))

        self.pre_projection = BreezeLinear(
            concat_in, draft.pre_projection, hidden_states,
            session=session, name=f"{name}.pre_projection", max_rows=draft_max_rows,
        )
        self.post_projection = BreezeLinear(
            sampled_normed, draft.post_projection, projected,
            session=session, name=f"{name}.post_projection", max_rows=draft_max_rows,
        )

        self.sliding_inv_freq = persistent_copy(draft_config.rotary_inverse("sliding_attention", device))
        self.full_inv_freq = persistent_copy(draft_config.rotary_inverse("full_attention", device))

        self.layers = [
            PreparedLayer(
                index,
                layer_weights,
                draft_config,
                hidden_states,
                self.batch,
                pool,
                mode="decode",
                session=session,
                name=f"{name}.layer{index}",
                examples=examples,
                linear_max_rows=draft_max_rows,
            )
            for index, layer_weights in enumerate(draft.layers)
        ]

        self.final_norm_w = draft.norm

        if draft_config.use_ordered_embeddings:
            self.uses_shortlist = True
            self.head: BreezeVocabularyProjection | None = None
            centroid_logits = ex("centroid_logits", (self.batch, draft_config.num_centroids))
            self.centroid_proj: BreezeLinear | None = BreezeLinear(
                sampled_normed, draft.centroids, centroid_logits,
                session=session, name=f"{name}.centroids", max_rows=draft_max_rows,
            )
            self.num_centroids = draft_config.num_centroids
            self.top_k = draft_config.centroid_intermediate_top_k
            self.vocab_per_centroid = target_config.vocabulary // draft_config.num_centroids
            self.shortlist_size = min(DRAFT_CANDIDATES, self.top_k * self.vocab_per_centroid)
            self.token_ordering = draft.token_ordering
            self.head_flat = draft.head
        else:
            self.uses_shortlist = False
            self.shortlist_size = 0
            self.centroid_proj = None
            logits_out = ex("logits", (self.batch, target_config.vocabulary))
            self.head = BreezeVocabularyProjection(
                sampled_normed, draft.head, logits_out,
                session=session, name=f"{name}.head", max_rows=draft_max_rows,
            )

        self.embedding.functional(session=session, dynamic_inputs=True)
        self.pre_projection.functional(session=session)
        self.post_projection.functional(session=session)
        for layer in self.layers:
            layer.functional(session=session)
        if self.head is not None:
            self.head.functional(session=session)
        if self.centroid_proj is not None:
            self.centroid_proj.functional(session=session)

    def prepare_round_context(
        self,
        before: torch.Tensor,
        states: torch.Tensor,
        pages: torch.Tensor,
        live_rows: torch.Tensor,
        active: torch.Tensor,
    ) -> AssistantRoundContext:
        starts = (before - 1).clamp_min(0)
        lengths = active.int()
        safe_pages = torch.where(active[:, None], pages, -1)
        zero_tokens = torch.zeros((self.batch, 1), dtype=torch.int64, device=before.device)
        m = Metadata.pack(
            starts,
            lengths,
            states,
            safe_pages,
            zero_tokens,
            live_rows,
            token_capacity=self.batch,
            sample_count=self.batch,
        )
        cache_metadata = cache_bindings(m)
        # Match HF SinglePositionMultiTokenCandidateGenerator: keep position_ids fixed at
        # the pending token's position (`before`) across every frozen-KV draft step.
        pos = torch.where(m.positions >= 0, before[m.requests], 0).float()[:, None]
        s_freq = pos * self.sliding_inv_freq[None, :]
        s_emb = torch.cat((s_freq, s_freq), dim=-1)
        sliding_cos, sliding_sin = s_emb.cos().bfloat16(), s_emb.sin().bfloat16()
        f_freq = pos * self.full_inv_freq[None, :]
        f_emb = torch.cat((f_freq, f_freq), dim=-1)
        full_cos, full_sin = f_emb.cos().bfloat16(), f_emb.sin().bfloat16()
        return AssistantRoundContext(m, cache_metadata, sliding_cos, sliding_sin, full_cos, full_sin)

    def step(
        self,
        tokens: torch.Tensor,
        prev_hidden: torch.Tensor,
        ctx: AssistantRoundContext,
        *,
        need_next: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        m = ctx.metadata
        step_tokens = torch.where(m.positions >= 0, tokens[m.requests], 0)
        token_embed = self.embedding(token_ids=step_tokens, num_rows=m.live_counts[:1]) * self.embed_scale
        hidden = self.pre_projection(torch.cat((token_embed, prev_hidden[m.requests]), dim=-1))
        normed: torch.Tensor | None = None
        num_layers = len(self.layers)
        for index, layer in enumerate(self.layers):
            cos, sin = (ctx.sliding_cos, ctx.sliding_sin) if layer.is_sliding else (ctx.full_cos, ctx.full_sin)
            next_w = self.layers[index + 1].input_layernorm_w if index + 1 < num_layers else self.final_norm_w
            hidden, normed = layer.forward_body_and_scale(
                hidden, cos, sin, metadata=m, cache_metadata=ctx.cache_metadata, normed=normed, next_norm_w=next_w
            )

        assert normed is not None
        sampled = normed[m.sample_indices]
        projected = self.post_projection(sampled) if need_next else prev_hidden
        if not self.uses_shortlist:
            logits = softcap_logits(self.head(sampled), self.softcap)
            return logits, None, projected

        assert self.centroid_proj is not None
        centroid_logits = self.centroid_proj(sampled)
        shortlist_scores, shortlist_ids = fused_draft_shortlist(
            sampled,
            centroid_logits,
            self.head_flat,
            self.token_ordering,
            softcap=float(self.softcap) if self.softcap is not None else 0.0,
            num_centroids=self.num_centroids,
            cluster_size=self.vocab_per_centroid,
            top_clusters_k=self.top_k,
            shortlist_k=self.shortlist_size,
        )
        return shortlist_scores, shortlist_ids, projected


class PreparedRound:
    """Multi-step Assistant proposal loop followed by parallel target verification and commit."""

    def __init__(
        self,
        *,
        weights: ModelWeights,
        pool,
        table,
        inputs,
        requests,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        rng,
        draft_offset: torch.Tensor,
        draft_generation: torch.Tensor,
        batch: int,
        width: int,
        session: BreezeSession,
        name: str,
        examples: dict,
        inv_freqs: tuple[torch.Tensor, torch.Tensor],
        head_max_rows: int | None = None,
        draft_max_rows: int | None = None,
    ) -> None:
        b, w = int(batch), int(width)
        self.batch, self.width = b, w
        self.name = name
        self.inputs, self.requests, self.pool = inputs, requests, pool
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.rng, self.draft_offset, self.draft_generation = rng, draft_offset, draft_generation
        self.hidden = weights.config.hidden
        self.vocabulary = weights.config.vocabulary
        device = weights.embedding.device

        self.decoder = PreparedDecoder(
            weights,
            b * w,
            b * w,
            pool,
            table,
            mode="decode" if w == 1 else "verify",
            session=session,
            name=f"{name}.target",
            examples=examples,
            inv_freqs=inv_freqs,
            batch=b,
            head_max_rows=head_max_rows,
        )
        self.decoder.functional(session=session)
        self.draft = (
            None
            if w == 1
            else PreparedAssistant(
                weights,
                pool,
                b,
                session=session,
                name=f"{name}.draft",
                examples=examples,
                max_rows=draft_max_rows,
            )
        )

        def ex(role: str, shape: tuple[int, ...], dtype: torch.dtype = torch.int64) -> torch.Tensor:
            return declaration_tensor(examples, f"round.{role}", shape, dtype, device)

        target_logits_ex = ex("target_logits", (b, w, self.vocabulary), torch.bfloat16)
        use_shortlist = self.draft is not None and self.draft.uses_shortlist
        draft_logits_ex = ex(
            "draft_logits", (b, 1, self.vocabulary), torch.float32 if use_shortlist else torch.bfloat16
        )
        candidates_ex = ex("candidates", (b, w))
        drafts_ex = ex("drafts", (b, w - 1))
        seed_ex = ex("seed", (b,))
        offset_ex = ex("offset", (b,))
        sampled_ex = ex("sampled", (b,))
        support_ids_ex = ex("draft_support_ids", (b, DRAFT_CANDIDATES), torch.int64)
        support_probs_ex = ex("draft_support_probs", (b, DRAFT_CANDIDATES), torch.float32)

        args = (
            requests,
            inputs.row_slot_ids[:b],
            inputs.row_generations[:b],
            inputs.live_rows,
        )
        proposals = (
            ()
            if w == 1
            else tuple(
                PreparedDraftDistribution(
                    draft_logits_ex,
                    *args,
                    drafts_ex,
                    prefix_offset=i,
                    seed=seed_ex,
                    offset=offset_ex,
                    sampled=sampled_ex,
                )
                for i in range(w - 1)
            )
        )
        if use_shortlist:
            sl_scores_ex = ex("shortlist_scores", (b, self.draft.shortlist_size), torch.float32)
            sl_ids_ex = ex("shortlist_ids", (b, self.draft.shortlist_size), torch.int64)
            for proposal in proposals:
                proposal.bind_shortlist_scores(sl_scores_ex, sl_ids_ex)
        for proposal in proposals:
            proposal.proposal.bind_support(support_ids_ex, support_probs_ex, write_dense=not use_shortlist)
            proposal.prepare()
        verify = PreparedSparseSpeculativeVerification(
            target_logits_ex,
            *args,
            rng=rng,
            token_limits=inputs.query_lengths[:b],
        )
        verify.prepare()
        commit = PreparedSpeculativeCommit(
            requests,
            verify.output,
            candidates_ex,
            inputs.row_slot_ids[:b],
            inputs.row_generations[:b],
            inputs.live_rows,
            completion,
            frame,
            sequence,
            logits=target_logits_ex,
            rng=rng,
            token_limits=inputs.query_lengths[:b],
            draft_context_lag=0,
        )
        commit.prepare()
        for op in (*proposals, verify, commit):
            op.functional(session=session)
        self.operations = (proposals, verify, commit)

    def __call__(self) -> None:
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        proposals, verify, commit = self.operations
        device = req.generation.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        raw_limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        pending = req.pending_token[safe]
        end = before + raw_limits

        valid = ~duplicate & (inp.live_rows <= b) & (raw_limits >= 1) & (raw_limits <= w)
        valid &= ((before >= 1) if w > 1 else (before >= 0)) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])
        valid &= (pending >= 0) & (pending < self.vocabulary)

        present = resident & (req.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        req.status.copy_(torch.where(bad_slots, ERROR, req.status))
        req.error_code.copy_(torch.where(bad_slots, 32, req.error_code))

        active = present & valid
        limits = torch.where(active, raw_limits, 0)
        states = torch.where(active, state_raw, 0)

        candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        draft_support_ids = torch.empty((b, w - 1, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
        draft_support_probs = torch.empty((b, w - 1, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
        draft_valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        candidates[:, 0].copy_(torch.where(active, pending, 0))
        base_offset = torch.where(
            self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0
        )
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN

        if w > 1:
            previous = torch.empty((b, self.hidden), dtype=torch.bfloat16, device=device)
            gather_rows(self.pool.last_hidden, states, previous)
            draft_ctx = self.draft.prepare_round_context(before, states, pages, inp.live_rows, active)
            for i, proposal in enumerate(proposals):
                tokens = candidates[:, 0] if i == 0 else drafts[:, i - 1]
                proposing = active & (i < limits - 1)
                draft_out, shortlist_ids, previous = self.draft.step(
                    tokens, previous, draft_ctx, need_next=(i + 1 < len(proposals))
                )
                scratch = {
                    name: torch.empty(shape, dtype=dtype, device=device)
                    for name, (shape, dtype) in proposal.layout.items()
                }
                if b == 1:
                    scratch["support_ids"] = draft_support_ids[:, i]
                    scratch["support_probabilities"] = draft_support_probs[:, i]
                else:
                    scratch["support_ids"] = torch.empty((b, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
                    scratch["support_probabilities"] = torch.empty(
                        (b, DRAFT_CANDIDATES), dtype=torch.float32, device=device
                    )
                sampled = torch.empty((b,), dtype=torch.int64, device=device)
                if shortlist_ids is not None:
                    proposal.run(
                        scratch,
                        None,
                        shortlist_scores=draft_out,
                        shortlist_ids=shortlist_ids,
                        candidates=drafts,
                        seed=seed,
                        offset=base_offset + 4 * i,
                        sampled=sampled,
                    )
                else:
                    proposal.run(
                        scratch,
                        draft_out.view(b, 1, -1),
                        candidates=drafts,
                        seed=seed,
                        offset=base_offset + 4 * i,
                        sampled=sampled,
                    )
                drafts[:, i].copy_(sampled)
                if b != 1:
                    draft_support_ids[:, i].copy_(scratch["support_ids"])
                    draft_support_probs[:, i].copy_(scratch["support_probabilities"])
                draft_valid[:, i].copy_(scratch["valid"][:, 0] & proposing)
            matches = active[None] & (slots[None] == slot_ids[:, None])
            base = torch.where(matches, base_offset[None], 0).sum(1)
            self.draft_offset.copy_(torch.where(matches.any(1), base + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matches.any(1), req.generation, self.draft_generation))

        candidates[:, 1:].copy_(drafts)
        metadata = Metadata.pack(
            before,
            limits,
            states,
            torch.where(active[:, None], pages, -1),
            candidates,
            inp.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
        )
        hidden, logits = self.decoder(metadata)
        acceptance = verify.run(
            logits.view(b, w, -1),
            drafts,
            draft_support_ids,
            draft_support_probs,
            draft_valid,
        )
        committed = commit(logits.view(b, w, -1), acceptance=acceptance, inputs=candidates)
        counts = committed.emitted_count
        selected = hidden.view(b, w, self.hidden)[row_ids, (counts - 1).long().clamp_min(0)]
        save_hidden(selected, self.pool.last_hidden, metadata.state_rows, counts > 0)
