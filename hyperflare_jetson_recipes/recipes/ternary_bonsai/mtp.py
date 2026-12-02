# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5/3.8 single-layer Q4_0 MTP drafter and speculative verification rounds for Ternary Bonsai 2.5 27B."""

from __future__ import annotations

import math
import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, save_hidden, scatter_rows
from ignition.preparation.persistent import persistent_copy, persistent_empty

from hyperflare_jetson_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_qk_norm_rope_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import (
    GDNSpecRecords,
    gdn_commit_all,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import (
    PTQ1Linear,
    PTQ1Workspace,
    Q4Linear,
    Q4SwiGLU,
    fused_add_rmsnorm,
    op_fused_attn_sigmoid_gate_bf16,
    op_fused_mtp_eh_norm_concat_bf16,
    op_quantize_q8_1_pt_bf16,
    ptq1_0_embedding,
    q8_pt_bytes,
)
from hyperflare_jetson_recipes.components.runtime_helpers import (
    BatchInputs,
    Metadata,
    PreparedGeneration,
    gather_rotary_offset,
    rotary_offset_region,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import BonsaiConfig, PAGE_TOKENS, rotary_axes
from .decoder import DecoderScratch, PreparedBonsaiDecoder
from .pool import ContinuationPool
from .weights import BonsaiMTPWeights, BonsaiWeights


class PreparedBonsaiMTP:
    """Single-layer Q4_0 MTP draft head (blk.64) + shared PTQ2 lm_head."""

    def __init__(
        self,
        weights: BonsaiWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        rows: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        cache_only: bool = False,
        scratch: DecoderScratch | None = None,
    ):
        if weights.mtp is None:
            raise ValueError("PreparedBonsaiMTP requires loaded blk.64 MTP weights")
        self.weights = weights
        self.mtp: BonsaiMTPWeights = weights.mtp
        self.config: BonsaiConfig = weights.config
        self.pool = pool
        self.tokens = tokens
        self.rows = rows
        self.device = device
        self.ptq1_ws = ptq1_ws
        self.cache_only = cache_only

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rope_dim, 2, dtype=torch.float32) / cfg.rope_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))
        self.rotary_axes = persistent_copy(rotary_axes(cfg.rotary_sections, cfg.rope_dim // 2).to(device))

        self.eh_proj = Q4Linear(
            self.mtp.eh_proj.qs, self.mtp.eh_proj.scales,
            self.mtp.eh_proj.out_features, self.mtp.eh_proj.in_features,
            workspace=ptq1_ws,
        )
        self.attn_kv = Q4Linear(
            self.mtp.attn_kv_packed.qs, self.mtp.attn_kv_packed.scales,
            self.mtp.attn_kv_packed.out_features, self.mtp.attn_kv_packed.in_features,
            workspace=ptq1_ws,
        )

        if not cache_only:
            self.attn_q = Q4Linear(
                self.mtp.attn_q.qs, self.mtp.attn_q.scales,
                self.mtp.attn_q.out_features, self.mtp.attn_q.in_features,
                workspace=ptq1_ws,
            )
            self.attn_output = Q4Linear(
                self.mtp.attn_output.qs, self.mtp.attn_output.scales,
                self.mtp.attn_output.out_features, self.mtp.attn_output.in_features,
                workspace=ptq1_ws,
            )
            self.ffn_swiglu = Q4SwiGLU(
                self.mtp.ffn_up.qs, self.mtp.ffn_up.scales,
                self.mtp.ffn_gate.qs, self.mtp.ffn_gate.scales,
                self.mtp.ffn_up.out_features, self.mtp.ffn_up.in_features,
                workspace=ptq1_ws,
            )
            self.ffn_down = Q4Linear(
                self.mtp.ffn_down.qs, self.mtp.ffn_down.scales,
                self.mtp.ffn_down.out_features, self.mtp.ffn_down.in_features,
                workspace=ptq1_ws,
            )
            signs_h = weights.hadamard_signs.get(weights.output_head.in_features) if weights.output_head.hadamard else None
            self.lm_head = PTQ1Linear(
                weights.output_head.data,
                weights.output_head.out_features, weights.output_head.in_features,
                signs=signs_h, workspace=ptq1_ws,
            )
            self.flashinfer_attn = FA2SM87PagedAttention(
                num_qo_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim_qk=cfg.head_dim,
                head_dim_vo=cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=tokens,
                batch_size=rows,
                max_pages=max_pages,
                kv_mode="k4v8_int4",
                workspace=fi_ws,
                window_left=-1,
                sm_scale=1.0 / math.sqrt(cfg.head_dim),
            )

    def __call__(
        self,
        token_ids: torch.Tensor,
        hidden_in: torch.Tensor,
        positions: torch.Tensor,
        page_table: torch.Tensor,
        token_page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        query_start_loc: torch.Tensor,
        *,
        live_count: torch.Tensor | None = None,
        rotary_positions: torch.Tensor | None = None,
        vision_state=None,
        vision_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        cfg = self.config
        w = self.weights
        m = self.mtp
        t = self.tokens
        dev = self.device

        emb_signs = w.hadamard_signs.get(cfg.hidden) if w.token_embd_inverse_hadamard else None
        tok_embd = ptq1_0_embedding(
            w.token_embd.data,
            token_ids,
            vocab_size=cfg.vocabulary,
            hidden_size=cfg.hidden,
            signs=emb_signs,
        )
        if vision_state is not None and vision_indices is not None:
            v_slot = vision_state.feature_slot.long().clamp(0, vision_state.arena.shape[0] - 1)
            v_idx = vision_indices.long().clamp(0, vision_state.arena.shape[1] - 1)
            tok_embd = torch.where(
                (token_ids == vision_state.image_token)[:, None],
                vision_state.arena[v_slot, v_idx],
                tok_embd,
            )
        eh_buf = torch.empty((t, 2 * cfg.hidden), dtype=torch.bfloat16, device=dev)
        op_fused_mtp_eh_norm_concat_bf16(tok_embd, hidden_in.contiguous(), m.enorm, m.hnorm, eh_buf, cfg.rms_norm_eps)
        h = self.eh_proj(eh_buf, live_count=live_count)
        norm_buf = torch.empty((t, cfg.hidden), dtype=torch.bfloat16, device=dev)
        normed = fused_add_rmsnorm(h, None, m.attn_norm, norm_buf, cfg.rms_norm_eps)
        normed_q8 = None
        if not self.cache_only and t <= 8:
            normed_q8 = torch.empty((q8_pt_bytes(t, cfg.hidden),), dtype=torch.uint8, device=dev)
            op_quantize_q8_1_pt_bf16(normed.contiguous(), normed_q8)
        kv_all = self.attn_kv(normed, pre_q8=normed_q8, live_count=live_count)

        if rotary_positions is None:
            pos = positions.clamp_min(0).float()
            freqs = pos[:, None] * self.inv_freq[None, :]
        else:
            rcols = (
                rotary_positions.clamp_min(0).expand(-1, 3)
                if rotary_positions.shape[1] == 1
                else rotary_positions.clamp_min(0)
            )
            freqs = rcols[:, self.rotary_axes].float() * self.inv_freq[None, :]
        cos = freqs.cos().contiguous()
        sin = freqs.sin().contiguous()

        cols = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=token_page_table.shape[1] - 1)
        tok_rows = torch.arange(positions.numel(), device=dev)
        tok_pages = token_page_table[tok_rows, cols]
        slots = torch.where(
            (positions >= 0) & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + positions.remainder(PAGE_TOKENS),
            -1,
        )
        draft_kv_u8 = self.pool.pages["draft_kv"]
        dummy_q = torch.empty((1,), dtype=torch.bfloat16, device=dev)
        dummy_g = torch.empty((1,), dtype=torch.bfloat16, device=dev)
        op_fused_qk_norm_rope_kv_write_packed_k4v8(
            kv_all,
            m.attn_q_norm,
            m.attn_k_norm,
            cos,
            sin,
            slots,
            dummy_q,
            dummy_g,
            draft_kv_u8,
            0,
            1,
            PAGE_TOKENS,
            0,
            cfg.num_kv_heads,
            cfg.rms_norm_eps,
            False,
        )
        if self.cache_only:
            return None

        q_all = self.attn_q(normed, pre_q8=normed_q8)
        attn_q_buf = torch.empty((t, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        attn_gate_buf = torch.empty((t, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
        dummy_kv = torch.empty((1,), dtype=torch.uint8, device=dev)
        op_fused_qk_norm_rope_kv_write_packed_k4v8(
            q_all,
            m.attn_q_norm,
            m.attn_k_norm,
            cos,
            sin,
            slots,
            attn_q_buf,
            attn_gate_buf,
            dummy_kv,
            0,
            1,
            PAGE_TOKENS,
            cfg.num_heads,
            0,
            cfg.rms_norm_eps,
            False,
        )

        attn_out_buf = torch.empty((t, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        attended = self.flashinfer_attn.run_packed(
            attn_q_buf, draft_kv_u8, 0, 1, page_table, cache_seqlens,
            query_start_loc, attn_out_buf, already_planned=False,
        )
        attn_gated_buf = torch.empty((t, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
        op_fused_attn_sigmoid_gate_bf16(attended, attn_gate_buf, attn_gated_buf)
        attn_out = self.attn_output(attn_gated_buf)
        ffn_norm_buf = torch.empty((t, cfg.hidden), dtype=torch.bfloat16, device=dev)
        ffn_in = fused_add_rmsnorm(h, attn_out, m.post_attn_norm, ffn_norm_buf, cfg.rms_norm_eps)
        swiglu_out = self.ffn_swiglu(ffn_in)
        ffn_out = self.ffn_down(swiglu_out)
        head_norm_buf = torch.empty((t, cfg.hidden), dtype=torch.bfloat16, device=dev)
        h_nextn = fused_add_rmsnorm(h, ffn_out, m.shared_head_norm, head_norm_buf, cfg.rms_norm_eps)
        logits = self.lm_head(h_nextn)
        return h_nextn, logits


class PreparedSpeculativePrefill:
    """Target prefill followed by draft-KV absorption of every committed (h[i], x[i+1]) pair."""

    def __init__(
        self,
        generation: PreparedGeneration,
        absorb: PreparedBonsaiMTP,
        inputs: BatchInputs,
        requests,
        pool: ContinuationPool,
        *,
        vision_state=None,
    ):
        self.generation = generation
        self.absorb = absorb
        self.inputs = inputs
        self.requests = requests
        self.pool = pool
        self.vision_state = vision_state
        self.rotary_offset = rotary_offset_region(pool)
        self.tokens = generation.batch.tokens
        self.hidden_size = generation.decoder.config.hidden

    def __call__(self):
        b, r = self.inputs, self.requests
        device = b.token_ids.device
        slot = b.row_slot_ids[:1].long().clamp(0, r.capacity - 1)
        before = r.consumed_tokens[slot]
        previous = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, b.request_state_rows[slot, 0], previous)
        previous_rope = None
        if self.rotary_offset is not None:
            previous_rope = torch.empty((1, 3), dtype=torch.int64, device=device)
            gather_rows(self.pool.last_rope_pos, b.request_state_rows[slot, 0], previous_rope)

        metadata = self.generation.batch.begin()
        sample_hidden, logits, all_hidden = self.generation.decoder(metadata, return_all_hidden=True)
        save_hidden(sample_hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        if self.rotary_offset is not None and metadata.rotary_positions is not None:
            sample_rope = metadata.rotary_positions[metadata.sample_indices]
            scatter_rows(
                sample_rope, metadata.state_rows, self.pool.last_rope_pos, metadata.lengths > 0,
                memory_capacity=self.pool.memory_capacity,
            )
        self.generation.batch.finish(metadata)
        self.generation.sampling.run(logits)

        # Absorb (h[i], x[i+1]) at draft positions max(before - 1, 0) .. before + length - 2.
        length = metadata.lengths[0].long()
        skip = (before[0] == 0).long()
        absorb_len = (length - skip).clamp_min(0)
        draft_start = (before[0] - 1).clamp_min(0)
        rows = torch.arange(self.tokens, device=device)
        live = rows < absorb_len
        tok_idx = (rows + skip).clamp_max(self.tokens - 1)
        draft_tokens = torch.where(live, metadata.token_ids[tok_idx], 0)
        draft_hidden = all_hidden[(tok_idx - 1).clamp_min(0)]
        draft_hidden = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, draft_hidden)
        draft_pos = torch.where(live, draft_start + rows, -1)
        draft_rope = None
        if self.rotary_offset is not None and metadata.rotary_positions is not None:
            raw_rope = metadata.rotary_positions[(tok_idx - 1).clamp_min(0)]
            draft_rope = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous_rope, raw_rope)
            draft_rope = torch.where(live[:, None], draft_rope, -1)
        draft_vis_indices = (
            None
            if self.vision_state is None
            else self.vision_state.prefill.vision_token_indices[: self.tokens][tok_idx]
        )
        draft_pt = torch.where((metadata.lengths > 0)[:, None], b.draft_page_tables[slot], -1)
        draft_tpt = draft_pt.expand(self.tokens, -1)
        draft_cu = torch.stack((torch.zeros((), dtype=torch.int32, device=device), absorb_len.to(torch.int32)))
        draft_seqlens = (draft_start + absorb_len).to(torch.int32).unsqueeze(0)
        self.absorb(
            draft_tokens,
            draft_hidden,
            draft_pos,
            draft_pt,
            draft_tpt,
            draft_seqlens,
            draft_cu,
            rotary_positions=draft_rope,
            vision_state=self.vision_state,
            vision_indices=draft_vis_indices,
        )


class PreparedSpeculativeRound:
    """Complete captured speculative round: draft -> target verify -> verify_chain -> commit -> absorb."""

    def __init__(
        self,
        weights: BonsaiWeights,
        pool: ContinuationPool,
        requests,
        inputs: BatchInputs,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        batch: int,
        width: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        gdn_layers: tuple[int, ...],
        rng: SpeculativeRngState,
        draft_generation: torch.Tensor,
        draft_offset: torch.Tensor,
        device: torch.device,
        session,
        decoder_scratch: DecoderScratch | None = None,
    ):
        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.batch = batch
        self.width = width
        self.max_pages = max_pages
        self.gdn_layers = gdn_layers if width > 1 else ()
        self.rng = rng
        self.draft_generation = draft_generation
        self.draft_offset = draft_offset
        self.device = device
        self.rotary_offset = rotary_offset_region(pool)

        cfg = self.config
        self.target_decoder = PreparedBonsaiDecoder(
            weights, pool, tokens=batch * width, rows=batch, max_pages=max_pages,
            ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
        )
        self.draft = (
            PreparedBonsaiMTP(
                weights, pool, tokens=batch, rows=batch, max_pages=max_pages,
                ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, cache_only=False, scratch=decoder_scratch,
            )
            if width > 1
            else None
        )
        # For width > 1, self.draft at i=0 always writes k=0 (previous, pending) into draft KV,
        # so self.absorb only needs to absorb k=1..emitted_count-1 (at most batch * (width - 1) tokens).
        absorb_tokens = batch * (width - 1) if width > 1 else batch
        self.absorb = PreparedBonsaiMTP(
            weights, pool, tokens=absorb_tokens, rows=batch, max_pages=max_pages,
            ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, cache_only=True, scratch=decoder_scratch,
        )

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, cfg.vocabulary),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, cfg.vocabulary),
        }
        if width > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(batch, 1, cfg.vocabulary)

        scratch = self._sampling_scratch(device)
        args = (requests, inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows)
        drafts_ex = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        target_logits_ex = torch.zeros((batch, width, cfg.vocabulary), dtype=torch.bfloat16, device=device)
        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex, *args, drafts_ex, workspace=scratch["target"]
        )
        self.target_dist.prepare()

        self.proposals = ()
        if width > 1:
            draft_logits_ex = torch.zeros((batch, 1, cfg.vocabulary), dtype=torch.bfloat16, device=device)
            seed_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            off_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            samp_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_ex, *args, drafts_ex, prefix_offset=i,
                    seed=seed_ex, offset=off_ex, sampled=samp_ex,
                    workspace=scratch["proposal"],
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.prepare()

        probs_ex = torch.zeros((batch, width - 1, cfg.vocabulary), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex, drafts_ex, self.target_dist.probabilities, *args,
            rng=rng, draft_valid=valid_ex, target_valid=self.target_dist.valid,
            token_limits=inputs.query_lengths[:batch], workspace=scratch["verify"],
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests, self.verify.output, candidates_ex,
            inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows,
            completion, frame, sequence,
            logits=target_logits_ex, rng=rng, token_limits=inputs.query_lengths[:batch],
            draft_context_lag=1,
        )
        self.commit.prepare()

        self.target_dist.functional(session=session)
        for prop in self.proposals:
            prop.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session)

    def _sampling_scratch(self, device: torch.device, roles: tuple[str, ...] | None = None):
        selected = self.sampling_layouts.keys() if roles is None else roles
        return {
            role: {name: torch.empty(shape, dtype=dtype, device=device) for name, (shape, dtype) in self.sampling_layouts[role].items()}
            for role in selected
            if role in self.sampling_layouts
        }

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        device = self.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        pending = req.pending_token[safe]
        end = before + limits

        valid = ~duplicate & (inp.live_rows <= b) & (limits >= 1) & (limits <= w)
        valid &= (before >= 0) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])
        valid &= (pending >= 0) & (pending < cfg.vocabulary)

        present = resident & (req.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        req.status.copy_(torch.where(bad_slots, ERROR, req.status))
        req.error_code.copy_(torch.where(bad_slots, 32, req.error_code))

        active = present & valid
        state_rows = torch.where(active, state_raw, 0)

        previous = torch.empty((b, cfg.hidden), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, state_rows, previous)
        previous_rope = None
        delta = None
        if self.rotary_offset is not None:
            previous_rope = torch.empty((b, 3), dtype=torch.int64, device=device)
            gather_rows(self.pool.last_rope_pos, state_rows, previous_rope)
            delta = gather_rotary_offset(self.rotary_offset, state_rows)

        base_offset = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, cfg.vocabulary), dtype=torch.float32, device=device)
        valid_draft = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        sampled = torch.zeros_like(before)

        draft_pt = torch.where(active[:, None], inp.draft_page_tables[safe], -1)
        draft_hidden = previous

        if self.proposals:
            proposal_scratch = self._sampling_scratch(device, ("proposal",))["proposal"]
        for i, proposal in enumerate(self.proposals):
            token = pending if i == 0 else drafts[:, i - 1]
            proposing = active & (i < limits - 1)
            # At i == 0, always write (previous, pending) to draft KV for every active row so
            # self.absorb never re-computes k = 0 (valid_draft[:, 0] still masks by proposing).
            write_draft = active if i == 0 else proposing
            d_lengths = write_draft.to(torch.int32)
            d_ends = d_lengths.cumsum(0, dtype=torch.int32)
            d_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), d_ends))
            d_pos = torch.where(write_draft, (before - 1 + i).clamp_min(0), -1)
            d_rope = None
            if self.rotary_offset is not None:
                raw_d_rope = (
                    previous_rope
                    if i == 0
                    else (before - 1 + i + delta).clamp_min(0)[:, None].expand(-1, 3)
                )
                d_rope = torch.where(write_draft[:, None], raw_d_rope, -1)
            d_seqlens = torch.where(write_draft, (before + i).clamp_min(1).to(torch.int32), 0)
            hidden_out, draft_logits = self.draft(
                torch.where(write_draft, token, 0),
                draft_hidden,
                d_pos,
                draft_pt,
                draft_pt,
                d_seqlens,
                d_cu,
                rotary_positions=d_rope,
            )
            draft_hidden = hidden_out
            proposal.run(
                proposal_scratch, draft_logits.view(b, 1, -1),
                candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
            )
            probabilities[:, i].copy_(proposal_scratch["probabilities"][:, 0])
            drafts[:, i].copy_(sampled)
            valid_draft[:, i].copy_(proposal_scratch["valid"][:, 0] & proposing)

        if w > 1:
            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matched, req.generation, self.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)

        # Build packed target verification metadata for B * W tokens.
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        t_ends = t_lengths.cumsum(0, dtype=torch.int32)
        t_starts = t_ends - t_lengths
        offsets = torch.arange(b * w, device=device)
        t_req = (offsets[:, None] >= t_ends[None, :]).sum(1).clamp_max(b - 1)
        t_col = offsets - t_starts[t_req]
        t_live = offsets < t_ends[-1]
        t_pos = torch.where(t_live, before[t_req] + t_col, -1)
        t_rope = (
            None
            if self.rotary_offset is None
            else torch.where(t_live[:, None], (t_pos + delta[t_req]).clamp_min(0)[:, None].expand(-1, 3), -1)
        )
        t_src = (t_req * w + t_col).clamp(0, b * w - 1)
        t_toks = torch.where(t_live, candidates.reshape(-1)[t_src], 0)
        t_pages = torch.where(active[:, None], pages, -1)
        cols_w = torch.arange(w, device=device)
        sample_indices = (t_starts[:, None] + cols_w).clamp(0, b * w - 1).reshape(-1)

        target_meta = Metadata(
            token_ids=t_toks,
            sample_indices=sample_indices,
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=device), t_ends)),
            state_rows=state_rows,
            starts=before,
            lengths=t_lengths,
            requests=t_req,
            positions=t_pos,
            page_table=t_pages,
            token_page_table=t_pages[t_req],
            live_counts=torch.cat((t_ends[-1:], inp.live_rows.clamp(0, b))),
            max_query_tokens=w,
            rotary_positions=t_rope,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if self.gdn_layers
            else None
        )
        sample_hidden, logits, _ = self.target_decoder(
            target_meta, spec_records=spec_records, return_all_hidden=True,
        )
        scratch = self._sampling_scratch(device, ("target", "verify"))
        logits_bw = logits.view(b, w, cfg.vocabulary)
        self.target_dist.run(scratch["target"], logits_bw, candidates=drafts)
        acceptance = self.verify.run(
            scratch["verify"], probabilities, scratch["target"]["probabilities"],
            scratch["target"]["valid"], drafts=drafts, draft_valid=valid_draft,
        )
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)

        if spec_records is not None:
            gdn_commit_all(
                self.pool, spec_records, state_rows.to(torch.int32), committed.emitted_count,
                num_k_heads=cfg.ssm_num_k_heads, num_v_heads=cfg.ssm_num_v_heads, head_dim=cfg.ssm_head_dim,
            )

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        selected_hidden = hidden_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)

        context_rope = None
        if self.rotary_offset is not None and t_rope is not None:
            t_rope_bw = t_rope[sample_indices].view(b, w, 3)
            selected_rope = t_rope_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
            scatter_rows(
                selected_rope, state_rows, self.pool.last_rope_pos, committed.emitted_count > 0,
                memory_capacity=self.pool.memory_capacity,
            )
            context_rope = torch.cat((previous_rope[:, None, :], t_rope_bw[:, :-1, :]), dim=1).reshape(b * w, 3)

        # Absorb committed pairs into draft KV cache (cache_only).
        # For w > 1, k=0 (previous, pending) was already written by self.draft at i=0; only absorb k=1..emitted-1.
        context = torch.cat((previous[:, None, :], hidden_bw[:, :-1, :]), dim=1).reshape(b * w, cfg.hidden)
        if w > 1:
            a_w = w - 1
            a_offsets = torch.arange(b * a_w, device=device)
            a_lengths = (committed.emitted_count - 1).clamp_min(0).to(torch.int32)
            a_ends = a_lengths.cumsum(0, dtype=torch.int32)
            a_starts = a_ends - a_lengths
            a_req = (a_offsets[:, None] >= a_ends[None, :]).sum(1).clamp_max(b - 1)
            a_col = a_offsets - a_starts[a_req]
            a_live = a_offsets < a_ends[-1]
            a_src = (a_req * w + a_col + 1).clamp(0, b * w - 1)
            a_toks = torch.where(a_live, candidates.reshape(-1)[a_src], 0)
            a_hidden = context[a_src]
            a_pos = torch.where(a_live, (before[a_req] + a_col).clamp_min(0), -1)
            a_rope = None if context_rope is None else torch.where(a_live[:, None], context_rope[a_src], -1)
            a_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), a_ends))
            a_seqlens = torch.where(a_lengths > 0, (before + a_lengths).clamp_min(1).to(torch.int32), 0)
            self.absorb(
                a_toks, a_hidden, a_pos, draft_pt, draft_pt[a_req], a_seqlens, a_cu,
                live_count=a_ends[-1:], rotary_positions=a_rope,
            )
        else:
            a_lengths = committed.emitted_count.to(torch.int32)
            a_ends = a_lengths.cumsum(0, dtype=torch.int32)
            a_starts = a_ends - a_lengths
            a_req = (offsets[:, None] >= a_ends[None, :]).sum(1).clamp_max(b - 1)
            a_col = offsets - a_starts[a_req]
            a_live = offsets < a_ends[-1]
            a_src = (a_req * w + a_col).clamp(0, b * w - 1)
            a_toks = torch.where(a_live, candidates.reshape(-1)[a_src], 0)
            a_hidden = context[a_src]
            a_pos = torch.where(a_live, (before[a_req] - 1 + a_col).clamp_min(0), -1)
            a_rope = None if context_rope is None else torch.where(a_live[:, None], context_rope[a_src], -1)
            a_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), a_ends))
            a_seqlens = torch.where(a_lengths > 0, (before - 1 + a_lengths).clamp_min(1).to(torch.int32), 0)
            self.absorb(
                a_toks, a_hidden, a_pos, draft_pt, draft_pt[a_req], a_seqlens, a_cu,
                live_count=a_ends[-1:], rotary_positions=a_rope,
            )
