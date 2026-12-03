# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 DFlash2 context absorption, block drafter, and speculative verification rounds for Ternary Bonsai 2 9B."""

from __future__ import annotations

import math
import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import save_hidden
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.candidate_selector_sm87 import Q8CandidateSelector
from hyperflare_jetson_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_dflash_context_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import (
    GDNSpecRecords,
    gdn_commit_all,
)
from hyperflare_jetson_recipes.components.grouped_convolution_sm87 import Q8GroupedConvolution
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    PQ2Linear,
    Q4Linear,
    Q4SwiGLU,
    op_fused_dflash_block_attn_merge_bf16,
    op_fused_dflash_qkv_norm_rope_bf16,
    pq2_embedding,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace, fused_add_rmsnorm
from hyperflare_jetson_recipes.components.runtime_helpers import (
    Metadata,
    PreparedGeneration,
    gather_rotary_offset,
    rotary_offset_region,
    rotary_positions,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import Bonsai9BConfig, PAGE_TOKENS, dflash_yarn_inv_freq_and_mscale
from .decoder import PreparedBonsai9BDecoder
from .pool import ContinuationPool
from .weights import Bonsai9BDFlashWeights, Bonsai9BWeights


class PreparedDFlash2Context:
    """Project accepted target hidden taps and write all 6 DFlash2 layers' K/V into packed FP8 draft_kv."""

    def __init__(
        self,
        weights: Bonsai9BWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        ptq1_ws: PTQ1Workspace,
        device: torch.device,
    ):
        if weights.dflash is None or weights.config.dflash is None:
            raise ValueError("PreparedDFlash2Context requires loaded DFlash2 weights")
        self.weights = weights
        self.df_weights: Bonsai9BDFlashWeights = weights.dflash
        self.config = weights.config
        self.df_config = weights.config.dflash
        self.pool = pool
        self.tokens = tokens
        self.device = device

        inv_freq, mscale = dflash_yarn_inv_freq_and_mscale(
            head_dim=self.df_config.head_dim,
            theta=self.df_config.rope_theta,
            scaling_type=self.df_config.rope_scaling_type,
            scaling_factor=self.df_config.rope_scaling_factor,
            original_context=self.df_config.rope_original_context,
            device=device,
        )
        self.inv_freq = persistent_copy(inv_freq)
        self.mscale = float(mscale)

        self.fc = Q4Linear(
            self.df_weights.fc.qs,
            self.df_weights.fc.scales,
            self.df_weights.fc.out_features,
            self.df_weights.fc.in_features,
            workspace=ptq1_ws,
        )
        self.context_kv = Q4Linear(
            self.df_weights.context_kv_packed.qs,
            self.df_weights.context_kv_packed.scales,
            self.df_weights.context_kv_packed.out_features,
            self.df_weights.context_kv_packed.in_features,
            workspace=ptq1_ws,
        )

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata: Metadata) -> None:
        df = self.df_weights
        df_cfg = self.df_config

        positions = metadata.positions
        offset = positions - metadata.starts[metadata.requests]
        count = counts[metadata.requests]
        valid = (positions >= 0) & (offset >= 0) & (offset < count)

        cols = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        tok_rows = torch.arange(positions.numel(), device=self.device)
        tok_pages = metadata.token_page_table[tok_rows, cols]
        slots = torch.where(
            valid & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + positions.remainder(PAGE_TOKENS),
            -1,
        )

        # DFlash2 rotates at the temporal axis (column 0 when three-axis M-RoPE is active).
        rpos = rotary_positions(metadata)
        tpos = (rpos[:, 0] if rpos.ndim == 2 else rpos).clamp_min(0).float()
        ang = tpos[:, None] * self.inv_freq[None, :]
        cos_buf = (ang.cos() * self.mscale).contiguous()
        sin_buf = (ang.sin() * self.mscale).contiguous()

        proj = self.fc(auxiliary)
        proj_norm = fused_add_rmsnorm(
            proj,
            None,
            df.enc_output_norm,
            torch.empty_like(proj),
            df_cfg.rms_norm_eps,
        )
        kv_all = self.context_kv(proj_norm)
        op_fused_dflash_context_kv_write_packed_k4v8(
            kv_all,
            df.context_k_norms,
            cos_buf,
            sin_buf,
            slots,
            self.pool.pages["draft_kv"],
            df_cfg.num_layers,
            df_cfg.num_kv_heads,
            PAGE_TOKENS,
            float(df_cfg.rms_norm_eps),
            False,
        )


class PreparedDFlash2Draft:
    """6-layer Q8_0 DFlash2 parallel block drafter with split paged+block LSE attention and Q8 selector."""

    def __init__(
        self,
        weights: Bonsai9BWeights,
        pool: ContinuationPool,
        *,
        batch: int,
        width: int,
        block_size: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
    ):
        if weights.dflash is None or weights.config.dflash is None:
            raise ValueError("PreparedDFlash2Draft requires loaded DFlash2 weights")
        if not 1 <= width <= block_size:
            raise ValueError(f"DFlash2 width {width} must fit within block_size {block_size}")
        self.weights = weights
        self.df_weights: Bonsai9BDFlashWeights = weights.dflash
        self.config: Bonsai9BConfig = weights.config
        self.df_config = weights.config.dflash
        self.pool = pool
        self.batch = batch
        self.width = width
        self.block_size = block_size
        self.tokens = batch * block_size
        self.device = device

        df_cfg = self.df_config
        inv_freq, mscale = dflash_yarn_inv_freq_and_mscale(
            head_dim=df_cfg.head_dim,
            theta=df_cfg.rope_theta,
            scaling_type=df_cfg.rope_scaling_type,
            scaling_factor=df_cfg.rope_scaling_factor,
            original_context=df_cfg.rope_original_context,
            device=device,
        )
        self.inv_freq = persistent_copy(inv_freq)
        self.mscale = float(mscale)

        # Split non-causal attention against committed K4V8 draft_kv:
        # FA2SM87 masks k < kv_len - q_len + q_i - window_left.
        # Setting window_left = (sliding_window - 1) - block_size gives exact k >= before + q_i - (sliding_window - 1).
        self.has_swa = any(df_cfg.sliding_window_pattern)
        self.has_full = any(not is_swa for is_swa in df_cfg.sliding_window_pattern)
        self.attn_swa = (
            FA2SM87PagedAttention(
                num_qo_heads=df_cfg.num_heads,
                num_kv_heads=df_cfg.num_kv_heads,
                head_dim_qk=df_cfg.head_dim,
                head_dim_vo=df_cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=self.tokens,
                batch_size=batch,
                max_pages=max_pages,
                kv_mode="k4v8_int4",
                workspace=fi_ws,
                causal=False,
                window_left=max(0, df_cfg.sliding_window - 1 - block_size),
                sm_scale=1.0 / math.sqrt(df_cfg.head_dim),
            )
            if self.has_swa
            else None
        )
        self.attn_full = (
            FA2SM87PagedAttention(
                num_qo_heads=df_cfg.num_heads,
                num_kv_heads=df_cfg.num_kv_heads,
                head_dim_qk=df_cfg.head_dim,
                head_dim_vo=df_cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=self.tokens,
                batch_size=batch,
                max_pages=max_pages,
                kv_mode="k4v8_int4",
                workspace=fi_ws,
                causal=False,
                window_left=-1,
                sm_scale=1.0 / math.sqrt(df_cfg.head_dim),
            )
            if self.has_full
            else None
        )

        self.layer_ops = []
        for lw in self.df_weights.layers:
            is_swa = df_cfg.sliding_window_pattern[lw.index]
            self.layer_ops.append(
                {
                    "w": lw,
                    "is_swa": is_swa,
                    "attn_conv": Q8GroupedConvolution(
                        Q4Linear(
                            lw.attn_conv_proj.qs,
                            lw.attn_conv_proj.scales,
                            lw.attn_conv_proj.out_features,
                            lw.attn_conv_proj.in_features,
                            workspace=ptq1_ws,
                        ),
                        lw.attn_conv_base,
                        block_size=block_size,
                        group_size=df_cfg.conv_group_size,
                    ),
                    "qkv": Q4Linear(
                        lw.attn_qkv_packed.qs,
                        lw.attn_qkv_packed.scales,
                        lw.attn_qkv_packed.out_features,
                        lw.attn_qkv_packed.in_features,
                        workspace=ptq1_ws,
                    ),
                    "o_proj": Q4Linear(
                        lw.attn_output.qs,
                        lw.attn_output.scales,
                        lw.attn_output.out_features,
                        lw.attn_output.in_features,
                        workspace=ptq1_ws,
                    ),
                    "ffn_conv": Q8GroupedConvolution(
                        Q4Linear(
                            lw.ffn_conv_proj.qs,
                            lw.ffn_conv_proj.scales,
                            lw.ffn_conv_proj.out_features,
                            lw.ffn_conv_proj.in_features,
                            workspace=ptq1_ws,
                        ),
                        lw.ffn_conv_base,
                        block_size=block_size,
                        group_size=df_cfg.conv_group_size,
                    ),
                    "ffn_swiglu": Q4SwiGLU(
                        lw.ffn_up_gate.qs,
                        lw.ffn_up_gate.scales,
                        lw.ffn_up_gate.out_features,
                        lw.ffn_up_gate.in_features,
                        workspace=ptq1_ws,
                    ),
                    "ffn_down": Q4Linear(
                        lw.ffn_down.qs,
                        lw.ffn_down.scales,
                        lw.ffn_down.out_features,
                        lw.ffn_down.in_features,
                        workspace=ptq1_ws,
                    ),
                }
            )

        signs_h = weights.hadamard_signs.get(weights.output_head.in_features) if weights.output_head.hadamard else None
        self.lm_head = PQ2Linear(
            weights.output_head.qs,
            weights.output_head.scales,
            weights.output_head.out_features,
            weights.output_head.in_features,
            signs=signs_h,
            workspace=ptq1_ws,
        )

        self.selector = Q8CandidateSelector(
            Q4Linear(
                self.df_weights.selector_hidden.qs,
                self.df_weights.selector_hidden.scales,
                self.df_weights.selector_hidden.out_features,
                self.df_weights.selector_hidden.in_features,
                workspace=ptq1_ws,
            ),
            self.df_weights.selector_predecessor.qs,
            self.df_weights.selector_predecessor.scales,
            self.df_weights.selector_successor.qs,
            self.df_weights.selector_successor.scales,
            vocab_size=self.config.vocabulary,
            rank=df_cfg.selector_rank,
            top_k=df_cfg.selector_top_k,
            quant_mode="q4_0",
        )

    def __call__(self, metadata: Metadata) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 6-layer DFlash2 block forward and return (unary, shortlist_ids, selector_features) for positions 1..W-1."""
        cfg = self.config
        df_cfg = self.df_config
        w = self.weights
        df = self.df_weights
        B = self.batch
        blk = self.block_size
        T = self.tokens
        H_Q = df_cfg.num_heads
        H_KV = df_cfg.num_kv_heads
        HD = df_cfg.head_dim
        eps = df_cfg.rms_norm_eps

        emb_signs = w.hadamard_signs.get(cfg.hidden) if w.token_embd_inverse_hadamard else None
        hidden = pq2_embedding(
            w.token_embd.qs,
            w.token_embd.scales,
            metadata.token_ids,
            vocab_size=cfg.vocabulary,
            hidden_size=cfg.hidden,
            signs=emb_signs,
        )

        rpos = rotary_positions(metadata)
        tpos = (rpos[:, 0] if rpos.ndim == 2 else rpos).clamp_min(0).float()
        ang = tpos[:, None] * self.inv_freq[None, :]
        cos_buf = (ang.cos() * self.mscale).contiguous()
        sin_buf = (ang.sin() * self.mscale).contiguous()

        active_b = metadata.lengths > 0
        ctx_seqlens = torch.where(active_b, metadata.starts.clamp_min(0).int(), 0)
        draft_kv_u8 = self.pool.pages["draft_kv"]

        # Track which wrapper currently owns the shared FlashInfer int_buf plan.
        planned_kind: str | None = None

        for ops in self.layer_ops:
            lw = ops["w"]
            is_swa = ops["is_swa"]
            need_kind = "swa" if is_swa else "full"
            attn_op = self.attn_swa if is_swa else self.attn_full
            if planned_kind != need_kind:
                attn_op.plan_device(metadata.page_table, ctx_seqlens, metadata.query_start_loc)
                planned_kind = need_kind

            normed = fused_add_rmsnorm(hidden, None, lw.attn_norm, torch.empty_like(hidden), eps)
            attn_in, attn_coeff = ops["attn_conv"].prepare(normed)
            qkv = ops["qkv"](attn_in)

            q = torch.empty((T, H_Q, HD), dtype=torch.bfloat16, device=self.device)
            k_blk = torch.empty((T, H_KV, HD), dtype=torch.bfloat16, device=self.device)
            v_blk = torch.empty((T, H_KV, HD), dtype=torch.bfloat16, device=self.device)
            op_fused_dflash_qkv_norm_rope_bf16(
                qkv, lw.attn_q_norm, lw.attn_k_norm, cos_buf, sin_buf, q, k_blk, v_blk, H_Q, H_KV, float(eps),
            )

            # 1) Committed context branch (read-only paged draft_kv[0..before-1]).
            o_ctx = torch.zeros((T, H_Q, HD), dtype=torch.bfloat16, device=self.device)
            lse_ctx_log2 = torch.full((T, H_Q), -float("inf"), dtype=torch.float32, device=self.device)
            attn_op.run_packed_lse(
                q, draft_kv_u8, lw.index, df_cfg.num_layers,
                metadata.page_table, ctx_seqlens, metadata.query_start_loc,
                o_ctx, lse_ctx_log2, already_planned=True,
            )

            # 2+3) Fused ephemeral draft block self-attention + exact online-softmax LSE merge.
            attended = torch.empty((T, H_Q, HD), dtype=torch.bfloat16, device=self.device)
            op_fused_dflash_block_attn_merge_bf16(
                q, k_blk, v_blk, o_ctx, lse_ctx_log2, ctx_seqlens, attended, blk,
            )

            attn_out = ops["o_proj"](attended.reshape(T, H_Q * HD))
            hidden = hidden + ops["attn_conv"].finish(attn_out, attn_coeff)

            normed_f = fused_add_rmsnorm(hidden, None, lw.ffn_norm, torch.empty_like(hidden), eps)
            ffn_in, ffn_coeff = ops["ffn_conv"].prepare(normed_f)
            ffn_mid = ops["ffn_swiglu"](ffn_in)
            ffn_out = ops["ffn_down"](ffn_mid)
            hidden = hidden + ops["ffn_conv"].finish(ffn_out, ffn_coeff)

        # Gather per-request block rows [B, block, H], keep only draft prediction positions 1..width-1.
        sample_hidden = hidden[metadata.sample_indices].view(B, blk, cfg.hidden)
        pred_hidden = sample_hidden[:, 1 : self.width, :].contiguous().view(B * (self.width - 1), cfg.hidden)
        normed_pred = fused_add_rmsnorm(pred_hidden, None, df.output_norm, torch.empty_like(pred_hidden), eps)
        logits = self.lm_head(normed_pred).view(B, self.width - 1, cfg.vocabulary)
        unary, shortlist_ids = self.selector.prepare_shortlists(logits)
        selector_features = self.selector.prepare_features(normed_pred.view(B, self.width - 1, cfg.hidden))
        return unary, shortlist_ids, selector_features


class PreparedDFlash2Prefill:
    """Target prefill followed by DFlash2 context KV absorption of every live prompt token."""

    def __init__(
        self,
        generation: PreparedGeneration,
        context: PreparedDFlash2Context,
        pool: ContinuationPool,
    ):
        self.generation = generation
        self.context = context
        self.pool = pool

    def __call__(self):
        metadata = self.generation.batch.begin()
        sample_hidden, logits, auxiliary = self.generation.decoder(metadata, return_auxiliary=True)
        save_hidden(sample_hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        self.generation.batch.finish(metadata)
        self.generation.sampling.run(logits)
        self.context(auxiliary, metadata.lengths, metadata)


class PreparedDFlash2Round:
    """Complete captured DFlash2 speculative round: draft -> shortlist sample -> target verify -> commit -> absorb."""

    def __init__(
        self,
        weights: Bonsai9BWeights,
        pool: ContinuationPool,
        requests,
        inputs,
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
        draft_block_size: int | None = None,
    ):
        if weights.dflash is None or weights.config.dflash is None:
            raise ValueError("PreparedDFlash2Round requires loaded DFlash2 weights")
        self.weights = weights
        self.config = weights.config
        self.df_config = weights.config.dflash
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
        self.rotary_offset_reg = rotary_offset_region(pool)

        cfg = self.config
        df_cfg = self.df_config
        # Default: use full trained block_size=16 when B * 16 <= 16 (keeps INT8 TC), otherwise width.
        if draft_block_size is None:
            draft_block_size = df_cfg.block_size if (batch * df_cfg.block_size <= 16) else width
        self.block_size = max(width, int(draft_block_size))

        self.target_decoder = PreparedBonsai9BDecoder(
            weights,
            pool,
            tokens=batch * width,
            rows=batch,
            max_pages=max_pages,
            ptq1_ws=ptq1_ws,
            fi_ws=fi_ws,
            device=device,
            capture_target_layers=df_cfg.target_layers,
        )
        self.draft = (
            PreparedDFlash2Draft(
                weights,
                pool,
                batch=batch,
                width=width,
                block_size=self.block_size,
                max_pages=max_pages,
                ptq1_ws=ptq1_ws,
                fi_ws=fi_ws,
                device=device,
            )
            if width > 1
            else None
        )
        self.context = PreparedDFlash2Context(
            weights,
            pool,
            tokens=batch * width,
            ptq1_ws=ptq1_ws,
            device=device,
        )

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, cfg.vocabulary),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, cfg.vocabulary, inplace_probs=True),
        }
        target_scratch = self._role_scratch("target", device)
        verify_scratch = self._role_scratch("verify", device)
        args = (requests, inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows)
        drafts_ex = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        target_logits_ex = torch.zeros((batch, width, cfg.vocabulary), dtype=torch.bfloat16, device=device)

        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex,
            *args,
            drafts_ex,
            token_limits=inputs.query_lengths[:batch],
            workspace=target_scratch,
        )
        self.target_dist.prepare()

        self.proposals = ()
        if width > 1:
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in PreparedDraftDistribution.scratch_layout(batch, 1, cfg.vocabulary).items()
            }
            draft_logits_ex = torch.zeros((batch, 1, cfg.vocabulary), dtype=torch.float32, device=device)
            seed_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            off_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            samp_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            sl_scores_ex = torch.zeros((batch, df_cfg.selector_top_k), dtype=torch.float32, device=device)
            sl_ids_ex = torch.zeros((batch, df_cfg.selector_top_k), dtype=torch.int64, device=device)
            supp_ids_ex = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
            supp_probs_ex = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_ex,
                    *args,
                    drafts_ex,
                    prefix_offset=i,
                    seed=seed_ex,
                    offset=off_ex,
                    sampled=samp_ex,
                    workspace=prop_scratch,
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.bind_shortlist_scores(sl_scores_ex, sl_ids_ex)
                prop.proposal.bind_support(supp_ids_ex, supp_probs_ex, write_dense=False)
                prop.prepare()

        probs_ex = torch.zeros((batch, width - 1, cfg.vocabulary), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex,
            drafts_ex,
            self.target_dist.probabilities,
            *args,
            rng=rng,
            draft_valid=valid_ex,
            target_valid=self.target_dist.valid,
            token_limits=inputs.query_lengths[:batch],
            workspace=verify_scratch,
            inplace_probs=True,
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests,
            self.verify.output,
            candidates_ex,
            inputs.row_slot_ids[:batch],
            inputs.row_generations[:batch],
            inputs.live_rows,
            completion,
            frame,
            sequence,
            logits=target_logits_ex,
            rng=rng,
            token_limits=inputs.query_lengths[:batch],
            draft_context_lag=0,
        )
        self.commit.prepare()

        self.target_dist.functional(session=session)
        for prop in self.proposals:
            prop.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session)

    def _role_scratch(self, role: str, device: torch.device):
        return {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in self.sampling_layouts[role].items()
        }

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        df_cfg = self.df_config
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
        active_pages = torch.where(active[:, None], pages, -1)
        rot_offsets = (
            gather_rotary_offset(self.rotary_offset_reg, state_rows)
            if self.rotary_offset_reg is not None
            else None
        )

        base_offset = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        draft_support_ids = torch.zeros((b, w - 1, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
        draft_support_probs = torch.zeros((b, w - 1, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
        valid_draft = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        sampled = torch.zeros_like(before)

        if self.draft is not None:
            blk = self.block_size
            draft_inputs = torch.full((b, blk), df_cfg.mask_token_id, dtype=torch.int64, device=device)
            draft_inputs[:, 0].copy_(torch.where(active, pending, 0))
            draft_meta = Metadata.pack(
                before,
                active.int() * blk,
                state_rows,
                active_pages,
                draft_inputs,
                inp.live_rows,
                token_capacity=b * blk,
                sample_count=b * blk,
                max_query_tokens=blk,
                rotary_offset=rot_offsets,
            )
            unary, shortlist_ids, selector_features = self.draft(draft_meta)
            markov_token = torch.where(active, pending, 0)
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.proposals[0].layout.items()
            }
            prop_scratch["support_ids"] = torch.empty((b, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
            prop_scratch["support_probabilities"] = torch.empty((b, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
            for i, proposal in enumerate(self.proposals):
                shortlist_scores = self.draft.selector.score_shortlist(
                    markov_token, i, selector_features, unary, shortlist_ids,
                )
                proposal.run(
                    prop_scratch,
                    None,
                    shortlist_scores=shortlist_scores,
                    shortlist_ids=shortlist_ids[:, i],
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                drafts[:, i].copy_(sampled)
                draft_support_ids[:, i].copy_(prop_scratch["support_ids"])
                draft_support_probs[:, i].copy_(prop_scratch["support_probabilities"])
                valid_draft[:, i].copy_(prop_scratch["valid"][:, 0] & active & (i < limits - 1))
                markov_token = sampled.clone()
            del prop_scratch, unary, shortlist_ids, selector_features

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matched, req.generation, self.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        target_meta = Metadata.pack(
            before,
            t_lengths,
            state_rows,
            active_pages,
            candidates,
            inp.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
            rotary_offset=rot_offsets,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if self.gdn_layers
            else None
        )
        sample_hidden, logits, auxiliary = self.target_decoder(
            target_meta, spec_records=spec_records, return_auxiliary=True,
        )
        target_scratch = self._role_scratch("target", device)
        logits_bw = logits.view(b, w, cfg.vocabulary)
        self.target_dist.run(target_scratch, logits_bw, candidates=drafts)
        target_probs = target_scratch.pop("probabilities")
        target_valid = target_scratch.pop("valid")
        del target_scratch

        probabilities = torch.zeros((b, w - 1, cfg.vocabulary), dtype=torch.float32, device=device)
        if w > 1:
            probabilities.scatter_(2, draft_support_ids, draft_support_probs)
        del draft_support_ids, draft_support_probs

        verify_scratch = self._role_scratch("verify", device)
        acceptance = self.verify.run(
            verify_scratch,
            probabilities,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=valid_draft,
        )
        del probabilities, target_probs, target_valid, verify_scratch
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)
        del logits_bw, logits

        if spec_records is not None:
            gdn_commit_all(
                self.pool,
                spec_records,
                state_rows.to(torch.int32),
                committed.emitted_count,
                num_k_heads=cfg.ssm_num_k_heads,
                num_v_heads=cfg.ssm_num_v_heads,
                head_dim=cfg.ssm_head_dim,
            )

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        selected_hidden = hidden_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)

        # Absorb all committed target taps [0 .. emitted_count - 1] into draft_kv at lag_tokens=0.
        self.context(auxiliary, committed.emitted_count, target_meta)
