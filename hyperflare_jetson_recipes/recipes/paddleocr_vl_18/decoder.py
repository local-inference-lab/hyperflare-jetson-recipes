# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q4_0 ERNIE-4.5-0.3B (18-layer GQA Hq=16, Hkv=2, D=128) decoder for PaddleOCR-VL-1.8."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.paddleocr_sm87 import (
    op_compute_mrope_positions,
    op_llm_qkv_mrope3d_kv_write,
    op_llm_qkv_rope1d_delta_kv_write,
)

from .config import KvDtype, PAGE_TOKENS, TextConfig
from .pool import ContinuationPool
from .weights import (
    PaddleOCRVLWeights,
    Q4PackedWeight,
    Q4SwiGLUPackedWeight,
    dequantize_q4_0_reference,
)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(x.dtype)


def _make_q4_linear(w: Q4PackedWeight | torch.Tensor, *, ptq1_ws, use_cuda_q4: bool):
    if isinstance(w, Q4PackedWeight) and use_cuda_q4:
        from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear

        return Q4Linear(
            w.qs, w.scales, w.out_features, w.in_features, workspace=ptq1_ws
        )

    def _fn(x: torch.Tensor) -> torch.Tensor:
        mat = dequantize_q4_0_reference(w).to(device=x.device, dtype=x.dtype) if isinstance(w, Q4PackedWeight) else w
        return F.linear(x, mat)

    return _fn


def _make_q4_swiglu(w: Q4SwiGLUPackedWeight | tuple[torch.Tensor, torch.Tensor], *, ptq1_ws, use_cuda_q4: bool):
    if isinstance(w, Q4SwiGLUPackedWeight) and use_cuda_q4:
        from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4SwiGLU

        return Q4SwiGLU(w.up_gate_qs, w.up_gate_scales, w.out_features, w.in_features, workspace=ptq1_ws)

    def _fn(x: torch.Tensor) -> torch.Tensor:
        if isinstance(w, Q4SwiGLUPackedWeight):
            packed = Q4PackedWeight(w.up_gate_qs, w.up_gate_scales, w.out_features * 2, w.in_features)
            mat = dequantize_q4_0_reference(packed).to(device=x.device, dtype=x.dtype)
            ug = F.linear(x, mat).view(x.shape[0], w.out_features, 2)
            return F.silu(ug[:, :, 1]) * ug[:, :, 0]
        up_w, gate_w = w
        return F.silu(F.linear(x, gate_w)) * F.linear(x, up_w)

    return _fn


class PreparedPaddleOCRDecoder:
    """Single-GPU SM87 (and CPU-testable) ERNIE-4.5-0.3B decoder with on-GPU 3D MRoPE and FA2SM87."""

    def __init__(
        self,
        weights: PaddleOCRVLWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        rows: int,
        max_pages: int,
        mode: str,
        ptq1_ws=None,
        fi_ws=None,
        device: torch.device | str = "cuda",
        vision_state=None,
        vision_grid_meta: torch.Tensor | None = None,
        kv_dtype: KvDtype = "fp8",
    ):
        self.weights = weights
        self.config: TextConfig = weights.config.text
        self.pool = pool
        self.tokens = tokens
        self.rows = rows
        self.max_pages = max_pages
        self.mode = mode
        self.device = torch.device(device)
        self.vision_state = vision_state
        self.vision_grid_meta = vision_grid_meta
        self.kv_dtype = kv_dtype
        if self.device.type == "cuda" and fi_ws is not None and kv_dtype != "fp8":
            raise ValueError(f"SM87 CUDA paged attention requires kv_dtype='fp8', got {kv_dtype!r}")

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        self.inv_freq = persistent_copy(inv_freq.to(self.device)) if self.device.type == "cuda" else inv_freq.to(self.device)

        use_cuda_q4 = self.device.type == "cuda" and ptq1_ws is not None
        self.use_cuda_q4 = use_cuda_q4
        self.layer_ops = tuple(
            {
                "qkv": _make_q4_linear(lw.qkv, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "o_proj": _make_q4_linear(lw.o_proj, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "mlp_up_gate": _make_q4_swiglu(lw.mlp_up_gate, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "mlp_down": _make_q4_linear(lw.mlp_down, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
            }
            for lw in weights.layers
        )
        self.lm_head = _make_q4_linear(weights.lm_head, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4)

        if self.device.type == "cuda" and fi_ws is not None:
            from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87PagedAttention

            self.fa2_attn = FA2SM87PagedAttention(
                num_qo_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim_qk=cfg.head_dim,
                head_dim_vo=cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=tokens,
                batch_size=rows,
                max_pages=max_pages,
                kv_mode=kv_dtype,
                workspace=fi_ws,
                causal=True,
                window_left=-1,
                sm_scale=cfg.attn_scale,
            )
        else:
            self.fa2_attn = None

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.weights.embed_tokens
        if isinstance(emb, Q4PackedWeight) and self.use_cuda_q4:
            from hyperflare_jetson_recipes.components.pq2_q8_linear import q4_0_embedding

            return q4_0_embedding(emb.qs, emb.scales, token_ids, vocab_size=self.config.vocab_size, hidden_size=self.config.hidden_size)
        if isinstance(emb, Q4PackedWeight):
            table = dequantize_q4_0_reference(emb).to(device=token_ids.device, dtype=torch.bfloat16)
            return F.embedding(token_ids.clamp(0, self.config.vocab_size - 1), table)
        return F.embedding(token_ids.clamp(0, self.config.vocab_size - 1), emb)

    def _kv_slots(self, metadata) -> torch.Tensor:
        pages = metadata.token_page_table
        pos = metadata.positions
        safe_pos = pos.clamp_min(0)
        page_idx = (safe_pos // PAGE_TOKENS).clamp(0, pages.shape[1] - 1)
        tok_idx = torch.arange(pos.numel(), device=pos.device)
        page_id = pages[tok_idx, page_idx].to(torch.int64)
        offset = safe_pos.remainder(PAGE_TOKENS).to(torch.int64)
        live = (tok_idx < metadata.query_start_loc[-1]) & (pos >= 0) & (page_id >= 0)
        return torch.where(live, page_id * PAGE_TOKENS + offset, -1)

    def _attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata,
        seqlens: torch.Tensor,
    ) -> torch.Tensor:
        if self.fa2_attn is not None:
            out = torch.empty_like(q)
            self.fa2_attn.run_packed(
                q,
                self.pool.pages["trunk_kv"],
                layer_idx,
                self.config.num_hidden_layers,
                metadata.page_table,
                seqlens,
                metadata.query_start_loc,
                out,
                already_planned=True,
            )
            return out.reshape(q.shape[0], self.config.q_proj_dim)

        cfg = self.config
        out = torch.zeros_like(q)
        kv_scale = cfg.attn_scale
        for b in range(self.rows):
            q_start = int(metadata.query_start_loc[b].item())
            q_end = int(metadata.query_start_loc[b + 1].item())
            q_len = q_end - q_start
            if q_len <= 0:
                continue
            seqlen = int(metadata.starts[b].item()) + q_len
            ks, vs = [], []
            for pos in range(seqlen):
                pid = int(metadata.page_table[b, pos // PAGE_TOKENS].item())
                off = pos % PAGE_TOKENS
                ks.append(k_cache[pid, off].float())
                vs.append(v_cache[pid, off].float())
            k_seq = torch.stack(ks, dim=0)
            v_seq = torch.stack(vs, dim=0)
            k_rep = k_seq.repeat_interleave(cfg.num_key_value_groups, dim=1).transpose(0, 1)
            v_rep = v_seq.repeat_interleave(cfg.num_key_value_groups, dim=1).transpose(0, 1)
            qb = q[q_start:q_end].float().transpose(0, 1)
            scores = torch.matmul(qb, k_rep.transpose(-2, -1)) * kv_scale
            q_pos = torch.arange(int(metadata.starts[b].item()), seqlen, device=q.device)[:, None]
            k_pos = torch.arange(seqlen, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v_rep).transpose(0, 1).to(q.dtype)
            out[q_start:q_end].copy_(attn)
        return out.reshape(q.shape[0], cfg.q_proj_dim)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        normed = _rmsnorm(hidden, self.weights.final_norm_weight, self.config.rms_norm_eps)
        return self.lm_head(normed.contiguous())

    def forward(self, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        hidden = self._embed(metadata.token_ids)
        if self.vision_state is not None:
            self.vision_state.inject(metadata, hidden)

        kv_slots = self._kv_slots(metadata)
        mrope_state = self.pool.mrope_state

        is_prefill_vision = (
            self.mode == "prefill"
            and self.vision_state is not None
            and self.vision_grid_meta is not None
        )
        pos_3d: torch.Tensor | None = None
        token_state_rows: torch.Tensor | None = None
        if is_prefill_vision:
            pos_3d = torch.zeros((3, self.tokens), dtype=torch.int64, device=self.device)
            op_compute_mrope_positions(
                self.vision_state.prefill.vision_token_indices[: self.tokens],
                self.vision_state.feature_slot,
                self.vision_grid_meta,
                metadata.lengths[:1].to(torch.int32),
                metadata.starts[:1].to(torch.int64),
                metadata.state_rows[:1].to(torch.int64),
                mrope_state,
                pos_3d,
            )
        else:
            token_state_rows = metadata.state_rows[metadata.requests].to(torch.int64)

        seqlens = torch.where(
            metadata.lengths > 0,
            (metadata.starts + metadata.lengths).to(torch.int32),
            0,
        )
        if self.fa2_attn is not None:
            self.fa2_attn.plan_device(metadata.page_table, seqlens, metadata.query_start_loc)

        for idx, lw in enumerate(self.weights.layers):
            ops = self.layer_ops[idx]
            normed = _rmsnorm(hidden, lw.input_layernorm_weight, cfg.rms_norm_eps)
            qkv = ops["qkv"](normed)
            q_out = torch.empty((self.tokens, cfg.num_attention_heads, cfg.head_dim), dtype=torch.bfloat16, device=self.device)
            k_cache, v_cache = self.pool.layer_kv(idx)
            if pos_3d is not None:
                op_llm_qkv_mrope3d_kv_write(qkv, pos_3d, self.inv_freq, kv_slots, q_out, k_cache, v_cache)
            else:
                assert token_state_rows is not None
                op_llm_qkv_rope1d_delta_kv_write(
                    qkv, metadata.positions, token_state_rows, mrope_state, self.inv_freq, kv_slots, q_out, k_cache, v_cache
                )
            attn_out = self._attention(idx, q_out, k_cache, v_cache, metadata, seqlens)
            hidden = hidden + ops["o_proj"](attn_out)

            mlp_in = _rmsnorm(hidden, lw.post_attention_layernorm_weight, cfg.rms_norm_eps)
            hidden = hidden + ops["mlp_down"](ops["mlp_up_gate"](mlp_in))

        sample_hidden = hidden[metadata.sample_indices].contiguous()
        logits = self.project_logits(sample_hidden)
        return sample_hidden, logits

    __call__ = forward
