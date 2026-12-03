# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 predecessor-conditioned low-rank shortlist candidate selector backed by Q8_0 storage."""

from __future__ import annotations

import torch

from .pq2_q8_linear import Q4Linear, Q8Linear, q4_0_embedding, q8_0_embedding


class Q8CandidateSelector:
    """DFlash2 low-rank bigram candidate selector with Q8_0 or Q4_0 projection and codebooks."""

    def __init__(
        self,
        hidden_proj: Q8Linear | Q4Linear,
        predecessor_qs: torch.Tensor,
        predecessor_scales: torch.Tensor,
        successor_qs: torch.Tensor,
        successor_scales: torch.Tensor,
        *,
        vocab_size: int,
        rank: int,
        top_k: int,
        quant_mode: str = "q8_0",
    ):
        self.hidden_proj = hidden_proj
        self.predecessor_qs = predecessor_qs
        self.predecessor_scales = predecessor_scales
        self.successor_qs = successor_qs
        self.successor_scales = successor_scales
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.top_k = int(top_k)
        self._embed = q4_0_embedding if quant_mode == "q4_0" else q8_0_embedding

    def prepare_features(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project draft block hidden states [B, block, H] -> [B, block, rank]."""
        projected = self.hidden_proj(hidden.flatten(0, -2))
        return projected.view(*hidden.shape[:-1], self.rank)

    def prepare_shortlists(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-k unary logits and token IDs along the last dimension."""
        unary, ids = logits.topk(self.top_k, dim=-1, sorted=False)
        return unary.float(), ids.long()

    def score_shortlist(
        self,
        predecessor: torch.Tensor,
        position: int,
        selector_features: torch.Tensor,
        unary: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predecessor-conditioned FP32 shortlist scores [B, top_k] for one draft position."""
        batch = predecessor.shape[0]
        pred_emb = self._embed(
            self.predecessor_qs,
            self.predecessor_scales,
            predecessor.clamp(0, self.vocab_size - 1),
            vocab_size=self.vocab_size,
            hidden_size=self.rank,
        )
        coded = pred_emb * selector_features[:, position]
        row_ids = ids[:, position]
        valid = (row_ids >= 0) & (row_ids < self.vocab_size)
        succ_emb = self._embed(
            self.successor_qs,
            self.successor_scales,
            row_ids.clamp(0, self.vocab_size - 1).reshape(-1),
            vocab_size=self.vocab_size,
            hidden_size=self.rank,
        ).view(batch, self.top_k, self.rank)
        correction = torch.bmm(succ_emb, coded.unsqueeze(-1)).squeeze(-1)
        return torch.where(valid, unary[:, position] + correction.float(), -torch.inf)
