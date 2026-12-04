# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, edge-case, batch-independence, graph, and Monte Carlo tests for PreparedSparseSpeculativeVerification."""

from __future__ import annotations

import os
import pytest
import torch

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()

pytestmark = pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")


def _make_draft_supports(
    req,
    slots: torch.Tensor,
    generations: torch.Tensor,
    live_rows: torch.Tensor,
    d_scores: torch.Tensor,
    d_ids_in: torch.Tensor,
    *,
    seed_val: int = 999,
    write_dense: bool = True,
):
    from hyperflare_jetson_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftDistribution

    device = d_scores.device
    batch, steps, _ = d_scores.shape
    vocab = req.vocab_size
    drafts = torch.zeros((batch, steps), dtype=torch.int64, device=device)
    d_probs_dense = torch.zeros((batch, steps, vocab), dtype=torch.float32, device=device)
    d_supp_ids = torch.zeros((batch, steps, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
    d_supp_probs = torch.zeros((batch, steps, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
    d_valid = torch.zeros((batch, steps), dtype=torch.bool, device=device)

    for i in range(steps):
        dl_ex = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
        sd_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
        of_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
        sa_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
        prop = PreparedDraftDistribution(
            dl_ex,
            req,
            slots,
            generations,
            live_rows,
            drafts,
            prefix_offset=i,
            seed=sd_ex,
            offset=of_ex,
            sampled=sa_ex,
        )
        prop.bind_shortlist_scores(d_scores[:, i].contiguous(), d_ids_in[:, i].contiguous())
        prop.proposal.bind_support(
            d_supp_ids[:, i].contiguous(), d_supp_probs[:, i].contiguous(), write_dense=write_dense
        )
        prop.prepare()
        prop.functional()
        scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in prop.layout.items()}
        scratch["support_ids"] = d_supp_ids[:, i].contiguous()
        scratch["support_probabilities"] = d_supp_probs[:, i].contiguous()
        samp = torch.empty((batch,), dtype=torch.int64, device=device)
        prop.run(
            scratch,
            None,
            shortlist_scores=d_scores[:, i].contiguous(),
            shortlist_ids=d_ids_in[:, i].contiguous(),
            candidates=drafts,
            seed=torch.full((batch,), seed_val, dtype=torch.int64, device=device),
            offset=torch.full((batch,), 4 * i, dtype=torch.int64, device=device),
            sampled=samp,
        )
        drafts[:, i].copy_(samp)
        if write_dense:
            d_probs_dense[:, i].copy_(scratch["probabilities"][:, 0])
        d_supp_ids[:, i].copy_(scratch["support_ids"])
        d_supp_probs[:, i].copy_(scratch["support_probabilities"])
        d_valid[:, i].copy_(scratch["valid"][:, 0])
    return drafts, d_probs_dense, d_supp_ids, d_supp_probs, d_valid


def _run_dense_reference(t_logits, d_probs_dense, drafts, d_valid, req, slots, generations, live_rows, rng, limits):
    from hyperflare_jetson_recipes.components.speculation import (
        PreparedSpeculativeDistributions,
        PreparedStochasticVerification,
    )

    device = t_logits.device
    batch, width, vocab = t_logits.shape
    ref_t = PreparedSpeculativeDistributions(
        t_logits.clone(), req, slots, generations, live_rows, drafts, token_limits=limits
    )
    ref_t.prepare()
    ref_t.functional()
    t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_t.layout.items()}
    ref_t.run(t_scratch, t_logits, candidates=drafts)

    ref_v = PreparedStochasticVerification(
        d_probs_dense,
        drafts,
        torch.zeros((batch, width, vocab), dtype=torch.float32, device=device),
        req,
        slots,
        generations,
        live_rows,
        rng=rng,
        draft_valid=d_valid,
        target_valid=torch.ones((batch, width), dtype=torch.bool, device=device),
        token_limits=limits,
    )
    ref_v.prepare()
    ref_v.functional()
    v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_v.layout.items()}
    return ref_v.run(
        v_scratch,
        d_probs_dense,
        t_scratch["probabilities"],
        t_scratch["valid"],
        disjoint=True,
        drafts=drafts,
        draft_valid=d_valid,
    )


@pytest.mark.parametrize(
    "top_k,top_p,min_p,temp,rep,pres,freq,grammar,limit",
    [
        (64, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 6),
        (20, 0.9, 0.05, 0.8, 1.2, 0.3, 0.2, False, 6),
        (1, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, False, 6),
        (0, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 6),
        (-1, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 6),
        (128, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 6),
        (64, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, True, 1),
        (64, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 3),
        (0, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, False, 3),
        (0, 0.95, 0.0, 1.0, 1.0, 0.0, 0.0, True, 1),
    ],
)
def test_sparse_verification_matches_dense_reference(
    top_k, top_p, min_p, temp, rep, pres, freq, grammar, limit
):
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab, batch, width = 16384, 1, 6
    torch.manual_seed(17)

    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    req.status[0] = RUNNING
    req.generation[0] = 7
    req.consumed_tokens[0] = 32
    req.pending_token[0] = 10
    req.seed[0] = 12345
    req.top_k[0] = top_k
    req.parameters[0, 0] = temp
    req.parameters[0, 1] = top_p
    req.parameters[0, 2] = min_p
    req.parameters[0, 3] = rep
    req.parameters[0, 4] = pres
    req.parameters[0, 5] = freq

    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([7], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    limits = torch.tensor([limit], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=4)

    t_logits = torch.randn((batch, width, vocab), dtype=torch.bfloat16, device=device) * 2.5
    d_scores = torch.randn((batch, width - 1, 64), dtype=torch.float32, device=device) * 2.5
    d_ids_in = torch.stack(
        [torch.stack([torch.randperm(vocab, device=device)[:64] for _ in range(width - 1)]) for _ in range(batch)]
    )
    for c in range(width - 1):
        t_logits[0, c, d_ids_in[0, c, :10]] = d_scores[0, c, :10].bfloat16() + 12.0
        d_scores[0, c, :10] += 12.0
    if rep != 1.0 or pres != 0.0 or freq != 0.0:
        req.histogram[0, d_ids_in[0, 0, :4]] = torch.tensor([1, 2, 3, 1], dtype=torch.int32, device=device)
    if grammar:
        req.grammar_enabled[0] = 1
        req.grammar_mask[0].zero_()
        for tok in d_ids_in[0, 0, :10].tolist():
            req.grammar_mask[0, tok // 32] |= 1 << (tok % 32)

    drafts, d_probs_dense, d_supp_ids, d_supp_probs, d_valid = _make_draft_supports(
        req, slots, gens, live, d_scores, d_ids_in, write_dense=True
    )
    # Also verify write_dense=False emits identical supports for shortlist path.
    drafts_nd, _, d_supp_ids_nd, d_supp_probs_nd, d_valid_nd = _make_draft_supports(
        req, slots, gens, live, d_scores, d_ids_in, write_dense=False
    )
    assert torch.equal(drafts, drafts_nd)
    assert torch.equal(d_valid, d_valid_nd)

    ref_acc = _run_dense_reference(t_logits, d_probs_dense, drafts, d_valid, req, slots, gens, live, rng, limits)

    sp = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng, token_limits=limits)
    sp.prepare()
    sp.functional()
    sp_acc = sp.run(t_logits, drafts_nd, d_supp_ids_nd, d_supp_probs_nd, d_valid_nd)

    assert torch.equal(ref_acc.valid, sp_acc.valid)
    assert torch.equal(ref_acc.offered_drafts, sp_acc.offered_drafts)
    assert torch.equal(ref_acc.rng_increment, sp_acc.rng_increment)
    offered = limit - 1
    if offered > 0:
        assert float((ref_acc.survival[:, :offered] - sp_acc.survival[:, :offered]).abs().max()) < 1e-4
    if grammar and limit == 1:
        allowed = set(d_ids_in[0, 0, :10].tolist())
        assert int(sp_acc.token_ids[0, 0].item()) in allowed
    if top_k == 1:
        assert torch.equal(ref_acc.token_ids, sp_acc.token_ids)
        assert torch.equal(ref_acc.accepted_drafts, sp_acc.accepted_drafts)


def test_sparse_zero_hole_rejection_and_dense_cancellation_edge_cases():
    """Deterministic regression tests for leading-zero residual holes and FP32 cancellation."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab, batch, width = 4096, 1, 2
    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    req.status[0] = RUNNING
    req.generation[0] = 1
    req.parameters[0, 0] = 1.0
    req.parameters[0, 1] = 1.0
    req.parameters[0, 3] = 1.0
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=2)

    # Case 1: Sparse path (top_k=64) with p=[0.6, 0.4] on tokens (10, 20) and q=[1.0, 0.0] on token 10.
    # Use -inf background so finite-tie count is 2 (strictly exercising the sparse path, not fallback).
    # Residual is [0.0, 1.0]: EVERY rejection must emit token 20, NEVER token 10!
    req.top_k[0] = 64
    t_logits = torch.full((batch, width, vocab), -float("inf"), dtype=torch.float32, device=device)
    t_logits[0, :, 10] = float(torch.tensor(0.6).log())
    t_logits[0, :, 20] = float(torch.tensor(0.4).log())
    d_supp_ids = torch.zeros((batch, 1, 64), dtype=torch.int64, device=device)
    d_supp_probs = torch.zeros((batch, 1, 64), dtype=torch.float32, device=device)
    d_supp_ids[0, 0, 0] = 10
    d_supp_probs[0, 0, 0] = 1.0
    drafts = torch.tensor([[10]], dtype=torch.int64, device=device)
    d_valid = torch.ones((batch, 1), dtype=torch.bool, device=device)

    sp = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp.prepare()
    sp.functional()

    rejected = 0
    for seed in range(1, 200):
        req.seed[0] = seed
        acc = sp.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid)
        assert bool(acc.valid[0])
        if int(acc.accepted_drafts[0]) == 0:
            rejected += 1
            assert int(acc.token_ids[0, 0]) == 20, "Zero-hole residual must emit token 20, never rejected token 10"
    assert rejected > 40

    # Case 2: Dense fallback (top_k=0) with token 0 masked out (-inf), forced rejection (p=0.1, q=0.9 on token 10)
    # verifying dense residual sampling emits only token 20 and never invalid token 0!
    req.top_k[0] = 0
    t_logits2 = torch.full((batch, width, vocab), -float("inf"), dtype=torch.float32, device=device)
    t_logits2[0, :, 10] = float(torch.tensor(0.1).log())
    t_logits2[0, :, 20] = float(torch.tensor(0.9).log())
    d_supp_ids2 = torch.zeros((batch, 1, 64), dtype=torch.int64, device=device)
    d_supp_probs2 = torch.zeros((batch, 1, 64), dtype=torch.float32, device=device)
    d_supp_ids2[0, 0, 0] = 10
    d_supp_ids2[0, 0, 1] = 20
    d_supp_probs2[0, 0, 0] = 0.9
    d_supp_probs2[0, 0, 1] = 0.1
    dense_rejected = 0
    for seed in range(1, 80):
        req.seed[0] = seed
        acc = sp.run(t_logits2, drafts, d_supp_ids2, d_supp_probs2, d_valid)
        assert bool(acc.valid[0])
        if int(acc.accepted_drafts[0]) == 0:
            dense_rejected += 1
            assert int(acc.token_ids[0, 0]) == 20, "Dense residual must emit token 20, never rejected token 10 or masked 0"
    assert dense_rejected > 50

    # Case 3: Exact sparse top_p inclusive-prefix cutoff regression ([2/3, 1/3] with top_p = 2/3).
    # Proposing the second token (token 20) with prob 1.0 must have survival == 0.0 on BOTH sparse (top_k=64)
    # and dense fallback (top_k=0), because token 10 alone reaches top_p = 2/3!
    t_logits3 = torch.full((batch, width, vocab), -float("inf"), dtype=torch.float32, device=device)
    t_logits3[0, :, 10] = 0.0
    t_logits3[0, :, 20] = -float(torch.tensor(2.0).log())
    req.parameters[0, 1] = float(torch.tensor(2.0, dtype=torch.float32) / torch.tensor(3.0, dtype=torch.float32))
    d_ids3 = torch.zeros((batch, 1, 64), dtype=torch.int64, device=device)
    d_probs3 = torch.zeros((batch, 1, 64), dtype=torch.float32, device=device)
    d_ids3[0, 0, 0] = 20
    d_probs3[0, 0, 0] = 1.0
    drafts3 = torch.tensor([[20]], dtype=torch.int64, device=device)
    for tk in (64, 0):
        req.top_k[0] = tk
        acc3 = sp.run(t_logits3, drafts3, d_ids3, d_probs3, d_valid)
        assert bool(acc3.valid[0])
        assert float(acc3.survival[0, 0]) == 0.0, f"top_p=2/3 must prune token 20 (top_k={tk})"
        assert int(acc3.token_ids[0, 0]) == 10


def test_batch_peer_independence_and_top_p_one_tail():
    """Bounded request must produce identical seeded tokens alone (sparse) vs beside top_k=0 peer (dense)."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab, width = 8192, 4
    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    for slot in (0, 1):
        req.status[slot] = RUNNING
        req.generation[slot] = 5 + slot
        req.seed[slot] = 777 + slot
        req.top_k[slot] = 64
        req.parameters[slot, 0] = 1.0
        req.parameters[slot, 1] = 1.0  # top_p == 1.0 exercises tail preservation too
        req.parameters[slot, 3] = 1.0
    rng = SpeculativeRngState.allocate(device, capacity=4)
    rng.generation[0] = 5
    rng.target_offset[0] = 12  # nonzero RNG offset

    torch.manual_seed(99)
    t_logits = torch.full((2, width, vocab), -float("inf"), dtype=torch.float32, device=device)
    # Token 9 has prob 0.75, token 0 has prob 0.25 (plus tiny tail at token 50 with score -20)
    t_logits[0, :, 9] = 0.0
    t_logits[0, :, 0] = float(torch.tensor(1.0 / 3.0).log())
    t_logits[0, :, 50] = -20.0
    t_logits[1] = torch.randn((width, vocab), dtype=torch.float32, device=device)

    d_supp_ids = torch.zeros((2, width - 1, 64), dtype=torch.int64, device=device)
    d_supp_probs = torch.zeros((2, width - 1, 64), dtype=torch.float32, device=device)
    d_supp_ids[:, :, 0] = 9
    d_supp_ids[:, :, 1] = 0
    d_supp_probs[:, :, 0] = 0.9
    d_supp_probs[:, :, 1:] = 0.1  # token-0 padding carries token 0's prob
    drafts = torch.full((2, width - 1), 9, dtype=torch.int64, device=device)
    d_valid = torch.ones((2, width - 1), dtype=torch.bool, device=device)

    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    gens = torch.tensor([5, 6], dtype=torch.int64, device=device)
    live = torch.tensor([2], dtype=torch.int32, device=device)

    sp = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp.prepare()
    sp.functional()

    for seed in range(1, 30):
        req.seed[0] = seed
        req.top_k[1] = 64  # both sparse
        acc_sparse = sp.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid)
        req.top_k[1] = 0   # peer forces dense fallback
        acc_dense = sp.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid)
        assert bool(acc_sparse.valid[0]) and bool(acc_dense.valid[0])
        assert torch.equal(acc_sparse.token_ids[0], acc_dense.token_ids[0])
        assert torch.equal(acc_sparse.accepted_drafts[0], acc_dense.accepted_drafts[0])
        assert torch.equal(acc_sparse.proposed_count[0], acc_dense.proposed_count[0])
        assert torch.equal(acc_sparse.offered_drafts[0], acc_dense.offered_drafts[0])
        assert torch.equal(acc_sparse.rng_increment[0], acc_dense.rng_increment[0])
        assert torch.equal(acc_sparse.survival[0], acc_dense.survival[0])


def test_sparse_70_ties_standalone_vs_200_ties_and_invalid_batch():
    """Standalone 70-tie sparse path, 200-tie fallback, +inf/-inf/NaN, width=1, 3D grammar, and duplicate slots."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab = 16384
    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=8)
    for slot in range(5):
        req.status[slot] = RUNNING
        req.generation[slot] = 10 + slot
        req.seed[slot] = 100 + slot
        req.top_k[slot] = 64
        req.parameters[slot, 0] = 1.0
        req.parameters[slot, 1] = 1.0
        req.parameters[slot, 3] = 1.0
    rng = SpeculativeRngState.allocate(device, capacity=8)

    # 1. Standalone 70 ties across blocks (genuinely stays on sparse fast path via K_TARGET=128).
    t70 = torch.full((1, 2, vocab), -10.0, dtype=torch.bfloat16, device=device)
    for i in range(70):
        t70[0, :, i * 200] = 5.0
    s1 = torch.tensor([0], dtype=torch.int32, device=device)
    g1 = torch.tensor([10], dtype=torch.int64, device=device)
    l1 = torch.tensor([1], dtype=torch.int32, device=device)
    d_ids1 = torch.arange(64, dtype=torch.int64, device=device).view(1, 1, 64)
    d_sc1 = torch.zeros((1, 1, 64), dtype=torch.float32, device=device)
    dr1, dp1, dsi1, dsp1, dv1 = _make_draft_supports(req, s1, g1, l1, d_sc1, d_ids1, write_dense=True)
    ref70 = _run_dense_reference(t70, dp1, dr1, dv1, req, s1, g1, l1, rng, torch.tensor([2], dtype=torch.int32, device=device))
    sp70 = PreparedSparseSpeculativeVerification(t70, req, s1, g1, l1, rng=rng)
    sp70.prepare()
    sp70.functional()
    acc70 = sp70.run(t70, dr1, dsi1, dsp1, dv1)
    assert bool(acc70.valid[0])
    assert float((ref70.survival - acc70.survival).abs().max()) < 1e-4

    # 2. Multi-row edge cases (power-of-two batch=8): 200 ties (dense fallback), NaN, +inf, all -inf, inactive rows.
    batch, width = 8, 4
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.arange(10, 10 + batch, dtype=torch.int64, device=device)
    live = torch.tensor([4], dtype=torch.int32, device=device)
    limits = torch.full((batch,), 4, dtype=torch.int32, device=device)
    t_edge = torch.full((batch, width, vocab), -10.0, dtype=torch.float32, device=device)
    t_edge[0, :, :200] = 5.0
    t_edge[1, 0, 5] = float("nan")
    t_edge[2, 0, 5] = float("inf")
    t_edge[3, 0, :] = -float("inf")
    d_ids5 = torch.arange(64, dtype=torch.int64, device=device).view(1, 1, 64).expand(batch, width - 1, 64).contiguous()
    d_sc5 = torch.zeros((batch, width - 1, 64), dtype=torch.float32, device=device)
    dr5, _, dsi5, dsp5, dv5 = _make_draft_supports(req, slots, gens, live, d_sc5, d_ids5, write_dense=False)
    sp5 = PreparedSparseSpeculativeVerification(t_edge, req, slots, gens, live, rng=rng, token_limits=limits)
    sp5.prepare()
    sp5.functional()
    acc5 = sp5.run(t_edge, dr5, dsi5, dsp5, dv5)
    assert acc5.valid.tolist() == [True, False, False, False, False, False, False, False]
    assert all(0 <= t < 200 for t in acc5.token_ids[0, : int(acc5.proposed_count[0])].tolist())
    for bad_row in range(1, batch):
        assert all(t == -1 for t in acc5.token_ids[bad_row].tolist())
        assert all(s == -1.0 for s in acc5.survival[bad_row].tolist())

    # 3. Duplicate slot invalidation.
    dup_slots = slots.clone()
    dup_slots[1] = 0
    dup_gens = gens.clone()
    dup_gens[1] = 10
    sp_dup = PreparedSparseSpeculativeVerification(t_edge, req, dup_slots, dup_gens, live, rng=rng, token_limits=limits)
    sp_dup.prepare()
    sp_dup.functional()
    assert sp_dup.run(t_edge, dr5, dsi5, dsp5, dv5).valid.tolist() == [False] * batch

    # 4. width == 1 (sparse & fallback).
    t_w1 = torch.randn((1, 1, vocab), dtype=torch.bfloat16, device=device)
    empty_i = torch.empty((1, 0), dtype=torch.int64, device=device)
    empty_si = torch.empty((1, 0, 64), dtype=torch.int64, device=device)
    empty_sp = torch.empty((1, 0, 64), dtype=torch.float32, device=device)
    empty_v = torch.empty((1, 0), dtype=torch.bool, device=device)
    sp_w1 = PreparedSparseSpeculativeVerification(t_w1, req, s1, g1, l1, rng=rng)
    sp_w1.prepare()
    sp_w1.functional()
    for tk in (64, 0):
        req.top_k[0] = tk
        acc_w1 = sp_w1.run(t_w1, empty_i, empty_si, empty_sp, empty_v)
        assert bool(acc_w1.valid[0]) and int(acc_w1.proposed_count[0]) == 1 and 0 <= int(acc_w1.token_ids[0, 0]) < vocab

    # 5. Constructor & runtime validation errors (including width==1 draft tensor validation).
    with pytest.raises(ValueError, match="prefix_offset"):
        PreparedSparseSpeculativeVerification(t_w1, req, s1, g1, l1, rng=rng, prefix_offset=1)
    with pytest.raises(ValueError, match="target_logits"):
        sp_w1.run(t_w1.float(), empty_i, empty_si, empty_sp, empty_v)
    with pytest.raises(ValueError, match="drafts"):
        sp_w1.run(t_w1, torch.zeros((1, 1), dtype=torch.int64, device=device), empty_si, empty_sp, empty_v)

    # 6. 3D conditional grammar mask check (width=2, count=2 vs count=1).
    g3d = torch.zeros((8, 2, (vocab + 31) // 32), dtype=torch.int32, device=device)
    g3d[0, 0, 0] = 1 << 7   # col 0 allows only token 7
    g3d[0, 1, 0] = 1 << 9   # col 1 allows only token 9
    gcnt = torch.full((8,), 2, dtype=torch.int32, device=device)
    req.top_k[0] = 64
    req.grammar_enabled[0] = 1
    t_g3d = torch.zeros((1, 2, vocab), dtype=torch.bfloat16, device=device)
    sp_g3d = PreparedSparseSpeculativeVerification(
        t_g3d, req, s1, g1, l1, rng=rng, grammar_masks=g3d, grammar_mask_count=gcnt
    )
    sp_g3d.prepare()
    sp_g3d.functional()
    d_g3d = torch.tensor([[7]], dtype=torch.int64, device=device)
    dsi_g3d = torch.zeros((1, 1, 64), dtype=torch.int64, device=device)
    dsp_g3d = torch.zeros((1, 1, 64), dtype=torch.float32, device=device)
    dsi_g3d[0, 0, 0] = 7
    dsp_g3d[0, 0, 0] = 1.0
    acc_g3d = sp_g3d.run(t_g3d, d_g3d, dsi_g3d, dsp_g3d, torch.ones((1, 1), dtype=torch.bool, device=device))
    assert bool(acc_g3d.valid[0]) and acc_g3d.token_ids[0].tolist() == [7, 9]
    gcnt[0] = 1  # insufficient grammar mask rows for width=2 -> invalid
    acc_g3d_bad = sp_g3d.run(t_g3d, d_g3d, dsi_g3d, dsp_g3d, torch.ones((1, 1), dtype=torch.bool, device=device))
    assert not bool(acc_g3d_bad.valid[0])
    req.grammar_enabled[0] = 0


def test_production_vocab_262144_cuda_graph_and_torch_compile():
    """Exercise V=262144, standalone prepare()->CUDA graph capture alternating sparse/dense, and fullgraph compile."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab, batch, width = 262144, 1, 6
    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    req.status[0] = RUNNING
    req.generation[0] = 3
    req.seed[0] = 123
    req.top_k[0] = 64
    req.parameters[0, 0] = 1.0
    req.parameters[0, 1] = 0.95
    req.parameters[0, 3] = 1.0
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([3], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=2)

    torch.manual_seed(55)
    t_logits = torch.randn((batch, width, vocab), dtype=torch.bfloat16, device=device) * 2.0
    d_ids_in = torch.arange(64, dtype=torch.int64, device=device).view(1, 1, 64).expand(batch, width - 1, 64).contiguous()
    d_scores = torch.randn((batch, width - 1, 64), dtype=torch.float32, device=device)
    drafts, _, d_supp_ids, d_supp_probs, d_valid = _make_draft_supports(
        req, slots, gens, live, d_scores, d_ids_in, write_dense=False
    )

    # Standalone prepare() -> immediate CUDA graph capture with NO prior eager run!
    sp_g = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp_g.prepare()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_g = sp_g.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid)
    torch.cuda.current_stream().wait_stream(stream)

    # Alternate sparse (top_k=64) -> dense (top_k=0) -> sparse (top_k=64) on the SAME captured graph
    # and assert exact equality with eager execution!
    sp_e = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp_e.prepare()
    sp_e.functional()
    for tk in (64, 0, 64):
        req.top_k[0] = tk
        graph.replay()
        torch.cuda.synchronize()
        eager = sp_e.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid)
        assert bool(out_g.valid[0]) and torch.equal(out_g.valid, eager.valid)
        assert torch.equal(out_g.token_ids, eager.token_ids)
        assert torch.equal(out_g.accepted_drafts, eager.accepted_drafts)
        assert torch.equal(out_g.proposed_count, eager.proposed_count)
        assert torch.equal(out_g.offered_drafts, eager.offered_drafts)
        assert torch.equal(out_g.rng_increment, eager.rng_increment)
        assert torch.equal(out_g.survival, eager.survival)

    # torch.compile(fullgraph=True) parity
    sp_c = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp_c.prepare()
    sp_c.functional()
    req.top_k[0] = 64
    compiled = torch.compile(lambda x: sp_c.run(x, drafts, d_supp_ids, d_supp_probs, d_valid).token_ids, fullgraph=True)
    assert torch.equal(compiled(t_logits), sp_c.run(t_logits, drafts, d_supp_ids, d_supp_probs, d_valid).token_ids)


@pytest.mark.parametrize("top_k", [8, 0])
@pytest.mark.parametrize("pattern", ["overconfident_head", "interleaved_zeros"])
def test_sparse_and_fallback_are_lossless_monte_carlo(top_k: int, pattern: str):
    """Empirical output distribution matches exact target p even when q > p leaves leading/interior zero residuals."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.sparse_verification import PreparedSparseSpeculativeVerification
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

    device = torch.device("cuda:0")
    vocab = 4096
    batch, width = 1, 2
    req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    req.status[0] = RUNNING
    req.generation[0] = 1
    req.top_k[0] = top_k
    req.parameters[0, 0] = 1.0
    req.parameters[0, 1] = 1.0
    req.parameters[0, 3] = 1.0
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=2)

    t_logits = torch.full((batch, width, vocab), -float("inf"), dtype=torch.float32, device=device)
    # Place tokens at non-zero IDs (10..13) so token 0 has p(0) == 0.0
    tok_ids = [10, 11, 12, 13]
    if pattern == "overconfident_head":
        expected_p = torch.tensor([0.50, 0.30, 0.15, 0.05], dtype=torch.float32)
        q_probs = torch.tensor([0.75, 0.15, 0.05, 0.05], dtype=torch.float32)  # res = [0, 0.15, 0.10, 0]
    else:
        expected_p = torch.tensor([0.40, 0.30, 0.20, 0.10], dtype=torch.float32)
        q_probs = torch.tensor([0.55, 0.15, 0.25, 0.05], dtype=torch.float32)  # res = [0, 0.15, 0, 0.05]

    for idx, tok in enumerate(tok_ids):
        t_logits[0, :, tok] = float(expected_p[idx].log())

    d_supp_ids = torch.zeros((batch, 1, 64), dtype=torch.int64, device=device)
    d_supp_probs = torch.zeros((batch, 1, 64), dtype=torch.float32, device=device)
    d_supp_ids[0, 0, :4] = torch.tensor(tok_ids, dtype=torch.int64, device=device)
    d_supp_probs[0, 0, :4] = q_probs.to(device)
    d_valid = torch.ones((batch, 1), dtype=torch.bool, device=device)

    sp = PreparedSparseSpeculativeVerification(t_logits, req, slots, gens, live, rng=rng)
    sp.prepare()
    sp.functional()

    trials = 6000
    counts = torch.zeros((4,), dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    drawn_idx = torch.multinomial(q_probs, trials, replacement=True, generator=gen)
    draft_buf = torch.empty((1, 1), dtype=torch.int64, device=device)
    for t in range(trials):
        req.seed[0] = t + 1
        draft_buf[0, 0] = tok_ids[int(drawn_idx[t])]
        acc = sp.run(t_logits, draft_buf, d_supp_ids, d_supp_probs, d_valid)
        tok = int(acc.token_ids[0, 0])
        assert tok in tok_ids, f"Invalid token {tok} emitted (top_k={top_k}, pattern={pattern})"
        counts[tok - 10] += 1

    empirical = counts.float() / trials
    max_err = float((empirical - expected_p).abs().max())
    assert max_err < 0.025, (
        f"Lossless mismatch (top_k={top_k}, pattern={pattern}): "
        f"empirical={empirical.tolist()} expected={expected_p.tolist()}"
    )


def test_kth_radix256_bf16_matches_full_32bit_across_all_bf16_values():
    """Exhaustive verification that 2-pass _kth_radix256_bf16 matches 4-pass _kth_radix256 on all finite/inf BF16 values."""
    import triton
    import triton.language as tl
    from hyperflare_jetson_recipes.components.draft_sampling import _orderable
    from hyperflare_jetson_recipes.components.sparse_verification import _kth_radix256, _kth_radix256_bf16

    @triton.jit
    def _compare(X, MaskLen, Out32, Out16, K: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = tl.arange(0, BLOCK)
        inside = off < tl.load(MaskLen + pid)
        x = tl.load(X + pid * BLOCK + off, mask=inside, other=-float("inf")).to(tl.float32)
        o = tl.where(inside, _orderable(x), -2147483648)
        tl.store(Out32 + pid, _kth_radix256(o, K))
        tl.store(Out16 + pid, _kth_radix256_bf16(o, K))

    device = torch.device("cuda:0")
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    clean = torch.where(torch.isnan(all_u16), torch.tensor(-float("inf"), dtype=torch.bfloat16, device=device), all_u16)
    torch.manual_seed(0)
    shuf = clean[torch.randperm(65536, device=device)]
    # Targeted boundary blocks: +subnormals, -subnormals, signed zeros +/-0.0, negative-only, all -inf, partial block with sentinels.
    pos_sub = torch.arange(1, 128, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    neg_sub = (torch.arange(1, 128, dtype=torch.int32, device=device) | 0x8000).to(torch.uint16).view(torch.bfloat16)
    b_sub = torch.full((4096,), -float("inf"), dtype=torch.bfloat16, device=device)
    b_sub[:127] = pos_sub
    b_sub[127:254] = neg_sub
    b_zero = torch.full((4096,), -1.0, dtype=torch.bfloat16, device=device)
    b_zero[:32] = 0.0
    b_zero[32:64] = -0.0
    b_partial_neg = torch.full((4096,), -2.5, dtype=torch.bfloat16, device=device)
    b_partial_neg[:10] = -0.5
    blocks = torch.cat([
        shuf,
        -torch.abs(shuf[:4096]),
        torch.full((4096,), -float("inf"), dtype=torch.bfloat16, device=device),
        b_sub,
        b_zero,
        b_partial_neg,
    ])
    n_blk = blocks.numel() // 4096
    mask_lens = torch.full((n_blk,), 4096, dtype=torch.int32, device=device)
    mask_lens[-1] = 20  # exercises partial block mixing negative BF16 with -2147483648 sentinels!
    for k in (1, 15, 32, 64, 150):
        o32 = torch.empty((n_blk,), dtype=torch.int64, device=device)
        o16 = torch.empty((n_blk,), dtype=torch.int64, device=device)
        _compare[(n_blk,)](blocks, mask_lens, o32, o16, K=k, BLOCK=4096, num_warps=4)
        assert torch.equal(o32, o16), f"_kth_radix256_bf16 mismatch for k={k}"


def test_single_binary_reuse_across_batch_and_width():
    """All (batch, width, capacity) eager shapes must share one compiled Triton binary per kernel."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState
    from hyperflare_jetson_recipes.components import sparse_verification as sv

    device = torch.device("cuda:0")
    vocab = 4096
    kernels = (
        sv._target_sparse_blocks,
        sv._target_sparse_finish,
        sv._verify_chain,
        sv._dense_fallback_scores,
        sv._dense_fallback_filter,
    )
    for kernel in kernels:
        kernel.device_caches.clear()

    for cap in (8, 16):
        req = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
        req.status.fill_(RUNNING)
        req.top_k.fill_(64)
        req.parameters[:, 0] = 1.0
        req.parameters[:, 1] = 0.95
        req.parameters[:, 3] = 1.0
        rng = SpeculativeRngState.allocate(device, capacity=cap)
        for b, w in ((1, 1), (1, 3), (1, 6), (2, 4), (4, 6)):
            logits = torch.randn((b, w, vocab), dtype=torch.bfloat16, device=device)
            slots = torch.arange(b, dtype=torch.int32, device=device)
            gens = torch.zeros((b,), dtype=torch.int64, device=device)
            live = torch.tensor([b], dtype=torch.int32, device=device)
            limits = torch.full((b,), w, dtype=torch.int32, device=device)
            verifier = sv.PreparedSparseSpeculativeVerification(
                logits, req, slots, gens, live, rng=rng, token_limits=limits
            )
            verifier.prepare()
            drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
            d_ids = torch.zeros((b, w - 1, sv._DRAFT_K), dtype=torch.int64, device=device)
            d_probs = torch.zeros((b, w - 1, sv._DRAFT_K), dtype=torch.float32, device=device)
            if w > 1:
                d_probs[:, :, 0] = 1.0
            d_valid = torch.ones((b, w - 1), dtype=torch.bool, device=device)
            acc = verifier.run(logits, drafts, d_ids, d_probs, d_valid)
            assert bool(acc.valid.all())
            counts = [len(kernel.device_caches[0][0]) for kernel in kernels]
            assert counts == [1, 1, 2, 1, 1], f"Unexpected recompile at (cap={cap}, b={b}, w={w}): {counts}"
