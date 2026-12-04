# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sparse-support lossless speculative target filtering and chain verification.

For each live request with bounded top-k (``1 <= top_k <= 64``, covering all default
Jetson recipes) and no finite-tie overflow (at most 64 tied entries per 4096-token block
at the global cutoff, and at most 128 finite tokens at or above the global top-k cutoff),
target BF16/FP32 logits are filtered via radix-256 selection directly into ascending
token-ID 128-entry sparse supports and verified losslessly in registers/L1 without
reading or writing dense FP32 vocabulary probability tables.

Gating is per row (``RowUnbounded[B]``): when an individual live request has unbounded
top-k (``top_k <= 0`` or ``top_k > 64``) or finite-tie overflow, only that row runs the
exact in-place full-vocabulary Triton fallback kernels in the same ascending token-ID
order. Bounded peer rows remain on the sparse path untouched, preserving exact
batch-peer output independence and CUDA-graph safety (early-exit when ``RowUnbounded``
is zero; batch peers still share step wall-clock latency while a flagged row runs
fallback). An addressable ``[B, W, V]`` FP32 scratch buffer is reserved for the gated
fallback path; rows on the sparse path never touch it. ``batch``, ``width``, and
``capacity`` are runtime integer arguments so all ``(batch, width)`` graph variants
share one compiled binary per kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.sampling import DeviceRequestState, RUNNING

from hyperflare_jetson_recipes.components.draft_sampling import (
    BLOCK as _SCORE_BLOCK,
    DRAFT_CANDIDATES,
    _candidate_positions,
    _orderable,
)
from hyperflare_jetson_recipes.components.speculation import (
    SpeculativeAcceptance,
    TARGET_RNG_DOMAIN,
    _geometry,
    _metadata,
    _tensor,
)

_DRAFT_K = DRAFT_CANDIDATES
_BLOCK_K = DRAFT_CANDIDATES
_TARGET_K = 128


@triton.jit
def _kth_radix256(ordered, k, BF16_EXACT: tl.constexpr = False):
    """Exact k-th largest signed int32 via MSB-first 8-bit radix histogram selection.

    When ``BF16_EXACT`` is True, runs only the top 2 bytes (exact on all finite BF16,
    +/-0.0, +/-inf, and -2147483648 sentinels; callers validate NaN rows separately).
    """
    u = (ordered ^ (-2147483648)).to(tl.uint32)
    prefix = tl.full((), 0, tl.uint32)
    rem_k = k
    bins = tl.arange(0, 256)
    stop_shift: tl.constexpr = 8 if BF16_EXACT else -1
    for shift in tl.static_range(24, stop_shift, -8):
        if shift < 24:
            mask = (u >> (shift + 8)) == (prefix >> (shift + 8))
        else:
            mask = tl.full(ordered.shape, True, tl.int1)
        byte = ((u >> shift) & 255).to(tl.int32)
        hist = tl.histogram(byte, 256, mask=mask)
        total = tl.sum(hist, 0)
        ge_count = total - (tl.cumsum(hist, 0) - hist)
        chosen = tl.max(tl.where(ge_count >= rem_k, bins, 0), 0)
        above_cnt = tl.sum(tl.where(bins > chosen, hist, 0), 0)
        rem_k = rem_k - above_cnt
        prefix = prefix | (chosen.to(tl.uint32) << shift)
    if BF16_EXACT:
        neg_nonzero = (prefix > 0) & (prefix < 2147483648)
        prefix = tl.where(neg_nonzero, prefix | 65535, prefix)
    return (prefix.to(tl.int32) ^ (-2147483648)).to(tl.int64)


@triton.jit
def _kth_radix256_bf16(ordered, k):
    """2-pass radix-256 k-th selection for BF16-originated FP32 order keys."""
    return _kth_radix256(ordered, k, BF16_EXACT=True)


@triton.jit
def _row_select(Slots, Generations, Generation, live_rows, row, capacity, batch):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), capacity - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= batch) & (slot >= 0) & (slot < capacity)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _row_live(Slots, Generations, Generation, Status, live_rows, row, capacity, batch, RUNNING_STATE: tl.constexpr):
    selected, slot, safe = _row_select(Slots, Generations, Generation, live_rows, row, capacity, batch)
    sharing = tl.full((), 0, tl.int32)
    for other in range(batch):
        other_selected, other_slot, _ = _row_select(Slots, Generations, Generation, live_rows, other, capacity, batch)
        sharing = sharing + (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return live, safe


@triton.jit
def _support_valid(probs):
    """Return True iff every probability entry is finite, nonnegative, and sums to 1 +/- 1e-4."""
    finite = tl.min(((probs == probs) & (probs >= 0.0) & (probs != float("inf"))).to(tl.int32), 0) != 0
    mass = tl.sum(probs, 0)
    return finite & (mass == mass) & (tl.abs(mass - 1.0) <= 1e-4)


@triton.jit
def _load_draft_support(DraftSupportIds, DraftSupportProbs, base, K: tl.constexpr):
    """Load a K-entry draft support, deduplicating token-0 padding and checking validity."""
    rank = tl.arange(0, K)
    q_ids = tl.load(DraftSupportIds + base + rank)
    q_probs = tl.load(DraftSupportProbs + base + rank)
    first_zero = (q_ids == 0) & (tl.cumsum((q_ids == 0).to(tl.int32), 0) == 1)
    keep_q = (q_ids > 0) | first_zero
    q_ids = tl.where(keep_q, q_ids, -1)
    q_probs = tl.where(keep_q, q_probs, 0.0)
    return q_ids, q_probs, _support_valid(q_probs)


@triton.jit
def _apply_target_policy(
    Logits, Histogram, Candidates, Params, GrammarMask, GrammarEnabled,
    pid0, row, prefix, safe, token, inside,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    V: tl.constexpr, HAS_3D_GRAMMAR: tl.constexpr, IS_BF16_LOGITS: tl.constexpr,
):
    """Load logits and apply penalties, temperature, and grammar mask."""
    score = tl.load(Logits + pid0.to(tl.int64) * V + token, mask=inside, other=0.0).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in range(prefix):
            cand = tl.load(Candidates + row * candidate_stride + idx)
            count = count + ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0.0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    temp_one = (temperature == 1.0) | (~(temperature > 0.0))
    if not temp_one:
        score = tl.math.div_rn(score, temperature)
    if tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                mask=inside, other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    return score, (neutral & temp_one) if IS_BF16_LOGITS else False


@triton.jit
def _step_rand(seed, offset):
    """Philox uniform draw with upper-32-bit counter folding to prevent 2^32 repetition."""
    hi = (offset >> 32).to(tl.int64)
    step_seed = seed ^ (hi * 2654435761)
    return tl.rand(step_seed, (offset & 4294967295).to(tl.uint32))


@triton.jit(do_not_specialize=("capacity", "batch", "width", "candidate_stride"))
def _target_sparse_blocks(
    Logits, Histogram, Candidates, Slots, Generations, LiveRows, Generation, Status,
    TopK, Params, GrammarMask, GrammarEnabled, TokenLimits,
    BlockCandidates, BlockMax, BlockOverflow, BlockUnbounded,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    capacity, batch, width,
    V: tl.constexpr, HAS_3D_GRAMMAR: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    IS_BF16_LOGITS: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
    K: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // width
    col = pid0 % width
    live_rows = tl.load(LiveRows)
    selected, _, safe = _row_select(Slots, Generations, Generation, live_rows, row, capacity, batch)
    col_active = selected & (tl.load(Status + safe) == RUNNING_STATE)
    if HAS_TOKEN_LIMITS:
        col_active &= col < tl.load(TokenLimits + row)

    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score, is_bf16_exact = _apply_target_policy(
        Logits, Histogram, Candidates, Params, GrammarMask, GrammarEnabled,
        pid0, row, col, safe, token, inside,
        hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
        V=V, HAS_3D_GRAMMAR=HAS_3D_GRAMMAR, IS_BF16_LOGITS=IS_BF16_LOGITS,
    )
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)

    top_k = tl.load(TopK + safe)
    if (block == 0) & col_active & (~((top_k >= 1) & (top_k <= K))):
        tl.atomic_max(BlockUnbounded + row, 1)

    k = tl.minimum(tl.maximum(top_k, 1), K)
    ordered = tl.where(inside, _orderable(score), -2147483648)
    pivot = _kth_radix256_bf16(ordered, k) if is_bf16_exact else _kth_radix256(ordered, k)
    position, take, count = _candidate_positions(ordered, pivot, inside, K)

    above = inside & (ordered.to(tl.int64) > pivot)
    tied_finite = inside & (ordered.to(tl.int64) == pivot) & (score > -float("inf"))
    finite_total = tl.sum(above.to(tl.int32), 0) + tl.sum(tied_finite.to(tl.int32), 0)
    tl.store(BlockOverflow + pid0 * BLOCKS + block, tl.where(finite_total > K, pivot.to(tl.int32), -2147483648))

    keys = (ordered.to(tl.int64) << 32) | (2147483647 - token).to(tl.int64)
    base = BlockCandidates + (pid0.to(tl.int64) * BLOCKS + block) * K
    slots_k = tl.arange(0, K)
    tl.store(base + slots_k, tl.full((K,), -9223372036854775808, tl.int64), slots_k >= count)
    tl.store(base + position, keys, take)


@triton.jit(do_not_specialize=("capacity", "batch", "width", "grammar_rows", "candidate_stride"))
def _target_sparse_finish(
    BlockCandidates, BlockMax, BlockOverflow, BlockUnbounded, Selected, Candidates, Slots,
    Generations, LiveRows, Generation, Status, TopK, Params, GrammarEnabled, GrammarMaskCount,
    TokenLimits, TargetSupportIds, TargetSupportProbs, Valid, RowUnbounded,
    candidate_stride, capacity, batch, width, grammar_rows,
    V: tl.constexpr, HAS_3D_GRAMMAR: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, POOL: tl.constexpr,
    K_BLOCK: tl.constexpr, K_TARGET: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    row = pid0 // width
    col = pid0 % width
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    max_overflow = tl.max(tl.load(BlockOverflow + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-2147483648), 0)

    live_rows = tl.load(LiveRows)
    live, safe = _row_live(Slots, Generations, Generation, Status, live_rows, row, capacity, batch, RUNNING_STATE)
    prefix_valid = tl.full((), True, tl.int1)
    for idx in range(col):
        cand = tl.load(Candidates + row * candidate_stride + idx)
        prefix_valid = prefix_valid & (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    row_valid = live & prefix_valid & finite
    col_used = live
    if HAS_TOKEN_LIMITS:
        limit = tl.load(TokenLimits + row)
        row_valid &= col < limit
        col_used &= col < limit
    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        row_valid &= (~gram_en) | ((col < cnt) & (cnt <= grammar_rows))
    else:
        row_valid &= (~gram_en) | (col == 0)

    # BlockUnbounded[row] is written exclusively in _target_sparse_blocks (read-only here);
    # RowUnbounded[row] is written exclusively via atomic_max here (never read inside this launch).
    if tl.load(BlockUnbounded + row) != 0:
        tl.atomic_max(RowUnbounded + row, 1)
        tl.store(Valid + pid0, row_valid)
        return

    top_k = tl.load(TopK + safe)
    index = tl.arange(0, POOL)
    pool = tl.load(
        BlockCandidates + pid0.to(tl.int64) * BLOCKS * K_BLOCK + index,
        index < BLOCKS * K_BLOCK,
        other=-9223372036854775808,
    )
    k = tl.minimum(tl.maximum(top_k, 1), K_BLOCK)
    present = pool != -9223372036854775808
    ordered = (pool >> 32).to(tl.int32)
    pivot = _kth_radix256(ordered, k)
    position, take, _ = _candidate_positions(ordered, pivot, present, K_TARGET)

    # -inf has ordered value _orderable(-inf) = -2139095041.
    above = present & (ordered.to(tl.int64) > pivot)
    tied_finite = present & (ordered.to(tl.int64) == pivot) & (ordered > -2139095041)
    block_truncated = (pivot > -2139095041) & (max_overflow.to(tl.int64) >= pivot)
    global_overflow = (tl.sum(above.to(tl.int32), 0) + tl.sum(tied_finite.to(tl.int32), 0)) > K_TARGET
    if col_used & (block_truncated | global_overflow):
        tl.atomic_max(RowUnbounded + row, 1)
        tl.store(Valid + pid0, row_valid)
        return

    rank = tl.arange(0, K_TARGET)
    tl.store(Selected + pid0 * K_TARGET + rank, tl.full((K_TARGET,), -9223372036854775808, tl.int64))
    tl.debug_barrier()
    tl.store(Selected + pid0 * K_TARGET + position, pool, take)
    tl.debug_barrier()
    keys = tl.sort(tl.load(Selected + pid0 * K_TARGET + rank), descending=True)
    ordered_k = (keys >> 32).to(tl.int32)
    scores = tl.where(ordered_k < 0, ordered_k ^ 2147483647, ordered_k).to(tl.float32, bitcast=True)
    tokens = 2147483647 - (keys & 2147483647).to(tl.int32)
    present_k = keys != -9223372036854775808
    finite_k = present_k & (scores == scores) & (scores != float("inf")) & (scores != -float("inf"))

    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    # Top-k keeps every candidate tied with the k-th score (guarding k > V via present_k).
    cutoff_k = tl.max(tl.where((rank == k - 1) & present_k, scores, -float("inf")), 0)
    kept = finite_k & (scores >= cutoff_k)
    max_s = tl.max(tl.where(kept, scores, -float("inf")), 0)
    weights = tl.where(kept, tl.exp(scores - max_s), 0.0)
    probs = weights / tl.where(tl.sum(weights, 0) > 0.0, tl.sum(weights, 0), 1.0)
    # Top-p keeps the shortest descending prefix reaching top_p plus boundary ties, using
    # the inclusive prefix directly (no cumsum - probs cancellation); skip when top_p >= 1.
    if top_p <= 0.0:
        kept = tl.full((K_TARGET,), False, tl.int1)
        probs = tl.zeros((K_TARGET,), tl.float32)
    elif top_p < 1.0:
        cum = tl.cumsum(probs, 0)
        first_reach = tl.min(tl.where(kept & (cum >= top_p), rank, K_TARGET), 0)
        last_kept = tl.max(tl.where(kept, rank, 0), 0)
        cut_rank = tl.where(first_reach < K_TARGET, first_reach, last_kept)
        cutoff_p = tl.sum(tl.where(rank == cut_rank, probs, 0.0), 0)
        kept &= probs >= cutoff_p
        probs = tl.where(kept, probs, 0.0)
        p_sum = tl.sum(probs, 0)
        probs = probs / tl.where(p_sum > 0.0, p_sum, 1.0)
    kept &= (probs > 0.0) & (probs >= tl.max(probs, 0) * min_p)
    probs = tl.where(kept, probs, 0.0)
    mass = tl.sum(probs, 0)
    valid = row_valid & (mass > 0.0) & (mass == mass) & (mass != float("inf"))
    probs = probs / tl.where(mass > 0.0, mass, 1.0)

    # Sort kept support by ascending token ID to match dense fallback CDF ordering.
    active_out = valid & kept
    sort_id = tl.where(active_out, tokens, V).to(tl.int64)
    prob_bits = tl.where(active_out, probs, 0.0).to(tl.uint32, bitcast=True).to(tl.int64)
    id_keys = tl.sort((sort_id << 32) | prob_bits, descending=False)
    out_ids = (id_keys >> 32).to(tl.int64)
    out_kept = out_ids < V
    out_probs = (id_keys & 4294967295).to(tl.uint32).to(tl.float32, bitcast=True)

    tl.store(Valid + pid0, valid)
    tl.store(TargetSupportIds + pid0 * K_TARGET + rank, tl.where(out_kept, out_ids, -1))
    tl.store(TargetSupportProbs + pid0 * K_TARGET + rank, tl.where(out_kept, out_probs, 0.0))


@triton.jit
def _sample_from_support(ids, probs, u, K: tl.constexpr):
    rank = tl.arange(0, K)
    kept = (ids >= 0) & (probs > 0.0)
    cumulative = tl.cumsum(tl.where(kept, probs, 0.0), 0)
    first = tl.min(tl.where(kept & (cumulative > u), rank, K), 0)
    last = tl.max(tl.where(kept, rank, 0), 0)
    chosen = tl.where(first < K, first, last)
    return tl.sum(tl.where(rank == chosen, ids, 0), 0)


@triton.jit
def _sample_dense_residual(
    ProbsBase, q_ids, q_probs, u, HAS_Q: tl.constexpr,
    V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr, K: tl.constexpr,
):
    """Exact sampling from normalized max(0, p - q) (or p if not HAS_Q) in ascending token-ID order."""
    q_valid = (q_ids >= 0) & (q_ids < V)
    q_safe = tl.where(q_valid, q_ids, 0)
    p_at_q = tl.zeros((K,), dtype=tl.float32)
    if HAS_Q:
        p_at_q = tl.load(ProbsBase + q_safe, mask=q_valid, other=0.0)
        tl.store(ProbsBase + q_safe, tl.maximum(p_at_q - q_probs, 0.0), mask=q_valid)
        tl.debug_barrier()

    total_mass = tl.full((), 0.0, tl.float32)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        total_mass = total_mass + tl.sum(tl.where(inside, tl.load(ProbsBase + tok, mask=inside, other=0.0), 0.0), 0)

    if HAS_Q & (total_mass <= 0.0):
        tl.store(ProbsBase + q_safe, p_at_q, mask=q_valid)
        tl.debug_barrier()
        total_mass = tl.full((), 0.0, tl.float32)
        for b in range(BLOCKS):
            tok = b * BLOCK + tl.arange(0, BLOCK)
            inside = tok < V
            total_mass = total_mass + tl.sum(tl.where(inside, tl.load(ProbsBase + tok, mask=inside, other=0.0), 0.0), 0)

    target_u = u * total_mass
    running = tl.full((), 0.0, tl.float32)
    chosen_tok = tl.full((), -1, tl.int64)
    last_pos_tok = tl.full((), 0, tl.int64)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        p = tl.where(inside, tl.load(ProbsBase + tok, mask=inside, other=0.0), 0.0)
        local_prefix = tl.cumsum(p, 0)
        blk_sum = tl.max(local_prefix, 0)
        if tl.max((p > 0.0).to(tl.int32), 0) != 0:
            last_pos_tok = tl.max(tl.where(p > 0.0, tok.to(tl.int64), 0), 0)
        if (chosen_tok < 0) & (running + blk_sum > target_u):
            first_hit = tl.min(tl.where((running + local_prefix > target_u) & (p > 0.0), tok.to(tl.int64), V), 0)
            chosen_tok = tl.where(first_hit < V, first_hit, chosen_tok)
        running = running + blk_sum
    return tl.where(chosen_tok >= 0, chosen_tok, last_pos_tok)


@triton.jit(do_not_specialize=("capacity", "batch", "width", "draw_reservation"))
def _verify_chain(
    DraftSupportIds, DraftSupportProbs, Drafts, DraftValid,
    TargetSupportIds, TargetSupportProbs, TargetProbs, TargetValid,
    Slots, Generations, LiveRows, Generation, Status, Seeds,
    RngGeneration, RngOffset, TokenLimits, RowUnbounded,
    OutTokenIds, OutProposed, OutAccepted, OutOffered, OutValid, OutRngInc, OutSurvival,
    capacity, batch, width, draw_reservation,
    V: tl.constexpr, K_Q: tl.constexpr, K_P: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr, IS_DENSE: tl.constexpr,
    RNG_DOMAIN: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    """Unified lossless speculative chain verification for sparse (IS_DENSE=False) and dense fallback (IS_DENSE=True)."""
    row = tl.program_id(0)
    unbounded = tl.load(RowUnbounded + row) != 0
    if unbounded != IS_DENSE:
        return

    live_rows = tl.load(LiveRows)
    live, safe = _row_live(Slots, Generations, Generation, Status, live_rows, row, capacity, batch, RUNNING_STATE)
    limit = tl.load(TokenLimits + row) if HAS_TOKEN_LIMITS else width
    offered = tl.minimum(tl.maximum(limit - 1, 0), width - 1)
    row_valid = (live & (limit >= 1) & (limit <= width)).to(tl.int1)

    seed = tl.load(Seeds + safe) ^ RNG_DOMAIN
    rng_same = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_offset = tl.where(rng_same, tl.load(RngOffset + safe), 0)

    rank_p = tl.arange(0, K_P)
    accepted = tl.full((), 0, tl.int32)
    still_accepting = tl.full((), True, tl.int1)
    rej_col = tl.full((), -1, tl.int32)
    bonus_col = tl.full((), 0, tl.int32) + (width - 1)
    surv_prod = tl.full((), 1.0, tl.float32)

    for c in range(width):
        tl.store(OutTokenIds + row * width + c, -1)

    for d in range(width - 1):
        draft_used = d < offered
        target_used = d <= offered
        d_tok = tl.load(Drafts + row * (width - 1) + d)
        d_ok = (tl.load(DraftValid + row * (width - 1) + d) != 0) & (d_tok >= 0) & (d_tok < V)
        row_valid = row_valid & (d_ok | (~draft_used))
        t_ok = tl.load(TargetValid + row * width + d) != 0
        row_valid = row_valid & (t_ok | (~target_used))

        q_ids, q_probs, q_valid = _load_draft_support(
            DraftSupportIds, DraftSupportProbs, (row * (width - 1) + d) * K_Q, K_Q
        )
        row_valid = row_valid & (q_valid | (~draft_used))
        q_d = tl.sum(tl.where(q_ids == d_tok, q_probs, 0.0), 0)

        if IS_DENSE:
            safe_dtok = tl.minimum(tl.maximum(d_tok, 0), V - 1)
            p_d = tl.load(TargetProbs + (row * width + d).to(tl.int64) * V + safe_dtok)
        else:
            p_base = (row * width + d) * K_P + rank_p
            p_ids = tl.load(TargetSupportIds + p_base)
            p_probs = tl.load(TargetSupportProbs + p_base)
            row_valid = row_valid & (_support_valid(p_probs) | (~target_used))
            p_d = tl.sum(tl.where(p_ids == d_tok, p_probs, 0.0), 0)

        ratio = tl.where(q_d > 0.0, tl.minimum(p_d / q_d, 1.0), tl.where(p_d > 0.0, 1.0, 0.0))
        surv_prod = tl.where(draft_used, surv_prod * ratio, 0.0)
        tl.store(OutSurvival + row * (width - 1) + d, surv_prod)

        u = _step_rand(seed, base_offset + d)
        acc_d = still_accepting & draft_used & ((u * q_d < p_d) | ((q_d == 0.0) & (p_d > 0.0)))
        if acc_d:
            tl.store(OutTokenIds + row * width + d, d_tok)
            accepted = accepted + 1
        elif still_accepting:
            if draft_used:
                rej_col = tl.full((), 0, tl.int32) + d
            else:
                bonus_col = tl.full((), 0, tl.int32) + d
            still_accepting = tl.full((), False, tl.int1)

    last_col = width - 1
    last_used = last_col <= offered
    row_valid = row_valid & ((tl.load(TargetValid + row * width + last_col) != 0) | (~last_used))
    if not IS_DENSE:
        p_last_probs = tl.load(TargetSupportProbs + (row * width + last_col) * K_P + rank_p)
        row_valid = row_valid & (_support_valid(p_last_probs) | (~last_used))

    # Single hoisted recovery or bonus draw outside the acceptance loop (skipped when row_valid is False).
    if row_valid:
        if rej_col >= 0:
            q_ids, q_probs, _ = _load_draft_support(
                DraftSupportIds, DraftSupportProbs, (row * (width - 1) + rej_col) * K_Q, K_Q
            )
            u_rec = _step_rand(seed, base_offset + (width - 1))
            if IS_DENSE:
                p_base = TargetProbs + (row * width + rej_col).to(tl.int64) * V
                tok = _sample_dense_residual(p_base, q_ids, q_probs, u_rec, True, V, BLOCK, BLOCKS, K_Q)
            else:
                p_base = (row * width + rej_col) * K_P + rank_p
                p_ids = tl.load(TargetSupportIds + p_base)
                p_probs = tl.load(TargetSupportProbs + p_base)
                match = (p_ids[:, None] == q_ids[None, :]) & (p_ids[:, None] >= 0)
                q_at_p = tl.sum(tl.where(match, q_probs[None, :], 0.0), axis=1)
                res = tl.maximum(p_probs - q_at_p, 0.0)
                res_sum = tl.sum(res, 0)
                dist = tl.where(res_sum > 0.0, res / tl.where(res_sum > 0.0, res_sum, 1.0), p_probs)
                tok = _sample_from_support(p_ids, dist, u_rec, K_P)
            tl.store(OutTokenIds + row * width + rej_col, tok)
        else:
            u_bonus = _step_rand(seed, base_offset + width)
            if IS_DENSE:
                p_base = TargetProbs + (row * width + bonus_col).to(tl.int64) * V
                empty_ids = tl.full((K_Q,), -1, tl.int64)
                empty_probs = tl.zeros((K_Q,), tl.float32)
                tok = _sample_dense_residual(p_base, empty_ids, empty_probs, u_bonus, False, V, BLOCK, BLOCKS, K_Q)
            else:
                p_base = (row * width + bonus_col) * K_P + rank_p
                tok = _sample_from_support(
                    tl.load(TargetSupportIds + p_base), tl.load(TargetSupportProbs + p_base), u_bonus, K_P
                )
            tl.store(OutTokenIds + row * width + bonus_col, tok)

    tl.store(OutValid + row, row_valid)
    tl.store(OutOffered + row, offered)
    tl.store(OutAccepted + row, tl.where(row_valid, accepted, 0))
    tl.store(OutProposed + row, tl.where(row_valid, accepted + 1, 0))
    tl.store(OutRngInc + row, tl.where(row_valid, draw_reservation, 0))
    if not row_valid:
        for c in range(width):
            tl.store(OutTokenIds + row * width + c, -1)
        for d in range(width - 1):
            tl.store(OutSurvival + row * (width - 1) + d, -1.0)


@triton.jit(do_not_specialize=("capacity", "width", "candidate_stride"))
def _dense_fallback_scores(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    Scores, RowUnbounded,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    capacity, width,
    V: tl.constexpr, HAS_3D_GRAMMAR: tl.constexpr, IS_BF16_LOGITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    row = pid0 // width
    if tl.load(RowUnbounded + row) == 0:
        return
    block = tl.program_id(1)
    col = pid0 % width
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), capacity - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score, _ = _apply_target_policy(
        Logits, Histogram, Candidates, Params, GrammarMask, GrammarEnabled,
        pid0, row, col, safe, token, inside,
        hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
        V=V, HAS_3D_GRAMMAR=HAS_3D_GRAMMAR, IS_BF16_LOGITS=IS_BF16_LOGITS,
    )
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)


@triton.jit(do_not_specialize=("capacity", "width"))
def _dense_fallback_filter(
    Buf, Valid, Slots, TopK, Params, RowUnbounded,
    capacity, width,
    V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    """Exact in-place full-vocabulary top-k, softmax, top-p, and min-p when RowUnbounded[row] != 0."""
    pid0 = tl.program_id(0)
    row = pid0 // width
    if (tl.load(RowUnbounded + row) == 0) | (tl.load(Valid + pid0) == 0):
        return
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), capacity - 1)
    top_k = tl.load(TopK + safe)
    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    if top_p <= 0.0:
        tl.store(Valid + pid0, False)
        return
    base = pid0.to(tl.int64) * V

    # Exact top-k threshold via 32-bit bisection over _orderable(score).
    has_topk = (top_k > 0) & (top_k < V)
    k_pivot = tl.full((), -2147483648, tl.int64)
    if has_topk:
        lo = tl.full((), -2147483648, tl.int64)
        hi = tl.full((), 2147483647, tl.int64)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            cnt = tl.full((), 0, tl.int32)
            for b in range(BLOCKS):
                tok = b * BLOCK + tl.arange(0, BLOCK)
                inside = tok < V
                s = tl.load(Buf + base + tok, mask=inside, other=-float("inf"))
                cnt = cnt + tl.sum((inside & (_orderable(s).to(tl.int64) >= mid)).to(tl.int32), 0)
            enough = cnt >= top_k
            lo = tl.where(enough, mid, lo)
            hi = tl.where(enough, hi, mid - 1)
        k_pivot = lo

    # Softmax in-place: max over kept scores, then exp + sumexp, then normalize.
    row_max = tl.full((), -float("inf"), tl.float32)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        s = tl.load(Buf + base + tok, mask=inside, other=-float("inf"))
        if has_topk:
            s = tl.where(_orderable(s).to(tl.int64) >= k_pivot, s, -float("inf"))
        row_max = tl.maximum(row_max, tl.max(tl.where(inside, s, -float("inf")), 0))

    sumexp = tl.full((), 0.0, tl.float32)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        s = tl.load(Buf + base + tok, mask=inside, other=-float("inf"))
        if has_topk:
            s = tl.where(_orderable(s).to(tl.int64) >= k_pivot, s, -float("inf"))
        w = tl.where(inside & (s > -float("inf")), tl.exp(s - row_max), 0.0)
        sumexp = sumexp + tl.sum(w, 0)
        tl.store(Buf + base + tok, w, mask=inside)

    inv_se = tl.where(sumexp > 0.0, 1.0 / sumexp, 0.0)
    max_p = tl.full((), 0.0, tl.float32)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        p = tl.load(Buf + base + tok, mask=inside, other=0.0) * inv_se
        max_p = tl.maximum(max_p, tl.max(tl.where(inside, p, 0.0), 0))
        tl.store(Buf + base + tok, p, mask=inside)

    # Optional exact top-p cutoff via 32-bit bisection over positive FP32 bit order.
    if top_p < 1.0:
        lo_p = tl.full((), 0, tl.int64)
        hi_p = tl.full((), 1065353216, tl.int64)  # bitcast(1.0f)
        for _ in range(32):
            mid_p = (lo_p + hi_p + 1) >> 1
            thr = mid_p.to(tl.int32).to(tl.float32, bitcast=True)
            mass_above = tl.full((), 0.0, tl.float32)
            for b in range(BLOCKS):
                tok = b * BLOCK + tl.arange(0, BLOCK)
                inside = tok < V
                p = tl.load(Buf + base + tok, mask=inside, other=0.0)
                mass_above = mass_above + tl.sum(tl.where(inside & (p >= thr), p, 0.0), 0)
            enough = mass_above >= top_p
            lo_p = tl.where(enough, mid_p, lo_p)
            hi_p = tl.where(enough, hi_p, mid_p - 1)
        p_thr = lo_p.to(tl.int32).to(tl.float32, bitcast=True)
        new_sum = tl.full((), 0.0, tl.float32)
        max_p = tl.full((), 0.0, tl.float32)
        for b in range(BLOCKS):
            tok = b * BLOCK + tl.arange(0, BLOCK)
            inside = tok < V
            p = tl.load(Buf + base + tok, mask=inside, other=0.0)
            p = tl.where(p >= p_thr, p, 0.0)
            new_sum = new_sum + tl.sum(tl.where(inside, p, 0.0), 0)
            max_p = tl.maximum(max_p, tl.max(tl.where(inside, p, 0.0), 0))
            tl.store(Buf + base + tok, p, mask=inside)
        inv_ns = tl.where(new_sum > 0.0, 1.0 / new_sum, 0.0)
        max_p = max_p * inv_ns
        for b in range(BLOCKS):
            tok = b * BLOCK + tl.arange(0, BLOCK)
            inside = tok < V
            tl.store(Buf + base + tok, tl.load(Buf + base + tok, mask=inside, other=0.0) * inv_ns, mask=inside)

    # Min-p filter and final renormalization.
    final_mass = tl.full((), 0.0, tl.float32)
    min_thr = max_p * min_p
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        p = tl.load(Buf + base + tok, mask=inside, other=0.0)
        if min_p > 0.0:
            p = tl.where((p > 0.0) & (p >= min_thr), p, 0.0)
        final_mass = final_mass + tl.sum(tl.where(inside, p, 0.0), 0)
        tl.store(Buf + base + tok, p, mask=inside)
    ok = (final_mass > 0.0) & (final_mass == final_mass) & (final_mass != float("inf"))
    inv_fm = tl.where(ok, 1.0 / final_mass, 0.0)
    for b in range(BLOCKS):
        tok = b * BLOCK + tl.arange(0, BLOCK)
        inside = tok < V
        tl.store(Buf + base + tok, tl.load(Buf + base + tok, mask=inside, other=0.0) * inv_fm, mask=inside)
    tl.store(Valid + pid0, ok)


class PreparedSparseSpeculativeVerification:
    """Fused sparse-support target filtering and lossless stochastic chain verification.

    Uses the 128-entry sparse fast path per row whenever that live request has
    ``1 <= top_k <= 64`` and no block (>64 per 4096-token block at cutoff) or global
    (>128) finite-tie overflow, avoiding dense FP32 vocabulary traffic for that row.
    Any individual row outside those bounds falls back to exact in-place full-vocabulary
    Triton kernels in the same ascending token-ID CDF order, while bounded peer rows
    remain on the sparse path.
    """

    def __init__(
        self,
        target_logits: torch.Tensor,
        requests: DeviceRequestState,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        rng,
        prefix_offset: int = 0,
        grammar_masks: torch.Tensor | None = None,
        grammar_mask_count: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
    ) -> None:
        if type(prefix_offset) is not int or prefix_offset != 0:
            raise ValueError("PreparedSparseSpeculativeVerification requires prefix_offset == 0")
        batch, width, vocab = target_logits.shape
        _geometry(batch, width)
        device = target_logits.device
        if target_logits.dtype not in (torch.float32, torch.bfloat16) or not target_logits.is_contiguous():
            raise ValueError("target_logits requires contiguous BF16 or FP32 [B, W, vocabulary]")
        if vocab < 1 or vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        _metadata(requests, slots, generations, live_rows, batch, device)
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires positive mask-row capacity")
            _tensor(
                grammar_masks,
                (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32),
                torch.int32,
                device,
                "grammar_masks",
            )
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")

        self.batch, self.width, self.vocab = batch, width, vocab
        self._logits_dtype = target_logits.dtype
        self.state = requests
        self.slots, self.generations, self.live_rows = slots, generations, live_rows
        self.rng = rng
        self.prefix_offset = 0
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        self.output = SpeculativeAcceptance.allocate(batch, width, device)
        self._prepared = False

    def prepare(self) -> None:
        device = self.state.generation.device
        if device.type != "cuda":
            raise ValueError("PreparedSparseSpeculativeVerification requires CUDA")
        self._prepared = True
        # Compile and warm all Triton kernels with live_rows=0 (zero mutation of request/RNG state)
        # so standalone CUDA graph capture never triggers JIT compilation inside capture.
        zero_live = torch.zeros((1,), dtype=torch.int32, device=device)
        warm_logits = torch.zeros((self.batch, self.width, self.vocab), dtype=self._logits_dtype, device=device)
        warm_drafts = torch.zeros((self.batch, self.width - 1), dtype=torch.int64, device=device)
        warm_d_ids = torch.zeros((self.batch, self.width - 1, _DRAFT_K), dtype=torch.int64, device=device)
        warm_d_probs = torch.zeros((self.batch, self.width - 1, _DRAFT_K), dtype=torch.float32, device=device)
        warm_d_valid = torch.zeros((self.batch, self.width - 1), dtype=torch.bool, device=device)
        warm_slots = torch.zeros((self.batch,), dtype=torch.int32, device=device)
        warm_gens = torch.zeros((self.batch,), dtype=torch.int64, device=device)
        warm_limits = torch.ones((self.batch,), dtype=torch.int32, device=device) if self._has_token_limits else None
        self._execute(
            warm_logits, warm_drafts, warm_d_ids, warm_d_probs, warm_d_valid,
            slots=warm_slots, generations=warm_gens, live_rows=zero_live,
            token_limits=warm_limits, out=SpeculativeAcceptance.allocate(self.batch, self.width, device),
        )

    def functional(self, *, session=None, dynamic_inputs: bool = False) -> PreparedSparseSpeculativeVerification:
        del session
        self.output = None
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        return self

    def run(
        self,
        target_logits: torch.Tensor,
        drafts: torch.Tensor,
        draft_support_ids: torch.Tensor,
        draft_support_probs: torch.Tensor,
        draft_valid: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
    ) -> SpeculativeAcceptance:
        if not self._prepared:
            raise RuntimeError("sparse verification requires prepare() before execution")
        device = self.state.generation.device
        batch, width, vocab = self.batch, self.width, self.vocab
        if (
            target_logits.shape != (batch, width, vocab)
            or target_logits.dtype != self._logits_dtype
            or target_logits.device != device
            or not target_logits.is_contiguous()
        ):
            raise ValueError("target_logits must match prepared shape, dtype, device, and contiguity")
        _tensor(drafts, (batch, width - 1), torch.int64, device, "drafts")
        _tensor(draft_support_ids, (batch, width - 1, _DRAFT_K), torch.int64, device, "draft_support_ids")
        _tensor(draft_support_probs, (batch, width - 1, _DRAFT_K), torch.float32, device, "draft_support_probs")
        _tensor(draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if slots is None or generations is None or live_rows is None:
            raise ValueError("dynamic slots, generations, and live_rows are required")
        _tensor(slots, (batch,), torch.int32, device, "slots")
        _tensor(generations, (batch,), torch.int64, device, "generations")
        _tensor(live_rows, (1,), torch.int32, device, "live_rows")
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match prepared contract")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        out = SpeculativeAcceptance.allocate(batch, width, device) if self.output is None else self.output
        return self._execute(
            target_logits, drafts, draft_support_ids, draft_support_probs, draft_valid,
            slots=slots, generations=generations, live_rows=live_rows,
            token_limits=token_limits, out=out,
        )

    def _execute(
        self,
        target_logits: torch.Tensor,
        drafts: torch.Tensor,
        draft_support_ids: torch.Tensor,
        draft_support_probs: torch.Tensor,
        draft_valid: torch.Tensor,
        *,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        token_limits: torch.Tensor | None,
        out: SpeculativeAcceptance,
    ) -> SpeculativeAcceptance:
        state = self.state
        device = target_logits.device
        batch, width, vocab = self.batch, self.width, self.vocab

        blocks = triton.cdiv(vocab, _SCORE_BLOCK)
        block_count = max(16, triton.next_power_of_2(blocks))
        pool = max(_TARGET_K, triton.next_power_of_2(blocks * _BLOCK_K))
        has_3d = self.grammar_masks is not None
        gmask = self.grammar_masks if has_3d else state.grammar_mask
        gcount = self.grammar_mask_count if has_3d else slots
        g_row_stride = gmask.stride(0)
        g_col_stride = gmask.stride(1) if has_3d else 0
        g_rows = gmask.shape[1] if has_3d else 0
        limits_arg = slots if token_limits is None else token_limits
        finish_warps = 8 if pool > 4096 else 4

        block_candidates = torch.empty((batch * width, blocks, _BLOCK_K), dtype=torch.int64, device=device)
        block_max = torch.empty((batch * width, blocks), dtype=torch.float32, device=device)
        block_overflow = torch.empty((batch * width, blocks), dtype=torch.int32, device=device)
        block_unbounded = torch.zeros((batch,), dtype=torch.int32, device=device)
        selected = torch.empty((batch * width, _TARGET_K), dtype=torch.int64, device=device)
        target_support_ids = torch.empty((batch, width, _TARGET_K), dtype=torch.int64, device=device)
        target_support_probs = torch.empty((batch, width, _TARGET_K), dtype=torch.float32, device=device)
        target_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
        row_unbounded = torch.zeros((batch,), dtype=torch.int32, device=device)

        # Drafts tensor has width-1 == 0 when width == 1; provide a safe non-empty dummy pointer.
        if width == 1:
            safe_drafts = torch.zeros((batch, 1), dtype=torch.int64, device=device)
            safe_d_ids = torch.zeros((batch, 1, _DRAFT_K), dtype=torch.int64, device=device)
            safe_d_probs = torch.zeros((batch, 1, _DRAFT_K), dtype=torch.float32, device=device)
            safe_d_valid = torch.ones((batch, 1), dtype=torch.bool, device=device)
            safe_survival = torch.empty((batch, 1), dtype=torch.float32, device=device)
        else:
            safe_drafts = drafts
            safe_d_ids = draft_support_ids
            safe_d_probs = draft_support_probs
            safe_d_valid = draft_valid
            safe_survival = out.survival

        is_bf16 = self._logits_dtype == torch.bfloat16
        has_limits = token_limits is not None

        torch.library.wrap_triton(_target_sparse_blocks)[(batch * width, blocks)](
            target_logits, state.histogram, safe_drafts, slots, generations, live_rows,
            state.generation, state.status, state.top_k, state.parameters,
            gmask, state.grammar_enabled, limits_arg,
            block_candidates, block_max, block_overflow, block_unbounded,
            state.histogram.stride(0), g_row_stride, g_col_stride, safe_drafts.stride(0),
            state.capacity, batch, width,
            V=vocab, HAS_3D_GRAMMAR=has_3d, HAS_TOKEN_LIMITS=has_limits,
            IS_BF16_LOGITS=is_bf16, BLOCK=_SCORE_BLOCK, BLOCKS=blocks, K=_BLOCK_K,
            RUNNING_STATE=RUNNING, num_warps=4, enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_target_sparse_finish)[(batch * width,)](
            block_candidates, block_max, block_overflow, block_unbounded, selected, safe_drafts,
            slots, generations, live_rows, state.generation, state.status, state.top_k, state.parameters,
            state.grammar_enabled, gcount, limits_arg,
            target_support_ids, target_support_probs, target_valid, row_unbounded,
            safe_drafts.stride(0), state.capacity, batch, width, g_rows,
            V=vocab, HAS_3D_GRAMMAR=has_3d, HAS_TOKEN_LIMITS=has_limits,
            BLOCKS=blocks, BLOCK_COUNT=block_count, POOL=pool,
            K_BLOCK=_BLOCK_K, K_TARGET=_TARGET_K, RUNNING_STATE=RUNNING,
            num_warps=finish_warps, enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_verify_chain)[(batch,)](
            safe_d_ids, safe_d_probs, safe_drafts, safe_d_valid,
            target_support_ids, target_support_probs, target_support_probs, target_valid,
            slots, generations, live_rows, state.generation, state.status,
            state.seed.view(torch.int64), self.rng.generation, self.rng.target_offset,
            limits_arg, row_unbounded,
            out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts,
            out.valid, out.rng_increment, safe_survival,
            state.capacity, batch, width, self.draw_reservation,
            V=vocab, K_Q=_DRAFT_K, K_P=_TARGET_K, BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
            HAS_TOKEN_LIMITS=has_limits, IS_DENSE=False,
            RNG_DOMAIN=TARGET_RNG_DOMAIN, RUNNING_STATE=RUNNING,
            num_warps=4, enable_fp_fusion=False,
        )

        # Exact per-row dense fallback for top_k <= 0, top_k > 64, or tie overflow (early-exits when RowUnbounded[row] == 0).
        fb_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
        torch.library.wrap_triton(_dense_fallback_scores)[(batch * width, blocks)](
            target_logits, state.histogram, safe_drafts, slots, state.parameters,
            gmask, state.grammar_enabled, fb_buf, row_unbounded,
            state.histogram.stride(0), g_row_stride, g_col_stride, safe_drafts.stride(0),
            state.capacity, width,
            V=vocab, HAS_3D_GRAMMAR=has_3d, IS_BF16_LOGITS=is_bf16, BLOCK=_SCORE_BLOCK,
            num_warps=8, enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_dense_fallback_filter)[(batch * width,)](
            fb_buf, target_valid, slots, state.top_k, state.parameters, row_unbounded,
            state.capacity, width,
            V=vocab, BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
            num_warps=8, enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_verify_chain)[(batch,)](
            safe_d_ids, safe_d_probs, safe_drafts, safe_d_valid,
            safe_drafts, fb_buf, fb_buf, target_valid,
            slots, generations, live_rows, state.generation, state.status,
            state.seed.view(torch.int64), self.rng.generation, self.rng.target_offset,
            limits_arg, row_unbounded,
            out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts,
            out.valid, out.rng_increment, safe_survival,
            state.capacity, batch, width, self.draw_reservation,
            V=vocab, K_Q=_DRAFT_K, K_P=_TARGET_K, BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
            HAS_TOKEN_LIMITS=has_limits, IS_DENSE=True,
            RNG_DOMAIN=TARGET_RNG_DOMAIN, RUNNING_STATE=RUNNING,
            num_warps=4, enable_fp_fusion=False,
        )
        return out
