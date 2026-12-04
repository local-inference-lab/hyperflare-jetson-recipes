# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA correctness and graph-replay tests for Breeze components and Qwen3.8 Jetson modules."""

from __future__ import annotations

import importlib.util
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _has_breeze_cuda() -> bool:
    return RUN_CUDA and torch.cuda.is_available() and importlib.util.find_spec("breeze") is not None


pytestmark = pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")


def test_breeze_linear_mlp_norm_varlen_and_short_conv():
    from hyperflare_jetson_recipes.components.breeze_ops import (
        BreezeLinear,
        BreezeMLP,
        BreezeRMSNorm,
        BreezeShortConv,
        BreezeVarlenAttention,
        MLPWeights,
        nvfp4_draft_head,
    )
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession

    device = torch.device("cuda", 0)
    torch.manual_seed(1)
    with BreezeSession(device, autotune_effort="off", default_max_rows=64) as session:
        # 1. BF16 Linear + bias
        x = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
        w = torch.randn((128, 256), dtype=torch.bfloat16, device=device)
        b = torch.randn((128,), dtype=torch.bfloat16, device=device)
        lin = BreezeLinear(x, w, torch.empty((16, 128), dtype=torch.bfloat16, device=device), session=session, bias=b).functional(session=session)

        # 2. NVFP4 draft head quantization + projection
        vocab_w = torch.randn((256, 256), dtype=torch.bfloat16, device=device) * 0.1
        nv_w = nvfp4_draft_head(vocab_w, max_rows=32)
        lin_nv = BreezeLinear(x, nv_w, torch.empty((16, 256), dtype=torch.bfloat16, device=device), session=session).functional(session=session)

        # 3. Plain RMSNorm + Gated RMSNorm
        nw = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
        norm = BreezeRMSNorm(x, nw, torch.empty_like(x), eps=1e-6, session=session, zero_centered=True).functional(session=session)

        res4 = torch.randn((8, 1024), dtype=torch.bfloat16, device=device)
        blk = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
        inj = torch.randn((8, 4), dtype=torch.bfloat16, device=device)
        gnw = torch.randn((1024,), dtype=torch.bfloat16, device=device) * 0.1
        gnorm = BreezeRMSNorm(res4, gnw, torch.empty_like(res4), eps=1e-6, session=session, zero_centered=True, group=256, form_name="gated", rows=32).functional(session=session)

        # 4. SwiGLU MLP
        gu = torch.randn((512, 256), dtype=torch.bfloat16, device=device) * 0.05
        dn = torch.randn((256, 256), dtype=torch.bfloat16, device=device) * 0.05
        mlp = BreezeMLP(
            x, MLPWeights(gu, dn),
            torch.empty((16, 512), dtype=torch.bfloat16, device=device),
            torch.empty((16, 256), dtype=torch.bfloat16, device=device),
            torch.empty_like(x),
            session=session,
        ).functional(session=session)

        # 5. Varlen attention (head_dim=72 -> padded 80)
        q = torch.randn((12, 4, 72), dtype=torch.bfloat16, device=device)
        k = torch.randn((12, 4, 72), dtype=torch.bfloat16, device=device)
        v = torch.randn((12, 4, 72), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, 5, 12], dtype=torch.int32, device=device)
        vattn = BreezeVarlenAttention(q, k, v, cu, torch.empty_like(q), session=session, sequences=2).functional(session=session)

        # 6. ShortConv with padding & null_slot=0 zero-output guarantee
        cw = torch.randn((128, 4), dtype=torch.bfloat16, device=device) * 0.1
        cstate = torch.zeros((4, 128, 3), dtype=torch.bfloat16, device=device)
        conv = BreezeShortConv(cw, state_shape=tuple(cstate.shape), rows=6, session=session, null_slot=0).functional(session=session)

        session.tune()

        # Verify Linear
        ref_lin = F.linear(x.float(), w.float(), b.float()).to(torch.bfloat16)
        torch.testing.assert_close(lin(x), ref_lin, atol=2e-1, rtol=2e-2)

        # Verify NVFP4 draft head stays closely correlated with BF16 head
        ref_nv = F.linear(x.float(), vocab_w.float())
        cos = F.cosine_similarity(lin_nv(x).float().flatten(), ref_nv.flatten(), dim=0)
        assert float(cos) > 0.985, f"NVFP4 draft head cosine similarity too low: {float(cos)}"

        # Verify plain RMSNorm
        xf = x.float()
        ref_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + nw.float())).to(torch.bfloat16)
        torch.testing.assert_close(norm(x), ref_norm, atol=2e-2, rtol=2e-2)

        # Verify gated RMSNorm (combine + grouped norm)
        comb, normed = gnorm(blk, res4, scale_logits=inj)
        scale = 2.0 * torch.sigmoid(inj.float() * 0.25)
        ref_comb = (res4.view(8, 4, 256).float() + blk.float().unsqueeze(1) * scale.unsqueeze(-1)).to(torch.bfloat16).flatten(1)
        torch.testing.assert_close(comb, ref_comb, atol=5e-2, rtol=2e-2)
        assert normed.shape == res4.shape

        # Verify SwiGLU MLP
        gate_up = F.linear(x.float(), gu.float())
        g_part, u_part = gate_up.chunk(2, dim=-1)
        ref_mlp = F.linear((F.silu(g_part) * u_part).to(torch.bfloat16).float(), dn.float()).to(torch.bfloat16)
        torch.testing.assert_close(mlp(x), ref_mlp, atol=5e-2, rtol=2e-2)

        # Verify Varlen Attention against per-sequence SDPA
        actual_v = vattn(q, k, v, cu)
        for s0, s1 in ((0, 5), (5, 12)):
            ref_s = F.scaled_dot_product_attention(
                q[s0:s1].transpose(0, 1).unsqueeze(0),
                k[s0:s1].transpose(0, 1).unsqueeze(0),
                v[s0:s1].transpose(0, 1).unsqueeze(0),
                scale=72 ** -0.5,
            )[0].transpose(0, 1)
            torch.testing.assert_close(actual_v[s0:s1], ref_s, atol=3e-2, rtol=2e-2)

        # Verify ShortConv zeroing on inactive tail rows (tokens 3..5) and null_slot=0
        cx = torch.randn((6, 128), dtype=torch.bfloat16, device=device)
        c_cu = torch.tensor([0, 3, 3], dtype=torch.int32, device=device)
        c_slots = torch.tensor([1, 0], dtype=torch.int64, device=device)
        c_has = torch.tensor([False, False], dtype=torch.bool, device=device)
        cout = conv(cx, cstate, cu_seqlens=c_cu, slots=c_slots, has_state=c_has)
        assert torch.all(cout[3:] == 0), "inactive ShortConv padding rows must be zero"
        assert torch.all(cstate[0] == 0), "null slot 0 must remain untouched"
        session.close()


def test_breeze_hyperconnection_in_place_mix_and_combine():
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
        prepare_breeze_mix,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(2)
    mod = torch.nn.Module()
    mod.hc_count = 4
    mod.hidden_size = 2560
    mod.hc_norm = SimpleNamespace(eps=1e-6, weight=torch.nn.Parameter(torch.randn(10240, dtype=torch.bfloat16, device=device) * 0.1, requires_grad=False))
    down = torch.randn((320, 10240), dtype=torch.bfloat16, device=device) * 0.02
    up = torch.randn((10240, 320), dtype=torch.bfloat16, device=device) * 0.02
    inj = torch.randn((4, 10240), dtype=torch.bfloat16, device=device) * 0.02
    mod.input_mix_weight_down = SimpleNamespace(weight=torch.nn.Parameter(down.clone(), requires_grad=False))
    mod.input_mix_weight_up = SimpleNamespace(weight=torch.nn.Parameter(up.clone(), requires_grad=False))
    mod.block_inject_weight = SimpleNamespace(weight=torch.nn.Parameter(inj.clone(), requires_grad=False))

    prepare_breeze_mix(mod, max_rows=32)

    with BreezeSession(device, autotune_effort="off", default_max_rows=32) as session:
        scratch = HyperconnectionScratch.allocate(8, device)
        hc = PreparedHyperconnection(mod, scratch, session=session, name="hc").functional(session=session)
        session.tune()

        residual = torch.randn((8, 10240), dtype=torch.bfloat16, device=device) * 0.2
        mixed, inject_out = hc.mix_runtime(residual)

        # Reference math
        r4 = residual.view(8, 4, 2560).float()
        w4 = (1.0 + mod.hc_norm.weight.float()).view(1, 4, 2560)
        normed = (r4 * torch.rsqrt(r4.pow(2).mean(-1, keepdim=True) + 1e-6) * w4).to(torch.bfloat16).flatten(1)
        bottleneck = (F.silu(F.linear(normed.float(), down.float())) * (320 ** -0.5)).to(torch.bfloat16)
        gate = torch.sigmoid(F.linear(bottleneck.float(), up.float())).view(8, 4, 2560)
        ref_mixed = (normed.view(8, 4, 2560).float() * gate).mean(dim=1).to(torch.bfloat16)
        ref_inj = F.linear(normed.float(), inj.float()).to(torch.bfloat16)

        torch.testing.assert_close(mixed, ref_mixed, atol=5e-2, rtol=3e-2)
        torch.testing.assert_close(inject_out, ref_inj, atol=5e-2, rtol=3e-2)
        session.close()


def test_breeze_gdn_width1_to_width4_transition_and_padding():
    """Verify Breeze width-1 decode and multi-token recovery/commit match closely and zero padding."""
    from hyperflare_jetson_recipes.components.breeze_gdn import (
        BreezeGDN,
        DeltaMetadata,
        GDNLayerRecords,
        GDNScratch,
        GDNState,
        PreparedGDNCommit,
    )
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession

    device = torch.device("cuda", 0)
    torch.manual_seed(3)
    mod = torch.nn.Module()
    mod.hidden_size = 2560
    mod.num_k_heads = 16
    mod.num_v_heads = 48
    mod.head_k_dim = 128
    mod.head_v_dim = 128
    mod.conv_dim = 10240
    mod.conv_kernel_size = 4
    mod.activation = "silu"
    mod.conv1d = SimpleNamespace(weight=torch.randn((10240, 1, 4), dtype=torch.bfloat16, device=device) * 0.1, bias=None)
    mod.A_log = torch.randn((48,), dtype=torch.float32, device=device) * 0.2
    mod.dt_bias = torch.randn((48,), dtype=torch.bfloat16, device=device) * 0.1
    mod.norm = SimpleNamespace(
        weight=torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.1 + 1.0,
        variance_epsilon=1e-6,
        activation="silu",
    )

    proj = {
        "in_proj_qkvz": torch.randn((16384, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "in_proj_ba": torch.randn((96, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "out_proj": torch.randn((2560, 6144), dtype=torch.bfloat16, device=device) * 0.02,
    }

    # Build two identical states: path A runs 4x width-1 Breeze decode, path B runs 1x width-4 verification + commit
    state_a = GDNState.allocate(4, device, speculative_tokens=5)
    state_b = GDNState(state_a.convolution.clone(), state_a.recurrent.clone())

    meta_w1 = DeltaMetadata.allocate(2, device, verification_columns=6)
    meta_w4 = DeltaMetadata.allocate(2, device, verification_columns=4)
    recs = GDNLayerRecords.allocate((0,), 2, device, key_heads=16, value_heads=48, width=4)

    with BreezeSession(device, autotune_effort="off", default_max_rows=16) as session:
        scratch_w1 = GDNScratch.allocate(2, device)
        scratch_w4 = GDNScratch.allocate(8, device)
        src_w1 = torch.zeros((2, 2560), dtype=torch.bfloat16, device=device)
        src_w4 = torch.zeros((8, 2560), dtype=torch.bfloat16, device=device)

        gdn_w1 = BreezeGDN(
            mod, proj, src_w1, scratch_w1, state_a, meta_w1, mode="decode", session=session, in_place=True,
        ).functional(session=session, dynamic_metadata=True)
        gdn_w4 = BreezeGDN(
            mod, proj, src_w4, scratch_w4, state_b, meta_w4, mode="decode", session=session, records=recs[0],
        ).functional(session=session, dynamic_metadata=True)

        backing = state_b.recurrent.view(4, -1).view(torch.uint8)
        counts = torch.zeros((2,), dtype=torch.int32, device=device)
        commit = PreparedGDNCommit(backing, {0: state_b.recurrent}, recs, meta_w4, counts, key_heads=16, value_heads=48).functional(dynamic_metadata=True)
        session.tune()

        # Sequence of 4 tokens for slot 1 (row 0), row 1 inactive (padding)
        seq_tokens = torch.randn((4, 2560), dtype=torch.bfloat16, device=device) * 0.2

        # Path A: 4 sequential width-1 steps
        outs_a = []
        for step in range(4):
            m = DeltaMetadata.allocate(2, device, verification_columns=6)
            m.query_start_loc.copy_(torch.tensor([0, 1, 1], dtype=torch.int32, device=device))
            m.convolution_slots.copy_(torch.tensor([1, 0], dtype=torch.int64, device=device))
            m.state_indices[0, 0] = 1
            m.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
            m.num_seqs.fill_(1)
            m.num_tokens.fill_(1)
            x_step = torch.zeros((2, 2560), dtype=torch.bfloat16, device=device)
            x_step[0] = seq_tokens[step]
            out_step = gdn_w1(x_step, metadata=m)
            # Inactive row 1 output must be zero!
            assert torch.all(out_step[1] == 0), f"width-1 padding row non-zero at step {step}"
            outs_a.append(out_step[0].clone())
        outs_a = torch.stack(outs_a, dim=0)

        # Path B: single width-4 verification + commit(4)
        m4 = DeltaMetadata.allocate(2, device, verification_columns=4)
        m4.query_start_loc.copy_(torch.tensor([0, 4, 4], dtype=torch.int32, device=device))
        m4.convolution_slots.copy_(torch.tensor([1, 0], dtype=torch.int64, device=device))
        m4.state_indices[0, 0] = 1
        m4.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
        m4.num_seqs.fill_(1)
        m4.num_tokens.fill_(4)
        x4 = torch.zeros((8, 2560), dtype=torch.bfloat16, device=device)
        x4[:4] = seq_tokens
        out_b = gdn_w4(x4, records=recs[0], metadata=m4)
        assert torch.all(out_b[4:] == 0), "width-4 padding rows must be zero"
        commit(torch.tensor([4, 0], dtype=torch.int32, device=device), records=recs, metadata=m4)

        torch.testing.assert_close(out_b[:4], outs_a, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(state_b.recurrent[1], state_a.recurrent[1], atol=2e-3, rtol=2e-3)
        assert torch.all(state_a.recurrent[0] == 0) and torch.all(state_b.recurrent[0] == 0)
        session.close()


def test_breeze_ple_cuda_graph_capture_and_replay():
    from hyperflare_jetson_recipes.components.breeze_ple import BreezePLELookup
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.qwen38.ple import PLEMetadata
    from ignition.components.readiness import ReadinessTimings

    device = torch.device("cuda", 0)
    torch.manual_seed(4)
    tokens, heads, head_dim = 8, 16, 160
    vocab_size = 248320

    ready = torch.cuda.Event(external=True)
    ready.record(torch.cuda.current_stream(device))
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    mailbox_dev = torch.zeros((tokens * heads + 1,), dtype=torch.int64, device=device)
    table = SimpleNamespace(
        vocab_size=vocab_size,
        pad_token_id=248044,
        max_order=3,
        heads_per_order=8,
        head_count=heads,
        embedding_dim=heads * head_dim,
        multipliers=torch.tensor([131, 257, 521], dtype=torch.int64),
        prime_sizes=torch.full((heads,), 10007, dtype=torch.int64),
        table_offsets=torch.arange(heads, dtype=torch.int64) * 10007,
        scale=torch.tensor([0.5], dtype=torch.float32, device=device),
        global_scale=0.5,
        weights=torch.randint(0, 256, (tokens * heads, head_dim // 2), dtype=torch.uint8, device=device),
        scales=torch.ones((tokens * heads, head_dim // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).view(torch.uint8),
        hashes=torch.full((tokens, heads), -1, dtype=torch.int64, device=device),
        mailbox=SimpleNamespace(device_view=mailbox_dev),
        sequence=torch.tensor([7], dtype=torch.int64, device=device),
        ready=ready,
        timings=ReadinessTimings.allocate(frame, 1),
    )

    meta = PLEMetadata.allocate(tokens, 2, device)
    meta.token_ids[:4].copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int64, device=device))
    meta.query_start_loc.copy_(torch.tensor([0, 4, 4], dtype=torch.int32, device=device))
    meta.num_seqs.fill_(1)
    meta.num_tokens.fill_(4)

    with BreezeSession(device, autotune_effort="off", default_max_rows=16) as session:
        out_ex = torch.zeros((tokens, heads * head_dim), dtype=torch.bfloat16, device=device)
        lookup = BreezePLELookup(table, meta, out_ex, session=session).functional(session=session)
        session.tune()

        src = torch.zeros((tokens, 10240), dtype=torch.bfloat16, device=device)
        # Warmup then capture in CUDA graph
        lookup.publish(meta)
        ref_out = lookup(src, meta)
        torch.cuda.synchronize(device)

        captured_out = torch.empty_like(ref_out)
        prefetch_dev = torch.zeros((tokens * heads + 2,), dtype=torch.int64, device=device)
        live_rows = torch.tensor([4 * heads], dtype=torch.int64, device=device)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        # Warm up advisory lookahead op before capture
        lookup.publish_lookahead(meta.token_ids, meta.query_start_loc, meta.committed_history, live_rows, prefetch_dev)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(stream):
            with session.capture():
                with torch.cuda.graph(graph, stream=stream):
                    lookup.publish_lookahead(
                        meta.token_ids, meta.query_start_loc, meta.committed_history, live_rows, prefetch_dev,
                    )
                    lookup.publish(meta)
                    captured_out.copy_(lookup(src, meta))
        stream.synchronize()
        prefetch_dev.zero_()
        mailbox_dev.zero_()
        captured_out.zero_()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        assert int(prefetch_dev[-2].item()) == 4 * heads, "advisory prefetch live_rows must be published"
        assert int(prefetch_dev[-1].item()) == 7, "advisory prefetch sequence flag must be published"
        assert int(mailbox_dev[-1].item()) == 7, "mailbox sequence flag must be published"
        assert torch.all(table.hashes[:4] >= 0), "active PLE hashes must be populated"
        assert torch.equal(captured_out, ref_out)
        graph.reset()
        session.close()


def test_prepare_breeze_qsa_routing_holes():
    from hyperflare_jetson_recipes.recipes.qwen38.attention import QSAMetadata, prepare_breeze_qsa_routing

    device = torch.device("cuda", 0)
    # Multi-batch verification with a hole (row 0 has 2 active of 4, row 1 has 3 active of 4)
    meta = QSAMetadata.allocate(tokens=8, batch=2, context=128, device=device)
    meta.request_ids.copy_(torch.tensor([0, 0, -1, -1, 1, 1, 1, -1], dtype=torch.int64, device=device))
    meta.sequence_lengths.copy_(torch.tensor([10, 20], dtype=torch.int32, device=device))
    meta.raw_state_slot_ids.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    meta.slot_mapping.copy_(torch.tensor([100, 101, -1, -1, 200, 201, 202, -1], dtype=torch.int64, device=device))

    r = prepare_breeze_qsa_routing(meta, batch=2, tokens=8, fixed_stride=True)
    assert r.cu_seqlens.tolist() == [0, 2, 5]
    assert r.seq_lens.tolist() == [10, 20]
    assert r.raw_slots.tolist() == [1, 2]
    assert r.slots_in[:5].tolist() == [100, 101, 200, 201, 202]
    assert r.gather_idx is not None and r.dest is not None
    # Round-trip gather -> scatter reproduces active slots
    src = torch.arange(8, device=device)
    gathered = src.index_select(0, r.gather_idx)
    scattered = torch.where(r.active, gathered.index_select(0, r.dest), -1)
    assert scattered.tolist() == [0, 1, -1, -1, 4, 5, 6, -1]


def test_breeze_routed_experts_shared_add_and_multi_instance_reuse():
    """Cover BreezeRoutedExperts (moe.sizes(e)) + multi-instance BreezeMLP / BreezeVarlenAttention reuse."""
    from hyperflare_jetson_recipes.components.breeze_ops import (
        BreezeMLP,
        BreezeRoutedExperts,
        BreezeVarlenAttention,
        MLPWeights,
        prepare_breeze_nvfp4_experts,
    )
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession

    device = torch.device("cuda", 0)
    torch.manual_seed(5)
    num_experts, hidden, inter, top_k, tokens = 16, 256, 128, 2, 8

    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    s13 = torch.ones((num_experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device)
    s2 = torch.ones((num_experts, hidden, inter // 16), dtype=torch.float8_e4m3fn, device=device)
    gs13 = torch.full((num_experts, 2), 0.01, dtype=torch.float32, device=device)
    gs2 = torch.full((num_experts,), 0.01, dtype=torch.float32, device=device)

    experts_w = prepare_breeze_nvfp4_experts(
        w13=w13, s13=s13, w2=w2, s2=s2,
        global_scale_w13=gs13, global_scale_w2=gs2,
        top_k=top_k, max_rows=32, renormalize=True, shared_add=True,
    )
    assert experts_w.has_csf_blocks is False

    with BreezeSession(device, autotune_effort="off", default_max_rows=32) as session:
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
        moe_op = BreezeRoutedExperts(x, experts_w, torch.empty_like(x), session=session, name="moe").functional(session=session)

        # Two BreezeMLP instances sharing the same SwiGLU cache key (tests get_or_prepare_rows reuse)
        gu1 = torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
        dn1 = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05
        mlp1 = BreezeMLP(
            x, MLPWeights(gu1, dn1),
            torch.empty((tokens, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((tokens, inter), dtype=torch.bfloat16, device=device),
            torch.empty_like(x), session=session, name="mlp1",
        ).functional(session=session)
        mlp2 = BreezeMLP(
            x, MLPWeights(gu1, dn1),
            torch.empty((tokens, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((tokens, inter), dtype=torch.bfloat16, device=device),
            torch.empty_like(x), session=session, name="mlp2",
        ).functional(session=session)

        # Two BreezeVarlenAttention instances reusing the same cache key
        q = torch.randn((8, 4, 72), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, 8], dtype=torch.int32, device=device)
        va1 = BreezeVarlenAttention(q, q, q, cu, torch.empty_like(q), session=session, name="va1").functional(session=session)
        va2 = BreezeVarlenAttention(q[:4], q[:4], q[:4], torch.tensor([0, 4], dtype=torch.int32, device=device),
                                    torch.empty_like(q[:4]), session=session, name="va2").functional(session=session)

        session.tune()

        logits = torch.randn((tokens, num_experts), dtype=torch.bfloat16, device=device)
        shared_rows = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
        shared_gate = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device)
        out_with_shared = moe_op(x, router_logits=logits, shared_rows=shared_rows, shared_gate=shared_gate)
        out_zero_shared = moe_op(x, router_logits=logits, shared_rows=torch.zeros_like(shared_rows), shared_gate=shared_gate)
        expected_delta = (shared_rows.float() * torch.sigmoid(shared_gate.float())).to(torch.bfloat16)
        torch.testing.assert_close(out_with_shared - out_zero_shared, expected_delta, atol=3e-2, rtol=2e-2)
        assert torch.allclose(mlp1(x), mlp2(x))
        assert va1(q, q, q, cu).shape == q.shape
        assert va2(q[:4], q[:4], q[:4], torch.tensor([0, 4], dtype=torch.int32, device=device)).shape == q[:4].shape
        session.close()


def test_breeze_qsa_end_to_end_cache_only_reuse_and_rebind():
    """Cover PreparedQSA full + cache_only (MTP absorption) + multi-layer reuse + holes + page rebind."""
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.qwen38.attention import (
        PreparedQSA,
        QSAMetadata,
        QSAScratch,
        QSAState,
        RotaryTables,
        prepare_breeze_qsa_routing,
    )

    device = torch.device("cuda", 0)
    torch.manual_seed(6)
    cfg = SimpleNamespace(
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_theta": 10000000},
    )
    rotary = RotaryTables.allocate(cfg, 256, device)
    mod = SimpleNamespace(
        config=cfg,
        q_norm=torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16),
        k_norm=torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros((128,), dtype=torch.bfloat16, device=device)),
            k_layernorm=SimpleNamespace(weight=torch.zeros((128,), dtype=torch.bfloat16, device=device)),
        ),
    )
    full_weights = {
        "qkv_proj": torch.randn((24 * 512 + 2 * 2 * 256, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "o_proj": torch.randn((2560, 24 * 256), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.index_qk_proj": torch.randn((640, 2560), dtype=torch.bfloat16, device=device) * 0.02,
    }
    cache_only_weights = {k: full_weights[k] for k in ("qkv_proj", "indexer.index_qk_proj")}

    state_a = QSAState.allocate(pages=4, slots=4, device=device, draft_tokens=5)
    state_b = QSAState.allocate(pages=4, slots=4, device=device, draft_tokens=5)
    meta_init = QSAMetadata.allocate(tokens=8, batch=2, context=256, device=device)
    scratch = QSAScratch.allocate(8, device)
    src = torch.zeros((8, 2560), dtype=torch.bfloat16, device=device)

    with BreezeSession(device, autotune_effort="off", default_max_rows=16) as session:
        # Two full QSA layers sharing the same selector/attention cache keys (tests get_or_prepare_rows reuse)
        qsa0 = PreparedQSA(mod, full_weights, src, scratch, state_a, meta_init, rotary, session=session, name="q0", fixed_stride=True).functional(session=session)
        qsa1 = PreparedQSA(mod, full_weights, src, scratch, state_b, meta_init, rotary, session=session, name="q1", fixed_stride=True).functional(session=session)
        # Cache-only MTP absorption QSA must reject extra o_proj and succeed with the 2 required keys
        with pytest.raises(ValueError, match="QSA requires"):
            PreparedQSA(mod, full_weights, src, scratch, state_b, meta_init, rotary, session=session, name="bad", cache_only=True)
        qsa_co = PreparedQSA(mod, cache_only_weights, src, scratch, state_b, meta_init, rotary, session=session, name="co", cache_only=True).functional(session=session)
        session.tune()

        # Rebind page pools preserving raw ring
        resized = state_a.resize_pages_for_preparation(4)
        qsa0.rebind_pages_for_preparation(resized)

        # Run batch=2 verification with holes (row 0 has 2 active, row 1 has 1 active)
        m = QSAMetadata.allocate(tokens=8, batch=2, context=256, device=device)
        m.main_block_table[0, 0] = 0
        m.main_block_table[1, 0] = 1
        m.raw_state_slot_ids.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        m.request_ids.copy_(torch.tensor([0, 0, -1, -1, 1, -1, -1, -1], dtype=torch.int64, device=device))
        m.query_positions.copy_(torch.tensor([0, 1, -1, -1, 0, -1, -1, -1], dtype=torch.int64, device=device))
        m.rope_positions.zero_()
        m.rope_positions[1] = 1
        m.sequence_lengths.copy_(torch.tensor([2, 1], dtype=torch.int32, device=device))
        m.slot_mapping.copy_(torch.tensor([0, 1, -1, -1, 64, -1, -1, -1], dtype=torch.int64, device=device))

        x = torch.randn((8, 2560), dtype=torch.bfloat16, device=device) * 0.1
        routing = prepare_breeze_qsa_routing(m, batch=2, tokens=8, fixed_stride=True)
        out0 = qsa0(x, m, routing=routing)
        out1 = qsa1(x, m, routing=routing)
        assert out0.shape == (8, 2560) and torch.isfinite(out0).all()
        assert torch.all(out0[[2, 3, 5, 6, 7]] == 0), "inactive QSA hole rows must be zero"
        torch.testing.assert_close(out0, out1, atol=1e-3, rtol=1e-3)
        assert qsa_co(x, m, routing=routing) is None
        session.close()


def test_breeze_state_transfers_raw_ring_snapshot_restore_and_reset():
    """Verify Breeze QSA rolling-ring exact snapshot, restore, and reset in state.py."""
    from hyperflare_jetson_recipes.recipes.qwen38.attention import QSAState
    from hyperflare_jetson_recipes.recipes.qwen38.state import (
        COPY,
        QSA_LAYERS,
        RESET,
        HybridStatePool,
        PreparedCheckpointCaches,
        PreparedStateTransfers,
        StateTransferMetadata,
    )

    device = torch.device("cuda", 0)
    pool = HybridStatePool.allocate(4, device, speculative_tokens=5)
    qsa_states = tuple(QSAState.allocate(pages=4, slots=4, device=device, draft_tokens=5) for _ in QSA_LAYERS)
    tables = torch.full((2, 4), -1, dtype=torch.int32, device=device)
    tables[0, 0] = 0
    state_rows = torch.zeros((2, 8), dtype=torch.int64, device=device)
    meta = StateTransferMetadata.allocate(2, device)
    exact = PreparedCheckpointCaches(pool, meta, qsa_states, tables, state_rows=state_rows)
    xfer = PreparedStateTransfers(pool, meta, qsa_states=qsa_states, exact=exact)
    xfer.prepare()

    # Seed live slot 1 (raw slot 1 = request 0 + 1) at endpoint=2 (2 tail entries in ring of 9)
    pool.consumed_tokens[1] = 2
    qsa_states[0].raw_k_ring[1, :2].fill_(3.5)
    qsa_states[0].raw_k_ring[1, 2:].fill_(9.0)  # stale beyond tail -> must NOT be snapshotted
    qsa_states[0].raw_rope_positions[1, :2] = 7
    qsa_states[0].raw_rope_positions[1, 2:] = 99

    # Snapshot slot 1 -> slot 2
    meta.request_slots[0] = 0
    meta.source_slots[0] = 1
    meta.destination_slots[0] = 2
    meta.operation[0] = COPY
    meta.qsa_slots[0] = -1  # snapshot
    meta.expected_consumed[0] = 2
    meta.num_ops.fill_(1)
    xfer()
    assert int(meta.errors[0].item()) == 0

    # Reset live slot 1 + raw ring
    meta.source_slots[0] = -1
    meta.destination_slots[0] = 1
    meta.operation[0] = RESET
    meta.qsa_slots[0] = 1
    meta.expected_consumed[0] = 0
    xfer()
    assert int(meta.errors[0].item()) == 0
    assert torch.all(qsa_states[0].raw_k_ring[1] == 0)
    assert torch.all(qsa_states[0].raw_rope_positions[1] == 0)

    # Restore slot 2 -> slot 1
    meta.source_slots[0] = 2
    meta.destination_slots[0] = 1
    meta.operation[0] = COPY
    meta.qsa_slots[0] = 1  # restore
    meta.expected_consumed[0] = 2
    xfer()
    assert int(meta.errors[0].item()) == 0
    assert torch.all(qsa_states[0].raw_k_ring[1, :2] == 3.5)
    assert torch.all(qsa_states[0].raw_k_ring[1, 2:] == 0)
    assert torch.all(qsa_states[0].raw_rope_positions[1, :2] == 7)
    assert torch.all(qsa_states[0].raw_rope_positions[1, 2:] == 0)
