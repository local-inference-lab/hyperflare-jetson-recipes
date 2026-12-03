#!/usr/bin/env python3
"""Unit tests for SM87 Inkling-2-Mini CUDA kernels (csrc/inkling2_sm87_ops.cu)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    _inkling2_ext,
    op_attn_decode_fp8,
    op_attn_prefill_fp8,
    op_cross_pass_prepare,
    op_gate_mix_rmsnorm,
    op_norm_cat_cross_pass,
    op_qkv_prep_write_fp8,
    op_sconv_dynamic,
    op_sconv_static,
    op_sigmoid_gate_bf16,
    op_softcap_fp32,
    residual_mix,
    rmsnorm_bf16,
    topk8_router,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear, q4_0_embedding
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y


def test_q4_0_quantize_and_linear(device: torch.device) -> None:
    torch.manual_seed(11)
    N, K = 512, 2304
    w = (torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.05).contiguous()

    # Exact quatrain/q4_0.py reference
    wf = w.float().view(N, K // 32, 32)
    d_h = (wf.abs().amax(dim=-1) / 7.0).to(torch.float16)
    d = d_h.float().unsqueeze(-1)
    q = torch.where(d == 0, torch.zeros_like(wf), torch.round(wf / d.clamp_min(1e-30)).clamp(-8.0, 7.0))
    w_hat = (q * d).view(N, K).to(torch.bfloat16)

    nb32 = N * (K // 32)
    qs = torch.empty((nb32 * 4,), dtype=torch.int32, device=device)
    scales = torch.empty((nb32,), dtype=torch.float16, device=device)
    _inkling2_ext().quantize_bf16_to_q4_0(w, qs, scales)

    ids = torch.tensor([0, 7, 13, 255, 511], dtype=torch.int32, device=device)
    emb = q4_0_embedding(qs, scales, ids, vocab_size=N, hidden_size=K)
    emb_diff = (emb.float() - w_hat[ids.long()].float()).abs().max().item()
    assert emb_diff == 0.0, f"q4_0_embedding max diff {emb_diff}"

    ws = PTQ1Workspace(device, max_tokens=64, max_k=K, max_dequant_elems=256 * K)
    lin = Q4Linear(qs, scales, N, K, workspace=ws)
    for M in (1, 4, 16, 64):
        x = (torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        y = lin(x)
        y_ref = F.linear(x, w_hat)
        c = _cos(y, y_ref)
        assert c > 0.999, f"Q4Linear M={M} cos={c}"
    print(f"[PASS] q4_0 quantize + embedding (max_diff={emb_diff:.6f}) + Q4Linear (M=1,4,16,64)")


def test_residual_mix(device: torch.device) -> None:
    torch.manual_seed(22)
    M, H = 37, 2304
    eps = 1e-6
    for n_src in (1, 2, 5, 9):
        for n_streams in (1, 3):
            for use_add in (False, True):
                for use_norm in (False, True):
                    srcs = [torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.4 for _ in range(n_src)]
                    addend = (torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.3) if use_add else None
                    q_raw = torch.randn(n_streams, H, device=device, dtype=torch.float32) * 0.5
                    q_scaled = (q_raw * (H ** -0.5)).contiguous()
                    norms = (
                        [(torch.randn(H, device=device, dtype=torch.float32) * 0.2 + 1.0).contiguous() for _ in range(n_streams)]
                        if use_norm
                        else None
                    )

                    outs = residual_mix(srcs, q_scaled, norms=norms, addend=addend, eps=eps)
                    assert len(outs) == n_streams

                    # Exact Inkling2LoopBlockAttentionResidual reference (attn_res_normalize_values=True!)
                    all_s = [s.float() for s in srcs]
                    if addend is not None:
                        all_s[-1] = all_s[-1] + addend.float()
                    stack = _ref_rmsnorm(torch.stack(all_s, dim=0), None, eps)  # [S, M, H]
                    logits = torch.einsum("smh,nh->nms", stack, q_scaled)       # [N_streams, M, S]
                    probs = torch.softmax(logits, dim=-1)
                    ref = torch.einsum("nms,smh->nmh", probs, stack)            # [N_streams, M, H]
                    for st in range(n_streams):
                        r = ref[st]
                        if use_norm:
                            r = _ref_rmsnorm(r, norms[st], eps).to(torch.bfloat16)
                        diff = (outs[st].float() - r.float()).abs().max().item()
                        c = _cos(outs[st], r)
                        tol = 0.05 if use_norm else 1e-4
                        assert c > 0.9999 and diff < tol, (
                            f"residual_mix S={n_src} st={n_streams} add={use_add} norm={use_norm}: cos={c}, diff={diff}"
                        )
    print("[PASS] residual_mix (S=1,2,5,9 x streams=1,3 x add x norm)")


def test_cross_pass_and_gate(device: torch.device) -> None:
    torch.manual_seed(33)
    M, H, R = 29, 2304, 64
    eps = 1e-6
    s0 = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.5
    s1 = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.5
    q_t = (torch.randn(H, 48, device=device, dtype=torch.float32) * (H ** -0.5)).contiguous()

    n0 = torch.empty_like(s0)
    n1 = torch.empty_like(s1)
    diff_buf = torch.empty((M, H), dtype=torch.float32, device=device)
    op_cross_pass_prepare(s0, s1, n0, n1, diff_buf, eps)
    probs = torch.sigmoid(diff_buf @ q_t)

    n0_ref = _ref_rmsnorm(s0, None, eps)
    n1_ref = _ref_rmsnorm(s1, None, eps)
    probs_ref = torch.sigmoid((n1_ref - n0_ref) @ q_t)
    assert (n0.float() - n0_ref.to(torch.bfloat16).float()).abs().max().item() < 0.02
    assert (probs - probs_ref).abs().max().item() < 1e-4

    hidden_fp32 = torch.randn(M, H, device=device, dtype=torch.float32) * 0.5
    slot = 17
    out_cat = torch.empty((M, 2 * H), dtype=torch.bfloat16, device=device)
    op_norm_cat_cross_pass(hidden_fp32, n0, n1, probs, out_cat, slot, 48, eps)

    w1 = probs[:, slot : slot + 1]
    msg_ref = (1.0 - w1) * n0.float() + w1 * n1.float()
    cat_ref = torch.cat([_ref_rmsnorm(hidden_fp32, None, eps), _ref_rmsnorm(msg_ref, None, eps)], dim=-1).to(torch.bfloat16)
    assert (out_cat.float() - cat_ref.float()).abs().max().item() < 0.02

    down_w = (torch.randn(R, 2 * H, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    fg_w = (torch.randn(2 * H, R, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    fg = F.linear(F.linear(out_cat, down_w), fg_w)
    norm_w = (torch.randn(H, device=device, dtype=torch.float32) * 0.2 + 1.0).contiguous()
    y = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    op_gate_mix_rmsnorm(hidden_fp32, n0, n1, probs, fg, norm_w, y, slot, 48, eps)

    f_gate = torch.tanh(fg[:, :H].float())
    g_gate = torch.tanh(fg[:, H:].float())
    mixed = (1.0 - f_gate) * hidden_fp32 + g_gate * msg_ref
    y_ref = _ref_rmsnorm(mixed, norm_w, eps).to(torch.bfloat16)
    c = _cos(y, y_ref)
    diff = (y.float() - y_ref.float()).abs().max().item()
    assert c > 0.9999 and diff < 0.05, f"gate_mix_rmsnorm cos={c}, diff={diff}"
    print(f"[PASS] cross_pass + gate_mix_rmsnorm (cos={c:.6f}, max_diff={diff:.4f})")


def test_sconv_static_and_dynamic(device: torch.device) -> None:
    torch.manual_seed(44)
    T = 135
    H = 2304
    D_kv = 1024
    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn(H, 4, device=device, dtype=torch.float32) * 0.3).contiguous()

    x_pad = F.pad(x.float().t().unsqueeze(0), (3, 0))
    conv_ref = F.conv1d(x_pad, w.unsqueeze(1), groups=H).squeeze(0).t()
    y_ref = ((x.float() + conv_ref) * (5.0 ** -0.5)).to(torch.bfloat16)

    def run_static(x_in, hist, srow, start, length):
        out = torch.empty_like(x_in)
        op_sconv_static(
            x_in, w, hist,
            torch.tensor([srow], dtype=torch.int32, device=device),
            torch.tensor([start], dtype=torch.int32, device=device),
            torch.tensor([length], dtype=torch.int32, device=device),
            torch.tensor([0, length], dtype=torch.int32, device=device),
            out, True,
        )
        return out

    hist_full_backing = torch.zeros((2, 4, 2, 3, H), dtype=torch.bfloat16, device=device)
    hist_full = hist_full_backing[:, 2, 1]
    y_full = run_static(x, hist_full, 1, 0, T)
    assert (y_full.float() - y_ref.float()).abs().max().item() < 0.02

    hist_chunk_backing = torch.zeros((2, 4, 2, 3, H), dtype=torch.bfloat16, device=device)
    hist_chunk = hist_chunk_backing[:, 2, 1]
    chunks, pos = [], 0
    for clen in (64, 64, 7):
        chunks.append(run_static(x[pos : pos + clen].contiguous(), hist_chunk, 1, pos, clen))
        pos += clen
    y_chunk = torch.cat(chunks, dim=0)
    assert (y_chunk - y_full).abs().max().item() == 0, "chunked static sconv mismatch"
    assert (hist_chunk - hist_full).abs().max().item() == 0, "chunked static sconv hist mismatch"
    # Verify neighboring visit slices were untouched!
    assert hist_chunk_backing[:, 2, 0].abs().max().item() == 0, "neighboring sconv slice corrupted!"

    hist_dec = torch.zeros((2, 3, H), dtype=torch.bfloat16, device=device)
    dec_outs = [run_static(x[t : t + 1].contiguous(), hist_dec, 1, t, 1) for t in range(20)]
    assert (torch.cat(dec_outs, dim=0) - y_full[:20]).abs().max().item() == 0, "decode static sconv mismatch"

    # Dynamic sconv (KV: H_kv=8, D=128 -> C=1024, NO tanh!)
    xk = (torch.randn(T, D_kv, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    static_w = (torch.randn(4, D_kv, device=device, dtype=torch.float32) * 0.3).contiguous()
    dyn_w_in = (torch.randn(T, 8, 4, device=device, dtype=torch.bfloat16) * 0.5).contiguous()

    dyn_wf = dyn_w_in.float()
    xk_f = xk.float().view(T, 8, 128)
    sw = static_w.view(4, 8, 128)
    y_dyn_ref = torch.zeros_like(xk_f)
    for t in range(T):
        acc = xk_f[t].clone()
        for k in range(4):
            if t - k >= 0:
                acc = acc + (sw[k] + dyn_wf[t, :, k].unsqueeze(-1)) * xk_f[t - k]
        y_dyn_ref[t] = acc / 3.0
    y_dyn_ref = y_dyn_ref.view(T, D_kv).to(torch.bfloat16)

    def run_dynamic(x_in, dw_in, hist, srow, start, length):
        out = torch.empty_like(x_in)
        op_sconv_dynamic(
            x_in, static_w, dw_in, hist,
            torch.tensor([srow], dtype=torch.int32, device=device),
            torch.tensor([start], dtype=torch.int32, device=device),
            torch.tensor([length], dtype=torch.int32, device=device),
            torch.tensor([0, length], dtype=torch.int32, device=device),
            out, 8, 128, True,
        )
        return out

    hd_full = torch.zeros((2, 3, D_kv), dtype=torch.bfloat16, device=device)
    yd_full = run_dynamic(xk, dyn_w_in, hd_full, 0, 0, T)
    assert (yd_full.float() - y_dyn_ref.float()).abs().max().item() < 0.02

    hd_chunk = torch.zeros((2, 3, D_kv), dtype=torch.bfloat16, device=device)
    dchunks, pos = [], 0
    for clen in (50, 50, 35):
        dchunks.append(run_dynamic(xk[pos : pos + clen].contiguous(), dyn_w_in[pos : pos + clen].contiguous(), hd_chunk, 0, pos, clen))
        pos += clen
    assert (torch.cat(dchunks, dim=0) - yd_full).abs().max().item() == 0, "chunked dynamic sconv mismatch"
    assert (hd_chunk - hd_full).abs().max().item() == 0, "chunked dynamic sconv hist mismatch"
    print("[PASS] sconv static & dynamic (full == chunked == decode bit-exact)")


def _ref_attention(
    q_raw: torch.Tensor,
    r_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    sink: torch.Tensor,
    q_clip: torch.Tensor,
    r_clip: torch.Tensor,
    rpb_rows: torch.Tensor,
    *,
    window: int,
    use_log_scale: bool,
    qk_threshold: float = 22.627416997969522,
    rel_threshold: float = 8.0,
    log_floor: float = 8192.0,
    log_alpha: float = 0.1,
) -> torch.Tensor:
    T = q_raw.shape[0]
    Hq, Hkv, D, Dr = 24, 8, 128, 16
    G = Hq // Hkv

    # Scaled L2Clip (scale FIRST, then clip!)
    q = q_raw.float().view(T, Hq, D) * q_clip.float().view(1, Hq, D)
    qn = q.norm(dim=-1, keepdim=True)
    q = q * torch.clamp(qk_threshold / (qn + 1e-6), max=1.0)

    r = r_raw.float().view(T, Hq, Dr) * r_clip.float().view(1, Hq, Dr)
    rn = r.norm(dim=-1, keepdim=True)
    r = r * torch.clamp(rel_threshold / (rn + 1e-6), max=1.0)

    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    if use_log_scale:
        log_s = (1.0 + log_alpha * torch.log(((pos + 1.0) / log_floor).clamp(min=1.0))).view(T, 1, 1)
        q = q * log_s
        r = r * log_s

    # K L2Clip -> FP8 roundtrip
    k = k_raw.float().view(T, Hkv, D)
    kn = k.norm(dim=-1, keepdim=True)
    k = (k * torch.clamp(qk_threshold / (kn + 1e-6), max=1.0)).to(torch.float8_e4m3fn).float()

    # V unweighted RMSNorm -> FP8 roundtrip
    v = v_raw.float().view(T, Hkv, D)
    v = (v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.float8_e4m3fn).float()

    k_rep = k.repeat_interleave(G, dim=1)
    v_rep = v.repeat_interleave(G, dim=1)

    scale = D ** -0.5
    scores = torch.einsum("qhd,khd->hqk", q, k_rep) * scale

    dist = (pos[:, None] - pos[None, :]).long()
    dist_clamped = dist.clamp(0, 1023)
    rpb_sel = rpb_rows.float()[dist_clamped]  # [T, T, Dr]
    rpb_bias = torch.einsum("qhr,qkr->hqk", r, rpb_sel)
    rpb_bias = rpb_bias.masked_fill(((dist < 0) | (dist >= 1024)).unsqueeze(0), 0.0)
    scores = scores + rpb_bias

    mask = dist < 0
    if window > 0:
        mask = mask | (dist >= window)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

    sink_col = sink.float().t().unsqueeze(-1)  # [Hq, T, 1]
    scores_aug = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(scores_aug, dim=-1)[:, :, :-1]
    out = torch.einsum("hqk,khd->qhd", probs, v_rep)
    return out.reshape(T, Hq * D).to(torch.bfloat16)


def test_attention_global_and_local(device: torch.device) -> None:
    torch.manual_seed(55)
    Hq, Hkv, D, Dr = 24, 8, 128, 16
    PAGE = 128
    RING = 1280
    WINDOW = 1024
    QK_THRESH = 22.627416997969522
    REL_THRESH = 8.0
    QK_SCALE = D ** -0.5

    for mode, T, window, use_log_scale in [
        ("global_cross_rpb", 1300, 0, True),
        ("local_cross_window", 1300, WINDOW, False),
    ]:
        q_raw = (torch.randn(T, Hq, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        r_raw = (torch.randn(T, Hq, Dr, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        k_raw = (torch.randn(T, Hkv, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        v_raw = (torch.randn(T, Hkv, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        sink = (torch.randn(T, Hq, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        q_clip = (torch.randn(Hq, D, device=device, dtype=torch.float32) * 0.2 + 1.0).contiguous()
        r_clip = (torch.randn(Hq, Dr, device=device, dtype=torch.float32) * 0.2 + 1.0).contiguous()
        rpb_rows = (torch.randn(1024, Dr, device=device, dtype=torch.bfloat16) * 0.1).contiguous()

        ref = _ref_attention(
            q_raw, r_raw, k_raw, v_raw, sink, q_clip, r_clip, rpb_rows,
            window=window, use_log_scale=use_log_scale,
            qk_threshold=QK_THRESH, rel_threshold=REL_THRESH,
        )

        ring_len = RING if window > 0 else 0
        if window == 0:
            n_pages = (T + PAGE - 1) // PAGE + 2
            # Multi-layer strided global KV layout matching ContinuationPool!
            kv_backing = torch.zeros((n_pages, 8, 2, PAGE, Hkv, D), dtype=torch.uint8, device=device)
            k_cache = kv_backing[:, 3, 0]
            v_cache = kv_backing[:, 3, 1]
            perm = torch.arange(n_pages - 1, -1, -1, dtype=torch.int32, device=device)
            page_table = perm.unsqueeze(0).contiguous()
            state_rows = torch.tensor([0], dtype=torch.int32, device=device)
        else:
            # Multi-layer strided local ring layout matching ContinuationPool!
            ring_backing = torch.zeros((2, 4, 2, RING, Hkv, D), dtype=torch.uint8, device=device)
            k_cache = ring_backing[:, 2, 0]
            v_cache = ring_backing[:, 2, 1]
            page_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
            state_rows = torch.tensor([1], dtype=torch.int32, device=device)

        outs = []
        pos = 0
        prefill_end = T - 8
        while pos < prefill_end:
            clen = min(256, prefill_end - pos)
            starts = torch.tensor([pos], dtype=torch.int32, device=device)
            lengths = torch.tensor([clen], dtype=torch.int32, device=device)
            cu_q = torch.tensor([0, clen], dtype=torch.int32, device=device)
            positions = torch.arange(pos, pos + clen, dtype=torch.int64, device=device)
            req_of_tok = torch.zeros((clen,), dtype=torch.int32, device=device)
            q_out = torch.empty((clen, Hq, D), dtype=torch.bfloat16, device=device)
            r_out = torch.empty((clen, Hq, Dr), dtype=torch.bfloat16, device=device)
            op_qkv_prep_write_fp8(
                q_raw[pos : pos + clen].contiguous(), q_clip,
                r_raw[pos : pos + clen].contiguous(), r_clip,
                k_raw[pos : pos + clen].contiguous(), v_raw[pos : pos + clen].contiguous(),
                q_out, r_out, k_cache, v_cache, positions, req_of_tok, state_rows, page_table,
                ring_len, QK_THRESH, REL_THRESH, use_log_scale, 8192.0, 0.1, 1e-6,
            )
            o_chunk = torch.empty((clen, Hq, D), dtype=torch.bfloat16, device=device)
            op_attn_prefill_fp8(
                q_out, r_out, rpb_rows, sink[pos : pos + clen].contiguous(),
                k_cache, v_cache, state_rows, starts, lengths, cu_q, page_table,
                o_chunk, ring_len, window, clen, QK_SCALE,
            )
            outs.append(o_chunk.view(clen, Hq * D))
            pos += clen

        num_splits = 8
        partial_o = torch.empty((1, Hq, num_splits, D), dtype=torch.float32, device=device)
        partial_ml = torch.empty((1, Hq, num_splits, 2), dtype=torch.float32, device=device)
        for _ in range(8):
            starts = torch.tensor([pos], dtype=torch.int32, device=device)
            lengths = torch.tensor([1], dtype=torch.int32, device=device)
            positions = torch.tensor([pos], dtype=torch.int64, device=device)
            req_of_tok = torch.zeros((1,), dtype=torch.int32, device=device)
            q_out = torch.empty((1, Hq, D), dtype=torch.bfloat16, device=device)
            r_out = torch.empty((1, Hq, Dr), dtype=torch.bfloat16, device=device)
            op_qkv_prep_write_fp8(
                q_raw[pos : pos + 1].contiguous(), q_clip,
                r_raw[pos : pos + 1].contiguous(), r_clip,
                k_raw[pos : pos + 1].contiguous(), v_raw[pos : pos + 1].contiguous(),
                q_out, r_out, k_cache, v_cache, positions, req_of_tok, state_rows, page_table,
                ring_len, QK_THRESH, REL_THRESH, use_log_scale, 8192.0, 0.1, 1e-6,
            )
            o_dec = torch.empty((1, Hq, D), dtype=torch.bfloat16, device=device)
            op_attn_decode_fp8(
                q_out, r_out, rpb_rows, sink[pos : pos + 1].contiguous(),
                k_cache, v_cache, state_rows, starts, lengths, page_table,
                partial_o, partial_ml, o_dec, ring_len, window, num_splits, QK_SCALE,
            )
            outs.append(o_dec.view(1, Hq * D))
            pos += 1

        got = torch.cat(outs, dim=0)
        c_pre = _cos(got[:prefill_end], ref[:prefill_end])
        c_dec = _cos(got[prefill_end:], ref[prefill_end:])
        max_pre = (got[:prefill_end].float() - ref[:prefill_end].float()).abs().max().item()
        max_dec = (got[prefill_end:].float() - ref[prefill_end:].float()).abs().max().item()
        assert c_pre > 0.9999 and max_pre < 0.03, f"{mode} prefill cos={c_pre} max={max_pre}"
        assert c_dec > 0.9999 and max_dec < 0.03, f"{mode} decode cos={c_dec} max={max_dec}"
        print(f"[PASS] attention {mode} (T={T}): prefill cos={c_pre:.6f} max={max_pre:.4f} | decode cos={c_dec:.6f} max={max_dec:.4f}")


def test_router_gate_softcap_rmsnorm(device: torch.device) -> None:
    torch.manual_seed(66)
    M = 33
    logits = torch.randn(M, 128, device=device, dtype=torch.float32) * 1.5
    bias = torch.randn(128, device=device, dtype=torch.float32) * 0.3
    ids, wts = topk8_router(logits, bias, route_scale=8.0)

    probs = torch.sigmoid(logits)
    _, ref_ids = torch.topk(probs + bias, k=8, dim=-1, sorted=True)
    ref_wts = probs.gather(-1, ref_ids)
    ref_wts = ref_wts / ref_wts.sum(dim=-1, keepdim=True).clamp_min(1e-20) * 8.0
    assert (ids.long() == ref_ids).all(), "topk8 ids mismatch"
    assert (wts - ref_wts).abs().max().item() < 1e-5, "topk8 weights mismatch"

    x = torch.randn(M, 3072, device=device, dtype=torch.bfloat16)
    g = torch.randn(M, 3072, device=device, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    op_sigmoid_gate_bf16(x, g, y)
    y_ref = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
    assert (y.float() - y_ref.float()).abs().max().item() < 0.03

    v = torch.randn(M, 200058, device=device, dtype=torch.bfloat16) * 20.0
    sc = torch.empty((M, 200058), dtype=torch.float32, device=device)
    op_softcap_fp32(v, sc, 30.0)
    sc_ref = 30.0 * torch.tanh(v.float() / 30.0)
    assert (sc - sc_ref).abs().max().item() < 1e-4

    xh = torch.randn(M, 2304, device=device, dtype=torch.bfloat16)
    nw = torch.randn(2304, device=device, dtype=torch.float32) + 1.0
    rn = rmsnorm_bf16(xh, nw, 1e-6)
    rn_ref = _ref_rmsnorm(xh, nw, 1e-6).to(torch.bfloat16)
    assert (rn.float() - rn_ref.float()).abs().max().item() < 0.03
    print("[PASS] topk8_router + sigmoid_gate_bf16 + softcap_fp32 + rmsnorm_bf16")


def main() -> None:
    device = torch.device("cuda:0")
    test_q4_0_quantize_and_linear(device)
    test_residual_mix(device)
    test_cross_pass_and_gate(device)
    test_sconv_static_and_dynamic(device)
    test_attention_global_and_local(device)
    test_router_gate_softcap_rmsnorm(device)
    print("\nALL INKLING2 SM87 KERNEL TESTS PASSED!")


if __name__ == "__main__":
    main()
