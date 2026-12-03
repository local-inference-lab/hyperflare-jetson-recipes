#!/usr/bin/env python3
"""Verify and benchmark SM87 native packed PTQ1_0 Top-K MoE kernels (Inkling-2-Mini geometry)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from hyperflare_jetson_recipes.components.ptq1_0_moe import (
    PTQ1MoE,
    dequantize_ptq1_0,
    fwht_128,
    pack_ptq1_0_from_trits,
    quantize_pack_ptq1_0,
)


def ref_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    g, u = gate.float(), up.float()
    if gate_cap > 0.0:
        return gate_cap * torch.tanh(g / gate_cap) * torch.sigmoid(g) * up_cap * torch.tanh(u / up_cap)
    return F.silu(g) * u


def ref_moe_fp32(
    x: torch.Tensor,
    w13_ptq1: torch.Tensor,
    w2_ptq1: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    use_fwht128: bool = False,
    signs_in: torch.Tensor | None = None,
    signs_down: torch.Tensor | None = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    M, H = x.shape
    K_top = topk_ids.shape[1]
    I = w13_ptq1.shape[1] // 2
    x_eff = fwht_128(x, signs_in, inverse=False).float() if use_fwht128 else x.float()
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for m in range(M):
        for k in range(K_top):
            e = int(topk_ids[m, k].item())
            w13 = dequantize_ptq1_0(w13_ptq1[e]).float()  # [2*I, H]
            w2 = dequantize_ptq1_0(w2_ptq1[e]).float()    # [H, I]
            gate = x_eff[m] @ w13[0::2].t()
            up = x_eff[m] @ w13[1::2].t()
            inter = ref_softcapped_swiglu(gate, up, gate_cap, up_cap)
            if use_fwht128:
                inter = fwht_128(inter.to(torch.bfloat16).unsqueeze(0), signs_down, inverse=False).squeeze(0).float()
            out[m] += topk_weights[m, k].float() * (inter @ w2.t())
    return out.to(torch.bfloat16)


def cosine_and_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().flatten(), b.float().flatten()
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    rel = float((af - bf).norm().item() / max(bf.norm().item(), 1e-8))
    return cos, rel


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    E, K_top, H, I = 128, 8, 2304, 1152

    print("=== 1. Bit-Exact PTQ1_0 Pack / Dequant + FWHT-128 Orthogonality ===")
    trits = torch.randint(-1, 2, (64, H), dtype=torch.int8, device=device)
    scales = (torch.rand((64, H // 128), dtype=torch.float32, device=device) * 0.1 + 0.01).to(torch.float16)
    packed = pack_ptq1_0_from_trits(trits, scales)
    deq = dequantize_ptq1_0(packed)
    expected = (trits.float().view(64, H // 128, 128) * scales.float().unsqueeze(-1)).view(64, H).to(torch.bfloat16)
    pack_diff = float((deq - expected).abs().max().item())
    print(f"pack_ptq1_0_from_trits -> dequant max_diff = {pack_diff:.6f} (expect 0.0)")
    assert pack_diff == 0.0, f"pack/dequant mismatch: {pack_diff}"

    signs_in = (torch.randint(0, 2, (H,), device=device).float() * 2.0 - 1.0).contiguous()
    signs_down = (torch.randint(0, 2, (I,), device=device).float() * 2.0 - 1.0).contiguous()
    x_test = torch.randn((16, H), dtype=torch.bfloat16, device=device)
    x_rt = fwht_128(fwht_128(x_test, signs_in, inverse=False), signs_in, inverse=True)
    fwht_cos, fwht_rel = cosine_and_rel(x_rt, x_test)
    print(f"FWHT-128 roundtrip cos={fwht_cos:.6f} rel_err={fwht_rel:.6f}")
    assert fwht_cos > 0.9999

    print("\n=== 2. Building Full Inkling-2-Mini Physical MoE Layer (E=128, top-8, H=2304, I=1152) ===")
    w13_plain = torch.empty((E, 2 * I, (H // 128) * 28), dtype=torch.uint8, device=device)
    w2_plain = torch.empty((E, H, (I // 128) * 28), dtype=torch.uint8, device=device)
    w13_fwht = torch.empty_like(w13_plain)
    w2_fwht = torch.empty_like(w2_plain)
    for e in range(E):
        w13_bf = torch.randn((2 * I, H), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(H))
        w2_bf = torch.randn((H, I), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(I))
        w13_plain[e] = quantize_pack_ptq1_0(w13_bf, use_fwht128=False)
        w2_plain[e] = quantize_pack_ptq1_0(w2_bf, use_fwht128=False)
        w13_fwht[e] = quantize_pack_ptq1_0(w13_bf, use_fwht128=True, signs=signs_in)
        w2_fwht[e] = quantize_pack_ptq1_0(w2_bf, use_fwht128=True, signs=signs_down)
    layer_bytes = w13_plain.nbytes + w2_plain.nbytes
    print(f"Packed 1-layer expert VRAM: {layer_bytes / (1024**2):.2f} MiB (24 layers = {24 * layer_bytes / (1024**3):.3f} GiB)")

    print("\n=== 3. Numerical Parity vs FP32 Reference (Plain & FWHT-128, Decode & Prefill) ===")
    for use_fwht in (False, True):
        w13_b = w13_fwht if use_fwht else w13_plain
        w2_b = w2_fwht if use_fwht else w2_plain
        si = signs_in if use_fwht else None
        sd = signs_down if use_fwht else None
        tag = "FWHT128" if use_fwht else "PLAIN  "

        for M in (1, 4, 8):
            x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
            ids = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
            wts = F.softmax(torch.randn((M, K_top), device=device), dim=-1)
            ref = ref_moe_fp32(x, w13_b, w2_b, ids, wts, use_fwht128=use_fwht, signs_in=si, signs_down=sd)
            for mode in (0, 2, 3, 4):
                for w2m in (3, 9, 10, 11):
                    moe = PTQ1MoE(w13_b, w2_b, hidden_size=H, intermediate_size=I,
                                  use_fwht128=use_fwht, signs_in=si, signs_down=sd,
                                  decode_w13_mode=mode, decode_w2_mode=w2m)
                    y = moe(x, ids, wts)
                    cos, rel = cosine_and_rel(y, ref)
                    if mode == 4 and w2m == 9:
                        print(f"[{tag} decode M={M:3d}] w13={mode} w2={w2m} cos={cos:.6f} rel={rel:.5f}")
                    assert cos > 0.999, f"decode mismatch {tag} M={M} w13={mode} w2={w2m}: cos={cos}"

        for M, bm in ((16, 16), (64, 16), (128, 32)):
            x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
            ids = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
            wts = F.softmax(torch.randn((M, K_top), device=device), dim=-1)
            ref = ref_moe_fp32(x[:8], w13_b, w2_b, ids[:8], wts[:8], use_fwht128=use_fwht, signs_in=si, signs_down=sd)
            moe = PTQ1MoE(w13_b, w2_b, hidden_size=H, intermediate_size=I,
                          use_fwht128=use_fwht, signs_in=si, signs_down=sd)
            y = moe(x, ids, wts, force_prefill=True, prefill_bm=bm)
            cos, rel = cosine_and_rel(y[:8], ref)
            print(f"[{tag} prefill M={M:3d} BM={bm}] cos={cos:.6f} rel={rel:.5f}")
            assert cos > 0.999, f"prefill mismatch {tag} M={M} BM={bm}: cos={cos}"

    print("\n=== 4. CUDA Graph Capture Replay Parity (Decode M=1 & Prefill M=256) ===")
    for M, force_pf in ((1, False), (256, True)):
        moe = PTQ1MoE(w13_fwht, w2_fwht, hidden_size=H, intermediate_size=I,
                      use_fwht128=True, signs_in=signs_in, signs_down=signs_down,
                      decode_w13_mode=4, decode_w2_mode=9)
        x_s = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        ids_s = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
        wts_s = F.softmax(torch.randn((M, K_top), device=device), dim=-1)
        out_s = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        # Warmup
        moe(x_s, ids_s, wts_s, out=out_s, force_prefill=force_pf)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            moe(x_s, ids_s, wts_s, out=out_s, force_prefill=force_pf)
        # Mutate inputs (including routing!) and replay
        x_new = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        ids_new = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
        wts_new = F.softmax(torch.randn((M, K_top), device=device), dim=-1)
        x_s.copy_(x_new); ids_s.copy_(ids_new); wts_s.copy_(wts_new)
        g.replay()
        eager = moe(x_new, ids_new, wts_new, force_prefill=force_pf)
        diff = float((out_s - eager).abs().max().item())
        print(f"CUDA graph replay M={M:3d} max_diff vs eager = {diff:.6f}")
        assert diff == 0.0, f"graph replay mismatch: {diff}"

    print("\n=== 5. SM87 CUDA-Graph Latency & Bandwidth Benchmarks (1 MoE Layer, Inkling-2-Mini) ===")
    active_bytes_m1 = K_top * (2 * I * (H // 128) + H * (I // 128)) * 28
    print(f"Active weight read per token (M=1, top-8): {active_bytes_m1 / (1024**2):.2f} MiB/layer ({48 * active_bytes_m1 / (1024**2):.1f} MiB / 48 passes)")
    for use_fwht in (False, True):
        tag = "FWHT128" if use_fwht else "PLAIN  "
        w13_b = w13_fwht if use_fwht else w13_plain
        w2_b = w2_fwht if use_fwht else w2_plain
        si = signs_in if use_fwht else None
        sd = signs_down if use_fwht else None
        moe = PTQ1MoE(w13_b, w2_b, hidden_size=H, intermediate_size=I,
                      use_fwht128=use_fwht, signs_in=si, signs_down=sd)
        for M in (1, 2, 4, 8):
            x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
            ids = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
            wts = torch.full((M, K_top), 1.0 / K_top, dtype=torch.float32, device=device)
            out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
            for _ in range(5):
                moe(x, ids, wts, out=out)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(10):
                    moe(x, ids, wts, out=out)
            g.replay(); torch.cuda.synchronize()
            ms = bench_ms(lambda: g.replay(), warmup=3, iters=10) / 10.0
            gbps = (M * active_bytes_m1 / (ms * 1e-3)) / 1e9
            print(f"[{tag} GRAPH decode M={M}] {ms*1000:6.1f} us/layer | 48-pass={ms*48:5.2f} ms/round ({ms*48/M:5.2f} ms/tok) | {gbps:6.1f} GB/s")

    print("\n--- Prefill Grouped-MoE INT8 Tensor Core (FWHT-128, CUDA Graph) ---")
    moe = PTQ1MoE(w13_fwht, w2_fwht, hidden_size=H, intermediate_size=I,
                  use_fwht128=True, signs_in=signs_in, signs_down=signs_down)
    for M in (32, 64, 128, 256, 512):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        ids = torch.stack([torch.randperm(E, device=device)[:K_top] for _ in range(M)]).to(torch.int32)
        wts = F.softmax(torch.randn((M, K_top), device=device), dim=-1)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        for _ in range(3):
            moe(x, ids, wts, out=out, force_prefill=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(5):
                moe(x, ids, wts, out=out, force_prefill=True)
        g.replay(); torch.cuda.synchronize()
        ms = bench_ms(lambda: g.replay(), warmup=2, iters=5) / 5.0
        bm = 16 if M <= 320 else 32
        print(f"[FWHT128 GRAPH prefill M={M:3d} BM={bm}] {ms:6.3f} ms/layer | 48-pass={ms*48/M:6.4f} ms/tok")


if __name__ == "__main__":
    main()
