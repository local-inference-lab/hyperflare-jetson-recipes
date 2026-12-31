# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU workspace/export contract and SM80+ CUDA parity tests
for SM87 SageAttention v1 (`HEAD_DIM=128`, bidirectional + optional `valid_k_len` mask).
"""

from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from hyperflare_jetson_recipes.components import sage_attn_sm87
from hyperflare_jetson_recipes.components.sage_attn_sm87 import (
    SAGE_BK,
    SAGE_HEAD_DIM,
    SageAttnSM87Workspace,
    op_sage_attn_hd128_bf16_out,
    sage_attn_hd128_bf16,
)

_HAS_SM80_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
_REQUIRES_SM80_CUDA = pytest.mark.skipif(
    not _HAS_SM80_CUDA, reason="Requires SM80+ CUDA GPU to execute sage_attn_sm87.cu"
)


# ---------------------------------------------------------------------------
# Test-Private Reference Helpers
# ---------------------------------------------------------------------------


def _metrics(pred: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    p = pred.float().reshape(-1)
    r = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(p.unsqueeze(0), r.unsqueeze(0)).item())
    rel_l2 = float(((p - r).norm() / r.norm().clamp_min(1e-12)).item())
    mse = float(((p - r) ** 2).mean().item())
    peak = float(r.abs().max().item())
    psnr = 20.0 * math.log10(peak / max(math.sqrt(mse), 1e-12)) if peak > 0.0 else float("inf")
    return cos, rel_l2, psnr


def _sdpa_fp32_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.to(torch.bfloat16).float(),
        k.to(torch.bfloat16).float(),
        v.to(torch.bfloat16).float(),
        scale=sm_scale,
    )


def _sage_attn_hd128_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    scale = (1.0 / math.sqrt(SAGE_HEAD_DIM)) if sm_scale is None else float(sm_scale)
    num_k_tiles = (Sk + SAGE_BK - 1) // SAGE_BK

    qf = q.to(torch.bfloat16).float()
    kf = k.to(torch.bfloat16).float()
    k_mean = kf.mean(dim=2)

    q_amax = qf.abs().amax(dim=-1)
    q_scale = torch.where(q_amax > 0.0, q_amax / 127.0, torch.ones_like(q_amax))
    q_inv = torch.where(q_amax > 0.0, 127.0 / q_amax, torch.zeros_like(q_amax))
    q_q8 = torch.round(qf * q_inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)

    k_q8 = torch.zeros((B, H, Sk, D), dtype=torch.int8, device=q.device)
    k_scale = torch.ones((B, H, num_k_tiles), dtype=torch.float32, device=q.device)
    k_smooth = kf - k_mean.unsqueeze(2)
    for kb in range(num_k_tiles):
        s0 = kb * SAGE_BK
        s1 = min(s0 + SAGE_BK, Sk)
        tile = k_smooth[:, :, s0:s1, :]
        amax = tile.abs().amax(dim=(-2, -1))
        sc = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
        inv_sc = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
        k_scale[:, :, kb] = sc
        k_q8[:, :, s0:s1, :] = (
            torch.round(tile * inv_sc[:, :, None, None]).clamp(-127.0, 127.0).to(torch.int8)
        )

    # Max |dot| <= 128 * 127 * 127 = 2,064,512 < 2^24, exact in float32 and int32.
    s_i32 = torch.matmul(q_q8.to(torch.float32), k_q8.to(torch.float32).transpose(-2, -1))
    k_tile_idx = torch.arange(Sk, device=q.device) // SAGE_BK
    logits = s_i32 * (q_scale.unsqueeze(-1) * k_scale[:, :, k_tile_idx].unsqueeze(-2) * scale)
    probs_bf16 = torch.softmax(logits, dim=-1).to(torch.bfloat16)
    return torch.matmul(probs_bf16.float(), v.to(torch.bfloat16).float()).to(torch.bfloat16)


def _make_spiky_rope_qkv(
    B: int,
    H: int,
    Sq: int,
    Sk: int,
    *,
    seed: int,
    channel_dc_bias: float = 8.0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate bidirectional transformer Q, K, V with RoPE-like spiky outlier channels
    and persistent per-head K channel DC offsets.
    """
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((B, H, Sq, SAGE_HEAD_DIM), generator=g, dtype=torch.float32) * 0.6
    k = torch.randn((B, H, Sk, SAGE_HEAD_DIM), generator=g, dtype=torch.float32) * 0.6
    v = torch.randn((B, H, Sk, SAGE_HEAD_DIM), generator=g, dtype=torch.float32) * 0.5

    dc = torch.zeros((B, H, 1, SAGE_HEAD_DIM), dtype=torch.float32)
    outlier_ch = [0, 1, 7, 15, 31, 63, 96, 127]
    for idx, ch in enumerate(outlier_ch):
        sign = 1.0 if (idx % 2 == 0) else -1.0
        dc[:, :, :, ch] = sign * channel_dc_bias * (0.7 + 0.3 * ((idx * 5) % 4) / 3.0)
    k = k + dc

    q[:, :, :, 0:4] *= 2.5
    k[:, :, :, 0:4] *= 1.8

    if Sq >= 64:
        q[:, :, :32, :] *= 2.0
    if Sk >= 64:
        k[:, :, :32, :] *= 1.5

    return (
        q.to(device=device, dtype=torch.bfloat16),
        k.to(device=device, dtype=torch.bfloat16),
        v.to(device=device, dtype=torch.bfloat16),
    )


def _poison_tail(
    k: torch.Tensor, v: torch.Tensor, valid_k_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    k_poison = k.clone()
    v_poison = v.clone()
    tail_len = k.shape[2] - valid_k_len
    if tail_len > 0:
        signs = torch.where(
            (torch.arange(tail_len, device=k.device) % 2) == 0,
            torch.tensor(1e4, dtype=torch.bfloat16, device=k.device),
            torch.tensor(-1e4, dtype=torch.bfloat16, device=k.device),
        ).view(1, 1, tail_len, 1)
        k_poison[:, :, valid_k_len:, :] = signs
        v_poison[:, :, valid_k_len:, :] = -signs
    return k_poison, v_poison


# ---------------------------------------------------------------------------
# Unmocked CPU Loader, Workspace & Export Tests
# ---------------------------------------------------------------------------


def test_ext_loader_checks_source_sha256_and_falls_back_to_jit(monkeypatch) -> None:
    """Prebuilt extension is accepted only when SOURCE_SHA256 matches packaged csrc; otherwise JIT runs."""
    src = Path(sage_attn_sm87.__file__).resolve().parents[1] / "csrc" / "sage_attn_sm87.cu"
    expected_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    good_mod = types.SimpleNamespace(SOURCE_SHA256=expected_sha)
    jit_calls: list[dict] = []
    monkeypatch.setattr(importlib, "import_module", lambda name: good_mod)
    monkeypatch.setattr(sage_attn_sm87, "load_cpp_extension", lambda **kw: jit_calls.append(kw) or "jit")
    sage_attn_sm87._sage_sm87_ext.cache_clear()
    try:
        assert sage_attn_sm87._sage_sm87_ext() is good_mod
        assert jit_calls == []

        stale_mod = types.SimpleNamespace(SOURCE_SHA256="f" * 64)
        monkeypatch.setitem(sys.modules, sage_attn_sm87._EXT_NAME, stale_mod)
        monkeypatch.setattr(importlib, "import_module", lambda name: stale_mod)
        sage_attn_sm87._sage_sm87_ext.cache_clear()
        assert sage_attn_sm87._sage_sm87_ext() == "jit"
        assert len(jit_calls) == 1 and jit_calls[0]["sources"] == [str(src)]

        def _raise_import(name: str):
            raise ImportError(name)

        monkeypatch.setattr(importlib, "import_module", _raise_import)
        sage_attn_sm87._sage_sm87_ext.cache_clear()
        assert sage_attn_sm87._sage_sm87_ext() == "jit"
        assert len(jit_calls) == 2
    finally:
        sage_attn_sm87._sage_sm87_ext.cache_clear()


def test_workspace_contracts_fake_tensor_and_torch_export() -> None:
    """Verify single mutating custom_op schema, workspace sub-capacity/overflow/contiguity,
    FakeTensor meta propagation (including non-contiguous inputs), and torch.export tracing.
    """
    assert hasattr(torch.ops.flare_sm87, "sage_attn_hd128_bf16_out")
    assert not hasattr(torch.ops.flare_sm87, "sage_attn_hd128_bf16")

    ws = SageAttnSM87Workspace(2, 8, 256, 512, torch.device("cpu"))
    assert len(ws.scratch_tensors()) == 5
    assert all(t.dim() == 1 and t.is_contiguous() for t in ws.scratch_tensors())

    # Capacity overflow & non-contiguous out guards
    q_ok = torch.empty((1, 4, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16)
    k_ok = torch.empty((1, 4, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16)
    out_noncontig = torch.empty((1, 64, 4, SAGE_HEAD_DIM), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        ws.run(q_ok, k_ok, k_ok, out_noncontig)
    with pytest.raises(ValueError, match="capacity"):
        ws.run(
            torch.empty((2, 9, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16),
            torch.empty((2, 9, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16),
            torch.empty((2, 9, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16),
            torch.empty((2, 9, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="capacity"):
        ws.run(
            torch.empty((1, 4, 300, SAGE_HEAD_DIM), dtype=torch.bfloat16),
            k_ok,
            k_ok,
            torch.empty((1, 4, 300, SAGE_HEAD_DIM), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="capacity"):
        k_over = torch.empty((1, 4, 600, SAGE_HEAD_DIM), dtype=torch.bfloat16)
        ws.run(q_ok, k_over, k_over, torch.empty_like(q_ok))

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        # Non-contiguous transposed q must still yield contiguous BF16 fake out
        fq_nc = torch.empty((1, 128, 8, SAGE_HEAD_DIM), dtype=torch.bfloat16).transpose(1, 2)
        fk = torch.empty((1, 8, 256, SAGE_HEAD_DIM), dtype=torch.bfloat16)
        fv = torch.empty((1, 8, 256, SAGE_HEAD_DIM), dtype=torch.bfloat16)
        fvlen = torch.empty((), dtype=torch.int32)
        fout = sage_attn_hd128_bf16(fq_nc, fk, fv, valid_k_len=fvlen, sm_scale=0.1)
        assert fout.shape == fq_nc.shape
        assert fout.dtype == torch.bfloat16
        assert fout.is_contiguous()

        # Sub-capacity workspace (B*H=4 < max_bh=16, Sq=96 < 256, Sk=160 < 512)
        fws = SageAttnSM87Workspace(2, 8, 256, 512, fq_nc.device)
        fq_sub = torch.empty((1, 4, 96, SAGE_HEAD_DIM), dtype=torch.bfloat16)
        fk_sub = torch.empty((1, 4, 160, SAGE_HEAD_DIM), dtype=torch.bfloat16)
        fout_sub = torch.empty_like(fq_sub)
        ret = fws.run(fq_sub, fk_sub, fk_sub, fout_sub, valid_k_len=fvlen)
        assert ret is fout_sub
        assert ret.shape == (1, 4, 96, SAGE_HEAD_DIM) and ret.dtype == torch.bfloat16

    class _ExportMod(torch.nn.Module):
        def forward(self, q, k, v, vlen):
            return sage_attn_hd128_bf16(q, k, v, valid_k_len=vlen)

    with FakeTensorMode():
        ep = torch.export.export(
            _ExportMod(),
            (
                torch.empty((1, 8, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16),
                torch.empty((1, 8, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16),
                torch.empty((1, 8, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16),
                torch.empty((), dtype=torch.int32),
            ),
        )
        assert "flare_sm87.sage_attn_hd128_bf16_out.default" in str(ep.graph)


# ---------------------------------------------------------------------------
# Unmocked SM80+ CUDA Kernel Parity, Poison Mask, CUDAGraph & opcheck Tests
# ---------------------------------------------------------------------------


@_REQUIRES_SM80_CUDA
@pytest.mark.parametrize(
    ("B", "H", "Sq", "Sk", "sm_scale"),
    [
        (1, 4, 65, 19, None),     # odd Sq (half-warp active mask) + single partial K tile
        (1, 6, 257, 257, None),   # odd Sq (half-warp active mask) + non-multiple of BQ/BK
        (1, 4, 128, 128, 0.125),  # explicit sm_scale
        (2, 4, 192, 320, None),   # Sq != Sk
    ],
)
def test_cuda_sage_attn_parity_aligned_and_odd_sq(
    B: int, H: int, Sq: int, Sk: int, sm_scale: float | None
) -> None:
    q, k, v = _make_spiky_rope_qkv(B, H, Sq, Sk, seed=100 + Sq + Sk, device="cuda")
    # Also exercise non-contiguous transposed inputs
    q_in = q.transpose(1, 2).contiguous().transpose(1, 2)
    out = sage_attn_hd128_bf16(q_in, k, v, sm_scale=sm_scale)
    out_ref = _sage_attn_hd128_reference(q, k, v, sm_scale=sm_scale)
    out_sdpa = _sdpa_fp32_ref(q, k, v, sm_scale=sm_scale)

    assert out.is_contiguous() and out.dtype == torch.bfloat16 and out.shape == q.shape
    assert torch.isfinite(out).all()
    cos_ref, l2_ref, _ = _metrics(out, out_ref)
    assert cos_ref > 0.9999 and l2_ref < 0.015
    cos_sdpa, l2_sdpa, _ = _metrics(out, out_sdpa)
    assert cos_sdpa > 0.9985 and l2_sdpa < 0.05


@_REQUIRES_SM80_CUDA
@pytest.mark.parametrize("valid_k_len", [1, 63, 64, 65, 191])
def test_cuda_valid_k_len_poison_invariance(valid_k_len: int) -> None:
    """Verify CUDA cp.async zero-fill, Smooth-K mean, k_scale, and -INFINITY mask leak exact 0.0."""
    q, k_clean, v_clean = _make_spiky_rope_qkv(1, 4, 131, 256, seed=900 + valid_k_len, device="cuda")
    k_poison, v_poison = _poison_tail(k_clean, v_clean, valid_k_len)

    out_trunc = sage_attn_hd128_bf16(
        q,
        k_clean[:, :, :valid_k_len, :].contiguous(),
        v_clean[:, :, :valid_k_len, :].contiguous(),
    )
    out_poison_i32 = sage_attn_hd128_bf16(
        q, k_poison, v_poison, valid_k_len=torch.tensor(valid_k_len, dtype=torch.int32, device="cuda")
    )
    out_poison_i64 = sage_attn_hd128_bf16(
        q, k_poison, v_poison, valid_k_len=torch.tensor([valid_k_len], dtype=torch.int64, device="cuda")
    )
    assert torch.equal(out_poison_i32, out_trunc)
    assert torch.equal(out_poison_i64, out_trunc)


@_REQUIRES_SM80_CUDA
def test_cuda_valid_k_len_64bit_clamping_and_zero() -> None:
    """Verify 64-bit valid_k_len values (INT64_MAX, 1<<32) clamp to Sk; 0 and <0 output exact zeros."""
    q, k, v = _make_spiky_rope_qkv(1, 4, 65, 128, seed=314, device="cuda")
    out_full = sage_attn_hd128_bf16(q, k, v)

    for huge in (128 + 50, 1 << 32, (1 << 63) - 1):
        out_huge = sage_attn_hd128_bf16(
            q, k, v, valid_k_len=torch.tensor(huge, dtype=torch.int64, device="cuda")
        )
        assert torch.equal(out_huge, out_full), f"64-bit valid_k_len={huge} did not clamp to Sk"

    for nonpos in (0, -1, -(1 << 40)):
        out_zero = sage_attn_hd128_bf16(
            q, k, v, valid_k_len=torch.tensor(nonpos, dtype=torch.int64, device="cuda")
        )
        assert torch.equal(out_zero, torch.zeros_like(q))


@_REQUIRES_SM80_CUDA
def test_cuda_graph_replay_dynamic_valid_k_len_and_workspace_subcapacity() -> None:
    """Capture SageAttnSM87Workspace.run into CUDAGraph and replay with in-place valid_k_len updates."""
    ws = SageAttnSM87Workspace(2, 8, 256, 256, torch.device("cuda"))
    q, k_clean, v_clean = _make_spiky_rope_qkv(1, 4, 131, 256, seed=555, device="cuda")
    k_buf = k_clean.clone()
    v_buf = v_clean.clone()
    out_buf = torch.empty_like(q)
    vlen_buf = torch.tensor(192, dtype=torch.int32, device="cuda")

    # Warmup outside capture
    ws.run(q, k_buf, v_buf, out_buf, valid_k_len=vlen_buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ws.run(q, k_buf, v_buf, out_buf, valid_k_len=vlen_buf)

    for eff in (192, 65, 0, 256):
        k_p, v_p = _poison_tail(k_clean, v_clean, eff)
        k_buf.copy_(k_p)
        v_buf.copy_(v_p)
        vlen_buf.fill_(eff)
        g.replay()
        torch.cuda.synchronize()
        expected = sage_attn_hd128_bf16(q, k_p, v_p, valid_k_len=vlen_buf)
        assert torch.equal(out_buf, expected), f"CUDAGraph replay mismatch at eff={eff}"


@_REQUIRES_SM80_CUDA
def test_cuda_zero_q_and_constant_k_uniform_v_mean() -> None:
    """Zero-amax Q and constant-channel K yield uniform softmax weights equal to the mean of V."""
    device = torch.device("cuda")
    torch.manual_seed(2026)
    v = (torch.randn((1, 4, 130, SAGE_HEAD_DIM), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    v_mean_expected = v.float().mean(dim=2, keepdim=True).expand(1, 4, 65, SAGE_HEAD_DIM).to(torch.bfloat16)

    # 1. All-zero Q with general K
    q_zero = torch.zeros((1, 4, 65, SAGE_HEAD_DIM), device=device, dtype=torch.bfloat16)
    k_gen = (torch.randn((1, 4, 130, SAGE_HEAD_DIM), device=device, dtype=torch.float32) * 0.6).to(
        torch.bfloat16
    )
    out_q0 = sage_attn_hd128_bf16(q_zero, k_gen, v)
    assert torch.isfinite(out_q0).all()
    assert torch.allclose(out_q0.float(), v_mean_expected.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(out_q0.float(), _sdpa_fp32_ref(q_zero, k_gen, v), atol=2e-2, rtol=1e-2)

    # 2. General Q with constant-channel K (Smooth-K makes every K tile identically 0)
    q_gen = (torch.randn((1, 4, 65, SAGE_HEAD_DIM), device=device, dtype=torch.float32) * 0.6).to(
        torch.bfloat16
    )
    k_const = torch.full((1, 4, 130, SAGE_HEAD_DIM), 3.5, device=device, dtype=torch.bfloat16)
    out_kc = sage_attn_hd128_bf16(q_gen, k_const, v)
    assert torch.isfinite(out_kc).all()
    assert torch.allclose(out_kc.float(), v_mean_expected.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(out_kc.float(), _sdpa_fp32_ref(q_gen, k_const, v), atol=2e-2, rtol=1e-2)


@_REQUIRES_SM80_CUDA
def test_cuda_empty_dims_validation_errors_and_opcheck() -> None:
    device = torch.device("cuda")
    # Empty B, H, and Sq return matching empty outputs
    for shape in ((0, 4, 64, SAGE_HEAD_DIM), (1, 0, 64, SAGE_HEAD_DIM), (1, 4, 0, SAGE_HEAD_DIM)):
        qe = torch.empty(shape, dtype=torch.bfloat16, device=device)
        ke = torch.empty((shape[0], shape[1], 64, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
        assert sage_attn_hd128_bf16(qe, ke, ke).shape == qe.shape

    # Empty Sk actively overwrites pre-poisoned NaN output buffer to exact zeros
    q_ok = torch.randn((1, 2, 65, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    k_empty = torch.empty((1, 2, 0, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    ws_empty = SageAttnSM87Workspace(1, 2, 128, 128, device)
    out_poison = torch.full_like(q_ok, float("nan"))
    ws_empty.run(q_ok, k_empty, k_empty, out_poison)
    assert torch.equal(out_poison, torch.zeros_like(q_ok))

    # Validation checks run before empty-shape early return
    with pytest.raises(RuntimeError, match="head_dim must be 128"):
        sage_attn_hd128_bf16(
            torch.empty((1, 2, 0, 64), dtype=torch.bfloat16, device=device),
            torch.empty((1, 2, 16, 64), dtype=torch.bfloat16, device=device),
            torch.empty((1, 2, 16, 64), dtype=torch.bfloat16, device=device),
        )
    with pytest.raises(RuntimeError, match="CUDA"):
        sage_attn_hd128_bf16(q_ok.cpu(), q_ok.cpu(), q_ok.cpu())

    k_ok = torch.randn((1, 2, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    v_ok = torch.randn((1, 2, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)

    # Invalid valid_k_len dtype, numel, and device rejected on host
    with pytest.raises(RuntimeError, match="int32 or int64"):
        sage_attn_hd128_bf16(q_ok, k_ok, v_ok, valid_k_len=torch.tensor(64.0, dtype=torch.float32, device=device))
    with pytest.raises(RuntimeError, match="numel\\(\\) == 1"):
        sage_attn_hd128_bf16(q_ok, k_ok, v_ok, valid_k_len=torch.tensor([64, 64], dtype=torch.int32, device=device))
    with pytest.raises(RuntimeError, match="CUDA"):
        sage_attn_hd128_bf16(q_ok, k_ok, v_ok, valid_k_len=torch.tensor(64, dtype=torch.int32))

    # Storage overlap between out and v rejected on host
    q_sq128 = torch.randn((1, 2, 128, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="alias or overlap"):
        ws_empty.run(q_sq128, k_ok, v_ok, out=v_ok)

    # Pointer alignment checks (16B on q/k/v/q_q8/k_q8, 4B on out)
    flat_q = torch.empty(1 * 2 * 64 * SAGE_HEAD_DIM + 1, dtype=torch.bfloat16, device=device)
    q_unaligned = flat_q[1:].view(1, 2, 64, SAGE_HEAD_DIM)
    out_64 = torch.empty((1, 2, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ws_empty.run(q_unaligned, k_ok, v_ok, out_64)
    q_64 = torch.randn((1, 2, 64, SAGE_HEAD_DIM), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        ws_empty.run(q_64, k_ok, v_ok, q_unaligned)

    # torch.library.opcheck on the mutating custom op
    out = torch.empty_like(q_ok)
    q_q8 = torch.empty(q_ok.shape, dtype=torch.int8, device=device)
    k_q8 = torch.empty(k_ok.shape, dtype=torch.int8, device=device)
    q_scale = torch.empty((1, 2, 65), dtype=torch.float32, device=device)
    k_scale = torch.empty((1, 2, 2), dtype=torch.float32, device=device)
    k_mean = torch.empty((1, 2, SAGE_HEAD_DIM), dtype=torch.float32, device=device)
    vlen = torch.tensor(100, dtype=torch.int32, device=device)
    torch.library.opcheck(
        op_sage_attn_hd128_bf16_out,
        (q_ok, k_ok, v_ok, out, q_q8, k_q8, q_scale, k_scale, k_mean, vlen, None),
        test_utils=("test_schema", "test_faketensor"),
    )
