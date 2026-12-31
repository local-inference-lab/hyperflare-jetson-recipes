# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, packer, export, and SM80+ CUDA parity tests for SM87 INT8 TC GEMMs."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch

from hyperflare_jetson_recipes.components import sm87_int8tc
from hyperflare_jetson_recipes.components.sm87_int8tc import (
    _PACK_ROW_CHUNK,
    _pack_s4_split_half,
    op_q4_g128_w4a8_gemm_bf16_into,
    op_q8_pc_w8a8_gemm_bf16_into,
    op_quantize_per_row_s8_bf16_into,
    pack_q4_g128,
    pack_q8_pc,
    q4_g128_w4a8_gemm_bf16,
    q8_pc_w8a8_gemm_bf16,
    quantize_per_row_s8_bf16,
    unpack_q4_nibbles,
)

_HAS_SM80_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
_REQUIRES_SM80_CUDA = pytest.mark.skipif(
    not _HAS_SM80_CUDA, reason="Requires SM80+ CUDA GPU to execute sm87_int8tc_ops.cu"
)


# ---------------------------------------------------------------------------
# Test-Private Reference Implementations (CPU & CUDA safe via float64 matmul)
# ---------------------------------------------------------------------------


def _cosine_and_rel_l2(y_hat: torch.Tensor, y_ref: torch.Tensor) -> tuple[float, float]:
    a = y_hat.float().reshape(-1)
    b = y_ref.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    rel_l2 = ((a - b).norm() / (b.norm() + 1e-12)).item()
    return cos, rel_l2


def _quantize_per_row_s8_bf16_ref(
    x_bf16: torch.Tensor,
    smooth_inv_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    lead_shape = x_bf16.shape[:-1]
    k = x_bf16.shape[-1]
    x = x_bf16.reshape(-1, k).to(torch.float32)
    if smooth_inv_scale is not None:
        x = x * smooth_inv_scale.to(torch.float32).reshape(1, k)
    amax = x.abs().amax(dim=-1)
    x_scale = (amax * (1.0 / 127.0)).to(torch.float32)
    inv = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    x_q8 = torch.round(x * inv.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8)
    return x_q8.reshape(*lead_shape, k).contiguous(), x_scale.reshape(*lead_shape).contiguous()


def _q8_pc_w8a8_gemm_bf16_ref(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_q8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    lead_shape = x_q8.shape[:-1]
    x2d = x_q8.reshape(-1, x_q8.shape[-1]).to(torch.float64)
    xs1d = x_scale.reshape(-1).to(torch.float32)
    acc = torch.matmul(x2d, w_q8.to(torch.float64).t()).to(torch.float32)
    y = acc * (xs1d.unsqueeze(-1) * w_scale.to(torch.float32).unsqueeze(0))
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    return y.to(torch.bfloat16).reshape(*lead_shape, w_q8.shape[0]).contiguous()


def _q4_g128_w4a8_gemm_bf16_ref(
    x_q8: torch.Tensor,
    x_scale: torch.Tensor,
    w_qs: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    lead_shape = x_q8.shape[:-1]
    k = x_q8.shape[-1]
    x2d = x_q8.reshape(-1, k)
    xs1d = x_scale.reshape(-1).to(torch.float32)
    m = x2d.shape[0]
    n = w_qs.shape[0]
    num_groups = k // 128
    w_s8 = unpack_q4_nibbles(w_qs).reshape(n, num_groups, 128)
    x_g = x2d.reshape(m, num_groups, 128)
    ws_f = w_scales.to(torch.float32)
    f_acc = torch.zeros((m, n), dtype=torch.float32, device=x_q8.device)
    for g in range(num_groups):
        g_dot = torch.matmul(x_g[:, g, :].to(torch.float64), w_s8[:, g, :].to(torch.float64).t()).to(
            torch.float32
        )
        f_acc = f_acc + g_dot * ws_f[:, g].unsqueeze(0)
    y = f_acc * xs1d.unsqueeze(-1)
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    return y.to(torch.bfloat16).reshape(*lead_shape, n).contiguous()


# ---------------------------------------------------------------------------
# Unmocked CPU Packer, Contract, Loader, FakeTensor & torch.export Tests
# ---------------------------------------------------------------------------


def test_q4_split_half_roundtrip_exact():
    """Pack/unpack roundtrip preserves every integer in [-8, +7] across multiple K=32 blocks."""
    torch.manual_seed(0)
    n, k = 37, 256
    q_orig = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    packed_direct = _pack_s4_split_half(q_orig)
    assert packed_direct.shape == (n, k // 2)
    assert packed_direct.dtype == torch.uint8
    assert torch.equal(unpack_q4_nibbles(packed_direct), q_orig)

    # Exact scale=1.0 check on symmetric [-7, 7] group-128 blocks
    w_sym = torch.randint(-7, 8, (n, k), dtype=torch.int8).to(torch.float32)
    w_sym[:, 0] = 7.0
    w_sym[:, 1] = -7.0
    w_sym[:, 128] = 7.0
    w_sym[:, 129] = -7.0
    qs_exact, sc_exact = pack_q4_g128(w_sym, scale_dtype=torch.float16, mse_clip=False)
    assert sc_exact.shape == (n, k // 128) and sc_exact.dtype == torch.float16
    assert torch.equal(sc_exact.float(), torch.ones(n, k // 128, dtype=torch.float32))
    assert torch.equal(unpack_q4_nibbles(qs_exact), w_sym.to(torch.int8))


def test_chunked_packers_match_unchunked_across_chunk_boundaries():
    """Row-chunked packers (N > _PACK_ROW_CHUNK) produce bit-identical tensors to single-chunk packing."""
    torch.manual_seed(5)
    n = _PACK_ROW_CHUNK * 2 + 73
    k = 256
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)

    # Q8_PC chunked vs full-matrix formula
    wq8, ws8 = pack_q8_pc(w)
    wf = w.float()
    amax = wf.abs().amax(dim=-1)
    ws8_ref = amax * (1.0 / 127.0)
    inv = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    wq8_ref = torch.round(wf * inv.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8)
    assert torch.equal(wq8, wq8_ref)
    assert torch.equal(ws8, ws8_ref)

    # Q4_G128 chunked vs per-slice unchunked for both fp16 and bf16
    for sd in (torch.float16, torch.bfloat16):
        qs_all, sc_all = pack_q4_g128(w, scale_dtype=sd, mse_clip=True, mse_grid_steps=8)
        qs_tail, sc_tail = pack_q4_g128(w[_PACK_ROW_CHUNK:], scale_dtype=sd, mse_clip=True, mse_grid_steps=8)
        assert torch.equal(qs_all[_PACK_ROW_CHUNK:], qs_tail)
        assert torch.equal(sc_all[_PACK_ROW_CHUNK:], sc_tail)


def test_packer_and_unpacker_validation_errors():
    with pytest.raises(ValueError, match="2D"):
        pack_q8_pc(torch.randn(128))
    with pytest.raises(ValueError, match="multiple of 32"):
        pack_q8_pc(torch.randn(16, 48))
    with pytest.raises(ValueError, match="multiple of 32"):
        pack_q8_pc(torch.randn(16, 0))
    with pytest.raises(ValueError, match="2D"):
        pack_q4_g128(torch.randn(128))
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        pack_q4_g128(torch.randn(16, 128), scale_dtype=torch.float32)
    with pytest.raises(ValueError, match="multiple of 128"):
        pack_q4_g128(torch.randn(16, 96))
    with pytest.raises(ValueError, match="multiple of 128"):
        pack_q4_g128(torch.randn(16, 0))
    with pytest.raises(ValueError, match="uint8"):
        unpack_q4_nibbles(torch.zeros((8, 16), dtype=torch.int8))
    with pytest.raises(ValueError, match="multiple of 16"):
        unpack_q4_nibbles(torch.zeros((8, 12), dtype=torch.uint8))


def test_smooth_inv_scale_packer_accuracy_recovers_outliers():
    """Verify per-channel SmoothQuant scaling paired with pack_q8_pc suppresses activation outliers."""
    torch.manual_seed(7)
    m, n, k = 64, 128, 256
    act_ch_scale = torch.ones(k)
    act_ch_scale[:4] = 32.0
    x = (torch.randn(m, k) * act_ch_scale).to(torch.bfloat16)
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    y_ref = (x.float() @ w.float().t()).to(torch.bfloat16)

    xq_raw, xs_raw = _quantize_per_row_s8_bf16_ref(x)
    wq_raw, ws_raw = pack_q8_pc(w)
    y_raw = _q8_pc_w8a8_gemm_bf16_ref(xq_raw, xs_raw, wq_raw, ws_raw)
    _, rel_raw = _cosine_and_rel_l2(y_raw, y_ref)

    smooth_scale = act_ch_scale.pow(0.70)
    smooth_inv = (1.0 / smooth_scale).contiguous()
    xq_sq, xs_sq = _quantize_per_row_s8_bf16_ref(x, smooth_inv_scale=smooth_inv)
    wq_sq, ws_sq = pack_q8_pc(w.float() * smooth_scale.unsqueeze(0))
    y_sq = _q8_pc_w8a8_gemm_bf16_ref(xq_sq, xs_sq, wq_sq, ws_sq)
    cos_sq, rel_sq = _cosine_and_rel_l2(y_sq, y_ref)

    assert rel_sq < rel_raw * 0.5
    assert cos_sq > 0.9998


def test_ext_loader_checks_source_sha256_and_falls_back_to_jit(monkeypatch):
    """Prebuilt extension is accepted only when SOURCE_SHA256 matches packaged csrc; otherwise JIT runs."""
    src = Path(sm87_int8tc.__file__).resolve().parents[1] / "csrc" / "sm87_int8tc_ops.cu"
    expected_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    # 1. Matching SOURCE_SHA256 prebuilt module is returned without JIT
    good_mod = types.SimpleNamespace(SOURCE_SHA256=expected_sha)
    jit_calls: list[dict] = []
    monkeypatch.setattr(importlib, "import_module", lambda name: good_mod)
    monkeypatch.setattr(sm87_int8tc, "load_cpp_extension", lambda **kw: jit_calls.append(kw) or "jit")
    sm87_int8tc._sm87_int8tc_ext.cache_clear()
    try:
        assert sm87_int8tc._sm87_int8tc_ext() is good_mod
        assert jit_calls == []

        # 2. Stale/mismatched SOURCE_SHA256 falls back to load_cpp_extension
        stale_mod = types.SimpleNamespace(SOURCE_SHA256="0" * 64)
        monkeypatch.setitem(sys.modules, sm87_int8tc._EXT_NAME, stale_mod)
        monkeypatch.setattr(importlib, "import_module", lambda name: stale_mod)
        sm87_int8tc._sm87_int8tc_ext.cache_clear()
        assert sm87_int8tc._sm87_int8tc_ext() == "jit"
        assert len(jit_calls) == 1
        assert jit_calls[0]["sources"] == [str(src)]

        # 3. Missing prebuilt module (ImportError) falls back to load_cpp_extension
        def _raise_import(name: str):
            raise ImportError(name)

        monkeypatch.setattr(importlib, "import_module", _raise_import)
        sm87_int8tc._sm87_int8tc_ext.cache_clear()
        assert sm87_int8tc._sm87_int8tc_ext() == "jit"
        assert len(jit_calls) == 2
    finally:
        sm87_int8tc._sm87_int8tc_ext.cache_clear()


def test_custom_ops_registered_fake_tensor_and_torch_export():
    """Verify custom_op schemas, FakeTensor propagation, and torch.export tracing."""
    assert hasattr(torch.ops.sm87_int8tc, "quantize_per_row_s8_bf16_into")
    assert hasattr(torch.ops.sm87_int8tc, "q8_pc_w8a8_gemm_bf16_into")
    assert hasattr(torch.ops.sm87_int8tc, "q4_g128_w4a8_gemm_bf16_into")

    class _ExportMod(torch.nn.Module):
        def forward(self, x, smooth, wq8, ws8, wqs, wsc, bias):
            xq, xs = quantize_per_row_s8_bf16(x, smooth_inv_scale=smooth)
            return q8_pc_w8a8_gemm_bf16(xq, xs, wq8, ws8, bias), q4_g128_w4a8_gemm_bf16(
                xq, xs, wqs, wsc, bias
            )

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((2, 17, 256), dtype=torch.bfloat16)
        smooth = torch.empty((256,), dtype=torch.float32)
        wq8 = torch.empty((64, 256), dtype=torch.int8)
        ws8 = torch.empty((64,), dtype=torch.float32)
        wqs = torch.empty((64, 128), dtype=torch.uint8)
        wsc = torch.empty((64, 2), dtype=torch.float16)
        bias = torch.empty((64,), dtype=torch.bfloat16)

        xq, xs = quantize_per_row_s8_bf16(x, smooth_inv_scale=smooth)
        assert xq.shape == (2, 17, 256) and xq.dtype == torch.int8
        assert xs.shape == (2, 17) and xs.dtype == torch.float32

        y8 = q8_pc_w8a8_gemm_bf16(xq, xs, wq8, ws8, bias)
        assert y8.shape == (2, 17, 64) and y8.dtype == torch.bfloat16

        y4 = q4_g128_w4a8_gemm_bf16(xq, xs, wqs, wsc, bias)
        assert y4.shape == (2, 17, 64) and y4.dtype == torch.bfloat16

        ep = torch.export.export(
            _ExportMod(),
            (torch.empty((8, 256), dtype=torch.bfloat16), smooth, wq8, ws8, wqs, wsc, bias),
        )
        graph_str = str(ep.graph)
        assert "sm87_int8tc.quantize_per_row_s8_bf16_into.default" in graph_str
        assert "sm87_int8tc.q8_pc_w8a8_gemm_bf16_into.default" in graph_str
        assert "sm87_int8tc.q4_g128_w4a8_gemm_bf16_into.default" in graph_str


# ---------------------------------------------------------------------------
# Unmocked SM80+ CUDA Kernel Parity, Edge-Case & CUDAGraph Tests
# ---------------------------------------------------------------------------


@_REQUIRES_SM80_CUDA
@pytest.mark.parametrize("k", [16, 33, 128, 256, 391])
@pytest.mark.parametrize("with_smooth", [False, True])
def test_cuda_quantize_per_row_s8_parity(k: int, with_smooth: bool):
    """Exercise vectorized (K%8==0) and scalar tail (K%8!=0) paths, zero rows, and 3D inputs."""
    torch.manual_seed(k * 10 + int(with_smooth))
    x = torch.randn(2, 17, k, dtype=torch.bfloat16, device="cuda")
    x[0, 3].zero_()
    smooth = (torch.rand(k, dtype=torch.float32, device="cuda") + 0.25) if with_smooth else None

    xq, xs = quantize_per_row_s8_bf16(x, smooth_inv_scale=smooth)
    xq_ref, xs_ref = _quantize_per_row_s8_bf16_ref(x, smooth_inv_scale=smooth)

    assert xq.shape == (2, 17, k) and xq.dtype == torch.int8
    assert xs.shape == (2, 17) and xs.dtype == torch.float32
    assert (xq[0, 3] == 0).all() and xs[0, 3].item() == 0.0
    assert torch.allclose(xs, xs_ref, atol=1e-5, rtol=1e-4)
    # --use_fast_math reciprocal may differ by at most 1 LSB on half-way ties
    assert (xq.to(torch.int16) - xq_ref.to(torch.int16)).abs().max().item() <= 1

    # 2B-unaligned contiguous BF16 view with K % 8 == 0 exercises the scalar fallback path
    if k % 8 == 0:
        flat = torch.empty(17 * k + 1, dtype=torch.bfloat16, device="cuda")
        x_unaligned = flat[1:].view(17, k)
        x_unaligned.copy_(x[0])
        assert (x_unaligned.data_ptr() & 15) == 2
        xq_u = torch.empty((17, k), dtype=torch.int8, device="cuda")
        xs_u = torch.empty((17,), dtype=torch.float32, device="cuda")
        op_quantize_per_row_s8_bf16_into(x_unaligned, smooth, xq_u, xs_u)
        assert torch.allclose(xs_u, xs_ref[0], atol=1e-5, rtol=1e-4)
        assert (xq_u.to(torch.int16) - xq_ref[0].to(torch.int16)).abs().max().item() <= 1


@_REQUIRES_SM80_CUDA
@pytest.mark.parametrize(
    ("m", "n", "k", "bias_dtype"),
    [
        (1, 33, 32, None),
        (17, 65, 96, torch.bfloat16),
        (64, 128, 160, torch.float32),
        (64, 128, 352, torch.bfloat16),
        (96, 130, 256, torch.bfloat16),
        (131, 259, 384, torch.float32),
        (128, 256, 512, None),
    ],
)
def test_cuda_q8_pc_w8a8_gemm_parity(m: int, n: int, k: int, bias_dtype: torch.dtype | None):
    torch.manual_seed(m * 1000 + n * 10 + k)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.bfloat16)
    bias = (torch.randn(n, device="cuda") * 0.1).to(bias_dtype) if bias_dtype is not None else None

    xq, xs = quantize_per_row_s8_bf16(x)
    wq8, ws8 = pack_q8_pc(w)
    y = q8_pc_w8a8_gemm_bf16(xq, xs, wq8, ws8, bias)
    y_ref = _q8_pc_w8a8_gemm_bf16_ref(xq, xs, wq8, ws8, bias)
    y_fp32 = (x.float() @ w.float().t()) + (bias.float().unsqueeze(0) if bias is not None else 0.0)

    assert torch.allclose(y.float(), y_ref.float(), atol=2e-2, rtol=1e-2)
    cos, rel_l2 = _cosine_and_rel_l2(y, y_fp32)
    assert cos > 0.9995 and rel_l2 < 0.03


@_REQUIRES_SM80_CUDA
@pytest.mark.parametrize(
    ("m", "n", "k", "scale_dtype", "bias_dtype"),
    [
        (1, 33, 128, torch.float16, None),
        (17, 65, 256, torch.bfloat16, torch.bfloat16),
        (64, 128, 384, torch.float16, torch.float32),
        (96, 130, 512, torch.bfloat16, None),
        (131, 259, 384, torch.float16, torch.bfloat16),
    ],
)
def test_cuda_q4_g128_w4a8_gemm_parity(
    m: int, n: int, k: int, scale_dtype: torch.dtype, bias_dtype: torch.dtype | None
):
    torch.manual_seed(m * 1000 + n * 10 + k)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.bfloat16)
    bias = (torch.randn(n, device="cuda") * 0.1).to(bias_dtype) if bias_dtype is not None else None

    xq, xs = quantize_per_row_s8_bf16(x)
    wqs, wsc = pack_q4_g128(w, scale_dtype=scale_dtype, mse_clip=True)
    y = q4_g128_w4a8_gemm_bf16(xq, xs, wqs, wsc, bias)
    y_ref = _q4_g128_w4a8_gemm_bf16_ref(xq, xs, wqs, wsc, bias)
    y_fp32 = (x.float() @ w.float().t()) + (bias.float().unsqueeze(0) if bias is not None else 0.0)

    assert torch.allclose(y.float(), y_ref.float(), atol=2e-2, rtol=1e-2)
    cos, _ = _cosine_and_rel_l2(y, y_fp32)
    assert cos > 0.990


@_REQUIRES_SM80_CUDA
def test_cuda_unaligned_out_view_and_3d_inputs():
    """Verify 4B-unaligned contiguous BF16 output slices and 3D inputs execute safely."""
    torch.manual_seed(42)
    x = torch.randn(2, 16, 256, dtype=torch.bfloat16, device="cuda")
    w = (torch.randn(64, 256, device="cuda") * 0.05).to(torch.bfloat16)
    xq, xs = quantize_per_row_s8_bf16(x)
    wq8, ws8 = pack_q8_pc(w)
    wqs, wsc = pack_q4_g128(w, scale_dtype=torch.float16)

    # 3D wrapper parity
    assert torch.allclose(
        q8_pc_w8a8_gemm_bf16(xq, xs, wq8, ws8).float(),
        _q8_pc_w8a8_gemm_bf16_ref(xq, xs, wq8, ws8).float(),
        atol=2e-2,
        rtol=1e-2,
    )
    assert torch.allclose(
        q4_g128_w4a8_gemm_bf16(xq, xs, wqs, wsc).float(),
        _q4_g128_w4a8_gemm_bf16_ref(xq, xs, wqs, wsc).float(),
        atol=2e-2,
        rtol=1e-2,
    )

    # 2-byte-offset (4B-unaligned) contiguous output view with even N=64
    flat = torch.empty(32 * 64 + 1, dtype=torch.bfloat16, device="cuda")
    out_unaligned = flat[1:].view(32, 64)
    assert (out_unaligned.data_ptr() & 3) == 2
    xq2d = xq.reshape(32, 256)
    xs1d = xs.reshape(32)
    op_q8_pc_w8a8_gemm_bf16_into(xq2d, xs1d, wq8, ws8, None, out_unaligned)
    assert torch.allclose(
        out_unaligned.float(), _q8_pc_w8a8_gemm_bf16_ref(xq2d, xs1d, wq8, ws8).float(), atol=2e-2, rtol=1e-2
    )
    op_q4_g128_w4a8_gemm_bf16_into(xq2d, xs1d, wqs, wsc, None, out_unaligned)
    assert torch.allclose(
        out_unaligned.float(), _q4_g128_w4a8_gemm_bf16_ref(xq2d, xs1d, wqs, wsc).float(), atol=2e-2, rtol=1e-2
    )


@_REQUIRES_SM80_CUDA
def test_cuda_host_validation_guards_and_empty_m():
    """Verify host validation guards (2D rank, 16-byte alignment, K > 0) and empty M=0 early return."""
    # M == 0 early return across quantize, q8_pc, and q4_g128
    x0 = torch.empty((0, 128), dtype=torch.bfloat16, device="cuda")
    xq0, xs0 = quantize_per_row_s8_bf16(x0)
    assert xq0.shape == (0, 128) and xs0.shape == (0,)
    wq8 = torch.zeros((64, 128), dtype=torch.int8, device="cuda")
    ws8 = torch.ones((64,), dtype=torch.float32, device="cuda")
    wqs = torch.zeros((64, 64), dtype=torch.uint8, device="cuda")
    wsc = torch.ones((64, 1), dtype=torch.float16, device="cuda")
    y8_0 = q8_pc_w8a8_gemm_bf16(xq0, xs0, wq8, ws8)
    y4_0 = q4_g128_w4a8_gemm_bf16(xq0, xs0, wqs, wsc)
    assert y8_0.shape == (0, 64) and y8_0.dtype == torch.bfloat16
    assert y4_0.shape == (0, 64) and y4_0.dtype == torch.bfloat16

    # K == 0 rejected across quantize, q8_pc, and q4_g128
    with pytest.raises(RuntimeError, match="K must be positive"):
        quantize_per_row_s8_bf16(torch.empty((4, 0), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(RuntimeError, match="K must be positive"):
        q8_pc_w8a8_gemm_bf16(
            torch.empty((4, 0), dtype=torch.int8, device="cuda"),
            torch.ones((4,), dtype=torch.float32, device="cuda"),
            torch.empty((64, 0), dtype=torch.int8, device="cuda"),
            ws8,
        )
    with pytest.raises(RuntimeError, match="K must be positive"):
        q4_g128_w4a8_gemm_bf16(
            torch.empty((4, 0), dtype=torch.int8, device="cuda"),
            torch.ones((4,), dtype=torch.float32, device="cuda"),
            torch.empty((64, 0), dtype=torch.uint8, device="cuda"),
            torch.empty((64, 0), dtype=torch.float16, device="cuda"),
        )

    # 3D zero-trailing x_q8 must be rejected instead of writing OOB
    x = torch.randn((4, 128), dtype=torch.bfloat16, device="cuda")
    bad_xq = torch.empty((4, 128, 0), dtype=torch.int8, device="cuda")
    xs = torch.empty((4,), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="2D"):
        op_quantize_per_row_s8_bf16_into(x, None, bad_xq, xs)

    # 16-byte unaligned x_q8, w_q8, and w_qs must be rejected on host
    buf = torch.zeros(4 * 128 + 1, dtype=torch.int8, device="cuda")
    unaligned_xq = buf[1:].view(4, 128)
    aligned_xq = torch.zeros((4, 128), dtype=torch.int8, device="cuda")
    out = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op_q8_pc_w8a8_gemm_bf16_into(unaligned_xq, xs, wq8, ws8, None, out)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op_q4_g128_w4a8_gemm_bf16_into(unaligned_xq, xs, wqs, wsc, None, out)

    wq8_buf = torch.zeros(64 * 128 + 1, dtype=torch.int8, device="cuda")
    unaligned_wq8 = wq8_buf[1:].view(64, 128)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op_q8_pc_w8a8_gemm_bf16_into(aligned_xq, xs, unaligned_wq8, ws8, None, out)

    wqs_buf = torch.zeros(64 * 64 + 1, dtype=torch.uint8, device="cuda")
    unaligned_wqs = wqs_buf[1:].view(64, 64)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op_q4_g128_w4a8_gemm_bf16_into(aligned_xq, xs, unaligned_wqs, wsc, None, out)

    # Non-CUDA tensor rejected (no silent CPU fallback)
    with pytest.raises(RuntimeError, match="CUDA"):
        quantize_per_row_s8_bf16(torch.randn((4, 128), dtype=torch.bfloat16))


@_REQUIRES_SM80_CUDA
def test_cuda_graph_capture_and_replay():
    """Verify zero-allocation CUDA-graph capture & replay after warming dynamic SMEM attribute."""
    torch.manual_seed(99)
    m, n, k = 64, 128, 256
    x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    w = (torch.randn((n, k), device="cuda") * 0.05).to(torch.bfloat16)
    wq8, ws8 = pack_q8_pc(w)
    wqs, wsc = pack_q4_g128(w, scale_dtype=torch.float16)
    xq_buf = torch.empty((m, k), dtype=torch.int8, device="cuda")
    xs_buf = torch.empty((m,), dtype=torch.float32, device="cuda")
    y8_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    y4_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

    # Warmup outside capture (configures q4_g128 max dynamic SMEM attribute once)
    op_quantize_per_row_s8_bf16_into(x_buf, None, xq_buf, xs_buf)
    op_q8_pc_w8a8_gemm_bf16_into(xq_buf, xs_buf, wq8, ws8, None, y8_buf)
    op_q4_g128_w4a8_gemm_bf16_into(xq_buf, xs_buf, wqs, wsc, None, y4_buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        op_quantize_per_row_s8_bf16_into(x_buf, None, xq_buf, xs_buf)
        op_q8_pc_w8a8_gemm_bf16_into(xq_buf, xs_buf, wq8, ws8, None, y8_buf)
        op_q4_g128_w4a8_gemm_bf16_into(xq_buf, xs_buf, wqs, wsc, None, y4_buf)

    # Mutate input in-place and replay
    x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    x_buf.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()

    xq_e, xs_e = quantize_per_row_s8_bf16(x_new)
    y8_e = q8_pc_w8a8_gemm_bf16(xq_e, xs_e, wq8, ws8)
    y4_e = q4_g128_w4a8_gemm_bf16(xq_e, xs_e, wqs, wsc)
    assert torch.equal(y8_buf, y8_e)
    assert torch.equal(y4_buf, y4_e)
