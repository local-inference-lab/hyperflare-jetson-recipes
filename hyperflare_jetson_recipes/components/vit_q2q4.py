# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q2_K16 (2.625 bpp) and Q4_A64 (4.50 bpp) asymmetric GPTQ vision projections."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load as load_cpp_extension

from ignition.preparation.persistent import persistent_empty

from .ptq1_0_linear import PTQ1Workspace


@lru_cache(maxsize=1)
def _vit_q2q4_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "vit_q2q4_ops.cu"
    return load_cpp_extension(
        name="hyperflare_vit_q2q4_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )


@torch.library.custom_op("bonsai::q2_k16_dequant_bf16", mutates_args=("out",))
def op_q2_k16_dequant_bf16(
    qs: torch.Tensor,
    sc_m: torch.Tensor,
    sb_scales: torch.Tensor,
    out: torch.Tensor,
    n_sb: int,
) -> None:
    _vit_q2q4_ext().q2_k16_dequant_bf16(qs, sc_m, sb_scales, out, n_sb)


@torch.library.custom_op("bonsai::q4_a64_dequant_bf16", mutates_args=("out",))
def op_q4_a64_dequant_bf16(
    qs: torch.Tensor,
    dm: torch.Tensor,
    out: torch.Tensor,
    n_b64: int,
) -> None:
    _vit_q2q4_ext().q4_a64_dequant_bf16(qs, dm, out, n_b64)


@torch.library.custom_op("bonsai::vit_bias_add_inplace_bf16", mutates_args=("x",))
def op_vit_bias_add_inplace_bf16(x: torch.Tensor, bias: torch.Tensor) -> None:
    _vit_q2q4_ext().vit_bias_add_inplace_bf16(x, bias)


@torch.library.custom_op("bonsai::vit_rope_pad_72_to_128_bf16", mutates_args=("dst_pad",))
def op_vit_rope_pad_72_to_128_bf16(
    src: torch.Tensor,
    bias: torch.Tensor,
    cos_buf: torch.Tensor,
    sin_buf: torch.Tensor,
    dst_pad: torch.Tensor,
    apply_rope: bool,
) -> None:
    _vit_q2q4_ext().vit_rope_pad_72_to_128_bf16(src, bias, cos_buf, sin_buf, dst_pad, apply_rope)


@dataclass
class Q2K16Weight:
    name: str
    qs: torch.Tensor         # persistent int32 [N * n_sb * 16]
    sc_m: torch.Tensor       # persistent uint8 [N * n_sb * 16]
    sb_scales: torch.Tensor  # persistent float16 [N * n_sb * 2]
    out_features: int
    in_features: int
    n_sb: int

    @property
    def nbytes(self) -> int:
        return self.qs.nbytes + self.sc_m.nbytes + self.sb_scales.nbytes


@dataclass
class Q4A64Weight:
    name: str
    qs: torch.Tensor         # persistent int32 [N * n_b64 * 8]
    dm: torch.Tensor         # persistent float16 [N * n_b64 * 2]
    out_features: int
    in_features: int
    n_b64: int

    @property
    def nbytes(self) -> int:
        return self.qs.nbytes + self.dm.nbytes


def _als_group_asym(
    g: torch.Tensor,
    h: torch.Tensor | None,
    n_levels: int,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation-weighted alternating least squares for asymmetric uniform quantization."""
    max_q = float(n_levels - 1)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    d = ((mx - mn) / max_q).clamp_min(1e-8)
    m = mn
    if h is None:
        gm = g.mean(dim=-1, keepdim=True)
        for _ in range(iters):
            q = torch.clamp(torch.round((g - m) / d), 0.0, max_q)
            qm = q.mean(dim=-1, keepdim=True)
            qd = q - qm
            denom = (qd * qd).sum(dim=-1, keepdim=True)
            d = torch.where(denom > 1e-8, ((g - gm) * qd).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8), d).clamp_min(1e-8)
            m = gm - d * qm
    else:
        hw = h / h.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        gm = (hw * g).sum(dim=-1, keepdim=True)
        for _ in range(iters):
            q = torch.clamp(torch.round((g - m) / d), 0.0, max_q)
            qm = (hw * q).sum(dim=-1, keepdim=True)
            qd = q - qm
            denom = (hw * qd * qd).sum(dim=-1, keepdim=True)
            d = torch.where(denom > 1e-10, (hw * (g - gm) * qd).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-10), d).clamp_min(1e-8)
            m = gm - d * qm
    return d, m


def _compute_hinv_upper(H: torch.Tensor, K_pad: int, damp: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Cholesky factor U of damped H^-1 on CPU LAPACK (portable across JetPack cuSOLVER)."""
    K = H.shape[0]
    Hf = H.detach().float().cpu().clone()
    dead = torch.diag(Hf) <= 0
    Hf[dead, dead] = 1.0
    if K_pad != K:
        Hpad = torch.eye(K_pad, dtype=torch.float32)
        Hpad[:K, :K] = Hf
        Hf = Hpad
    diag = torch.diag(Hf).clone()
    d_mean = diag[:K].mean().clamp_min(1e-6)
    Hf.diagonal().add_(damp * d_mean)
    L = torch.linalg.cholesky(Hf)
    Hinv = torch.cholesky_inverse(L)
    Hinv_U = torch.linalg.cholesky(Hinv, upper=True).to(device=H.device, dtype=torch.float32)
    return Hinv_U, diag.to(device=H.device, dtype=torch.float32)


@torch.no_grad()
def quantize_q2_k16_gptq_persistent(
    w_bf16: torch.Tensor,
    H: torch.Tensor | None,
    name: str,
    *,
    damp: float = 0.02,
) -> Q2K16Weight:
    """Quantize BF16 weight [N, K] into persistent Q2_K16 (2.625 bpp) with optional GPTQ Hessian."""
    device = w_bf16.device
    N, K = w_bf16.shape
    n_sb = (K + 255) // 256
    K_pad = n_sb * 256
    W = F.pad(w_bf16.float(), (0, K_pad - K)) if K_pad != K else w_bf16.float().clone()

    Hinv_U, h_diag = (_compute_hinv_upper(H, K_pad, damp=damp) if H is not None else (None, None))

    q_all = torch.empty((N, n_sb, 16, 16), dtype=torch.uint8, device=device)
    dq_all = torch.empty((N, n_sb, 16), dtype=torch.uint8, device=device)
    mq_all = torch.empty((N, n_sb, 16), dtype=torch.int8, device=device)
    sb_all = torch.empty((N, n_sb, 2), dtype=torch.float16, device=device)

    for sb_idx in range(n_sb):
        b0 = sb_idx * 256
        b1 = b0 + 256
        W_blk = W[:, b0:b1].clone()
        g0 = W_blk.view(N, 16, 16)
        h0 = h_diag[b0:b1].view(1, 16, 16) if h_diag is not None else None
        d, m = _als_group_asym(g0, h0, 4, iters=5)

        d_sb_f16 = (d.amax(dim=-2, keepdim=True) / 15.0).clamp_min(1e-8).to(torch.float16)
        m_sb_f16 = (m.abs().amax(dim=-2, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16)
        d_sb = d_sb_f16.float().clamp_min(1e-8)
        m_sb = m_sb_f16.float().clamp_min(1e-8)

        dq_i = torch.clamp(torch.round(d / d_sb), 0.0, 15.0)
        mq_i = torch.clamp(torch.round(m / m_sb), -7.0, 7.0)
        d_q = (dq_i * d_sb).clamp_min(1e-8)
        m_q = mq_i * m_sb

        sb_all[:, sb_idx, 0] = d_sb_f16.view(N)
        sb_all[:, sb_idx, 1] = m_sb_f16.view(N)
        dq_all[:, sb_idx, :] = dq_i.view(N, 16).to(torch.uint8)
        mq_all[:, sb_idx, :] = mq_i.view(N, 16).to(torch.int8)

        if Hinv_U is None:
            q_sb = torch.clamp(torch.round((g0 - m_q) / d_q), 0.0, 3.0).to(torch.uint8)
            q_all[:, sb_idx, :, :] = q_sb
        else:
            Err_blk = torch.empty_like(W_blk)
            Hinv_blk = Hinv_U[b0:b1, b0:b1]
            d_2d = d_q.view(N, 16)
            m_2d = m_q.view(N, 16)
            for j in range(256):
                gi = j >> 4
                wj = W_blk[:, j]
                dj = d_2d[:, gi]
                mj = m_2d[:, gi]
                qi = torch.clamp(torch.round((wj - mj) / dj), 0.0, 3.0)
                q_all[:, sb_idx, gi, j & 15] = qi.to(torch.uint8)
                qj = qi * dj + mj
                err = (wj - qj) / Hinv_blk[j, j]
                Err_blk[:, j] = err
                if j + 1 < 256:
                    W_blk[:, j + 1 :] -= err[:, None] * Hinv_blk[j, j + 1 :][None, :]
            if b1 < K_pad:
                W[:, b1:] -= Err_blk @ Hinv_U[b0:b1, b1:]

    total_g16 = N * n_sb * 16
    qs = persistent_empty((total_g16,), torch.int32, device)
    sc_m = persistent_empty((total_g16,), torch.uint8, device)
    sb_scales = persistent_empty((N * n_sb * 2,), torch.float16, device)
    cur = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    if cur != default:
        cur.wait_stream(default)
    sb_scales.copy_(sb_all.reshape(-1))
    _vit_q2q4_ext().pack_q2_k16(
        q_all.contiguous(),
        dq_all.contiguous(),
        mq_all.contiguous(),
        qs,
        sc_m,
    )
    del W, Hinv_U, h_diag, q_all, dq_all, mq_all, sb_all
    return Q2K16Weight(name=name, qs=qs, sc_m=sc_m, sb_scales=sb_scales, out_features=N, in_features=K, n_sb=n_sb)


@torch.no_grad()
def quantize_q4_a64_gptq_persistent(
    w_bf16: torch.Tensor,
    H: torch.Tensor | None,
    name: str,
    *,
    damp: float = 0.02,
) -> Q4A64Weight:
    """Quantize BF16 weight [N, K] into persistent Q4_A64 (4.50 bpp) with optional GPTQ Hessian."""
    device = w_bf16.device
    N, K = w_bf16.shape
    n_b64 = (K + 63) // 64
    K_pad = n_b64 * 64
    W = F.pad(w_bf16.float(), (0, K_pad - K)) if K_pad != K else w_bf16.float().clone()

    Hinv_U, h_diag = (_compute_hinv_upper(H, K_pad, damp=damp) if H is not None else (None, None))

    q_all = torch.empty((N, n_b64, 64), dtype=torch.uint8, device=device)
    dm_all = torch.empty((N, n_b64, 2), dtype=torch.float16, device=device)

    for b_idx in range(n_b64):
        b0 = b_idx * 64
        b1 = b0 + 64
        W_blk = W[:, b0:b1].clone()
        g0 = W_blk.view(N, 1, 64)
        h0 = h_diag[b0:b1].view(1, 1, 64) if h_diag is not None else None
        d, m = _als_group_asym(g0, h0, 16, iters=3)
        d_f16 = d.view(N).clamp_min(1e-8).to(torch.float16)
        m_f16 = m.view(N).to(torch.float16)
        d_q = d_f16.float().clamp_min(1e-8)
        m_q = m_f16.float()
        dm_all[:, b_idx, 0] = d_f16
        dm_all[:, b_idx, 1] = m_f16

        if Hinv_U is None:
            q_b = torch.clamp(torch.round((W_blk - m_q[:, None]) / d_q[:, None]), 0.0, 15.0).to(torch.uint8)
            q_all[:, b_idx, :] = q_b
        else:
            Err_blk = torch.empty_like(W_blk)
            Hinv_blk = Hinv_U[b0:b1, b0:b1]
            for j in range(64):
                wj = W_blk[:, j]
                qi = torch.clamp(torch.round((wj - m_q) / d_q), 0.0, 15.0)
                q_all[:, b_idx, j] = qi.to(torch.uint8)
                qj = qi * d_q + m_q
                err = (wj - qj) / Hinv_blk[j, j]
                Err_blk[:, j] = err
                if j + 1 < 64:
                    W_blk[:, j + 1 :] -= err[:, None] * Hinv_blk[j, j + 1 :][None, :]
            if b1 < K_pad:
                W[:, b1:] -= Err_blk @ Hinv_U[b0:b1, b1:]

    qs = persistent_empty((N * n_b64 * 8,), torch.int32, device)
    dm = persistent_empty((N * n_b64 * 2,), torch.float16, device)
    cur = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    if cur != default:
        cur.wait_stream(default)
    dm.copy_(dm_all.reshape(-1))
    _vit_q2q4_ext().pack_q4_a64(q_all.contiguous(), qs)
    del W, Hinv_U, h_diag, q_all, dm_all
    return Q4A64Weight(name=name, qs=qs, dm=dm, out_features=N, in_features=K, n_b64=n_b64)


class Q2K16Linear:
    """Chunked Q2_K16 -> BF16 dequantization + plain cuBLAS mm + in-place bias (avoids cuBLASLt)."""

    def __init__(
        self,
        weight: Q2K16Weight,
        *,
        workspace: PTQ1Workspace,
        bias: torch.Tensor | None = None,
    ):
        self.weight = weight
        self.workspace = workspace
        self.bias = bias

    def project_slice(
        self,
        x: torch.Tensor,
        start_row: int,
        end_row: int,
        *,
        apply_bias: bool = True,
    ) -> torch.Tensor:
        w = self.weight
        K, n_sb = w.in_features, w.n_sb
        rows = end_row - start_row
        g16_per_row = n_sb * 16
        sc_per_row = n_sb * 2
        w_bf16 = torch.empty((rows, K), dtype=torch.bfloat16, device=x.device)
        op_q2_k16_dequant_bf16(
            w.qs[start_row * g16_per_row : end_row * g16_per_row],
            w.sc_m[start_row * g16_per_row : end_row * g16_per_row],
            w.sb_scales[start_row * sc_per_row : end_row * sc_per_row],
            w_bf16,
            n_sb,
        )
        out = torch.mm(x, w_bf16.t())
        if apply_bias and self.bias is not None:
            op_vit_bias_add_inplace_bf16(out, self.bias[start_row:end_row].contiguous())
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        N, K, n_sb = w.out_features, w.in_features, w.n_sb
        # Cap w_bf16 <= 9.5 MiB so all 108 ViT block projections stay single-shot (1 dequant + 1 mm)
        # while fitting (w_bf16 9.46 MiB + mlp_half 8.41 MiB = 17.87 MiB) inside one 20 MiB graph_pool slab.
        max_elems = min(self.workspace.max_dequant_elems, 5_000_000)
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_q2_k16_dequant_bf16(w.qs, w.sc_m, w.sb_scales, w_bf16, n_sb)
            out = torch.mm(x, w_bf16.t())
            if self.bias is not None:
                op_vit_bias_add_inplace_bf16(out, self.bias)
            return out

        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        g16_per_row = n_sb * 16
        sc_per_row = n_sb * 2
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q2_k16_dequant_bf16(
                w.qs[start * g16_per_row : end * g16_per_row],
                w.sc_m[start * g16_per_row : end * g16_per_row],
                w.sb_scales[start * sc_per_row : end * sc_per_row],
                w_view,
                n_sb,
            )
            chunks.append(torch.mm(x, w_view.t()))
        out = torch.cat(chunks, dim=1)
        if self.bias is not None:
            op_vit_bias_add_inplace_bf16(out, self.bias)
        return out


class Q4A64Linear:
    """Chunked Q4_A64 -> BF16 dequantization + plain cuBLAS mm + in-place bias (avoids cuBLASLt)."""

    def __init__(
        self,
        weight: Q4A64Weight,
        *,
        workspace: PTQ1Workspace,
        bias: torch.Tensor | None = None,
    ):
        self.weight = weight
        self.workspace = workspace
        self.bias = bias

    def project_slice(
        self,
        x: torch.Tensor,
        start_row: int,
        end_row: int,
        *,
        apply_bias: bool = True,
    ) -> torch.Tensor:
        w = self.weight
        K, n_b64 = w.in_features, w.n_b64
        rows = end_row - start_row
        g8_per_row = n_b64 * 8
        dm_per_row = n_b64 * 2
        w_bf16 = torch.empty((rows, K), dtype=torch.bfloat16, device=x.device)
        op_q4_a64_dequant_bf16(
            w.qs[start_row * g8_per_row : end_row * g8_per_row],
            w.dm[start_row * dm_per_row : end_row * dm_per_row],
            w_bf16,
            n_b64,
        )
        out = torch.mm(x, w_bf16.t())
        if apply_bias and self.bias is not None:
            op_vit_bias_add_inplace_bf16(out, self.bias[start_row:end_row].contiguous())
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        N, K, n_b64 = w.out_features, w.in_features, w.n_b64
        max_elems = min(self.workspace.max_dequant_elems, 5_000_000)
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_q4_a64_dequant_bf16(w.qs, w.dm, w_bf16, n_b64)
            out = torch.mm(x, w_bf16.t())
            if self.bias is not None:
                op_vit_bias_add_inplace_bf16(out, self.bias)
            return out

        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        g8_per_row = n_b64 * 8
        dm_per_row = n_b64 * 2
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q4_a64_dequant_bf16(
                w.qs[start * g8_per_row : end * g8_per_row],
                w.dm[start * dm_per_row : end * dm_per_row],
                w_view,
                n_b64,
            )
            chunks.append(torch.mm(x, w_view.t()))
        out = torch.cat(chunks, dim=1)
        if self.bias is not None:
            op_vit_bias_add_inplace_bf16(out, self.bias)
        return out
