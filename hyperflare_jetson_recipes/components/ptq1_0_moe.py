# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 native packed PTQ1_0 (28 B / 128 weights) Top-K MoE component."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension


@lru_cache(maxsize=1)
def _ptq1_moe_ext():
    src = Path(__file__).resolve().parents[2] / "csrc" / "ptq1_0_moe_ops.cu"
    return load_cpp_extension(
        name="hyperflare_ptq1_0_moe_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def q8_128_moe_bytes(num_rows: int, K: int) -> int:
    """Byte size of MoE Q8_128 buffer (128 B data + 8 B float2 {d, bias} per 128-elem block)."""
    return num_rows * (K // 128) * 136


def moe_max_tiles(M: int, K_top: int, num_experts: int, bm: int) -> int:
    """Tight CUDA-graph-safe upper bound on active (expert, M-tile) blocks."""
    total = M * K_top
    return min(total, (total + num_experts * (bm - 1)) // bm)


@torch.library.custom_op("bonsai::fwht_128_bf16", mutates_args=("dst",))
def op_fwht_128_bf16(
    src: torch.Tensor, signs: torch.Tensor | None, inverse: bool, dst: torch.Tensor
) -> None:
    _ptq1_moe_ext().fwht_128_bf16(src, signs, inverse, dst)


@torch.library.custom_op("bonsai::pack_ptq1_0_from_trits", mutates_args=("out_ptq1",))
def op_pack_ptq1_0_from_trits(
    trits: torch.Tensor, scales: torch.Tensor, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().pack_ptq1_0_from_trits(trits, scales, out_ptq1)


@torch.library.custom_op("bonsai::quantize_pack_ptq1_0_bf16", mutates_args=("out_ptq1",))
def op_quantize_pack_ptq1_0_bf16(
    w_bf16: torch.Tensor, use_fwht128: bool, signs: torch.Tensor | None, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().quantize_pack_ptq1_0_bf16(w_bf16, use_fwht128, signs, out_ptq1)


@torch.library.custom_op("bonsai::dequantize_ptq1_0_moe_bf16", mutates_args=("out_bf16",))
def op_dequantize_ptq1_0_moe_bf16(w_ptq1: torch.Tensor, out_bf16: torch.Tensor) -> None:
    _ptq1_moe_ext().dequantize_ptq1_0_bf16(w_ptq1, out_bf16)


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_decode_bf16",
    mutates_args=("q8_in", "inter_bf16", "q8_inter", "down_slot", "out"),
)
def op_moe_ptq1_0_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    w13_mode: int,
    w2_mode: int,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, w13_mode, w2_mode,
        q8_in, inter_bf16, q8_inter, down_slot, out,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_grouped_decode_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in", "inter_bf16", "q8_inter", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_grouped_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    chunk_mode: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_grouped_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, chunk_mode,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in, inter_bf16, q8_inter, down_slot, out,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_prefill_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in_tc", "inter_sorted", "q8_inter_tc", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_prefill_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    bm: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in_tc: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter_tc: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_prefill_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, bm,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out,
    )


def fwht_128(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    out = torch.empty_like(x)
    op_fwht_128_bf16(x.contiguous(), signs, inverse, out)
    return out


def pack_ptq1_0_from_trits(trits: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack exact int8 trits in {-1, 0, +1} and fp16 scales into native block_ptq1_0 bytes."""
    shape = (*trits.shape[:-1], (trits.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=trits.device)
    op_pack_ptq1_0_from_trits(trits.contiguous(), scales.contiguous(), out)
    return out


def quantize_pack_ptq1_0(
    w_bf16: torch.Tensor,
    *,
    use_fwht128: bool = False,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize BF16 weight tensor (+ optional FWHT-128) into native block_ptq1_0 bytes."""
    shape = (*w_bf16.shape[:-1], (w_bf16.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=w_bf16.device)
    op_quantize_pack_ptq1_0_bf16(w_bf16.contiguous(), use_fwht128, signs, out)
    return out


def dequantize_ptq1_0(w_ptq1: torch.Tensor) -> torch.Tensor:
    """Dequantize native block_ptq1_0 bytes back to BF16."""
    shape = (*w_ptq1.shape[:-1], (w_ptq1.shape[-1] // 28) * 128)
    out = torch.empty(shape, dtype=torch.bfloat16, device=w_ptq1.device)
    op_dequantize_ptq1_0_moe_bf16(w_ptq1.contiguous(), out)
    return out


class PTQ1MoE:
    """CUDA-graph-safe SM87 native packed PTQ1_0 Top-K MoE layer.

    Weight contracts (zero PTQ2 expansion):
      - w13_bank: uint8 [E, 2*I, (H // 128) * 28], row-interleaved gate first
        (row 2*r = gate[r], row 2*r+1 = up[r]).
      - w2_bank:  uint8 [E, H, (I // 128) * 28].
    """

    def __init__(
        self,
        w13_bank: torch.Tensor,
        w2_bank: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        use_fwht128: bool = False,
        signs_in: torch.Tensor | None = None,
        signs_down: torch.Tensor | None = None,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        decode_w13_mode: int = 0,
        decode_w2_mode: int = 3,
    ):
        self.w13_bank = w13_bank
        self.w2_bank = w2_bank
        self.num_experts = int(w13_bank.shape[0])
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.use_fwht128 = bool(use_fwht128)
        self.signs_in = signs_in
        self.signs_down = signs_down
        self.gate_softcap = float(gate_softcap)
        self.up_softcap = float(up_softcap)
        self.decode_w13_mode = int(decode_w13_mode)
        self.decode_w2_mode = int(decode_w2_mode)

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        force_prefill: bool = False,
        prefill_bm: int | None = None,
        grouped_chunk_mode: int | None = None,
    ) -> torch.Tensor:
        M = int(x.shape[0])
        H = self.hidden_size
        I = self.intermediate_size
        K_top = int(topk_ids.shape[1])
        device = x.device
        x_c = x.contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        if out is None:
            out = torch.empty((M, H), dtype=torch.bfloat16, device=device)

        if not force_prefill and (grouped_chunk_mode is not None or (2 <= M <= 8)):
            cm = int(grouped_chunk_mode) if grouped_chunk_mode is not None else (0 if M == 2 else 1)
            T = M * K_top
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_expert = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_start = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_len = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            q8_in = torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = torch.empty((T, I), dtype=torch.bfloat16, device=device)
            q8_inter = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
            down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            op_moe_ptq1_0_grouped_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap, cm,
                sorted_slot_ids, tile_expert, tile_start, tile_len,
                q8_in, inter_bf16, q8_inter, down_slot, out,
            )
            return out

        if M <= 4 and not force_prefill:
            q8_in = torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = (
                torch.empty((1,), dtype=torch.bfloat16, device=device)
                if self.decode_w13_mode == 2
                else torch.empty((M * K_top, I), dtype=torch.bfloat16, device=device)
            )
            q8_inter = torch.empty((q8_128_moe_bytes(M * K_top, I),), dtype=torch.uint8, device=device)
            down_slot = (
                torch.empty((M * K_top, H), dtype=torch.bfloat16, device=device)
                if self.decode_w2_mode in (1, 2, 3, 9, 13)
                else torch.empty((1,), dtype=torch.bfloat16, device=device)
            )
            op_moe_ptq1_0_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap,
                self.decode_w13_mode, self.decode_w2_mode,
                q8_in, inter_bf16, q8_inter, down_slot, out,
            )
            return out

        bm = prefill_bm if prefill_bm is not None else (16 if M <= 320 else 32)
        T = M * K_top
        max_tiles = moe_max_tiles(M, K_top, self.num_experts, bm)
        sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
        tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        q8_in_tc = torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
        inter_sorted = torch.empty((T, I), dtype=torch.bfloat16, device=device)
        q8_inter_tc = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
        down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        op_moe_ptq1_0_prefill_bf16(
            x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
            self.signs_in, self.signs_down, self.use_fwht128,
            self.gate_softcap, self.up_softcap, bm,
            sorted_slot_ids, tile_expert, tile_start, tile_len,
            q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out,
        )
        return out
