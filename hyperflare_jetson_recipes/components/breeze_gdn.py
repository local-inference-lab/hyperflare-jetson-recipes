# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Gated DeltaNet prefill, decode, speculative verification recovery, and gated norm."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Register torch.ops.breeze.* at import time for CompilePool spawn workers.
import breeze.torch_ops  # noqa: F401

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, warmup_triton

from hyperflare_jetson_recipes.preparation.breeze import BreezeBuffers, BreezeSession, breeze_op_key
from .breeze_ops import BreezeLinear, BreezeLinearWeight, BreezeShortConv


@dataclass(frozen=True)
class DeltaState:
    """Chronological BF16 convolution history and FP32 value-by-key recurrence."""

    convolution: torch.Tensor
    recurrent: torch.Tensor

    @classmethod
    def allocate(cls, slots: int, device: torch.device, *, heads: int, channels: int, speculative_tokens: int = 0):
        if type(slots) is not int or slots < 2:
            raise ValueError("delta state requires a null slot and at least one live state slot")
        if any(type(value) is not int or value <= 0 for value in (heads, channels)):
            raise ValueError("delta state requires positive head and convolution channel counts")
        if type(speculative_tokens) is not int or not 0 <= speculative_tokens <= 7:
            raise ValueError("delta state supports zero through seven speculative tokens")
        return cls(
            torch.zeros((slots, channels, 3 + speculative_tokens), dtype=torch.bfloat16, device=device),
            torch.zeros((slots, heads, 128, 128), dtype=torch.float32, device=device),
        )


@dataclass(frozen=True)
class GDNState(DeltaState):
    """Persistent Qwen GDN convolution history (10240 ch) and transposed FP32 recurrence (48x128x128)."""

    @classmethod
    def allocate(cls, slots: int, device: torch.device, *, speculative_tokens: int = 0) -> GDNState:
        return super().allocate(slots, device, heads=48, channels=10240, speculative_tokens=speculative_tokens)


@dataclass(frozen=True)
class DeltaMetadata:
    """Fixed-address device metadata updated by the native scheduler."""

    query_start_loc: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    state_indices: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    checkpoint_state_indices: torch.Tensor
    checkpoint_offsets: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(cls, sequences: int, device: torch.device, *, verification_columns: int = 1) -> DeltaMetadata:
        if type(sequences) is not int or sequences <= 0:
            raise ValueError("delta sequence capacity must be positive")
        if type(verification_columns) is not int or not 1 <= verification_columns < 1 << 31:
            raise ValueError("delta verification columns must be positive Int32 token lengths")

        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((sequences + 1,)),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            zeros((sequences,), torch.bool),
            torch.ones(sequences, dtype=torch.int32, device=device),
            zeros((sequences, verification_columns), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,)),
            zeros((1,)),
            zeros((1,)),
        )


@dataclass(frozen=True)
class GDNScratch:
    """Caller-owned graph operands reusable across serialized decoder layers."""

    projected_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    recurrence: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    projected_qkvz: torch.Tensor
    projected_ba: torch.Tensor

    @classmethod
    def allocate(
        cls, tokens: int, device: torch.device, *, hidden_size: int = 2560, buffers=None, output=None,
    ) -> GDNScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GDN token capacity must be positive")

        def zeros(width):
            return (
                torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
                if buffers is None else buffers.zeros((tokens, width), torch.bfloat16)
            )

        qkvz = zeros(16384)
        ba = zeros(96)
        convolved, recurrence, gated = (zeros(width) for width in (10240, 6144, 6144))
        output = zeros(hidden_size) if output is None else output
        return cls(
            qkvz[:, :10240], convolved, qkvz[:, 10240:], ba[:, 48:], ba[:, :48],
            recurrence, gated, output, qkvz, ba,
        )

    def rows(self, tokens: int) -> GDNScratch:
        if type(tokens) is not int or not 0 < tokens <= self.projected_qkv.shape[0]:
            raise ValueError("GDN rows exceed scratch capacity")
        return GDNScratch(*(getattr(self, field.name)[:tokens] for field in fields(self)))


# ---------------------------------------------------------------------------
# Fused FP32 gated RMSNorm (matches Breeze's unrounded FP32 GDN output norm)
# ---------------------------------------------------------------------------

@triton.jit
def _gated_rms_norm(
    Hidden, Gate, Weight, Output, Live, gate_row_stride,
    EPS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, HEAD_BLOCK: tl.constexpr,
    SILU_GATE: tl.constexpr, NORM_BEFORE_GATE: tl.constexpr = True, WEIGHT_PER_HEAD: tl.constexpr = False,
):
    row = tl.program_id(0)
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)[:, None]
    column = tl.arange(0, DIM)[None, :]
    mask = head < HEADS
    offset = row * (HEADS * DIM) + head * DIM + column
    hidden = tl.load(Hidden + offset, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(Gate + row.to(tl.int64) * gate_row_stride + head * DIM + column, mask=mask, other=0.0).to(tl.float32)
    gate = gate * tl.sigmoid(gate) if SILU_GATE else tl.sigmoid(gate)
    if not NORM_BEFORE_GATE:
        hidden = hidden * gate
    weight = tl.load(Weight + (head * DIM if WEIGHT_PER_HEAD else 0) + column, mask=mask, other=0).to(tl.float32)
    variance = tl.sum(hidden * hidden, axis=1)[:, None] / DIM
    hidden = weight * (hidden * tl.rsqrt(variance + EPS))
    value = hidden * gate if NORM_BEFORE_GATE else hidden
    live = row < tl.load(Live)
    tl.store(Output + offset, tl.where(live, value, 0.0).to(tl.bfloat16), mask=mask)


class PreparedGatedRMSNorm:
    """FP32 gated RMSNorm matching Breeze GDN output normalization, zeroing rows >= live."""

    def __init__(
        self,
        hidden: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        live: torch.Tensor,
        *,
        eps: float,
        activation: str = "sigmoid",
        norm_before_gate: bool = True,
    ) -> None:
        rows, heads, dim = hidden.shape
        gate_rows_contiguous = gate.stride()[1:] == (dim, 1)
        if (gate.shape != hidden.shape or output.shape != hidden.shape
                or weight.shape not in ((dim,), (heads, dim))
                or any(t.dtype != torch.bfloat16 for t in (hidden, gate, output))
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or not all(t.is_contiguous() for t in (hidden, weight, output)) or not gate_rows_contiguous
                or live.shape != (1,) or dim & (dim - 1) or activation not in ("sigmoid", "silu")):
            raise ValueError("gated RMS norm requires BF16 [rows,heads,dim] tensors with contiguous rows")
        self.head_block = min(8, triton.next_power_of_2(heads))
        self.args: tuple | None = (hidden, gate, weight, output, live, gate.stride(0))
        self.grid = (rows, triton.cdiv(heads, self.head_block), 1)
        self.options = {
            "EPS": float(eps),
            "HEADS": heads,
            "DIM": dim,
            "HEAD_BLOCK": self.head_block,
            "SILU_GATE": activation == "silu",
            "NORM_BEFORE_GATE": bool(norm_before_gate),
            "WEIGHT_PER_HEAD": weight.ndim == 2,
            "num_warps": 4,
        }
        self.compiled = warmup_triton(_gated_rms_norm, self.args, self.grid, **self.options)

    def functional(self, *, session=None, dynamic_live: bool = False) -> PreparedGatedRMSNorm:
        del session
        if self.args is None:
            return self
        hidden, _gate, self.weight, _output, self.live, _ = self.args
        if dynamic_live:
            self.live = None
        self.output_shape = tuple(hidden.shape)
        self.output_dtype = hidden.dtype
        self.args = None
        return self

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        *,
        live: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        args = self.args
        output = None
        if args is None:
            if hidden is None or gate is None:
                raise ValueError("functional gated norm requires hidden and gate operands")
            output = torch.empty(self.output_shape, dtype=self.output_dtype, device=hidden.device)
            live = self.live if live is None else live
            if live is None:
                raise ValueError("functional gated norm requires a live count")
            args = (hidden, gate, self.weight, output, live, gate.stride(0))
        launch_triton(_gated_rms_norm, self.compiled, args, self.grid, **self.options)
        return output


# ---------------------------------------------------------------------------
# Speculative verification recovery + single-launch commit (FP32 beta)
# ---------------------------------------------------------------------------

WINDOW = 8
ROWS = 16
_CONFIG = triton.Config({}, num_warps=1, num_stages=2)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _prepare_inputs(
    Mixed, A, B, ALog, DtBias, Starts, Slots, NumSeqs, Queries, Keys, Decay, Beta,
    mixed_stride, a_stride, b_stride, slot_stride,
    KEY_HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr, SCALE: tl.constexpr,
    WINDOW: tl.constexpr, RECORD_WIDTH: tl.constexpr, GROUP: tl.constexpr,
):
    position, request_key = tl.program_id(0), tl.program_id(1)
    request = request_key // KEY_HEADS
    key_head = request_key % KEY_HEADS
    if request < tl.load(NumSeqs):
        start = tl.load(Starts + request)
        end = tl.load(Starts + request + 1)
        slot = tl.load(Slots + request * slot_stride)
        if (slot != 0) & (position < end - start):
            token = (start + position).to(tl.int64)
            keys = tl.arange(0, 128)
            q = tl.load(Mixed + token * mixed_stride + key_head * 128 + keys).to(tl.float32)
            k = tl.load(Mixed + token * mixed_stride + (KEY_HEADS + key_head) * 128 + keys).to(tl.float32)
            q = q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * SCALE
            k = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
            tl.store(Queries + (request_key * WINDOW + position) * 128 + keys, q)
            tl.store(Keys + (request_key * RECORD_WIDTH + position) * 128 + keys, k)
            groups = tl.arange(0, GROUP)
            head = key_head * (VALUE_HEADS // KEY_HEADS) + groups
            live = groups < VALUE_HEADS // KEY_HEADS
            a_scale = tl.exp(tl.load(ALog + head, live, other=0).to(tl.float32))
            bias = tl.load(DtBias + head, live, other=0).to(tl.float32)
            a = tl.load(A + token * a_stride + head, live, other=0).to(tl.float32) + bias
            softplus = tl.where(a <= 20.0, libdevice.log1p(tl.exp(a)), a)
            decay = tl.exp(-a_scale * softplus)
            gate = tl.load(B + token * b_stride + head, live, other=0).to(tl.float32)
            beta = 1.0 / (1.0 + tl.exp(-gate))
            tl.store(Decay + (request * VALUE_HEADS + head) * RECORD_WIDTH + position, decay, live)
            tl.store(Beta + (request * VALUE_HEADS + head) * WINDOW + position, beta, live)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _verify(
    Mixed, A, B, ALog, DtBias, State, Starts, Slots, NumSeqs, Output, Delta, Keys, Decay, Queries, Beta,
    mixed_stride, a_stride, b_stride, state_stride, slot_stride,
    KEY_HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr, SCALE: tl.constexpr,
    WINDOW: tl.constexpr, RECORD_WIDTH: tl.constexpr, ROWS: tl.constexpr,
    IN_PLACE: tl.constexpr, PRECOMPUTED: tl.constexpr,
):
    tile, request_head = tl.program_id(0), tl.program_id(1)
    request = request_head // VALUE_HEADS
    head = request_head % VALUE_HEADS
    key_head = head // (VALUE_HEADS // KEY_HEADS)
    if request < tl.load(NumSeqs):
        start = tl.load(Starts + request)
        end = tl.load(Starts + request + 1)
        slot = tl.load(Slots + request * slot_stride).to(tl.int64)
        rows = tile * ROWS + tl.arange(0, ROWS)
        keys = tl.arange(0, 128)
        if slot == 0:
            for position in tl.static_range(WINDOW):
                if position < end - start:
                    token = (start + position).to(tl.int64)
                    tl.store(Output + token * (VALUE_HEADS * 128) + head * 128 + rows, tl.zeros((ROWS,), tl.bfloat16))
        else:
            offsets = slot * state_stride + head * (128 * 128) + rows[:, None] * 128 + keys[None, :]
            state = tl.load(State + offsets)
            if not PRECOMPUTED:
                a_scale = tl.exp(tl.load(ALog + head).to(tl.float32))
                bias = tl.load(DtBias + head).to(tl.float32)
            for position in tl.range(0, WINDOW, loop_unroll_factor=1):
                if position < end - start:
                    token = (start + position).to(tl.int64)
                    if PRECOMPUTED:
                        q = tl.load(Queries + ((request * KEY_HEADS + key_head) * WINDOW + position) * 128 + keys)
                        k = tl.load(Keys + ((request * KEY_HEADS + key_head) * RECORD_WIDTH + position) * 128 + keys)
                        decay = tl.load(Decay + (request * VALUE_HEADS + head) * RECORD_WIDTH + position)
                        beta = tl.load(Beta + (request * VALUE_HEADS + head) * WINDOW + position).to(tl.float32)
                    else:
                        q = tl.load(Mixed + token * mixed_stride + key_head * 128 + keys).to(tl.float32)
                        k = tl.load(Mixed + token * mixed_stride + KEY_HEADS * 128 + key_head * 128 + keys).to(tl.float32)
                        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * SCALE
                        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
                        a = tl.load(A + token * a_stride + head).to(tl.float32) + bias
                        softplus = tl.where(a <= 20.0, libdevice.log1p(tl.exp(a)), a)
                        decay = tl.exp(-a_scale * softplus)
                        gate = tl.load(B + token * b_stride + head).to(tl.float32)
                        beta = 1.0 / (1.0 + tl.exp(-gate))
                    value = tl.load(Mixed + token * mixed_stride + 2 * KEY_HEADS * 128 + head * 128 + rows).to(tl.float32)
                    state = state * decay
                    delta = (value - tl.sum(state * k[None, :], 1)) * beta
                    state = state + delta[:, None] * k[None, :]
                    output = tl.sum(state * q[None, :], 1)
                    tl.store(Output + token * (VALUE_HEADS * 128) + head * 128 + rows, output.to(tl.bfloat16))
                    if not IN_PLACE:
                        tl.store(Delta + ((request * VALUE_HEADS + head) * RECORD_WIDTH + position) * 128 + rows, delta)
                        if not PRECOMPUTED:
                            if (tile == 0) & (head % (VALUE_HEADS // KEY_HEADS) == 0):
                                tl.store(Keys + ((request * KEY_HEADS + key_head) * RECORD_WIDTH + position) * 128 + keys, k)
                            if tile == 0:
                                tl.store(Decay + (request * VALUE_HEADS + head) * RECORD_WIDTH + position, decay)
            if IN_PLACE:
                tl.store(State + offsets, state)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _commit(
    State, LayerOffsets, Delta, KeyRecords, Decay, Slots, Counts, NumSeqs, state_stride, slot_stride,
    ROWS_CAPACITY: tl.constexpr, KEY_HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr,
    WINDOW: tl.constexpr, RECORD_WIDTH: tl.constexpr, ROWS: tl.constexpr, STATE_ALIGNMENT: tl.constexpr,
):
    tile, request, layer_head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = layer_head // VALUE_HEADS
    head = layer_head % VALUE_HEADS
    key_head = head // (VALUE_HEADS // KEY_HEADS)
    if request < tl.load(NumSeqs):
        slot = tl.load(Slots + request * slot_stride).to(tl.int64)
        count = tl.load(Counts + request)
        if (slot != 0) & (count > 0):
            rows = tile * ROWS + tl.arange(0, ROWS)
            keys = tl.arange(0, 128)
            base = tl.multiple_of(tl.load(LayerOffsets + layer) + slot * state_stride, STATE_ALIGNMENT)
            offsets = base + head * (128 * 128) + rows[:, None] * 128 + keys[None, :]
            state = tl.load(State + offsets)
            owner = layer * ROWS_CAPACITY + request
            for position in tl.range(0, WINDOW, loop_unroll_factor=1):
                if position < count:
                    k = tl.load(KeyRecords + ((owner * KEY_HEADS + key_head) * RECORD_WIDTH + position) * 128 + keys)
                    delta = tl.load(Delta + ((owner * VALUE_HEADS + head) * RECORD_WIDTH + position) * 128 + rows)
                    decay = tl.load(Decay + (owner * VALUE_HEADS + head) * RECORD_WIDTH + position)
                    state = state * decay
                    state = state + delta[:, None] * k[None, :]
            tl.store(State + offsets, state)


@dataclass(frozen=True)
class GDNRecords:
    """Per-request correction, normalized key, and decay records of one GDN layer's verified tokens."""

    delta: torch.Tensor
    keys: torch.Tensor
    decay: torch.Tensor


@dataclass(frozen=True)
class GDNLayerRecords:
    """Records of every GDN layer in stacked tensors, with one view per layer for verification."""

    layers: tuple[int, ...]
    delta: torch.Tensor
    keys: torch.Tensor
    decay: torch.Tensor

    @classmethod
    def allocate(
        cls, layers, rows: int, device, *, key_heads: int, value_heads: int, width: int = WINDOW,
    ) -> GDNLayerRecords:
        if type(width) is not int or not 1 <= width <= 16:
            raise ValueError("GDN record width must be in [1,16]")
        layers = tuple(layers)
        count = len(layers)
        return cls(
            layers,
            torch.zeros((count, rows, value_heads, width, 128), dtype=torch.float32, device=device),
            torch.zeros((count, rows, key_heads, width, 128), dtype=torch.float32, device=device),
            torch.zeros((count, rows, value_heads, width), dtype=torch.float32, device=device),
        )

    def __getitem__(self, layer: int) -> GDNRecords:
        index = self.layers.index(layer)
        return GDNRecords(self.delta[index], self.keys[index], self.decay[index])


torch.utils._pytree.register_dataclass(
    GDNRecords, serialized_type_name="hyperflare_jetson_recipes.components.breeze_gdn.GDNRecords",
)
torch.utils._pytree.register_pytree_node(
    GDNLayerRecords,
    lambda records: ([records.delta, records.keys, records.decay], records.layers),
    lambda tensors, layers: GDNLayerRecords(tuple(layers), *tensors),
    serialized_type_name="hyperflare_jetson_recipes.components.breeze_gdn.GDNLayerRecords",
    to_dumpable_context=list,
    from_dumpable_context=tuple,
    flatten_with_keys_fn=lambda records: (
        [(torch.utils._pytree.GetAttrKey(name), tensor)
         for name, tensor in (("delta", records.delta), ("keys", records.keys), ("decay", records.decay))],
        records.layers,
    ),
)


class PreparedRecoveredRecurrence:
    """Multi-token GDN speculative verification recording per-token FP32 delta updates."""

    def __init__(
        self,
        *,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state: torch.Tensor,
        metadata: DeltaMetadata,
        output: torch.Tensor,
        records: GDNRecords | None,
        key_heads: int,
        value_heads: int,
        buffers=None,
    ) -> None:
        sequences = metadata.query_start_loc.numel() - 1
        width = metadata.state_indices.shape[1]
        record_width = width if records is None else records.delta.shape[2]
        if (state.ndim != 4 or state.shape[1:] != (value_heads, 128, 128) or state.dtype != torch.float32
                or state.stride()[1:] != (128 * 128, 128, 1) or output.shape[-1] != value_heads * 128
                or output.dtype != torch.bfloat16 or not output.is_contiguous()
                or (records is not None and (
                    records.delta.shape[1:] != (value_heads, record_width, 128)
                    or records.keys.shape[1:] != (key_heads, record_width, 128)
                    or records.keys.shape[0] != records.delta.shape[0]
                    or records.delta.shape[0] < sequences))
                or not 1 <= width <= record_width <= 16 or value_heads % key_heads
                or mixed_qkv.stride(1) != 1 or a.stride(1) != 1 or b.stride(1) != 1):
            raise ValueError("recovered GDN verification requires packed FP32 state slots and matching records")
        slots = metadata.state_indices[:, 0]
        delta, keys, decay = (state, state, state) if records is None else (records.delta, records.keys, records.decay)
        precomputed = records is not None and width > 1
        from ignition.preparation.scratch import bind_scratch

        prepared = (
            bind_scratch(
                dict(
                    queries=((sequences, key_heads, width, 128), torch.float32),
                    beta=((sequences, value_heads, width), torch.float32),
                ),
                device=state.device,
                workspace=buffers,
            )
            if precomputed else {}
        )
        queries, beta = (prepared["queries"], prepared["beta"]) if precomputed else (state, state)
        self.prepare_args: tuple | None = None
        if precomputed:
            self.prepare_args = (
                mixed_qkv, a, b, A_log, dt_bias, metadata.query_start_loc, slots,
                metadata.num_seqs, queries, keys, decay, beta, mixed_qkv.stride(0),
                a.stride(0), b.stride(0), metadata.state_indices.stride(0),
            )
            self.prepare_options = {
                "KEY_HEADS": key_heads,
                "VALUE_HEADS": value_heads,
                "SCALE": 1.0 / math.sqrt(128),
                "WINDOW": width,
                "RECORD_WIDTH": record_width,
                "GROUP": triton.next_power_of_2(value_heads // key_heads),
            }
            self.prepare_grid = (width, sequences * key_heads, 1)
            self.prepare_compiled = warmup_triton(
                _prepare_inputs.fn, self.prepare_args, self.prepare_grid,
                num_warps=_CONFIG.num_warps, num_stages=_CONFIG.num_stages, **self.prepare_options,
            )
        self.args: tuple | None = (
            mixed_qkv, a, b, A_log, dt_bias, state, metadata.query_start_loc, slots, metadata.num_seqs,
            output, delta, keys, decay, queries, beta, mixed_qkv.stride(0), a.stride(0),
            b.stride(0), state.stride(0), metadata.state_indices.stride(0),
        )
        verify_rows = 8 if precomputed or sequences * value_heads >= 192 else 4
        self.options = {
            "KEY_HEADS": key_heads,
            "VALUE_HEADS": value_heads,
            "SCALE": 1.0 / math.sqrt(128),
            "WINDOW": width,
            "RECORD_WIDTH": record_width,
            "ROWS": verify_rows,
            "IN_PLACE": records is None,
            "PRECOMPUTED": precomputed,
        }
        self.grid = (128 // verify_rows, sequences * value_heads, 1)
        self.compiled = warmup_triton(
            _verify.fn, self.args, self.grid,
            num_warps=_CONFIG.num_warps, num_stages=_CONFIG.num_stages, **self.options,
        )

    def functional(self, *, dynamic_metadata: bool = False) -> PreparedRecoveredRecurrence:
        if self.args is None:
            return self
        (
            _mixed, _a, _b, A_log, dt_bias, state, starts, slots, num_seqs,
            output, delta, keys, decay, queries, beta, _, _, _, state_stride, slot_stride,
        ) = self.args
        self.persistent = (
            A_log, dt_bias, state,
            None if dynamic_metadata else starts,
            None if dynamic_metadata else slots,
            None if dynamic_metadata else num_seqs,
        )
        self.record_layout = (
            None if self.options["IN_PLACE"]
            else tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (delta, keys, decay))
        )
        self.output_shape = tuple(output.shape)
        self.recovery_shapes = (tuple(queries.shape), tuple(beta.shape)) if self.prepare_args is not None else None
        self.state_strides = (state_stride, slot_stride)
        self.args = None
        self.prepare_args = None
        return self

    def __call__(
        self,
        mixed_qkv: torch.Tensor | None = None,
        a: torch.Tensor | None = None,
        b: torch.Tensor | None = None,
        *,
        records: GDNRecords | None = None,
        metadata: DeltaMetadata | None = None,
    ) -> torch.Tensor | None:
        args, prepare_args = self.args, self.prepare_args
        output = None
        if args is None:
            if mixed_qkv is None or a is None or b is None:
                raise ValueError("functional GDN recovery requires QKV and gate operands")
            A_log, dt_bias, state, starts, slots, num_seqs = self.persistent
            if metadata is not None:
                starts, slots, num_seqs = metadata.query_start_loc, metadata.state_indices[:, 0], metadata.num_seqs
            if starts is None or slots is None or num_seqs is None:
                raise ValueError("functional GDN recovery requires metadata at invocation")
            if self.record_layout is None:
                if records is not None:
                    raise ValueError("in-place GDN recurrence does not produce correction records")
                delta = keys = decay = state
            else:
                if records is None:
                    raise ValueError("functional GDN verification requires correction records")
                delta, keys, decay = records.delta, records.keys, records.decay
                layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (delta, keys, decay))
                if layout != self.record_layout or any(t.device != state.device for t in (delta, keys, decay)):
                    raise ValueError("GDN correction records differ from the prepared layout")
            output = torch.empty(self.output_shape, dtype=torch.bfloat16, device=state.device)
            queries, beta = state, state
            if self.recovery_shapes is not None:
                queries = torch.empty(self.recovery_shapes[0], dtype=torch.float32, device=state.device)
                beta = torch.empty(self.recovery_shapes[1], dtype=torch.float32, device=state.device)
                prepare_args = (
                    mixed_qkv, a, b, A_log, dt_bias, starts, slots, num_seqs,
                    queries, keys, decay, beta, mixed_qkv.stride(0), a.stride(0),
                    b.stride(0), self.state_strides[1],
                )
            args = (
                mixed_qkv, a, b, A_log, dt_bias, state, starts, slots, num_seqs,
                output, delta, keys, decay, queries, beta, mixed_qkv.stride(0), a.stride(0),
                b.stride(0), *self.state_strides,
            )
        elif records is not None:
            raise ValueError("runtime GDN correction records require functional recovery")
        if prepare_args is not None:
            launch_triton(_prepare_inputs, self.prepare_compiled, prepare_args, self.prepare_grid, **self.prepare_options)
        launch_triton(_verify, self.compiled, args, self.grid, **self.options)
        return output


class PreparedGDNCommit:
    """Replay each request's accepted verification records into its committed state across all GDN layers."""

    def __init__(
        self,
        backing: torch.Tensor,
        states: Mapping[int, torch.Tensor],
        records: GDNLayerRecords,
        metadata: DeltaMetadata,
        counts: torch.Tensor,
        *,
        key_heads: int,
        value_heads: int,
    ) -> None:
        if set(states) != set(records.layers) or not records.layers:
            raise ValueError("GDN commit requires records for every committed layer")
        floats = backing.view(torch.float32)
        rows = floats.shape[0]
        for layer in records.layers:
            state = states[layer]
            if (state.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr()
                    or state.stride(0) != floats.stride(0) or state.shape[0] != rows):
                raise ValueError("GDN commit requires recurrent views of the state backing rows")
        if counts.shape != (metadata.query_start_loc.numel() - 1,) or counts.numel() > records.delta.shape[1]:
            raise ValueError("GDN commit requires a count and records per request")
        self.layers = tuple(records.layers)
        layer_offsets = [states[layer].storage_offset() - floats.storage_offset() for layer in records.layers]
        state_alignment = math.gcd(4, floats.data_ptr() // 4, floats.stride(0), *layer_offsets)
        offsets = persistent_empty((len(layer_offsets),), torch.int64, backing.device)
        offsets.copy_(torch.tensor(layer_offsets, dtype=torch.int64))
        self.args: tuple | None = (
            floats, offsets, records.delta, records.keys, records.decay, metadata.state_indices[:, 0],
            counts, metadata.num_seqs, floats.stride(0), metadata.state_indices.stride(0),
        )
        self.options = {
            "ROWS_CAPACITY": records.delta.shape[1],
            "KEY_HEADS": key_heads,
            "VALUE_HEADS": value_heads,
            "WINDOW": metadata.state_indices.shape[1],
            "RECORD_WIDTH": records.delta.shape[3],
            "ROWS": ROWS,
            "STATE_ALIGNMENT": state_alignment,
        }
        self.grid = (128 // ROWS, counts.numel(), len(records.layers) * value_heads)
        self.compiled = warmup_triton(
            _commit.fn, self.args, self.grid,
            num_warps=_CONFIG.num_warps, num_stages=_CONFIG.num_stages, **self.options,
        )

    def functional(self, *, session=None, dynamic_metadata: bool = False) -> PreparedGDNCommit:
        del session
        if self.args is None:
            return self
        state, offsets, delta, keys, decay, slots, counts, num_seqs, state_stride, slot_stride = self.args
        self.persistent = (
            state, offsets,
            None if dynamic_metadata else slots,
            None if dynamic_metadata else num_seqs,
            state_stride, slot_stride,
        )
        self.record_layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (delta, keys, decay))
        self.count_shape, self.count_dtype = tuple(counts.shape), counts.dtype
        self.args = None
        return self

    def __call__(
        self,
        counts: torch.Tensor | None = None,
        *,
        records: GDNLayerRecords | None = None,
        metadata: DeltaMetadata | None = None,
    ) -> None:
        args = self.args
        if args is None:
            if counts is None or records is None:
                raise ValueError("functional GDN commit requires accepted counts and correction records")
            state, offsets, slots, num_seqs, state_stride, slot_stride = self.persistent
            if metadata is not None:
                slots, num_seqs = metadata.state_indices[:, 0], metadata.num_seqs
            if slots is None or num_seqs is None:
                raise ValueError("functional GDN commit requires metadata at invocation")
            delta, keys, decay = records.delta, records.keys, records.decay
            layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (delta, keys, decay))
            if (tuple(records.layers) != self.layers or layout != self.record_layout
                    or any(t.device != state.device for t in (delta, keys, decay))):
                raise ValueError("GDN correction records differ from the prepared commit layout")
            if tuple(counts.shape) != self.count_shape:
                raise ValueError("GDN accepted counts differ from the prepared request capacity")
            counts = counts.to(device=state.device, dtype=self.count_dtype).contiguous()
            args = (state, offsets, delta, keys, decay, slots, counts, num_seqs, state_stride, slot_stride)
        elif counts is not None or records is not None:
            raise ValueError("runtime GDN commit operands require functional execution")
        launch_triton(_commit, self.compiled, args, self.grid, **self.options)


# ---------------------------------------------------------------------------
# Pure-Breeze Qwen GDN layer (prefill, width-1 decode, multi-token verify)
# ---------------------------------------------------------------------------

def _validate_geometry(module: torch.nn.Module) -> None:
    required = {
        "num_k_heads": 16,
        "num_v_heads": 48,
        "head_k_dim": 128,
        "head_v_dim": 128,
        "conv_dim": 10240,
        "conv_kernel_size": 4,
    }
    if any(getattr(module, name, None) != value for name, value in required.items()):
        raise ValueError("Qwen GDN requires 16 key heads, 48 value heads, and 128-element head dims")
    if module.activation != "silu" or module.norm.activation not in ("silu", "sigmoid"):
        raise ValueError("Qwen GDN requires SiLU convolution and SiLU/sigmoid output gating")
    if module.conv1d.bias is not None:
        raise ValueError("Qwen GDN convolution must not have bias")


class BreezeGDN:
    """Single-GPU Breeze GDN pipeline for prefill, width-1 decode, and speculative verification."""

    def __init__(
        self,
        module: torch.nn.Module,
        projections: Mapping[str, BreezeLinearWeight | torch.Tensor],
        source: torch.Tensor,
        scratch: GDNScratch,
        state: GDNState,
        metadata: DeltaMetadata,
        *,
        mode: str,
        session: BreezeSession,
        name: str = "",
        records: GDNRecords | None = None,
        in_place: bool = False,
        gdn_buffers=None,
    ) -> None:
        from breeze import gdn

        _validate_geometry(module)
        if mode not in ("decode", "prefill"):
            raise ValueError("GDN graph mode must be decode or prefill")
        self.key_heads = module.num_k_heads
        self.value_heads = module.num_v_heads
        self.mode = mode
        self.scratch: GDNScratch | None = scratch
        self.state = state
        self.metadata: DeltaMetadata | None = metadata
        self.tokens, self.device = source.shape[0], source.device
        if source.ndim != 2 or source.shape[1] != module.hidden_size or source.dtype != torch.bfloat16:
            raise ValueError("GDN source must be BF16 with the module's hidden width")
        if self.device.type != "cuda":
            raise ValueError("BreezeGDN requires CUDA")
        if state.convolution.ndim != 3 or state.convolution.shape[1] != module.conv_dim:
            raise ValueError(f"GDN convolution history must have shape [slots, {module.conv_dim}, 3 + drafts]")
        self.speculative_tokens = state.convolution.shape[2] - 3
        if not 0 <= self.speculative_tokens <= 15:
            raise ValueError("GDN history supports zero through fifteen speculative tokens")
        if state.recurrent.ndim != 4 or tuple(state.recurrent.shape[1:]) != (self.value_heads, 128, 128):
            raise ValueError(f"GDN recurrence must have shape [slots, {self.value_heads}, 128, 128]")
        self.sequences = metadata.query_start_loc.numel() - 1
        columns = metadata.state_indices.shape[1]
        if self.sequences <= 0 or metadata.state_indices.ndim != 2 or metadata.state_indices.shape[0] != self.sequences:
            raise ValueError("GDN metadata capacities disagree")
        if mode == "decode" and (self.tokens > self.sequences * columns or columns > self.speculative_tokens + 1):
            raise ValueError("decode token/verification capacity exceeds its convolution history")
        if metadata.num_tokens.item() or metadata.num_seqs.item():
            raise ValueError("GDN preparation requires zero live token and sequence counts")

        expected = {"in_proj_qkvz", "in_proj_ba", "out_proj"}
        if set(projections) != expected:
            raise ValueError(f"BreezeGDN requires {sorted(expected)} projections (got {sorted(projections)})")
        self.projections = {
            "in_proj_qkvz": BreezeLinear(source, projections["in_proj_qkvz"], scratch.projected_qkvz, session=session, name=f"{name}.in_proj_qkvz"),
            "in_proj_ba": BreezeLinear(source, projections["in_proj_ba"], scratch.projected_ba, session=session, name=f"{name}.in_proj_ba"),
            "out_proj": BreezeLinear(scratch.gated, projections["out_proj"], scratch.output, session=session, name=f"{name}.out_proj"),
        }

        for param_tensor in (module.conv1d.weight, module.A_log, module.dt_bias, module.norm.weight):
            if param_tensor.device != self.device:
                raise ValueError("canonical GDN parameters and graph buffers must share a device")
            record_numeric_tensor(param_tensor)

        conv_weight = module.conv1d.weight.squeeze(1).contiguous()
        gate = gdn.Gate.SIGMOID if module.norm.activation == "sigmoid" else gdn.Gate.SILU
        params = gdn.Params(
            hk=self.key_heads,
            hv=self.value_heads,
            dk=128,
            dv=128,
            A_log=module.A_log.detach(),
            dt_bias=module.dt_bias.detach(),
            norm_weight=module.norm.weight.detach(),
            eps=float(module.norm.variance_epsilon),
            gate=gate,
        )
        self._conv: BreezeShortConv | None = None
        self._gdn_key: torch.Tensor | None = None
        self._gdn_buffers: BreezeBuffers | None = None
        self._use_fused_conv = False
        self._use_accepted = False
        self.recovered: PreparedRecoveredRecurrence | None = None
        self.output_norm: PreparedGatedRMSNorm | None = None

        if mode == "prefill":
            # Prefill never uses speculative conv columns even when conv_state holds them.
            self._conv = BreezeShortConv(
                conv_weight, state_shape=tuple(state.convolution.shape), rows=self.tokens,
                session=session, dilation=1, index_dtype=torch.int64,
                has_state_dtype=torch.bool, accepted_dtype=None, residual=False, null_slot=0,
            )
            prefill_key = ("gdn.prefill", module.A_log.data_ptr(), self.key_heads, self.value_heads, gate)
            calls = gdn.Calls(
                dtype=torch.bfloat16, state_dtype=torch.float32, gate_dtype=torch.bfloat16,
                index_dtype=torch.int64, has_state_dtype=torch.bool,
            )
            prepared = session.get_or_prepare(
                prefill_key, lambda: gdn.prepare_prefill(params, calls), keep=(module.A_log,),
            )
            self._gdn_key = breeze_op_key(prepared)
        elif records is not None:
            self._conv = BreezeShortConv(
                conv_weight, state_shape=tuple(state.convolution.shape), rows=self.tokens,
                session=session, dilation=1, index_dtype=torch.int64,
                has_state_dtype=None, accepted_dtype=torch.int32, residual=False, null_slot=0,
            )
            self.recovered = PreparedRecoveredRecurrence(
                mixed_qkv=scratch.convolved_qkv, a=scratch.a, b=scratch.b, A_log=module.A_log,
                dt_bias=module.dt_bias, state=state.recurrent, metadata=metadata, output=scratch.recurrence,
                records=records, key_heads=self.key_heads, value_heads=self.value_heads,
                buffers=gdn_buffers,
            )
            self.output_norm = PreparedGatedRMSNorm(
                scratch.recurrence.view(self.tokens, self.value_heads, 128),
                scratch.z.view(self.tokens, self.value_heads, 128),
                module.norm.weight,
                scratch.gated.view(self.tokens, self.value_heads, 128),
                metadata.num_tokens,
                eps=module.norm.variance_epsilon,
                activation=module.norm.activation,
            )
        else:
            self._use_fused_conv = True
            self._use_accepted = bool(in_place)
            decode_key = (
                "gdn.decode", module.A_log.data_ptr(), self.key_heads, self.value_heads, gate,
                (int(state.convolution.shape[1]), int(state.convolution.shape[2])), self._use_accepted,
            )
            calls = gdn.Calls(
                dtype=torch.bfloat16, state_dtype=torch.float32, gate_dtype=torch.bfloat16,
                index_dtype=torch.int64, accepted_dtype=torch.int32 if self._use_accepted else None,
            )
            conv_params = gdn.ConvParams(weight=conv_weight, state_shape=tuple(state.convolution.shape))
            prepared = session.get_or_prepare(
                decode_key, lambda: gdn.prepare_decode(params, calls, conv=conv_params), keep=(module.A_log, conv_weight),
            )
            self._gdn_key = breeze_op_key(prepared)
            conv_slots = int(state.convolution.shape[0])
            self._gdn_buffers = session.buffers(
                lambda p=prepared, n=conv_slots: (0, int(gdn.sizes(p, conv_slots=n).state)),
            )
        self._functional_mode = False

    def functional(self, *, session=None, dynamic_metadata: bool = False) -> BreezeGDN:
        if self._functional_mode:
            return self
        self._functional_mode = True
        for projection in self.projections.values():
            projection.functional(session=session)
        if self._conv is not None:
            self._conv.functional(session=session)
        if self.recovered is not None:
            self.recovered.functional(dynamic_metadata=dynamic_metadata)
        if self.output_norm is not None:
            self.output_norm.functional(session=session, dynamic_live=dynamic_metadata)
        self.scratch = None
        if dynamic_metadata:
            self.metadata = None
        return self

    def _run_sequence(
        self,
        projected: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        records: GDNRecords | None = None,
        metadata: DeltaMetadata | None = None,
    ) -> torch.Tensor:
        runtime_metadata = metadata
        metadata = self.metadata if metadata is None else metadata
        if metadata is None:
            raise ValueError("BreezeGDN requires metadata at invocation")
        state = self.state
        if self.mode == "prefill":
            has_state = ~metadata.fresh
            convolved = self._conv(
                projected, state.convolution,
                cu_seqlens=metadata.query_start_loc, slots=metadata.convolution_slots, has_state=has_state,
            )
            gated = torch.zeros((self.tokens, self.value_heads * 128), dtype=torch.bfloat16, device=projected.device)
            torch.ops.breeze.gdn_prefill(
                convolved, self._gdn_key, a, b, z, state.recurrent, gated,
                metadata.query_start_loc, metadata.final_state_indices,
                has_state=has_state, null_slot=0,
            )
            return gated
        if self.recovered is not None:
            convolved = self._conv(
                projected, state.convolution,
                cu_seqlens=metadata.query_start_loc, slots=metadata.convolution_slots,
                num_accepted=metadata.accepted_tokens,
            )
            recurrence = self.recovered(convolved, a, b, records=records, metadata=runtime_metadata)
            recurrence = recurrence.view(self.tokens, self.value_heads, 128)
            return self.output_norm(recurrence, z.view_as(recurrence), live=metadata.num_tokens).view(self.tokens, -1)
        gated = torch.zeros((self.tokens, self.value_heads * 128), dtype=torch.bfloat16, device=projected.device)
        if self._use_accepted:
            slots = metadata.state_indices[:, :1].expand(-1, metadata.state_indices.shape[1]).contiguous()
            accepted = metadata.accepted_tokens
        else:
            slots = metadata.state_indices[:, 0].contiguous()
            accepted = None
        _, op_state = self._gdn_buffers.get()
        torch.ops.breeze.gdn_decode(
            projected, self._gdn_key, a, b, z, state.recurrent, gated,
            metadata.query_start_loc, slots,
            num_accepted=accepted, null_slot=0,
            conv_state=state.convolution if self._use_fused_conv else None,
            state=op_state,
        )
        return gated

    def __call__(
        self,
        source: torch.Tensor,
        *,
        records: GDNRecords | None = None,
        metadata: DeltaMetadata | None = None,
    ) -> torch.Tensor:
        if self._functional_mode:
            qkvz = self.projections["in_proj_qkvz"](source)
            ba = self.projections["in_proj_ba"](source)
            projected, z = qkvz.split((10240, 6144), dim=-1)
            b, a = ba.chunk(2, dim=-1)
            gated = self._run_sequence(projected, z, a, b, records=records, metadata=metadata)
            return self.projections["out_proj"](gated)
        if records is not None or metadata is not None:
            raise ValueError("runtime GDN operands require functional execution")
        scratch = self.scratch
        self.projections["in_proj_qkvz"](source)
        self.projections["in_proj_ba"](source)
        if self.recovered is not None:
            convolved = self._conv(
                scratch.projected_qkv, self.state.convolution,
                cu_seqlens=self.metadata.query_start_loc, slots=self.metadata.convolution_slots,
                num_accepted=self.metadata.accepted_tokens,
            )
            scratch.convolved_qkv.copy_(convolved)
            self.recovered()
            self.output_norm()
        else:
            gated = self._run_sequence(scratch.projected_qkv, scratch.z, scratch.a, scratch.b, metadata=self.metadata)
            scratch.gated.copy_(gated)
        return self.projections["out_proj"](scratch.gated)


__all__ = [
    "BreezeGDN",
    "DeltaMetadata",
    "DeltaState",
    "GDNLayerRecords",
    "GDNRecords",
    "GDNScratch",
    "GDNState",
    "PreparedGDNCommit",
    "PreparedGatedRMSNorm",
    "PreparedRecoveredRecurrence",
]
