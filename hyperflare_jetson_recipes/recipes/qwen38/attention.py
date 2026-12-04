# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Qwen sparse attention (QSA) with FP8 paged KV cache and rolling-ring selector."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

# Register torch.ops.breeze.* at module import time for CompilePool spawn workers.
import breeze.torch_ops  # noqa: F401

from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinear, BreezeLinearWeight
from hyperflare_jetson_recipes.components.head_norm_rope import qk_head_norm_mrope
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession, breeze_op_key


@dataclass(frozen=True)
class RotaryTables:
    cos: torch.Tensor
    sin: torch.Tensor
    axes: torch.Tensor

    @classmethod
    def allocate(cls, config, capacity: int, device: torch.device) -> RotaryTables:
        if capacity <= 0:
            raise ValueError("rotary position capacity must be positive")
        rope = config.rope_parameters
        if (config.head_dim != 256 or rope["partial_rotary_factor"] != 0.25
                or tuple(rope["mrope_section"]) != (11, 11, 10)
                or rope["rope_theta"] != 10000000):
            raise ValueError("Qwen rotary geometry differs from the checkpoint contract")
        kind, scale = rope.get("rope_type", "default"), None
        if kind == "default":
            inverse = (1.0 / (rope["rope_theta"] ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))).to(device)
        elif kind == "yarn":
            from transformers import PretrainedConfig
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            canonical = PretrainedConfig(
                rope_parameters={key: value for key, value in rope.items() if not key.startswith("mrope_")},
                head_dim=config.head_dim,
                hidden_size=config.head_dim,
                num_attention_heads=1,
                max_position_embeddings=rope["original_max_position_embeddings"],
            )
            inverse, scale = ROPE_INIT_FUNCTIONS["yarn"](canonical, device=device)
        else:
            raise ValueError(f"Qwen rotary tables do not implement rope_type {kind!r}")
        frequency = torch.arange(capacity, device=device, dtype=torch.float32)[:, None] * inverse
        axes = persistent_zeros((32,), dtype=torch.int64, device=device)
        axes[1:33:3] = 1
        axes[2:30:3] = 2
        cos = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        sin = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        torch.cos(frequency, out=cos)
        torch.sin(frequency, out=sin)
        if scale is not None:
            cos.mul_(scale)
            sin.mul_(scale)
        return cls(cos, sin, axes)


@dataclass(frozen=True)
class QSAState:
    main_k_cache: torch.Tensor
    main_v_cache: torch.Tensor
    compressed_k_cache: torch.Tensor
    raw_k_ring: torch.Tensor
    raw_logical_positions: torch.Tensor
    raw_rope_positions: torch.Tensor
    raw_interval_start_positions: torch.Tensor

    @classmethod
    def allocate(
        cls, *, pages: int, slots: int, device: torch.device,
        page_size: int = 64, draft_tokens: int = 0, kv_heads: int = 2,
    ) -> QSAState:
        if pages <= 0 or slots <= 0:
            raise ValueError("QSA page and state capacities must be positive")

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, device=device, dtype=dtype)

        raw_window = 4 + int(draft_tokens)
        return cls(
            zeros((pages, page_size, kv_heads, 256), torch.float8_e4m3fn),
            zeros((pages, page_size, kv_heads, 256), torch.float8_e4m3fn),
            zeros((pages, page_size // 4, 128)),
            zeros((slots, raw_window, 128)),
            zeros((slots, 0), torch.int64),
            zeros((slots, raw_window, 3), torch.int32),
            zeros((slots,), torch.int64),
        )

    def resize_pages_for_preparation(
        self, pages: int, *, metadata_mode=None, storage=None, prefix: str = "", backed_pages=None,
    ) -> QSAState:
        if type(pages) is not int or pages <= 0:
            raise ValueError("QSA page capacity must be positive")

        def pages_like(value, name):
            if metadata_mode is not None:
                from ignition.preparation.deferred import deferred_tensor

                return deferred_tensor((pages, *value.shape[1:]), dtype=value.dtype, device=value.device, mode=metadata_mode)
            if storage is not None:
                return storage.device_allocate(
                    prefix + name, (pages, *value.shape[1:]), value.dtype,
                    group="KV_PAGES", maximum=pages, units=backed_pages,
                )
            return torch.zeros((pages, *value.shape[1:]), dtype=value.dtype, device=value.device)

        return type(self)(
            pages_like(self.main_k_cache, "key"),
            pages_like(self.main_v_cache, "value"),
            pages_like(self.compressed_k_cache, "selector"),
            self.raw_k_ring,
            self.raw_logical_positions,
            self.raw_rope_positions,
            self.raw_interval_start_positions,
        )


@dataclass(frozen=True)
class QSAMetadata:
    main_block_table: torch.Tensor
    compressed_block_table: torch.Tensor
    raw_state_slot_ids: torch.Tensor
    request_ids: torch.Tensor
    query_positions: torch.Tensor
    rope_positions: torch.Tensor
    sequence_lengths: torch.Tensor
    query_start_loc: torch.Tensor
    num_accepted_tokens: torch.Tensor
    is_prefilling: torch.Tensor
    slot_mapping: torch.Tensor

    @classmethod
    def allocate(cls, *, tokens: int, batch: int, context: int, device: torch.device, page_size: int = 64) -> QSAMetadata:
        if tokens < batch or min(batch, context) <= 0 or context % page_size:
            raise ValueError("QSA requires positive, page-aligned capacity and tokens >= batch")

        def full(shape, value=-1, dtype=torch.int64):
            return torch.full(shape, value, dtype=dtype, device=device)

        return cls(
            full((batch, context // page_size), dtype=torch.int32),
            full((batch, context // page_size), dtype=torch.int32),
            full((batch,)),
            full((tokens,)),
            full((tokens,)),
            full((tokens, 3)),
            full((batch,), 0, torch.int32),
            full((batch + 1,), 0, torch.int32),
            full((batch,), 0, torch.int32),
            full((batch,), False, torch.bool),
            full((tokens,)),
        )


@dataclass(frozen=True)
class QSAScratch:
    projected_qkv: torch.Tensor
    projected_index: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, output=None) -> QSAScratch:
        if tokens <= 0:
            raise ValueError("QSA token capacity must be positive")

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, device=device, dtype=dtype)

        return cls(
            zeros(tokens, 24 * 512 + 2 * 2 * 256),
            zeros(tokens, 640),
            zeros(tokens, 24 * 256),
            zeros(tokens, 2560) if output is None else output,
        )

    def rows(self, tokens: int) -> QSAScratch:
        return QSAScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class BreezeQSARouting:
    """Precomputed packed Breeze QSA metadata shared across all QSA layers in one forward."""

    cu_seqlens: torch.Tensor
    seq_lens: torch.Tensor
    raw_slots: torch.Tensor
    slots_in: torch.Tensor
    rope_pos_in: torch.Tensor
    gather_idx: torch.Tensor | None
    dest: torch.Tensor | None
    active: torch.Tensor | None


def prepare_breeze_qsa_routing(
    metadata: QSAMetadata, *, batch: int, tokens: int, fixed_stride: bool,
) -> BreezeQSARouting:
    """Build dense Breeze ``cu_seqlens`` routing once per forward."""
    dev = metadata.request_ids.device
    if not fixed_stride:
        cu_seqlens = metadata.query_start_loc
        counts = cu_seqlens[1:] - cu_seqlens[:-1]
        seq_lens = torch.where(counts > 0, metadata.sequence_lengths, 0)
        raw_slots = torch.where(counts > 0, metadata.raw_state_slot_ids.to(torch.int32), -1)
        return BreezeQSARouting(
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            raw_slots=raw_slots,
            slots_in=metadata.slot_mapping,
            rope_pos_in=metadata.rope_positions.to(torch.int32).contiguous(),
            gather_idx=None,
            dest=None,
            active=None,
        )
    if batch == 1:
        count = (metadata.request_ids == 0).sum(dtype=torch.int32)
        cu_seqlens = torch.stack((count.new_zeros(()), count))
        seq_lens = torch.where(count > 0, metadata.sequence_lengths, 0)
        raw_slots = torch.where(count > 0, metadata.raw_state_slot_ids.to(torch.int32), -1)
        return BreezeQSARouting(
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            raw_slots=raw_slots,
            slots_in=metadata.slot_mapping,
            rope_pos_in=metadata.rope_positions.to(torch.int32).contiguous(),
            gather_idx=None,
            dest=None,
            active=None,
        )
    req_ids = metadata.request_ids
    active = (req_ids >= 0) & (req_ids < batch)
    row_range = torch.arange(batch, dtype=torch.int64, device=dev)
    counts = (req_ids[:, None] == row_range[None, :]).sum(dim=0, dtype=torch.int32)
    cu_seqlens = torch.cat((counts.new_zeros((1,)), counts.cumsum(0, dtype=torch.int32)))
    seq_lens = torch.where(counts > 0, metadata.sequence_lengths, 0)
    raw_slots = torch.where(counts > 0, metadata.raw_state_slot_ids.to(torch.int32), -1)
    active_pos = active.to(torch.int64).cumsum(0) - 1
    total = active.to(torch.int64).sum()
    inactive_pos = total + (~active).to(torch.int64).cumsum(0) - 1
    dest = torch.where(active, active_pos, inactive_pos)
    gather_idx = torch.empty((tokens,), dtype=torch.int64, device=dev)
    gather_idx.scatter_(0, dest, torch.arange(tokens, dtype=torch.int64, device=dev))
    return BreezeQSARouting(
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        raw_slots=raw_slots,
        slots_in=metadata.slot_mapping.index_select(0, gather_idx).contiguous(),
        rope_pos_in=metadata.rope_positions.index_select(0, gather_idx).to(torch.int32).contiguous(),
        gather_idx=gather_idx,
        dest=dest,
        active=active,
    )


class PreparedQSA:
    """Single-GPU Breeze QSA: fused QK norm + MRoPE, FP8 KV write, top-512 block selection, gated attention."""

    def __init__(
        self,
        module: torch.nn.Module,
        weights: Mapping[str, BreezeLinearWeight | torch.Tensor],
        source: torch.Tensor,
        scratch: QSAScratch,
        state: QSAState,
        metadata: QSAMetadata,
        rotary: RotaryTables,
        *,
        session: BreezeSession,
        name: str = "",
        cache_page_capacity: int | None = None,
        cache_only: bool = False,
        fixed_stride: bool = False,
    ) -> None:
        from breeze import attention, kv_cache, select

        self.q_heads = 24
        self.kv_heads = 2
        self.tokens = int(source.shape[0])
        self.batch = int(metadata.main_block_table.shape[0])
        self.table_width = int(metadata.main_block_table.shape[1])
        self.page_size = int(state.main_k_cache.shape[1])
        self.device = source.device
        self.state = state
        self.rotary = rotary
        self.cache_only = bool(cache_only)
        self._fixed_stride = bool(fixed_stride)
        self.cache_page_capacity = state.main_k_cache.shape[0] if cache_page_capacity is None else int(cache_page_capacity)
        if self.cache_page_capacity < state.main_k_cache.shape[0]:
            raise ValueError("cache_page_capacity cannot be smaller than the bound cache pool")

        if bool((metadata.request_ids >= 0).any().item()) or bool((metadata.slot_mapping >= 0).any().item()):
            raise ValueError("QSA preparation requires inactive metadata rows (request_ids < 0, slot_mapping < 0)")
        self.q_norm_weight = module.q_norm.weight.detach()
        self.k_norm_weight = module.k_norm.weight.detach()
        if self.q_norm_weight.shape != (256,) or self.k_norm_weight.shape != (256,):
            raise ValueError("QSA requires ungrouped per-head [256] Q/K RMSNorm weights")
        if getattr(module.q_norm, "group_size", None) is not None or getattr(module.k_norm, "group_size", None) is not None:
            raise ValueError("QSA requires ungrouped Q/K RMSNorm modules")
        q_eps = float(module.q_norm.eps)
        k_eps = float(module.k_norm.eps)
        if q_eps != k_eps or q_eps <= 0:
            raise ValueError("QSA Q/K norms must share a positive epsilon")
        self.q_norm_eps = q_eps
        if type(module.q_norm) is not type(module.k_norm):
            raise ValueError("QSA Q/K norms must share the same module type")
        if isinstance(module.q_norm, torch.nn.RMSNorm):
            self._qk_norm_zero_centered = False
        else:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

            if not isinstance(module.q_norm, Qwen4ExpTextRMSNorm):
                raise ValueError(f"unsupported QSA Q/K norm type: {type(module.q_norm).__name__}")
            self._qk_norm_zero_centered = True

        for param_tensor in (
            self.q_norm_weight,
            self.k_norm_weight,
            module.indexer.q_layernorm.weight,
            module.indexer.k_layernorm.weight,
        ):
            record_numeric_tensor(param_tensor)

        expected = {"qkv_proj", "indexer.index_qk_proj"} if cache_only else {"qkv_proj", "o_proj", "indexer.index_qk_proj"}
        if set(weights) != expected:
            raise ValueError(f"QSA requires {sorted(expected)} weights (got {sorted(weights)})")

        self.projections: dict[str, BreezeLinear] = {
            "qkv_proj": BreezeLinear(source, weights["qkv_proj"], scratch.projected_qkv, session=session, name=f"{name}.qkv_proj"),
            "indexer.index_qk_proj": BreezeLinear(source, weights["indexer.index_qk_proj"], scratch.projected_index, session=session, name=f"{name}.index_qk"),
        }
        if not cache_only:
            self.projections["o_proj"] = BreezeLinear(scratch.gated, weights["o_proj"], scratch.output, session=session, name=f"{name}.o_proj")

        eps = float(module.config.rms_norm_eps)
        self._fp8_cache = state.main_k_cache.dtype == torch.float8_e4m3fn
        self._kv_scale = (
            session.get_or_prepare(
                ("qsa.unit_fp8_scale",),
                lambda: persistent_copy(torch.ones(1, dtype=torch.float32, device=self.device)),
            )
            if self._fp8_cache else None
        )
        if self._kv_scale is not None:
            record_numeric_tensor(self._kv_scale)

        rope_key = ("select.rope", rotary.cos.data_ptr(), rotary.sin.data_ptr(), rotary.axes.data_ptr())
        rope_table, rope_axes = session.get_or_prepare(
            rope_key,
            lambda: (
                persistent_cat((rotary.cos.to(torch.bfloat16), rotary.sin.to(torch.bfloat16)), dim=-1),
                tuple(int(axis) for axis in rotary.axes.tolist()),
            ),
            keep=(rotary.cos, rotary.sin, rotary.axes),
        )
        record_numeric_tensor(rope_table)
        self._rope_table = rope_table

        kv_key = ("kv_cache", 256, self.kv_heads, self.page_size, state.main_k_cache.dtype)
        kv_writer = session.get_or_prepare(
            kv_key,
            lambda: kv_cache.prepare(
                head_dim=256,
                kv_heads=self.kv_heads,
                page_size=self.page_size,
                cache_dtype=state.main_k_cache.dtype,
                input_dtype=torch.bfloat16,
                device=self.device,
            ),
        )
        self._kv_key = breeze_op_key(kv_writer)

        sel_key = (
            "select",
            module.indexer.q_layernorm.weight.data_ptr(),
            module.indexer.k_layernorm.weight.data_ptr(),
            rope_table.data_ptr(),
            rope_axes,
            self.page_size,
        )
        selector = session.get_or_prepare_rows(
            sel_key,
            self.tokens,
            lambda max_rows: select.prepare(
                heads=4,
                head_dim=128,
                block=4,
                max_blocks=512,
                page_size=self.page_size,
                max_rows=max_rows,
                norm=select.NormWeights(
                    q=module.indexer.q_layernorm.weight.detach(),
                    k=module.indexer.k_layernorm.weight.detach(),
                    eps=eps,
                    zero_centered=True,
                ),
                rope=select.Rope(cos_sin=rope_table, axes=rope_axes),
                device=self.device,
            ),
            keep=(module.indexer.q_layernorm.weight, module.indexer.k_layernorm.weight, rope_table),
        )
        self._select_key = breeze_op_key(selector)
        self._select_buffers = session.buffers(
            lambda s=selector: ((sz := select.sizes(s)).workspace, sz.state),
        )

        self._use_bitmap = self.tokens > attention.DECODE_MAX
        raw_words = (self.table_width * (self.page_size // 4) + 31) // 32
        self._bitmap_words = ((raw_words + 3) // 4) * 4

        self._attn_key: torch.Tensor | None = None
        self._attn_buffers = None
        if not cache_only:
            attn_key = ("attention.selected", self.q_heads, self.kv_heads, 256, self.page_size, state.main_k_cache.dtype)
            attn = session.get_or_prepare_rows(
                attn_key,
                self.tokens,
                lambda max_rows: attention.prepare_batch(
                    q_heads=self.q_heads,
                    kv_heads=self.kv_heads,
                    head_dim=256,
                    page_size=self.page_size,
                    cache_dtype=state.main_k_cache.dtype,
                    kv_layout=attention.CacheForm.SEPARATE,
                    block=4,
                    max_blocks=512,
                    gate=True,
                    causal=True,
                    max_rows=max_rows,
                    device=self.device,
                ),
            )
            self._attn_key = breeze_op_key(attn)
            session.declare((attention.tune_entry(attn, (self.tokens,)),))
            self._attn_buffers = session.buffers(
                lambda a=attn: ((sz := attention.sizes(a)).workspace, sz.state),
            )

    def rebind_pages_for_preparation(self, state: QSAState) -> None:
        if state.main_k_cache.shape[0] > self.cache_page_capacity:
            raise ValueError("replacement cache exceeds prepared QSA page capacity")
        for name in ("raw_k_ring", "raw_rope_positions"):
            before, after = getattr(self.state, name), getattr(state, name)
            if (after.data_ptr() != before.data_ptr() or after.shape != before.shape
                    or after.stride() != before.stride() or after.dtype != before.dtype
                    or after.device != before.device):
                raise ValueError("page rebinding must preserve raw selector state storage")
        pages = state.main_k_cache.shape[0]
        for name in ("main_k_cache", "main_v_cache", "compressed_k_cache"):
            before, after = getattr(self.state, name), getattr(state, name)
            if (after.shape[0] != pages or before.shape[1:] != after.shape[1:]
                    or before.stride()[1:] != after.stride()[1:]
                    or before.dtype != after.dtype or before.device != after.device
                    or not after.is_contiguous()):
                raise ValueError("page rebinding must preserve the prepared cache ABI")
        self.state = state

    def functional(self, *, session=None) -> PreparedQSA:
        for projection in self.projections.values():
            projection.functional(session=session)
        return self

    def _prepare_qkv_runtime(self, projected_qkv: torch.Tensor, metadata: QSAMetadata):
        q_width = self.q_heads * 512
        kv_width = self.kv_heads * 256
        gate = projected_qkv[:, :q_width].view(self.tokens, self.q_heads, 512)[..., 256:]
        value = projected_qkv[:, q_width + kv_width:].view(self.tokens, self.kv_heads, 256)
        query, key = qk_head_norm_mrope(
            projected_qkv,
            self.q_norm_weight,
            self.k_norm_weight,
            metadata.rope_positions,
            self.rotary.cos,
            self.rotary.sin,
            q_heads=self.q_heads,
            kv_heads=self.kv_heads,
            eps=self.q_norm_eps,
            zero_centered=self._qk_norm_zero_centered,
        )
        return query, gate, key, value

    def __call__(
        self,
        source: torch.Tensor,
        metadata: QSAMetadata,
        *,
        routing: BreezeQSARouting | None = None,
    ) -> torch.Tensor | None:
        projected_index = self.projections["indexer.index_qk_proj"](source)
        projected_qkv = self.projections["qkv_proj"](source)
        query, gate, key, value = self._prepare_qkv_runtime(projected_qkv, metadata)
        gate = gate.reshape(self.tokens, self.q_heads * 256).contiguous()

        torch.ops.breeze.kv_cache(
            key, self._kv_key, value,
            self.state.main_k_cache, self.state.main_v_cache, metadata.slot_mapping,
            k_scale=self._kv_scale, v_scale=self._kv_scale,
        )

        dev = source.device
        if routing is None:
            routing = prepare_breeze_qsa_routing(
                metadata, batch=self.batch, tokens=self.tokens, fixed_stride=self._fixed_stride,
            )
        raw_index_key = projected_index[:, 512:]
        raw_key_in = (
            raw_index_key.index_select(0, routing.gather_idx).contiguous()
            if routing.gather_idx is not None else raw_index_key
        )
        torch.ops.breeze.select_write(
            raw_key_in, self._select_key,
            self.state.raw_k_ring, self.state.compressed_k_cache,
            routing.slots_in, routing.cu_seqlens, routing.seq_lens, routing.raw_slots,
            rope_positions=routing.rope_pos_in, raw_positions=self.state.raw_rope_positions,
        )
        if self.cache_only:
            return None

        index_query = projected_index[:, :512].view(self.tokens, 4, 128)
        if routing.gather_idx is not None:
            query_in = query.index_select(0, routing.gather_idx).contiguous()
            gate_in = gate.index_select(0, routing.gather_idx).contiguous()
            iq_in = index_query.index_select(0, routing.gather_idx).contiguous()
        else:
            query_in, gate_in, iq_in = query, gate, index_query

        block_ids = torch.empty((self.tokens, 512), dtype=torch.int32, device=dev)
        bitmap = torch.empty((self.tokens, self._bitmap_words), dtype=torch.int32, device=dev) if self._use_bitmap else None
        sel_ws, sel_st = self._select_buffers.get()
        torch.ops.breeze.select_run(
            iq_in, self._select_key,
            self.state.compressed_k_cache, metadata.main_block_table, routing.cu_seqlens, routing.seq_lens, block_ids,
            workspace=sel_ws, state=sel_st, bitmap=bitmap, rope_positions=routing.rope_pos_in,
        )

        attended_in = torch.zeros((self.tokens, self.q_heads, 256), dtype=source.dtype, device=dev)
        attn_ws, attn_st = self._attn_buffers.get()
        torch.ops.breeze.attention_batch(
            query_in, self._attn_key,
            self.state.main_k_cache, self.state.main_v_cache, metadata.main_block_table, routing.seq_lens,
            attended_in, routing.cu_seqlens,
            workspace=attn_ws, state=attn_st,
            scales_k=self._kv_scale, scales_v=self._kv_scale, gate=gate_in,
            blocks_ids=None if self._use_bitmap else block_ids,
            blocks_words=bitmap if self._use_bitmap else None,
        )

        if routing.dest is not None:
            attended_flat = torch.where(
                routing.active[:, None],
                attended_in.view(self.tokens, self.q_heads * 256).index_select(0, routing.dest),
                0,
            ).contiguous()
        else:
            attended_flat = attended_in.view(self.tokens, self.q_heads * 256)

        output = self.projections["o_proj"](attended_flat)
        output.masked_fill_((metadata.request_ids < 0)[:, None], 0)
        return output
