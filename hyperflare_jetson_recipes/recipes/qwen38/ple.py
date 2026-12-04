# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Qwen per-layer embedding (PLE) table, staged lookup, and dilated convolution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math

from safetensors import safe_open
import torch

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.runtime_core import FileSource
from ignition.progress import phase

from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinear, BreezeRMSNorm, BreezeShortConv
from hyperflare_jetson_recipes.components.breeze_ple import BreezePLELookup
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .checkpoint import CheckpointManifest
from .checkpoint_schema import PLE_PREFIX, TEXT_PREFIX

PLE_LAYER_PREFIX = f"{TEXT_PREFIX}.layers.1.ple"
TABLE_ROWS = 320001536
ROWS_PER_PLANE = 2500012
TABLE_BYTES = TABLE_ROWS * 90


@dataclass(frozen=True)
class LookaheadInputs:
    """Upcoming prefill-chunk token window consumed by graph-driven advisory prefetch."""

    lookahead_token_ids: torch.Tensor
    lookahead_query_lengths: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, sequences: int, device, *, eos_token_id: int = 248044) -> LookaheadInputs:
        if any(type(v) is not int or v <= 0 for v in (tokens, sequences)):
            raise ValueError("PLE lookahead capacities must be positive")
        return cls(
            torch.full((tokens,), eos_token_id, dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "lookahead_token_ids": self.lookahead_token_ids,
            "lookahead_query_lengths": self.lookahead_query_lengths,
        }


def _read_small(manifest: CheckpointManifest, name: str) -> torch.Tensor:
    from ignition.preparation.checkpoint_source import read_small_tensor, source_for

    info = manifest.tensors[name]
    if info.nbytes > 1024:
        raise ValueError(f"{name}: expected small PLE metadata tensor (<= 1024 bytes, got {info.nbytes})")
    if source_for(manifest.snapshot) is not None:
        return read_small_tensor(manifest, name, limit=1024)
    with safe_open(manifest.snapshot / info.shard, framework="pt", device="cpu") as handle:
        slice_view = handle.get_slice(name)
        if tuple(slice_view.get_shape()) != info.shape or slice_view.get_dtype() != info.dtype:
            raise ValueError(f"{name} metadata changed after checkpoint inspection")
        return handle.get_tensor(name).clone()


@dataclass
class PLETable:
    config: dict
    vocab_size: int
    pad_token_id: int
    max_order: int
    heads_per_order: int
    head_count: int
    embedding_dim: int
    multipliers: torch.Tensor
    prime_sizes: torch.Tensor
    table_offsets: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    scales: torch.Tensor
    hashes: torch.Tensor
    mailbox: object
    ready: object
    sources: tuple
    global_scale: float
    sequence: torch.Tensor | None = None
    timings: object = None
    prefetch_mailbox: object = None

    @classmethod
    def load(cls, manifest: CheckpointManifest, device, *, tokens: int, progress=None, host_allocator=None) -> PLETable:
        device = torch.device(device)
        config = json.loads((manifest.snapshot / "config.json").read_text())["text_config"]
        eos = config["eos_token_id"]
        pad_token_id = int(eos[0] if isinstance(eos, list) else eos)
        vocab_size = int(config["vocab_size"])
        max_order = int(config["ngram_size"])
        heads_per_order = int(config["heads_per_ngram"])
        head_count = (max_order - 1) * heads_per_order
        embedding_dim = int(config["ple_embed_dim"])
        if head_count <= 0 or embedding_dim != head_count * 160:
            raise ValueError(f"unexpected PLE geometry: head_count={head_count}, embedding_dim={embedding_dim}")

        multipliers = _read_small(manifest, f"{PLE_PREFIX}.layer_multipliers").to(dtype=torch.int64).reshape(-1)
        prime_sizes = _read_small(manifest, f"{PLE_PREFIX}.ngram_heads_vocab_sizes").to(dtype=torch.int64).reshape(-1)
        table_offsets = _read_small(manifest, f"{PLE_PREFIX}.ngram_heads_offsets").to(dtype=torch.int64).reshape(-1)
        if prime_sizes.numel() != head_count or table_offsets.numel() != head_count:
            raise ValueError("PLE prime_sizes and table_offsets must match head_count")
        if int(table_offsets[-1].item() + prime_sizes[-1].item()) > TABLE_ROWS:
            raise ValueError("PLE table offsets exceed 320001536 rows")

        scale = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.weight_scale_2")
        if scale.dtype != torch.float32 or scale.shape != (1,) or not bool(torch.isfinite(scale).all() & (scale > 0).all()):
            raise ValueError("PLE global scale must be a finite positive FP32 scalar")

        sources = []
        with phase(progress, "Prepare embedding tables") as stage:
            for suffix, columns, dtype in (("weight", 80, "U8"), ("weight_scale", 10, "F8_E4M3")):
                plane = []
                for shard in range(TABLE_ROWS // ROWS_PER_PLANE):
                    name = f"{PLE_PREFIX}.ngram_embedding.shard_{shard}.{suffix}"
                    metadata = manifest.tensors[name]
                    if metadata.shape != (ROWS_PER_PLANE, columns) or metadata.dtype != dtype:
                        raise ValueError(f"{name}: invalid PLE table geometry or dtype")
                    plane.append(FileSource(manifest.snapshot / metadata.shard, metadata.offset, metadata.nbytes))
                sources.append(tuple(plane))
            shape = (tokens * head_count + 1,)
            prefetch_shape = (tokens * head_count + 2,)
            if host_allocator is None:
                from b12x.sequence._shared.disk_table import MappedHostAllocation

                mailbox = MappedHostAllocation(shape, torch.int64, device)
                prefetch_mailbox = MappedHostAllocation(prefetch_shape, torch.int64, device)
            else:
                mailbox = host_allocator("ple_requests", shape, torch.int64)
                prefetch_mailbox = host_allocator("ple_prefetch", prefetch_shape, torch.int64)
            try:
                mailbox.host_view.zero_()
                prefetch_mailbox.host_view.zero_()
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(device))
                table = cls(
                    config=config,
                    vocab_size=vocab_size,
                    pad_token_id=pad_token_id,
                    max_order=max_order,
                    heads_per_order=heads_per_order,
                    head_count=head_count,
                    embedding_dim=embedding_dim,
                    multipliers=multipliers,
                    prime_sizes=prime_sizes,
                    table_offsets=table_offsets,
                    scale=persistent_empty(scale.shape, scale.dtype, device).copy_(scale),
                    weights=torch.zeros((tokens * head_count, 80), dtype=torch.uint8, device=device),
                    scales=torch.zeros((tokens * head_count, 10), dtype=torch.uint8, device=device),
                    hashes=torch.full((tokens, head_count), -1, dtype=torch.int64, device=device),
                    mailbox=mailbox,
                    ready=ready,
                    sources=tuple(sources),
                    global_scale=float(scale.item()),
                    prefetch_mailbox=prefetch_mailbox,
                )
            except BaseException:
                if prefetch_mailbox is not None:
                    prefetch_mailbox.close()
                mailbox.close()
                raise
            stage.update(f"{TABLE_BYTES / (1 << 30):.1f} GiB table")
        return table

    def buffers(self) -> dict[str, torch.Tensor]:
        return dict(
            ple_weights=self.weights,
            ple_scales=self.scales,
            ple_hashes=self.hashes,
            ple_requests=self.mailbox.device_view,
            **({"ple_prefetch": self.prefetch_mailbox.device_view} if self.prefetch_mailbox is not None else {}),
            **self.timings.buffers(),
        )

    def events(self) -> dict[str, object]:
        return {"ple_ready": self.ready.cuda_event}

    def export_metadata(self) -> dict[str, object]:
        hashes = dict(
            method="EOS_XOR_MODULO",
            orders=[order for order in range(2, self.max_order + 1) for _ in range(self.heads_per_order)],
            multipliers=[int(v) for v in self.multipliers.tolist()],
            primes=[int(v) for v in self.prime_sizes.tolist()],
            offsets=[int(v) for v in self.table_offsets.tolist()],
        )
        table = dict(
            layer=1,
            rows=TABLE_ROWS,
            embedding_width=160,
            scale_block=16,
            encoding="NVFP4_E4M3_GLOBAL",
            weight_buffer="ple_weights",
            scale_buffer="ple_scales",
            hash_buffer="ple_hashes",
            ready_event="ple_ready",
            request_buffer="ple_requests",
            **({"prefetch_buffer": "ple_prefetch"} if self.prefetch_mailbox is not None else {}),
            global_scale=self.global_scale,
            hash=hashes,
        )
        for name, sources in zip(("weights", "scales"), self.sources, strict=True):
            table[name] = [dict(path=str(source.path), offset=source.offset, nbytes=source.nbytes) for source in sources]
        return dict(
            pad_token_id=self.pad_token_id,
            compressed_vocabulary=self.vocab_size,
            tables=[table],
        )

    def close(self) -> None:
        if self.prefetch_mailbox is not None:
            self.prefetch_mailbox.close()
        self.mailbox.close()


@dataclass(frozen=True)
class PLEMetadata:
    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    committed_history: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, sequences: int, device, *, eos_token_id: int = 248044) -> PLEMetadata:
        if any(type(v) is not int or v <= 0 for v in (tokens, sequences)):
            raise ValueError("PLE token and sequence capacities must be positive")
        return cls(
            torch.full((tokens,), eos_token_id, dtype=torch.int64, device=device),
            torch.zeros((sequences + 1,), dtype=torch.int32, device=device),
            torch.full((sequences, 2), eos_token_id, dtype=torch.int64, device=device),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.bool, device=device),
            torch.ones((sequences,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class PLEScratch:
    embedding: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    gated: torch.Tensor
    normalized: torch.Tensor
    convolved: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device) -> PLEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("PLE token capacity must be positive")
        return cls(*(torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                     for width in (2560, 10240, 2560, 10240, 10240, 10240, 10240)))


def allocate_convolution_state(slots: int, device, *, speculative_tokens: int = 0) -> torch.Tensor:
    if type(slots) is not int or slots <= 0 or type(speculative_tokens) is not int or speculative_tokens < 0:
        raise ValueError("PLE needs positive state capacity and nonnegative speculative capacity")
    return torch.zeros((slots, 10240, 9 + speculative_tokens), dtype=torch.bfloat16, device=device)


class PreparedPLE:
    """Pure-Breeze layer-1 PLE lookup, gating, normalization, and dilation-3 short convolution."""

    def __init__(
        self,
        module: torch.nn.Module,
        projections: Mapping[str, torch.Tensor],
        table: PLETable,
        source: torch.Tensor,
        scratch: PLEScratch,
        convolution_state: torch.Tensor,
        metadata: PLEMetadata,
        *,
        mode: str,
        session: BreezeSession,
        name: str = "ple",
        lookahead_inputs: LookaheadInputs | None = None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError("PLE mode must be decode or prefill")
        self.tokens = int(source.shape[0])
        self.device = source.device
        self.state = convolution_state
        if source.shape != (self.tokens, 10240) or source.dtype != torch.bfloat16:
            raise ValueError("PLE input must be BF16 [tokens, 10240]")
        if convolution_state.ndim != 3 or convolution_state.shape[1] != 10240 or convolution_state.shape[2] < 9:
            raise ValueError("PLE convolution state must be [slots, 10240, 9 + speculative_tokens]")
        if set(projections) != {"key_proj", "value_proj"}:
            raise ValueError("PLE requires key_proj and value_proj weights")
        for param in (module.conv1d.weight, module.norm_key.weight, module.norm_query.weight, module.norm_conv.weight):
            if param.device != self.device:
                raise ValueError("canonical PLE parameters must share the graph device")

        self.embedding_lookup = BreezePLELookup(table, metadata, scratch.embedding, session=session)
        self.lookahead_inputs = lookahead_inputs
        self.prefetch_mailbox = None if table.prefetch_mailbox is None else table.prefetch_mailbox.device_view
        self.heads = table.head_count
        self.key_projection = BreezeLinear(scratch.embedding, projections["key_proj"], scratch.key, session=session, name=f"{name}.key")
        self.value_projection = BreezeLinear(scratch.embedding, projections["value_proj"], scratch.value, session=session, name=f"{name}.value")
        self.norm_key = BreezeRMSNorm(
            scratch.key, module.norm_key.weight.detach(), scratch.key,
            eps=float(module.norm_key.eps), session=session, name=f"{name}.norm_key",
            zero_centered=True, group=2560, rows=self.tokens * 4,
        )
        self.norm_query = BreezeRMSNorm(
            scratch.normalized, module.norm_query.weight.detach(), scratch.normalized,
            eps=float(module.norm_query.eps), session=session, name=f"{name}.norm_query",
            zero_centered=True, group=2560, rows=self.tokens * 4,
        )
        self.norm_conv = BreezeRMSNorm(
            scratch.normalized, module.norm_conv.weight.detach(), scratch.normalized,
            eps=float(module.norm_conv.eps), session=session, name=f"{name}.norm_conv",
            zero_centered=True, group=2560, rows=self.tokens * 4,
        )
        # Prefill never enters the speculative conv path even when conv_state has speculative columns.
        self.speculative_conv = (mode == "decode") and (convolution_state.shape[2] > 9)
        self.breeze_conv = BreezeShortConv(
            module.conv1d.weight.squeeze(1).contiguous(),
            state_shape=tuple(convolution_state.shape),
            rows=self.tokens,
            session=session,
            dilation=3,
            index_dtype=torch.int64,
            has_state_dtype=torch.bool,
            accepted_dtype=torch.int32 if self.speculative_conv else None,
            residual=True,
            null_slot=0,
        )

    def functional(self, *, session=None) -> PreparedPLE:
        self.embedding_lookup.functional(session=session)
        self.key_projection.functional(session=session)
        self.value_projection.functional(session=session)
        self.norm_key.functional(session=session)
        self.norm_query.functional(session=session)
        self.norm_conv.functional(session=session)
        self.breeze_conv.functional(session=session)
        return self

    def publish_lookahead(self, metadata: PLEMetadata) -> None:
        if self.lookahead_inputs is None or self.prefetch_mailbox is None:
            return
        starts = metadata.query_start_loc[:-1].long()
        ends = metadata.query_start_loc[1:].long()
        lengths = (ends - starts).clamp(min=0)
        rows = starts.numel()
        device = starts.device
        la_tokens = self.lookahead_inputs.lookahead_token_ids[:self.tokens]
        la_lengths = torch.where(lengths > 0, self.lookahead_inputs.lookahead_query_lengths[:rows], 0).clamp(0, self.tokens)
        la_ends = la_lengths.cumsum(0).clamp(max=self.tokens).to(torch.int32)
        la_qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), la_ends))
        la_num_tokens = la_ends[-1:].clone()
        la_live_rows = la_num_tokens.to(torch.int64) * self.heads
        columns = torch.arange(2, dtype=torch.int64, device=device)
        relative = lengths[:, None] + columns - 2
        indices = (starts[:, None] + relative).clamp(0, metadata.token_ids.numel() - 1)
        next_history = torch.where(
            relative >= 0,
            metadata.token_ids[indices],
            metadata.committed_history.gather(1, (relative + 2).clamp(0, 1)),
        )
        self.embedding_lookup.publish_lookahead(
            la_tokens, la_qsl, next_history, la_live_rows, self.prefetch_mailbox,
        )

    def __call__(self, source: torch.Tensor, metadata: PLEMetadata) -> torch.Tensor:
        embedding = self.embedding_lookup(source, metadata)
        key = self.norm_key(self.key_projection(embedding)).view(self.tokens, 4, 2560)
        value = self.value_projection(embedding)
        query = self.norm_query(source.view(self.tokens, 10240)).view(self.tokens, 4, 2560)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(2560)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(1)).flatten(1)
        normalized = self.norm_conv(gated)
        token_rows = torch.arange(self.tokens, dtype=torch.int32, device=source.device).view(-1, 1)
        sequence_rows = torch.arange(metadata.query_start_loc.numel() - 1, dtype=torch.int32, device=source.device).view(1, -1)
        live = (
            (token_rows >= metadata.query_start_loc[:-1].view(1, -1))
            & (token_rows < metadata.query_start_loc[1:].view(1, -1))
            & (sequence_rows < metadata.num_seqs)
            & (metadata.convolution_slots.view(1, -1) >= 0)
            & (token_rows < metadata.num_tokens)
        ).any(dim=1, keepdim=True)
        gated = gated.masked_fill(~live, 0)
        normalized = normalized.masked_fill(~live, 0)
        return self.breeze_conv(
            normalized,
            self.state,
            cu_seqlens=metadata.query_start_loc,
            slots=metadata.convolution_slots,
            has_state=~metadata.fresh,
            num_accepted=metadata.accepted_tokens if self.speculative_conv else None,
            residual=gated,
        )
