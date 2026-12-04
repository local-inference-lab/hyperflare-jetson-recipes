# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SSD-staged BF16 direct token-ID Per-Layer Embedding (PLE) table for Gemma 4."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.ngram_delivery import publish_advisory_requests, publish_requests
from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.runtime_core import FileSource
from ignition.progress import phase

from .config import ModelConfig


@torch.library.custom_op("jetson::gemma4_ple_wait_read", mutates_args=("out", "timings", "barrier_output"))
def _gemma4_ple_wait_read(
    anchor: torch.Tensor,
    mailbox: torch.Tensor,
    weights_u8: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    barrier: int,
    event: int,
) -> None:
    # `mailbox` is a read-only dependency on the preceding `publish_requests` write so
    # torch.compile / Inductor can never schedule the readiness wait before publication.
    del mailbox
    wait_for_readiness(anchor, event, timings, frame, 0, barrier_input, barrier_output, barrier)
    out.copy_(weights_u8.view(torch.bfloat16).view_as(out))


@_gemma4_ple_wait_read.register_fake
def _gemma4_ple_wait_read_fake(
    anchor, mailbox, weights_u8, out, timings, frame, barrier_input, barrier_output, barrier, event,
) -> None:
    pass


@dataclass(frozen=True)
class LookaheadInputs:
    """Upcoming prefill-chunk token window consumed by advisory SSD row-cache prefetch."""

    lookahead_token_ids: torch.Tensor
    lookahead_query_lengths: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, sequences: int, device: torch.device) -> LookaheadInputs:
        if any(type(v) is not int or v <= 0 for v in (tokens, sequences)):
            raise ValueError("PLE lookahead capacities must be positive")
        return cls(
            torch.zeros((tokens,), dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "lookahead_token_ids": self.lookahead_token_ids,
            "lookahead_query_lengths": self.lookahead_query_lengths,
        }


@dataclass
class Gemma4PLETable:
    """Single-plane BF16 token-indexed PLE table backed by Helios's SSD/RowCache engine."""

    rows: int
    num_layers: int
    ple_dim: int
    embedding_width: int
    row_bytes: int
    weights: torch.Tensor
    hashes: torch.Tensor
    mailbox: object
    prefetch_mailbox: object | None
    ready: object
    source: FileSource
    sequence: torch.Tensor | None = None
    timings: object = None

    @classmethod
    def load(
        cls,
        manifest: IndexedCheckpoint,
        config: ModelConfig,
        device: torch.device | str,
        *,
        tokens: int,
        progress=None,
        host_allocator=None,
    ) -> Gemma4PLETable:
        device = torch.device(device)
        name = f"{config.text_prefix}.embed_tokens_per_layer.weight"
        info = manifest.tensors.get(name)
        if info is None:
            raise ValueError(f"Gemma 4 checkpoint lacks {name}")
        embedding_width = config.num_layers * config.ple_dim
        if info.dtype != "BF16" or tuple(info.shape) != (config.ple_vocabulary, embedding_width):
            raise ValueError(
                f"{name}: expected BF16 ({config.ple_vocabulary}, {embedding_width}), "
                f"got {info.dtype} {tuple(info.shape)}"
            )
        row_bytes = embedding_width * 2
        expected_nbytes = config.ple_vocabulary * row_bytes
        if info.nbytes != expected_nbytes:
            raise ValueError(f"{name}: expected {expected_nbytes} bytes, got {info.nbytes}")

        with phase(progress, "Prepare embedding tables") as stage:
            source = FileSource(manifest.snapshot / info.shard, info.offset, info.nbytes)
            request_shape = (tokens + 1,)
            prefetch_shape = (tokens + 2,)
            mailbox = None
            prefetch_mailbox = None
            try:
                if host_allocator is None:
                    from b12x.sequence._shared.disk_table import MappedHostAllocation

                    mailbox = MappedHostAllocation(request_shape, torch.int64, device)
                    prefetch_mailbox = MappedHostAllocation(prefetch_shape, torch.int64, device)
                else:
                    mailbox = host_allocator("ple_requests", request_shape, torch.int64)
                    prefetch_mailbox = host_allocator("ple_prefetch", prefetch_shape, torch.int64)
                mailbox.host_view.zero_()
                prefetch_mailbox.host_view.zero_()
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(device))
                table = cls(
                    rows=config.ple_vocabulary,
                    num_layers=config.num_layers,
                    ple_dim=config.ple_dim,
                    embedding_width=embedding_width,
                    row_bytes=row_bytes,
                    weights=torch.zeros((tokens, row_bytes), dtype=torch.uint8, device=device),
                    hashes=torch.full((tokens, 1), -1, dtype=torch.int64, device=device),
                    mailbox=mailbox,
                    prefetch_mailbox=prefetch_mailbox,
                    ready=ready,
                    source=source,
                )
            except BaseException:
                if prefetch_mailbox is not None:
                    prefetch_mailbox.close()
                if mailbox is not None:
                    mailbox.close()
                raise
            stage.update(f"{expected_nbytes / (1 << 30):.2f} GiB SSD PLE table")
        return table

    def buffers(self) -> dict[str, torch.Tensor]:
        return dict(
            ple_weights=self.weights,
            ple_hashes=self.hashes,
            ple_requests=self.mailbox.device_view,
            **({"ple_prefetch": self.prefetch_mailbox.device_view} if self.prefetch_mailbox is not None else {}),
            **self.timings.buffers(),
        )

    def events(self) -> dict[str, object]:
        return {"ple_ready": self.ready.cuda_event}

    def export_metadata(self) -> dict[str, object]:
        table = dict(
            layer=0,
            rows=self.rows,
            embedding_width=self.embedding_width,
            scale_block=0,
            encoding="BF16",
            weight_buffer="ple_weights",
            scale_buffer="",
            hash_buffer="ple_hashes",
            ready_event="ple_ready",
            request_buffer="ple_requests",
            **({"prefetch_buffer": "ple_prefetch"} if self.prefetch_mailbox is not None else {}),
            global_scale=0.0,
            hash=dict(
                method="IDENTITY",
                orders=[],
                multipliers=[],
                primes=[],
                offsets=[],
            ),
            weights=[dict(path=str(self.source.path), offset=self.source.offset, nbytes=self.source.nbytes)],
        )
        return dict(
            pad_token_id=0,
            compressed_vocabulary=self.rows,
            tables=[table],
        )

    def close(self) -> None:
        if self.prefetch_mailbox is not None:
            self.prefetch_mailbox.close()
        self.mailbox.close()


class Gemma4PLELookup:
    """Publish direct token-ID PLE requests and wait/read Helios's staged BF16 rows."""

    def __init__(self, table: Gemma4PLETable, tokens: int) -> None:
        self.tokens = int(tokens)
        self.ple_vocab = int(table.rows)
        self.num_layers = int(table.num_layers)
        self.ple_dim = int(table.ple_dim)
        self.ids = table.hashes[: self.tokens]
        self.weights = table.weights[: self.tokens]
        self.mailbox = table.mailbox.device_view
        self.prefetch_mailbox = None if table.prefetch_mailbox is None else table.prefetch_mailbox.device_view
        self.sequence = table.sequence
        self.handle = table.ready.cuda_event
        self.wait = PreparedReadinessWait(table.timings, 0, barrier=None)

    def functional(self, *, session=None) -> Gemma4PLELookup:
        self.wait.functional(session=session)
        return self

    def publish_lookahead(self, lookahead: LookaheadInputs | None, lengths: torch.Tensor) -> None:
        if lookahead is None or self.prefetch_mailbox is None:
            return
        rows = lengths.numel()
        device = lengths.device
        la_lengths = torch.where(lengths > 0, lookahead.lookahead_query_lengths[:rows], 0).clamp(0, self.tokens)
        la_live = la_lengths.sum(dim=0, keepdim=True).clamp(max=self.tokens).to(torch.int64)
        offsets = torch.arange(self.tokens, device=device)
        la_tokens = lookahead.lookahead_token_ids[: self.tokens]
        valid = (la_tokens >= 0) & (la_tokens < self.ple_vocab)
        la_ids = torch.where(offsets < la_live[0], torch.where(valid, la_tokens, 0), -1).to(torch.int64).unsqueeze(1)
        publish_advisory_requests(la_ids, la_live, self.prefetch_mailbox, self.sequence)

    def publish(self, token_ids: torch.Tensor, live_tokens: torch.Tensor) -> None:
        offsets = torch.arange(self.tokens, device=token_ids.device)
        valid = (token_ids >= 0) & (token_ids < self.ple_vocab)
        ple_ids = torch.where(offsets < live_tokens, torch.where(valid, token_ids, 0), -1).to(torch.int64)
        self.ids[:, 0].copy_(ple_ids)
        publish_requests(self.ids, self.mailbox, self.sequence)

    def wait_and_read(self, anchor: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.tokens, self.num_layers, self.ple_dim), dtype=torch.bfloat16, device=anchor.device)
        barrier_input, barrier_output = self.wait.operands(anchor)
        _gemma4_ple_wait_read(
            anchor,
            self.mailbox,
            self.weights,
            out,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            barrier_input,
            barrier_output,
            self.wait.handle,
            self.handle,
        )
        return out
