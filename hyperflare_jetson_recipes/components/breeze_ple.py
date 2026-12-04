# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Breeze-backed staged PLE hash publication, lookahead prefetch, and NVFP4 dequantization."""

from __future__ import annotations

import torch

# Register torch.ops.breeze.* at module import time for CompilePool spawn workers.
import breeze.torch_ops  # noqa: F401

from ignition.components.ngram_delivery import publish_advisory_requests, publish_requests
from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.preparation.breeze import BreezeSession, breeze_op_key


@torch.library.custom_op("jetson::breeze_ple_requests", mutates_args=("ids", "mailbox"))
def _breeze_requests(
    token_ids: torch.Tensor,
    query_start: torch.Tensor,
    history: torch.Tensor,
    ids: torch.Tensor,
    mailbox: torch.Tensor,
    sequence: torch.Tensor,
    hash_key: torch.Tensor,
) -> None:
    torch.ops.breeze.ngram_hash(token_ids, hash_key, query_start, ids, history)
    publish_requests(ids, mailbox, sequence)


@_breeze_requests.register_fake
def _breeze_requests_fake(token_ids, query_start, history, ids, mailbox, sequence, hash_key):
    pass


@torch.library.custom_op("jetson::breeze_ple_advisory_requests", mutates_args=("ids", "mailbox"))
def _breeze_advisory_requests(
    token_ids: torch.Tensor,
    query_start: torch.Tensor,
    history: torch.Tensor,
    ids: torch.Tensor,
    live_rows: torch.Tensor,
    mailbox: torch.Tensor,
    sequence: torch.Tensor,
    hash_key: torch.Tensor,
) -> None:
    torch.ops.breeze.ngram_hash(token_ids, hash_key, query_start, ids, history)
    publish_advisory_requests(ids, live_rows, mailbox, sequence)


@_breeze_advisory_requests.register_fake
def _breeze_advisory_requests_fake(
    token_ids, query_start, history, ids, live_rows, mailbox, sequence, hash_key,
):
    pass


@torch.library.custom_op("jetson::breeze_staged_ple", mutates_args=("out", "timings", "barrier_output"))
def _breeze_lookup(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    barrier: int,
    dequant_key: torch.Tensor,
    event: int,
) -> None:
    wait_for_readiness(source, event, timings, frame, 0, barrier_input, barrier_output, barrier)
    torch.ops.breeze.ngram_dequant(
        weight, dequant_key, scales.view(torch.float8_e4m3fn), global_scale, ids, out,
    )


@_breeze_lookup.register_fake
def _breeze_lookup_fake(
    source, weight, scales, global_scale, ids, out, timings, frame, barrier_input, barrier_output, barrier, dequant_key, event,
):
    pass


class BreezePLELookup:
    """Publish n-gram row requests and wait/dequantize staged PLE rows via ``breeze.ngram``."""

    def __init__(self, table, metadata, output: torch.Tensor, *, session: BreezeSession) -> None:
        from breeze import ngram

        self.metadata = metadata
        self.output: torch.Tensor | None = output
        self.mailbox = table.mailbox.device_view
        self.sequence = table.sequence
        self.scale = table.scale
        tokens = int(output.shape[0])
        heads = int(table.head_count)
        self.ids = table.hashes[:tokens]
        self.weights = table.weights[:tokens * heads]
        self.scales = table.scales[:tokens * heads]
        self.handle = table.ready.cuda_event
        self.wait = PreparedReadinessWait(table.timings, 0, barrier=None)

        device = output.device
        orders = tuple(range(2, int(table.max_order) + 1))
        hash_cache_key = (
            "ngram.hash",
            int(table.pad_token_id),
            orders,
            tuple(int(v) for v in table.multipliers.tolist()),
            tuple(int(v) for v in table.prime_sizes.tolist()),
            tuple(int(v) for v in table.table_offsets.tolist()),
        )

        def make_hasher():
            multipliers = persistent_copy(table.multipliers.to(device=device, dtype=torch.int64).contiguous())
            moduli = persistent_copy(table.prime_sizes.to(device=device, dtype=torch.int64).contiguous())
            offsets = persistent_copy(table.table_offsets.to(device=device, dtype=torch.int64).contiguous())
            session.retain(multipliers, moduli, offsets)
            return ngram.prepare_hash(
                multipliers,
                moduli,
                offsets,
                orders=orders,
                token_dtype=torch.int64,
                boundary_token=int(table.pad_token_id),
            )

        hasher = session.get_or_prepare(hash_cache_key, make_hasher)
        head_dim = int(table.embedding_dim) // heads
        dequant = session.get_or_prepare(
            ("ngram.dequant", head_dim, str(device)),
            lambda: ngram.prepare_dequant(head_dim=head_dim, device=device),
        )
        self._hash_key = breeze_op_key(hasher)
        self._dequant_key = breeze_op_key(dequant)

    def functional(self, *, session=None) -> BreezePLELookup:
        self.output_shape = tuple(self.output.shape)
        self.output_dtype = self.output.dtype
        self.metadata = None
        self.output = None
        self.wait.functional(session=session)
        return self

    def publish(self, metadata=None) -> None:
        m = self.metadata if metadata is None else metadata
        _breeze_requests(
            m.token_ids, m.query_start_loc, m.committed_history,
            self.ids, self.mailbox, self.sequence, self._hash_key,
        )

    def publish_lookahead(
        self,
        token_ids: torch.Tensor,
        query_start: torch.Tensor,
        history: torch.Tensor,
        live_rows: torch.Tensor,
        prefetch_mailbox: torch.Tensor,
    ) -> None:
        _breeze_advisory_requests(
            token_ids, query_start, history,
            self.ids, live_rows, prefetch_mailbox, self.sequence, self._hash_key,
        )

    def __call__(self, source: torch.Tensor, metadata=None) -> torch.Tensor:
        del metadata
        output = self.output
        barrier_input, barrier_output = self.wait.operands(source)
        if output is None:
            output = torch.empty(self.output_shape, dtype=self.output_dtype, device=source.device)
        _breeze_lookup(
            source, self.weights, self.scales, self.scale, self.ids, output,
            self.wait.timings.timestamps, self.wait.timings.frame,
            barrier_input, barrier_output, self.wait.handle, self._dequant_key, self.handle,
        )
        return output
