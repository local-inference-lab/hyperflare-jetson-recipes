# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Qwen hyperconnection mixing and residual injection."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Register torch.ops.breeze.* at module import time for CompilePool spawn workers.
import breeze.torch_ops  # noqa: F401

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_jetson_recipes.components.breeze_ops import BreezeRMSNorm
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession, breeze_op_key


def prepare_breeze_mix(module: torch.nn.Module, *, max_rows: int) -> object:
    """Prepare one Breeze ``Mix`` in place on a loader-owned hyperconnection module."""
    existing = getattr(module, "breeze_mix", None)
    if existing is not None:
        if existing.max_rows < max_rows:
            raise ValueError(
                f"requested Breeze mix max_rows {max_rows} exceeds already-packed capacity {existing.max_rows}"
            )
        return existing
    from breeze import mix

    down = module.input_mix_weight_down.weight.detach()
    up = module.input_mix_weight_up.weight.detach()
    inject = None if module.block_inject_weight is None else module.block_inject_weight.weight.detach()
    for tensor in (module.hc_norm.weight.detach(), down, up, inject):
        if tensor is not None:
            record_numeric_tensor(tensor)
    prepared = mix.prepare(down, up, inject, streams=int(module.hc_count), max_rows=int(max_rows), in_place=True)
    record_numeric_tensor(prepared.up)
    module.breeze_mix = prepared
    return prepared


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations for serialized Breeze hyperconnection mixers."""

    normalized: torch.Tensor
    block_input: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, block_input=None) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        normalized = torch.zeros((tokens, 10240), device=device, dtype=torch.bfloat16)
        block_input = torch.zeros((tokens, 2560), device=device, dtype=torch.bfloat16) if block_input is None else block_input
        return cls(normalized, block_input)

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(self.normalized[:tokens], self.block_input[:tokens])


class PreparedHyperconnection:
    """Pure-Breeze hyperconnection mixer and residual combine."""

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        session: BreezeSession,
        name: str = "",
    ) -> None:
        from breeze import mix

        if module.hc_count != 4 or module.hidden_size != 2560:
            raise ValueError("Qwen hyperconnection requires four streams of width 2560")
        self.tokens = int(scratch.normalized.shape[0])
        self.eps = float(module.hc_norm.eps)
        self.streams = int(module.hc_count)
        self.hidden_size = int(module.hidden_size)
        self.hc_norm_weight = module.hc_norm.weight.detach()
        self.has_injection = module.block_inject_weight is not None
        down = module.input_mix_weight_down.weight.detach()
        up = module.input_mix_weight_up.weight.detach()
        inject = None if not self.has_injection else module.block_inject_weight.weight.detach()
        for tensor in (self.hc_norm_weight, down, up, inject):
            if tensor is not None:
                record_numeric_tensor(tensor)

        mix_key = ("mix", down.data_ptr(), up.data_ptr(), 0 if inject is None else inject.data_ptr())
        preprepared = getattr(module, "breeze_mix", None)
        if preprepared is not None:
            if self.tokens > preprepared.max_rows:
                raise ValueError(
                    f"hyperconnection tokens {self.tokens} exceed loader-prepared Breeze max_rows "
                    f"{preprepared.max_rows}"
                )
            prepared = preprepared
            session.retain(prepared)
        else:
            keep = (down, up) if inject is None else (down, up, inject)
            prepared = session.get_or_prepare_rows(
                mix_key,
                self.tokens,
                lambda max_rows: mix.prepare(
                    down, persistent_copy(up), inject, streams=self.streams, max_rows=max_rows, in_place=True,
                ),
                capacity_of=lambda obj: int(obj.max_rows),
                keep=keep,
            )
        record_numeric_tensor(prepared.up)
        self._mix_key = breeze_op_key(prepared)
        session.declare((mix.tune_entry(prepared, (self.tokens,)),))
        self._mix_buffers = session.buffers(
            lambda m=prepared: ((sz := mix.sizes(m)).workspace, sz.state),
        )
        self._plain_norm = BreezeRMSNorm(
            scratch.normalized, self.hc_norm_weight, scratch.normalized,
            eps=self.eps, session=session, name=f"{name}.norm",
            zero_centered=True, group=self.hidden_size, rows=self.tokens * self.streams,
        )
        self._combine_norm: BreezeRMSNorm | None = None

    def prepare_combine_norm(
        self,
        following: PreparedHyperconnection,
        *,
        priming_state: torch.Tensor,
        session: BreezeSession,
        name: str = "",
    ) -> None:
        if not self.has_injection:
            raise ValueError("the final hyperconnection mixer has no residual injection")
        self._combine_norm = BreezeRMSNorm(
            priming_state, following.hc_norm_weight, priming_state,
            eps=following.eps, session=session, name=name,
            zero_centered=True, group=self.hidden_size, form_name="gated", rows=self.tokens * self.streams,
        )

    def functional(self, *, session=None) -> PreparedHyperconnection:
        self._plain_norm.functional(session=session)
        if self._combine_norm is not None:
            self._combine_norm.functional(session=session)
        return self

    def mix_runtime(self, residual: torch.Tensor, normalized: torch.Tensor | None = None):
        if normalized is None:
            normalized = self._plain_norm(residual)
        out = torch.empty((self.tokens, self.hidden_size), dtype=torch.bfloat16, device=residual.device)
        inject_out = (
            torch.empty((self.tokens, self.streams), dtype=torch.bfloat16, device=residual.device)
            if self.has_injection else None
        )
        ws, st = self._mix_buffers.get()
        torch.ops.breeze.mix(normalized, self._mix_key, out, inject_out=inject_out, workspace=ws, state=st)
        return out, inject_out

    def combine_runtime(self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        scale = 2.0 * torch.sigmoid(injection.float() * (1.0 / self.streams))
        combined = residual.view(self.tokens, self.streams, self.hidden_size).float()
        combined = combined + block_output.float().unsqueeze(1) * scale.unsqueeze(-1)
        return combined.to(torch.bfloat16).flatten(1)

    def combine_norm_runtime(
        self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._combine_norm is None:
            raise RuntimeError("prepare_combine_norm must precede combine_norm_runtime")
        return self._combine_norm(block_output, residual, scale_logits=injection)
