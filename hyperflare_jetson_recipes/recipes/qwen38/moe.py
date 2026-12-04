# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Qwen routed NVFP4/NVFP4-CSF experts and shared MXFP8/BF16 expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.breeze_ops import (
    BreezeExpertsWeight,
    BreezeLinear,
    BreezeLinearWeight,
    BreezeMLP,
    BreezeRoutedExperts,
    MLPWeights,
)
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .checkpoint_schema import TEXT_PREFIX
from .weights import QwenWeightLoader


@weight_container(("gate_up", "down", "gate"))
@dataclass(frozen=True)
class SharedExpertWeights:
    gate_up: BreezeLinearWeight | torch.Tensor
    down: BreezeLinearWeight | torch.Tensor
    gate: torch.Tensor

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int) -> SharedExpertWeights:
        if type(layer) is not int or not 0 <= layer < 48:
            raise ValueError("decoder layer must be an integer in [0, 48)")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        return cls(
            loader.load_linear_group(tuple(f"{prefix}.shared_expert.{name}" for name in ("gate_proj", "up_proj"))),
            loader.load_linear(f"{prefix}.shared_expert.down_proj"),
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight"),
        )


@weight_container(("router", "experts", "shared"))
@dataclass(frozen=True)
class QwenMoeWeights:
    router: torch.Tensor
    experts: BreezeExpertsWeight
    shared: SharedExpertWeights

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int) -> QwenMoeWeights:
        shared = SharedExpertWeights.load(loader, layer)
        return cls(
            loader.load_tensor(f"{TEXT_PREFIX}.layers.{layer}.mlp.gate.weight"),
            loader.load_experts(layer),
            shared,
        )


@dataclass(frozen=True)
class SharedExpertScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    projected: torch.Tensor
    gate_logits: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate: int = 640) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        return cls(*(torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                     for width in (2 * intermediate, intermediate, 2560, 1, 2560)))

    def rows(self, tokens: int) -> SharedExpertScratch:
        if not 0 < tokens <= self.gate_up.shape[0]:
            raise ValueError("shared expert rows exceed scratch capacity")
        return SharedExpertScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class QwenMoeScratch:
    router_logits: torch.Tensor
    output: torch.Tensor
    shared: SharedExpertScratch

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate: int = 640, output=None) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")

        def zeros(width):
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)

        return cls(
            zeros(512),
            zeros(2560) if output is None else output,
            SharedExpertScratch.allocate(tokens, device, intermediate=intermediate),
        )

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(self.router_logits[:tokens], self.output[:tokens], self.shared.rows(tokens))


class PreparedSharedExpert(BreezeMLP):
    """MXFP8 or BF16 SwiGLU shared expert with BF16 sigmoid gate projection."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: SharedExpertWeights,
        *,
        session: BreezeSession,
        name: str = "",
        scratch: SharedExpertScratch | None = None,
    ) -> None:
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("shared expert input must be BF16 [tokens, 2560]")

        def geometry(weight):
            return tuple(reversed(weight.shape)) if isinstance(weight, torch.Tensor) else (weight.in_features, weight.out_features)

        intermediate = geometry(weights.down)[0]
        if geometry(weights.gate_up) != (2560, 2 * intermediate):
            raise ValueError("shared gate/up projection must have geometry [2*intermediate, 2560]")
        if geometry(weights.down) != (intermediate, 2560):
            raise ValueError("shared down projection must have geometry [2560, intermediate]")
        if tuple(weights.gate.shape) != (1, 2560):
            raise ValueError("shared expert gate must have geometry [1, 2560]")
        tokens, device = source.shape[0], source.device
        scratch = SharedExpertScratch.allocate(tokens, device, intermediate=intermediate) if scratch is None else scratch.rows(tokens)
        super().__init__(
            source, MLPWeights(weights.gate_up, weights.down),
            scratch.gate_up, scratch.intermediate, scratch.projected,
            session=session, name=name,
        )
        self.gate_projection = BreezeLinear(source, weights.gate, scratch.gate_logits, session=session, name=f"{name}.shared_gate")

    def functional(self, *, session=None) -> PreparedSharedExpert:
        super().functional(session=session)
        self.gate_projection.functional(session=session)
        return self

    def project_runtime(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return super().__call__(source), self.gate_projection(source)


class PreparedQwenMoe:
    """Pure-Breeze fused routing + NVFP4/NVFP4-CSF routed experts + gated shared-expert add."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: QwenMoeWeights,
        *,
        session: BreezeSession,
        name: str = "",
        scratch: QwenMoeScratch | None = None,
    ) -> None:
        if (weights.experts.num_experts, weights.experts.hidden_size) != (512, 2560):
            raise ValueError("Qwen MoE requires all 512 experts with hidden size 2560")
        if tuple(weights.router.shape) != (512, 2560):
            raise ValueError("Qwen router weight must have geometry [512, 2560]")
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("Qwen MoE source must be BF16 [tokens, 2560]")
        scratch = (
            QwenMoeScratch.allocate(source.shape[0], source.device, intermediate=weights.experts.intermediate_size)
            if scratch is None else scratch.rows(source.shape[0])
        )
        self.router_projection = BreezeLinear(source, weights.router, scratch.router_logits, session=session, name=f"{name}.router")
        self.shared = PreparedSharedExpert(source, weights.shared, session=session, name=f"{name}.shared", scratch=scratch.shared)
        self.experts = BreezeRoutedExperts(source, weights.experts, scratch.output, session=session, name=f"{name}.experts")

    def functional(self, *, session=None) -> PreparedQwenMoe:
        self.router_projection.functional(session=session)
        self.shared.functional(session=session)
        self.experts.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        projected, gate = self.shared.project_runtime(source)
        logits = self.router_projection(source)
        return self.experts(source, router_logits=logits, shared_rows=projected, shared_gate=gate)
