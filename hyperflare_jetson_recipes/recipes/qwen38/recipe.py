# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint, parameters, serving range, and memory costs of Jetson Qwen3.8 (SM110 Breeze)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from .checkpoint_schema import ARCHITECTURE, MODEL_ID, REVISION, TEXT_GEOMETRY

_TARGET_PAGE_LAYERS = 12
_GRAPH_BYTES = 7168 << 20


def _costs(state_row_bytes: int, page_layer_bytes: int, graph_bytes: int, *, speculating: bool) -> RankCosts:
    layers = _TARGET_PAGE_LAYERS + int(speculating)
    return RankCosts(state_row_bytes, layers * page_layer_bytes, graph_bytes)


@dataclass(frozen=True)
class Qwen38Checkpoint(Checkpoint):
    """Qwen3.8 checkpoint carrying the checkpoint configuration's validated rotary parameters."""

    rope_parameters: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Qwen38Parameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 Flash Next on Jetson Thor (SM110 Breeze, TP1)."""

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None and context.world_size != 1:
            raise UsageError("Qwen3.8 on Jetson Thor (Breeze SM110) supports only single-GPU (TP1) execution")

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        checkpoint = None if context is None else context.checkpoint
        if isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.rope_parameters is not None:
            result["rope_parameters"] = dict(checkpoint.rope_parameters)
        return result


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare the plan's catalog and MTP settings on one local Jetson Thor (SM110) GPU."""
    from hyperflare_jetson_recipes.preparation.breeze import require_breeze

    if plan.world_size != 1 or ranks is not None:
        raise UsageError("Qwen3.8 on Jetson Thor (Breeze SM110) supports only one local GPU")
    require_breeze()
    from .bootstrap import PreparationConfig, prepare_model
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
        ),
    )
    storage = {} if core_storage is None else {"core_storage": core_storage}
    return prepare_model(snapshot, config, progress=progress, compile_decoder=compile_forwards, **storage)


def inspect_replacement(metadata, replacement):
    """Serve the context the checkpoint directory's own rotary configuration declares."""
    from .checkpoint import CheckpointError, serving_context

    text = json.loads((metadata / "config.json").read_text()).get("text_config")
    if not isinstance(text, dict) or "rope_parameters" not in text:
        return None
    try:
        context = serving_context(text)
    except CheckpointError as error:
        raise UsageError(str(error)) from error
    if context == TEXT_GEOMETRY["max_position_embeddings"]:
        return None
    values = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    values["context"] = context
    return Qwen38Checkpoint(**values, rope_parameters=MappingProxyType(dict(text["rope_parameters"])))


def usage(prepared):
    report = prepared.memory_report
    return (RankUsage(report["pages"], report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen38",
    served_model_name="Qwen3.8-Flash-Next",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        ranges={
            "temperature": SamplingRange(0.7, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "presence_penalty": SamplingRange(0.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-flash",
            repository=MODEL_ID,
            revision=REVISION,
            architecture=ARCHITECTURE,
            stored_bytes=102_329_644_144,
            device_bytes=73_529_505_900,
            draft_bytes=1_596_720_640,
            # Breeze executes NVFP4-CSF routed experts directly without scale expansion.
            expansion_bytes=0,
        ),
    ),
    context=262144,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            method="mtp",
            supported_methods=("mtp",),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(122_014_720, 69_632, _GRAPH_BYTES, speculating=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(116_505_344, 69_632, _GRAPH_BYTES, speculating=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
)
