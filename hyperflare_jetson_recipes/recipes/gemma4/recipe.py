# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 E2B and E4B INT4 QAT recipe declaration (with QAT Assistant MTP) for Jetson SM87 & SM110."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs


@dataclass(frozen=True)
class Gemma4Parameters(RecipeParameters):
    """Preparation parameters for Gemma 4 Jetson checkpoints."""


# Measured non-weight fixed storage (graph capture pool + scratch + PLE staging) at default chunk=4096, MTP=5
# (without prompt-logprobs): E2B c=2 on SM87 = 560 MiB; E4B c=4 on SM110 = 574 MiB. Budget 768 MiB (~200 MiB margin).
_GRAPH_BYTES = 768 << 20
# BF16 KV page bytes (128 tokens/page, separate K and V, non-KV-shared donor layers):
# E2B: 15 non-shared layers (12 sliding hd=256 + 3 full hd=512), kv_heads=1 -> 2,359,296 B/page
# E4B: 24 non-shared layers (20 sliding hd=256 + 4 full hd=512), kv_heads=2 -> 7,340,032 B/page
_E2B_RANKS = MappingProxyType({1: RankCosts(2_362_624, 2_359_296, _GRAPH_BYTES)})
_E4B_RANKS = MappingProxyType({1: RankCosts(7_345_408, 7_340_032, _GRAPH_BYTES)})


def _assistant_for(snapshot, checkpoint):
    from .config import ASSISTANT_REPOSITORIES, ModelConfig

    if (Path(snapshot) / "config.json").is_file():
        return ASSISTANT_REPOSITORIES[ModelConfig.load(snapshot).hidden]
    key = f"{checkpoint.alias} {checkpoint.repository}".casefold()
    if "e2b" in key:
        return ASSISTANT_REPOSITORIES[1536]
    return ASSISTANT_REPOSITORIES[2560]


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
    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Gemma 4 Jetson recipe currently supports single-GPU (TP=1) preparation only")
    from .bootstrap import PreparationConfig, prepare as prepare_model
    from .config import DRAFT_DIRECTORY

    draft_checkpoint = None
    if plan.speculation is not None:
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if local_draft.is_dir():
            draft_checkpoint = str(local_draft)
        else:
            from huggingface_hub import snapshot_download

            assistant = _assistant_for(snapshot, plan.checkpoint)
            draft_checkpoint = snapshot_download(
                assistant[0],
                revision=assistant[1],
                cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "model.safetensors"),
            )

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        device=0,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
        draft_checkpoint=draft_checkpoint,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return (RankUsage(report["pages"], report["free_device_bytes"]),)


RECIPE = Recipe(
    name="gemma4",
    served_model_name="Gemma-4",
    prepare=prepare,
    usage=usage,
    # Gemma 4 model card sampling recommendations: https://huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="gemma-4-e2b-qat",
            repository="google/gemma-4-E2B-it-qat-w4a16-ct",
            revision="971342c08f607aa7779983f6b5289778b5d271a7",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=8_316_306_646,
            device_bytes=2_158_000_000,
            draft_bytes=157_565_344,
            ranks=_E2B_RANKS,
            plain_ranks=_E2B_RANKS,
        ),
        Checkpoint(
            alias="gemma-4-e4b-qat",
            repository="google/gemma-4-E4B-it-qat-w4a16-ct",
            revision="6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=11_513_861_828,
            device_bytes=3_760_000_000,
            draft_bytes=159_138_208,
            ranks=_E4B_RANKS,
            plain_ranks=_E4B_RANKS,
        ),
    ),
    context=131072,
    page_tokens=128,
    verification_rows=0,
    parameters=Gemma4Parameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=32),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_E4B_RANKS,
    plain_ranks=_E4B_RANKS,
)
