# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ternary Bonsai 2 9B (PQ2_0 + Q8_0 ViT + Q8_0 DFlash2) recipe declaration for Jetson SM87."""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .bootstrap import PreparationConfig, TernaryBonsai9BParameters, prepare as prepare_model
from .config import PAGE_TOKENS

# Image feature slot: 512 BF16 vectors (2,048 patches / 4 merge) at width 4,096 = 4 MiB.
VISION_SLOT_BYTES = 512 * 4_096 * 2
# Float32 patch upload (2048 * 1536 * 4) + interpolation/position metadata (~12.1 MiB).
VISION_INPUT_BYTES = 12_714_048
# Q2_K16 / Q4_A64 GPTQ mmproj weights (~179 MiB).
VISION_TOWER_BYTES = 188_000_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES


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
        raise ValueError("Ternary Bonsai 2 9B Jetson preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="ternary_bonsai_9b",
    served_model_name="Ternary-Bonsai-2-9B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.7, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "presence_penalty": SamplingRange(0.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="ternary-bonsai-2-9b",
            repository="prism-ml/Ternary-Bonsai-2-9B-gguf",
            revision="main",
            architecture="qwen35_pq2",
            stored_bytes=2_417_000_000,
            device_bytes=2_500_000_000,
            draft_bytes=870_000_000,
            expansion_bytes=256_000_000,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=TernaryBonsai9BParameters(
        max_concurrency=1,
        max_concurrency_limit=8,
        prefill_chunk=256,
        speculation=SpeculationParameters(
            draft_tokens=15,
            max_draft_tokens=15,
            token_capacity=16,
            mtp_only=True,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True, image_concurrency=1),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    max_images=2,
    image_bytes=32 << 20,
    # 24 GDN layers * (3*8192*2 + 32*128*128*2) + partial K4V8 trunk (1.56 MiB) + draft (1.17 MiB) KV ~= 27.9 MiB/row;
    # 8 GQA trunk (1.5625 MiB) + 6 GQA draft (1.171875 MiB) = 2.734 MiB/page (1.5625 MiB plain).
    ranks=MappingProxyType({
        1: RankCosts(
            29_229_568,
            2_867_200,
            512 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=29_229_824,
        ),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            28_000_768,
            1_638_400,
            512 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=28_001_024,
        ),
    }),
)
