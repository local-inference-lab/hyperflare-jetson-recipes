# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Mini (block_ptq1_0 + FWHT-128 QAD + Q4_0 + Q4_0 Vision + Q4_0 DSpark MTP) Jetson SM87 recipe."""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .bootstrap import Inkling2MiniParameters, PreparationConfig, prepare as prepare_model
from .config import DEFAULT_PREFILL_CHUNK, PAGE_TOKENS
from .frontend import SAMPLING_DEFAULTS
from .vision import FEATURES, MAX_IMAGES, PATCHES

# Image feature slot: 2,048 BF16 vectors at text width 2,304 = 9.0 MiB.
VISION_SLOT_BYTES = FEATURES * 2_304 * 2
# Float32 patch upload (4096 * 1200 * 4 = 18.75 MiB) + interpolation/position metadata (~0.25 MiB).
VISION_INPUT_BYTES = PATCHES * (1200 * 4 + 4 * 8 + 4 * 4 + 2 * 8) + 128
# Q4_0 vision tower weights (174.34 MiB -> ~183 MB).
VISION_TOWER_BYTES = 185_000_000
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
        raise ValueError("Inkling-2-Mini Jetson preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


# Plain continuation row (K4V8 trunk, chunk=128 -> ring=1152):
#   40 local K4V8 rings (70.31 MiB) + 48x4 sconv (1.83 MiB) + 8 global K4V8 partial pages (1.56 MiB) = 73.71 MiB.
# With DSpark MTP: + 3 K4V8 draft partial pages (0.59 MiB) + draft_rnn_context (4.5 KiB) = 74.30 MiB.
# Global KV page: 8 trunk K4V8 (1.56 MiB) + 3 draft K4V8 (0.59 MiB) = 2.15 MiB (1.56 MiB plain).
_PLAIN_ROW_BYTES = 77_288_192
_PLAIN_PAGE_BYTES = 1_638_400
_MTP_ROW_BYTES = 77_907_200
_MTP_PAGE_BYTES = 2_252_800

RECIPE = Recipe(
    name="inkling2_mini",
    served_model_name="Inkling-2-Mini",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(
        Checkpoint(
            alias="inkling-2-mini",
            repository="thinkingmachines/Inkling-2-Mini",
            revision="c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
            architecture="Inkling2LoopForConditionalGeneration",
            stored_bytes=9_206_883_840,
            device_bytes=6_350_000_000,
            draft_bytes=215_000_000,
            expansion_bytes=128_000_000,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=Inkling2MiniParameters(
        max_concurrency=1,
        max_concurrency_limit=4,
        prefill_chunk=DEFAULT_PREFILL_CHUNK,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=8,
            mtp_only=True,
            method="dspark",
            supported_methods=("dspark",),
        ),
        vision=VisionParameters(separable_encoder=True, image_concurrency=1),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    max_images=MAX_IMAGES,
    image_bytes=16 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            _MTP_ROW_BYTES,
            _MTP_PAGE_BYTES,
            128 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=_MTP_ROW_BYTES,
        ),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            _PLAIN_ROW_BYTES,
            _PLAIN_PAGE_BYTES,
            128 << 20,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=_PLAIN_ROW_BYTES,
        ),
    }),
)
