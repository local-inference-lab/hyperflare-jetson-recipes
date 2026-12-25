# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL-1.8 (0.9B Q4_0 NaViT + ERNIE-4.5-0.3B) SM87 Jetson recipe declaration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import MODEL_ID, PAGE_TOKENS, REVISION

# Active pruned Q4_0 weights:
# - Vision (27L NaViT padded 4304->4352 + mlp_AR): 239.72 MiB (251,364,864 B)
# - LLM (18L ERNIE-4.5-0.3B + untied embed + lm_head): 250.38 MiB (262,541,312 B)
LLM_Q4_WEIGHT_BYTES = 263_000_000
VISION_TOWER_BYTES = 252_000_000

# Full-page vision5120 input buffers ([5120, 1176] float32 = 24.08 MB + position IDs) and feature slot (2.5 MiB).
VISION_INPUT_BYTES = 24_200_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES
VISION_SLOT_BYTES = 1280 * 1024 * 2

# Co-resident vision2048 input buffers ([2048, 1176] float32 = 9.63 MB + position IDs) and feature slot (1.0 MiB).
CO_RESIDENT_VISION_INPUT_BYTES = 9_700_000
CO_RESIDENT_VISION_BYTES = VISION_TOWER_BYTES + CO_RESIDENT_VISION_INPUT_BYTES
CO_RESIDENT_VISION_SLOT_BYTES = 512 * 1024 * 2

# Per-page FP8 KV cache: 18 layers * 2 (K/V) * 128 tokens * 2 KV heads * 128 head_dim = 1,179,648 B.
FP8_PAGE_BYTES = 18 * 2 * PAGE_TOKENS * 2 * 128 * 1
STATE_ROW_BYTES = FP8_PAGE_BYTES + 4_096
DEFAULT_GRAPH_BYTES = 178 << 20
CO_RESIDENT_GRAPH_BYTES = 96 << 20


@dataclass(frozen=True)
class PaddleOCRVLParameters(RecipeParameters):
    """Preparation parameters for PaddleOCR-VL-1.8 on Jetson SM87."""

    co_resident: bool = param(
        False,
        flag="--co-resident",
        scope=ParameterScope.DEPLOYMENT,
        help="bound vision patch capacities to 2048 patches (512 features) for dual-model co-residency",
    )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        # Update vision and base graph budgets BEFORE super().adjust_rank_costs folds active image slots into graph_bytes.
        costs = replace(
            costs,
            graph_bytes=CO_RESIDENT_GRAPH_BYTES if self.co_resident else DEFAULT_GRAPH_BYTES,
            vision_bytes=CO_RESIDENT_VISION_BYTES if self.co_resident else VISION_BYTES,
            vision_slot_bytes=CO_RESIDENT_VISION_SLOT_BYTES if self.co_resident else VISION_SLOT_BYTES,
        )
        return super().adjust_rank_costs(costs, context)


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
        raise ValueError("PaddleOCR-VL-1.8 Jetson preparation supports one local GPU")
    from .bootstrap import PreparationConfig, prepare as prepare_model

    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="paddleocr_vl_18",
    served_model_name="PaddleOCR-VL-1.8-0.9B",
    prepare=prepare,
    usage=usage,
    # Model card documents deterministic greedy decoding (top_k=1) with no stochastic sampling ranges.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="paddleocr-vl-1.8",
            repository=MODEL_ID,
            revision=REVISION,
            architecture="PaddleOCRVLForConditionalGeneration",
            stored_bytes=1_917_255_968,
            device_bytes=LLM_Q4_WEIGHT_BYTES,
            draft_bytes=0,
            expansion_bytes=48_000_000,
        ),
    ),
    context=32_768,
    page_tokens=PAGE_TOKENS,
    parameters=PaddleOCRVLParameters(
        max_concurrency=1,
        max_concurrency_limit=16,
        prefill_chunk=256,
        compiled_forwards=False,
        vision=VisionParameters(separable_encoder=True, image_concurrency=1),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    max_images=4,
    image_bytes=16 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES,
            FP8_PAGE_BYTES,
            DEFAULT_GRAPH_BYTES,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES,
        ),
    }),
)
