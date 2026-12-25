# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios model contract for PaddleOCR-VL-1.8 (NaViT + ERNIE-4.5-0.3B)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    DEFAULT_PATCH_CAPACITIES,
    IMAGE_TOKEN_ID,
    PAGE_TOKENS,
    VIDEO_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
    VisionConfig,
)


def frontend(*, vision: bool = True) -> dict:
    """Declare Helios FrontendContract for PaddleOCR-VL-1.8.

    Uses `PATCH_MERGE_IMAGE_PREPARATION` and `BRACKETED_IMAGE_LAYOUT` with `position_dimensions=0`;
    contiguous 3D MRoPE and stateful `mrope_delta` execute on GPU inside the captured graphs.
    """
    if vision:
        images = dict(
            image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
            image_preparation=p.PATCH_MERGE_IMAGE_PREPARATION,
            image_layout=p.BRACKETED_IMAGE_LAYOUT,
            rejected_tokens=[VIDEO_TOKEN_ID],
        )
    else:
        images = dict(
            rejected_tokens=[
                IMAGE_TOKEN_ID,
                VISION_START_TOKEN_ID,
                VISION_END_TOKEN_ID,
                VIDEO_TOKEN_ID,
            ],
        )
    fe = c.frontend(
        tools=None,
        assistant_marker="Assistant:\n",
        message_end_markers=["</s>"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<|begin_of_sentence|>",
            required_marker="",
        ),
        position_dimensions=0,
        **images,
    )
    fe["reasoning"] = None
    return fe


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    image_slots: int = 1,
    patch_capacities: tuple[int, ...] = DEFAULT_PATCH_CAPACITIES,
    max_images: int = 4,
):
    """Build Helios `model_contract` for PaddleOCR-VL-1.8."""
    vision_enabled = image_slots > 0
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision_enabled:
        raise ValueError("vision graphs require the image frontend and feature storage")

    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision_enabled:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=None)

    vision_cap = None
    if vision_enabled:
        max_patches = max(patch_capacities)
        vision_cap = {
            "feature_slots": image_slots,
            "features_per_request": max_patches // 4,
            "max_images": max_images,
            "patches_per_feature": 4,
            "patch_capacities": list(patch_capacities),
            "patch_features": VisionConfig().bracketed_patch_features,  # 1176 = 3 * 2 * 14 * 14
        }

    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=c.default_field_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=vision_cap,
        frontend=frontend(vision=vision_enabled),
    )
