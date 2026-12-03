# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios model contract for Ternary Bonsai 2.5 27B (Qwen3.5/3.8 hybrid text + minimal vision + MTP)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import IMAGE_TOKEN_ID, PAGE_TOKENS
from .vision import FEATURES, MAX_IMAGES, PATCH_CAPACITIES

VISION = {
    "features_per_request": FEATURES,
    "max_images": MAX_IMAGES,
    "patches_per_feature": 4,
    "patch_capacities": list(PATCH_CAPACITIES),
}


def frontend(*, vision: bool = False):
    images = {}
    if vision:
        images = dict(
            image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
            image_preparation=p.QWEN_IMAGE_PREPARATION,
            image_layout=p.QWEN_IMAGE_LAYOUT,
        )
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        prefix_boundary=c.prefix_boundary(
            ["system", "developer"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        position_dimensions=3 if vision else 0,
        **images,
    )


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    draft_lag: int | None = None,
    image_slots: int = 0,
):
    vision = image_slots > 0
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision:
        raise ValueError("vision graphs require the image frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor)
    if vision:
        prefill_kinds = (p.PREFILL, p.SCORED_PREFILL) + (
            (p.TERMINAL_PREFILL,) if hasattr(p, "TERMINAL_PREFILL") else ()
        )
        missing = [
            g["graph"]
            for g in graphs
            if g["kind"] in prefill_kinds
            and not any(v["source"] == p.PROMPT_POSITION for v in g["inputs"])
        ]
        if missing:
            raise ValueError("three-axis prefill graphs must bind prompt positions: " + ", ".join(missing))
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if draft_lag is not None and "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=c.default_field_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision={**VISION, "feature_slots": image_slots} if vision else None,
        frontend=frontend(vision=vision),
    )
