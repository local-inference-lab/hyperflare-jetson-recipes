# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios ModelContract bindings for Inkling-2-Mini (text + optional Q4_0 vision + optional Q4_0 DSpark MTP)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS
from .frontend import frontend
from .vision import FEATURES, MAX_IMAGES, PATCH_CAPACITIES


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    drafting: bool = False,
    vision: bool = False,
    image_slots: int = 1,
):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    if vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0,
        )
        if drafting
        else None
    )
    regions = [dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0)]
    regions.extend(
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    )
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=regions,
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        vision=(
            dict(
                feature_slots=image_slots,
                features_per_request=FEATURES,
                max_images=MAX_IMAGES,
                patches_per_feature=4,
                patch_capacities=list(PATCH_CAPACITIES),
            )
            if vision
            else None
        ),
        frontend=frontend(vision=vision),
    )
