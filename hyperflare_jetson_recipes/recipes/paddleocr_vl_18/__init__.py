# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL-1.8 (NaViT + ERNIE-4.5-0.3B) SM87 Jetson recipe."""

from .config import (
    CO_RESIDENT_PATCH_CAPACITIES,
    DEFAULT_PATCH_CAPACITIES,
    MODEL_ID,
    PAGE_TOKENS,
    REVISION,
    PaddleOCRVLConfig,
    TextConfig,
    VisionConfig,
)
from .weights import (
    DEAD_TENSOR_PREFIXES,
    PREPACKED_Q4_FILENAME,
    DecoderLayerWeights,
    PaddleOCRVLWeights,
    Q4PackedWeight,
    Q4SwiGLUPackedWeight,
    VisionLayerWeights,
    VisionWeights,
    dequantize_q4_0_reference,
    is_dead_tensor,
    load_prepacked_q4_weights,
    load_weights,
    pack_prepacked_q4_weights,
    pad_vision_fc1,
    pad_vision_fc2,
    quantize_bf16_to_q4_0_reference,
)


def __getattr__(name: str):
    if name == "RECIPE":
        from .recipe import RECIPE

        return RECIPE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CO_RESIDENT_PATCH_CAPACITIES",
    "DEAD_TENSOR_PREFIXES",
    "DEFAULT_PATCH_CAPACITIES",
    "DecoderLayerWeights",
    "MODEL_ID",
    "PAGE_TOKENS",
    "PREPACKED_Q4_FILENAME",
    "PaddleOCRVLConfig",
    "PaddleOCRVLWeights",
    "Q4PackedWeight",
    "Q4SwiGLUPackedWeight",
    "RECIPE",
    "REVISION",
    "TextConfig",
    "VisionConfig",
    "VisionLayerWeights",
    "VisionWeights",
    "dequantize_q4_0_reference",
    "is_dead_tensor",
    "load_prepacked_q4_weights",
    "load_weights",
    "pack_prepacked_q4_weights",
    "pad_vision_fc1",
    "pad_vision_fc2",
    "quantize_bf16_to_q4_0_reference",
]
