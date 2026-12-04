# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical Transformers module structure for Qwen graph preparation."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import torch

from ignition.preparation.checkpoint import CheckpointError
from .checkpoint import CheckpointManifest
from .checkpoint_schema import require_transformers_version

if TYPE_CHECKING:
    from transformers import Qwen4ExpForConditionalGeneration


def create_model_tree(manifest: CheckpointManifest) -> Qwen4ExpForConditionalGeneration:
    """Construct the pinned canonical module tree on meta storage without loading weights."""
    require_transformers_version("Qwen preparation")
    raw = (manifest.snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.metadata_sha256["config.json"]:
        raise CheckpointError("config.json changed after checkpoint inspection")

    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

    config = Qwen4ExpConfig.from_dict(json.loads(raw))
    with torch.device("meta"):
        tree = Qwen4ExpForConditionalGeneration(config)
    tree.eval().requires_grad_(False)
    return tree
