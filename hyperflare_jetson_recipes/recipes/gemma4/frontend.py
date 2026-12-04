# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate the canonical Google Gemma 4 E2B/E4B chat template."""

import hashlib
import json
from pathlib import Path

from ignition.preparation.frontend import annotated_template_asset, downloaded_template_asset


def chat_template_asset(snapshot: Path, hidden_size: int, *, cache_dir=None):
    """Apply Google's canonical E2B/E4B message-boundary patch."""
    if hidden_size not in (1536, 2560):
        raise ValueError(f"unsupported Gemma 4 Jetson hidden size: {hidden_size}")
    patch_path = Path(__file__).with_name("assets").joinpath("chat_template.google-e2b-e4b.patch.json").resolve()
    local_template = Path(snapshot) / "chat_template.jinja"
    if local_template.is_file():
        expected = json.loads(patch_path.read_text())["source_sha256"]
        raw = local_template.read_bytes()
        if hashlib.sha256(raw).hexdigest() == expected:
            return annotated_template_asset(raw, patch_path)
    return downloaded_template_asset(patch_path, cache_dir=cache_dir)
