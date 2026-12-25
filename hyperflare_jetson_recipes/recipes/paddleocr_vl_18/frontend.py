# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios frontend settings and annotated chat template for PaddleOCR-VL-1.8.

Configures `PATCH_MERGE_IMAGE_PREPARATION` and `BRACKETED_IMAGE_LAYOUT` (`patch_size=14`,
`min_pixels=112_896`, `max_pixels=1_003_520`, `image_mean=[0.5]*3`, `image_std=[0.5]*3`,
`image_token='<|IMAGE_PLACEHOLDER|>'`, `start_token='<|IMAGE_START|>'`, `end_token='<|IMAGE_END|>'`).
Because `BRACKETED_IMAGE_LAYOUT` wraps each `<|IMAGE_PLACEHOLDER|>` with `<|IMAGE_START|>` and
`<|IMAGE_END|>`, the annotated chat template emits a single `<|IMAGE_PLACEHOLDER|>` per image with
`{%- mark -%}` message boundaries, producing the canonical
`<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|>...<|IMAGE_END|>{prompt}\nAssistant:\n`
token stream.
"""

from __future__ import annotations

import json
from pathlib import Path

from ignition.preparation.frontend import prepare_frontend, verified_file_asset, verified_text_asset

from .config import (
    EOS_TOKEN_ID,
    IMAGE_TOKEN_ID,
    IMAGE_TOKEN_STR,
    VISION_END_TOKEN_ID,
    VISION_END_TOKEN_STR,
    VISION_START_TOKEN_ID,
    VISION_START_TOKEN_STR,
    VisionConfig,
)

BRACKETED_CHAT_TEMPLATE = """\
{%- if not add_generation_prompt is defined -%}
    {%- set add_generation_prompt = true -%}
{%- endif -%}
{%- if not cls_token is defined -%}
    {%- set cls_token = "<|begin_of_sentence|>" -%}
{%- endif -%}
{%- if not eos_token is defined -%}
    {%- set eos_token = "</s>" -%}
{%- endif -%}
{{- cls_token -}}
{%- for message in messages -%}
    {%- mark -%}
    {%- if message["role"] == "user" -%}
        {{- "User: " -}}
        {%- if message["content"] is string -%}
            {{- message["content"] -}}
        {%- else -%}
            {%- for content in message["content"] -%}
                {%- if content["type"] == "image" -%}
                    {{- "<|IMAGE_PLACEHOLDER|>" -}}
                {%- endif -%}
            {%- endfor -%}
            {%- for content in message["content"] -%}
                {%- if content["type"] == "text" -%}
                    {{- content["text"] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- "\n" -}}
    {%- elif message["role"] == "assistant" -%}
        {{- "Assistant:\n" -}}
        {%- if message["content"] is string -%}
            {{- message["content"] -}}
        {%- else -%}
            {%- for content in message["content"] -%}
                {%- if content["type"] == "text" -%}
                    {{- content["text"] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- eos_token -}}
    {%- elif message["role"] == "system" -%}
        {%- if message["content"] is string -%}
            {{- message["content"] + "\n" -}}
        {%- else -%}
            {%- for content in message["content"] -%}
                {%- if content["type"] == "text" -%}
                    {{- content["text"] + "\n" -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- "Assistant:\n" -}}
{%- endif -%}
"""


def _validate_tokenizer_controls(snapshot: Path) -> None:
    tok_cfg = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tok_cfg.get("clean_up_tokenization_spaces") is True:
        raise ValueError("PaddleOCR-VL-1.8 requires clean_up_tokenization_spaces=false")
    added = tok_cfg.get("added_tokens_decoder", {})
    expected = {
        str(EOS_TOKEN_ID): "</s>",
        str(IMAGE_TOKEN_ID): IMAGE_TOKEN_STR,
        str(VISION_START_TOKEN_ID): VISION_START_TOKEN_STR,
        str(VISION_END_TOKEN_ID): VISION_END_TOKEN_STR,
    }
    for tid, content in expected.items():
        entry = added.get(tid)
        if not isinstance(entry, dict) or entry.get("content") != content:
            raise ValueError(f"Expected special token {tid}={content!r}, got {entry!r}")


def prepare(
    snapshot: str | Path,
    *,
    vision: bool = True,
    max_pixels: int | None = None,
) -> dict:
    """Build Helios `FrontendSettings` for PaddleOCR-VL-1.8."""
    snapshot = Path(snapshot)
    _validate_tokenizer_controls(snapshot)
    settings = prepare_frontend(snapshot, eos_token_ids=[EOS_TOKEN_ID])

    if vision:
        prep_path = snapshot / "preprocessor_config.json"
        if not prep_path.is_file():
            raise FileNotFoundError(f"Missing preprocessor_config.json in {snapshot}")
        prep = json.loads(prep_path.read_text(encoding="utf-8"))
        if (
            prep.get("patch_size") != 14
            or prep.get("merge_size") != 2
            or prep.get("image_mean") != [0.5, 0.5, 0.5]
            or prep.get("image_std") != [0.5, 0.5, 0.5]
        ):
            raise ValueError("Unsupported PaddleOCR-VL-1.8 image preprocessor configuration")

        vdefaults = VisionConfig()
        eff_min = int(prep.get("min_pixels", vdefaults.min_pixels))
        eff_max = int(max_pixels if max_pixels is not None else prep.get("max_pixels", vdefaults.max_pixels))
        if eff_max < eff_min:
            eff_min = min(eff_min, eff_max)

        settings["image"] = {
            "patch_merge": {
                "patch_size": 14,
                "min_pixels": eff_min,
                "max_pixels": eff_max,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "image_token": IMAGE_TOKEN_STR,
                "start_token": VISION_START_TOKEN_STR,
                "end_token": VISION_END_TOKEN_STR,
            }
        }
    return settings


def runtime_assets(snapshot: str | Path) -> dict[str, dict[str, str]]:
    """Return verified `tokenizer.json` file asset and annotated `BRACKETED_CHAT_TEMPLATE` asset."""
    snapshot = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": verified_text_asset(BRACKETED_CHAT_TEMPLATE),
    }
