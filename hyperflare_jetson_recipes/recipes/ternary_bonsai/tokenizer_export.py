# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synthesize HuggingFace tokenizer.json / tokenizer_config.json / chat_template from GGUF metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperflare_jetson_recipes.gguf_reader import GGUFReader


def _is_post_bpe_structural_tag(idx: int, token: str, first_control_idx: int) -> bool:
    """Identify post-BPE angle-bracket structural tags (such as <think> or <tool_call>) even when tagged NORMAL in GGUF."""
    return (
        idx >= first_control_idx
        and len(token) > 2
        and token.startswith("<")
        and token.endswith(">")
        and not token.startswith("<|unused_")
    )


def ensure_post_bpe_structural_added_tokens(raw_tokenizer_json: bytes) -> bytes:
    """Ensure post-BPE angle-bracket structural tags in model.vocab are registered in added_tokens."""
    obj = json.loads(raw_tokenizer_json.decode("utf-8"))
    added_tokens = obj.get("added_tokens")
    vocab = obj.get("model", {}).get("vocab")
    if not isinstance(added_tokens, list) or not isinstance(vocab, dict):
        return raw_tokenizer_json

    control_ids = [
        int(e["id"])
        for e in added_tokens
        if isinstance(e, dict) and "id" in e and e.get("special")
    ]
    if not control_ids:
        return raw_tokenizer_json
    first_control_idx = min(control_ids)
    existing_ids = {int(e["id"]) for e in added_tokens if isinstance(e, dict) and "id" in e}

    missing: list[dict] = []
    for tok, idx in vocab.items():
        tok_id = int(idx)
        if tok_id not in existing_ids and _is_post_bpe_structural_tag(tok_id, str(tok), first_control_idx):
            missing.append({
                "id": tok_id,
                "content": str(tok),
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            })
    if not missing:
        return raw_tokenizer_json

    merged = list(added_tokens) + missing
    merged.sort(key=lambda entry: int(entry["id"]))
    obj["added_tokens"] = merged
    return json.dumps(obj).encode("utf-8")


def materialize_gguf_frontend_assets(gguf_path: Path, out_dir: Path) -> tuple[Path, dict]:
    """Write tokenizer.json, tokenizer_config.json, and chat_template.jinja from GGUF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_json = out_dir / "tokenizer.json"
    tok_cfg = out_dir / "tokenizer_config.json"
    tpl_path = out_dir / "chat_template.jinja"

    with GGUFReader(gguf_path) as r:
        m = r.metadata
        tokens: list[str] = m["tokenizer.ggml.tokens"]
        merges_raw: list[str] = m["tokenizer.ggml.merges"]
        token_types: list[int] = m.get("tokenizer.ggml.token_type", [1] * len(tokens))
        bos_id = int(m.get("tokenizer.ggml.bos_token_id", 248044))
        eos_id = int(m.get("tokenizer.ggml.eos_token_id", 248046))
        pad_id = int(m.get("tokenizer.ggml.padding_token_id", bos_id))
        chat_template = str(m.get("tokenizer.chat_template", ""))

    vocab = {}
    added_tokens = []
    for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
        key = tok if tok not in vocab else f"<|unused_{idx}|>"
        vocab[key] = idx
        if ttype in (3, 4):  # CONTROL (special=True) and USER_DEFINED (<think>, <tool_call>, ...)
            added_tokens.append({
                "id": idx,
                "content": key,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": (ttype == 3),
            })

    merges = [entry.split(" ", 1) if " " in entry else entry for entry in merges_raw]

    # Qwen2/Qwen3/Qwen3.5 standard GPT-2 ByteLevel BPE pre-tokenizer.
    tokenizer_obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    tok_bytes = ensure_post_bpe_structural_added_tokens(json.dumps(tokenizer_obj).encode("utf-8"))
    tok_json.write_bytes(tok_bytes)

    eos_str = tokens[eos_id] if 0 <= eos_id < len(tokens) else "<|im_end|>"
    bos_str = tokens[bos_id] if 0 <= bos_id < len(tokens) else "<|endoftext|>"
    pad_str = tokens[pad_id] if 0 <= pad_id < len(tokens) else bos_str

    tok_cfg.write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "bos_token": bos_str,
                "eos_token": eos_str,
                "pad_token": pad_str,
                "add_bos_token": False,
                "chat_template": chat_template,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tpl_path.write_text(chat_template, encoding="utf-8")

    assets = {
        "tokenizer": {
            "path": str(tok_json),
            "sha256": hashlib.sha256(tok_bytes).hexdigest(),
        },
        "chat_template": {
            "path": str(tpl_path),
            "sha256": hashlib.sha256(tpl_path.read_bytes()).hexdigest(),
        },
    }
    return out_dir, assets


_QWEN35_MARK_ANCHORS = (
    "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}",
    "{%- endfor %}\n{%- if add_generation_prompt %}",
)


def _annotate_qwen35_chat_template(template: str) -> str:
    """Insert Helios message-boundary marks matching Qwen3.5/3.8 chat templates."""
    if "{%- mark" in template or "{% mark" in template:
        return template
    annotated = template
    for anchor in _QWEN35_MARK_ANCHORS:
        idx = annotated.find(anchor)
        if idx < 0:
            raise ValueError(f"cannot locate Qwen3.5 chat template boundary anchor: {anchor!r}")
        annotated = annotated[:idx] + "{%- mark -%}" + annotated[idx:]
    return annotated


def materialize_bonsai_frontend_assets(
    config,
    out_dir: Path,
    *,
    vision: bool = False,
) -> tuple[Path, dict]:
    """Write tokenizer.json, tokenizer_config.json, marked chat_template.jinja, and Qwen3.5 vision configs."""
    out_dir, assets = materialize_gguf_frontend_assets(config.gguf_path, out_dir)
    tpl_path = out_dir / "chat_template.jinja"
    raw_tpl = tpl_path.read_text(encoding="utf-8")
    if vision or all(a in raw_tpl for a in _QWEN35_MARK_ANCHORS):
        annotated = _annotate_qwen35_chat_template(raw_tpl)
        tpl_bytes = annotated.encode("utf-8")
        tpl_path.write_bytes(tpl_bytes)
        assets["chat_template"] = {
            "path": str(tpl_path),
            "sha256": hashlib.sha256(tpl_bytes).hexdigest(),
        }
    if vision:
        if config.vision is None:
            raise ValueError("vision frontend assets require loaded vision config")
        v = config.vision
        model_cfg = {
            "model_type": "qwen3_5",
            "image_token_id": v.image_token_id,
            "video_token_id": v.video_token_id,
            "vision_config": {
                "model_type": "qwen3_5_vision",
                "patch_size": v.patch_size,
                "temporal_patch_size": v.temporal_patch_size,
                "spatial_merge_size": v.spatial_merge_size,
                "in_channels": 3,
                "num_position_embeddings": v.num_position_embeddings,
                "hidden_size": v.hidden_size,
                "num_heads": v.num_heads,
                "intermediate_size": v.intermediate_size,
                "depth": v.depth,
                "out_hidden_size": v.out_hidden_size,
            },
        }
        preproc_cfg = {
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": v.patch_size,
            "temporal_patch_size": v.temporal_patch_size,
            "merge_size": v.spatial_merge_size,
            "image_mean": list(v.image_mean),
            "image_std": list(v.image_std),
            "size": {
                "shortest_edge": 65536,
                "longest_edge": 16777216,
            },
            "do_resize": True,
            "do_rescale": True,
            "rescale_factor": 1.0 / 255.0,
            "do_normalize": True,
            "do_convert_rgb": True,
        }
        (out_dir / "config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")
        (out_dir / "preprocessor_config.json").write_text(json.dumps(preproc_cfg, indent=2), encoding="utf-8")
    return out_dir, assets
