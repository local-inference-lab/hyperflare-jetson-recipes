# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU regression tests for GGUF Qwen3.5 structural added_tokens and chat-template export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

from tokenizers import Tokenizer

from hyperflare_jetson_recipes.recipes.ternary_bonsai.tokenizer_export import (
    _QWEN35_MARK_ANCHORS,
    ensure_post_bpe_structural_added_tokens,
    materialize_bonsai_frontend_assets,
    materialize_gguf_frontend_assets,
)

# Exact Qwen3.5 / Bonsai-2.5-27B & Bonsai-2-9B post-BPE control/structural range (248044..248076).
_QWEN35_CONTROL_TOKENS: dict[int, str] = {
    248044: "<|endoftext|>",
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248047: "<|object_ref_start|>",
    248048: "<|object_ref_end|>",
    248049: "<|box_start|>",
    248050: "<|box_end|>",
    248051: "<|quad_start|>",
    248052: "<|quad_end|>",
    248053: "<|vision_start|>",
    248054: "<|vision_end|>",
    248055: "<|vision_pad|>",
    248056: "<|image_pad|>",
    248057: "<|video_pad|>",
    248060: "<|fim_prefix|>",
    248061: "<|fim_middle|>",
    248062: "<|fim_suffix|>",
    248063: "<|fim_pad|>",
    248064: "<|repo_name|>",
    248065: "<|file_sep|>",
    248070: "<|audio_start|>",
    248071: "<|audio_end|>",
    248072: "<tts_pad>",
    248073: "<tts_text_bos>",
    248074: "<tts_text_eod>",
    248075: "<tts_text_bos_single>",
    248076: "<|audio_pad|>",
}

_QWEN35_USER_DEFINED_TOKENS: dict[int, str] = {
    248058: "<tool_call>",
    248059: "</tool_call>",
    248066: "<tool_response>",
    248067: "</tool_response>",
    248068: "<think>",
    248069: "</think>",
}


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf(
    path: Path,
    *,
    tokens: list[str],
    token_types: list[int],
    merges: list[str],
    bos_id: int = 248044,
    eos_id: int = 248046,
    chat_template: str = "{{ messages }}",
) -> None:
    """Write a minimal valid GGUF v3 file with tokenizer metadata (zero tensors)."""
    kvs: list[tuple[str, int, bytes]] = []

    tok_payload = struct.pack("<IQ", 8, len(tokens)) + b"".join(_pack_gguf_str(t) for t in tokens)
    kvs.append(("tokenizer.ggml.tokens", 9, tok_payload))

    merges_payload = struct.pack("<IQ", 8, len(merges)) + b"".join(_pack_gguf_str(m) for m in merges)
    kvs.append(("tokenizer.ggml.merges", 9, merges_payload))

    tt_payload = struct.pack("<IQ", 5, len(token_types)) + struct.pack(f"<{len(token_types)}i", *token_types)
    kvs.append(("tokenizer.ggml.token_type", 9, tt_payload))

    kvs.append(("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", bos_id)))
    kvs.append(("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", eos_id)))
    kvs.append(("tokenizer.chat_template", 8, _pack_gguf_str(chat_template)))

    parts = [b"GGUF", struct.pack("<IQQ", 3, 0, len(kvs))]
    for key, vtype, payload in kvs:
        parts.append(_pack_gguf_str(key))
        parts.append(struct.pack("<I", vtype))
        parts.append(payload)
    path.write_bytes(b"".join(parts))


def _build_qwen35_vocab(user_defined_token_type: int) -> tuple[list[str], list[int], list[str]]:
    """Build a 248,320-entry vocab matching Qwen3.5 / Bonsai-2.5-27B IDs and ByteLevel base bytes."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_tokens = [chr(c) for _, c in sorted(zip(bs, cs))]

    vocab_size = 248320
    tokens = [f"v{i}" for i in range(vocab_size)]
    token_types = [1] * vocab_size

    for i, ch in enumerate(byte_tokens):
        tokens[i] = ch

    # Normal angle-bracket BPE token below first_control_idx (248044) must stay excluded.
    tokens[1000] = "<div>"
    token_types[1000] = 1

    # Post-BPE [PAD*] slots, empty "<>", and duplicate <|unused_*|> entries must stay excluded.
    for idx in range(248077, vocab_size):
        tokens[idx] = f"[PAD{idx}]"
    tokens[248318] = "<>"
    tokens[248319] = "<|endoftext|>"

    for idx, tok in _QWEN35_CONTROL_TOKENS.items():
        tokens[idx] = tok
        token_types[idx] = 3

    for idx, tok in _QWEN35_USER_DEFINED_TOKENS.items():
        tokens[idx] = tok
        token_types[idx] = user_defined_token_type

    return tokens, token_types, []


def test_bonsai27b_gguf_normal_tagged_structural_tokens_exported_and_single_token(tmp_path: Path) -> None:
    """Verify Bonsai-2.5-27B's 6 NORMAL-tagged Qwen3.5 tags export as exact single-token added_tokens."""
    tokens, token_types, merges = _build_qwen35_vocab(user_defined_token_type=1)
    gguf_path = tmp_path / "bonsai27b_synth.gguf"
    _write_minimal_gguf(gguf_path, tokens=tokens, token_types=token_types, merges=merges)

    out_dir = tmp_path / "assets_27b"
    materialize_gguf_frontend_assets(gguf_path, out_dir)
    tok_raw = (out_dir / "tokenizer.json").read_text(encoding="utf-8")
    tok_obj = json.loads(tok_raw)

    added = tok_obj["added_tokens"]
    assert len(added) == 33, f"expected 33 Qwen3.5 added_tokens (27 control + 6 user-defined), got {len(added)}"

    added_by_id = {int(e["id"]): e for e in added}
    for tid, expected_str in _QWEN35_CONTROL_TOKENS.items():
        assert tid in added_by_id
        assert added_by_id[tid]["content"] == expected_str
        assert added_by_id[tid]["special"] is True

    for tid, expected_str in _QWEN35_USER_DEFINED_TOKENS.items():
        assert tid in added_by_id, f"missing structural token {expected_str!r} ({tid})"
        assert added_by_id[tid]["content"] == expected_str
        assert added_by_id[tid]["special"] is False

    # Normal BPE angle-bracket tokens (< first_control_idx), [PAD*], "<>", and <|unused_*|> must never be added.
    for excluded_id in (1000, 248077, 248318, 248319):
        assert excluded_id not in added_by_id

    # Unmocked Rust HuggingFace tokenizers check: every tag must encode as a single exact ID.
    tokenizer = Tokenizer.from_str(tok_raw)
    for tid, tag in _QWEN35_USER_DEFINED_TOKENS.items():
        enc = tokenizer.encode(tag, add_special_tokens=False)
        assert enc.ids == [tid], f"{tag!r} split into {enc.ids} instead of [{tid}]"

    # Full Qwen3.5 assistant turn must keep every structural tag atomic.
    prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n</tool_call><tool_response>\n</tool_response><|im_end|>"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    for tid in (248045, 248068, 248069, 248058, 248059, 248066, 248067, 248046):
        assert tid in prompt_ids, f"expected atomic token ID {tid} in encoded prompt {prompt_ids}"

    # Sensitivity check: dropping the 6 non-special entries reproduces the subword split.
    broken_obj = json.loads(tok_raw)
    broken_obj["added_tokens"] = [e for e in broken_obj["added_tokens"] if e["special"]]
    assert len(broken_obj["added_tokens"]) == 27
    broken_tok = Tokenizer.from_str(json.dumps(broken_obj))
    broken_think_ids = broken_tok.encode("<think>", add_special_tokens=False).ids
    assert broken_think_ids != [248068] and len(broken_think_ids) > 1

    # Serialized tokenizer.json repair helper must restore all 33 entries and be idempotent.
    repaired_bytes = ensure_post_bpe_structural_added_tokens(json.dumps(broken_obj).encode("utf-8"))
    repaired_obj = json.loads(repaired_bytes.decode("utf-8"))
    assert len(repaired_obj["added_tokens"]) == 33
    repaired_tok = Tokenizer.from_str(repaired_bytes.decode("utf-8"))
    for tid, tag in _QWEN35_USER_DEFINED_TOKENS.items():
        assert repaired_tok.encode(tag, add_special_tokens=False).ids == [tid]
    assert ensure_post_bpe_structural_added_tokens(repaired_bytes) == repaired_bytes


def test_bonsai9b_gguf_user_defined_tagged_tokens_no_duplicates(tmp_path: Path) -> None:
    """Verify GGUFs that already tag the 6 tokens as USER_DEFINED (token_type=4) emit the same 33 entries."""
    tokens, token_types, merges = _build_qwen35_vocab(user_defined_token_type=4)
    gguf_path = tmp_path / "bonsai9b_synth.gguf"
    _write_minimal_gguf(gguf_path, tokens=tokens, token_types=token_types, merges=merges)

    out_dir = tmp_path / "assets_9b"
    materialize_gguf_frontend_assets(gguf_path, out_dir)
    tok_obj = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = tok_obj["added_tokens"]
    assert len(added) == 33
    assert len({e["id"] for e in added}) == 33


def test_materialize_bonsai_frontend_assets_text_only_marks_qwen35_template(tmp_path: Path) -> None:
    """Verify materialize_bonsai_frontend_assets(vision=False) still marks Qwen3.5 chat templates."""
    tokens, token_types, merges = _build_qwen35_vocab(user_defined_token_type=1)
    qwen_tpl = (
        "{%- for message in messages -%}\n"
        + "\n".join(_QWEN35_MARK_ANCHORS)
        + "\n{%- endfor -%}\n"
    )
    gguf_path = tmp_path / "bonsai27b_tpl.gguf"
    _write_minimal_gguf(
        gguf_path,
        tokens=tokens,
        token_types=token_types,
        merges=merges,
        chat_template=qwen_tpl,
    )

    out_dir = tmp_path / "assets_text_only"
    assets_dir, manifest = materialize_bonsai_frontend_assets(
        SimpleNamespace(gguf_path=gguf_path, vision=None), out_dir, vision=False
    )
    assert assets_dir == out_dir
    rendered_bytes = (out_dir / "chat_template.jinja").read_bytes()
    rendered_tpl = rendered_bytes.decode("utf-8")
    assert rendered_tpl.count("{%- mark -%}") == 2
    assert manifest["chat_template"]["sha256"] == hashlib.sha256(rendered_bytes).hexdigest()
    assert not (out_dir / "config.json").exists()
    assert len(json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]) == 33
