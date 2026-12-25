# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Structural checkpoint configuration and geometry helpers for PaddleOCR-VL-1.8 on SM87."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.8"
REVISION = "7ce6ff8e4aac449e61f6086641912161b09216ae"

PAGE_TOKENS = 128

# Verified special token IDs from tokenizer_config.json and config.json.
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 2                     # </s>
IMAGE_TOKEN_ID = 100295              # <|IMAGE_PLACEHOLDER|>
VISION_START_TOKEN_ID = 101305       # <|IMAGE_START|>
VISION_END_TOKEN_ID = 101306         # <|IMAGE_END|>
VIDEO_TOKEN_ID = 101307              # <|video_pad|>

IMAGE_TOKEN_STR = "<|IMAGE_PLACEHOLDER|>"
VISION_START_TOKEN_STR = "<|IMAGE_START|>"
VISION_END_TOKEN_STR = "<|IMAGE_END|>"

# Vision graph patch capacities (multiples of spatial_merge_size**2 = 4):
# - 2048: co-resident crop budget (up to 512 merged image features)
# - 5120: full-page OCR budget (1,003,520 pixels -> 5,120 patches -> 1,280 merged features)
CO_RESIDENT_PATCH_CAPACITIES = (512, 1024, 2048)
DEFAULT_PATCH_CAPACITIES = (512, 1024, 2048, 5120)

QuantMode = Literal["q4_0", "bf16"]
KvDtype = Literal["fp8", "bf16"]


def pad_to_multiple(value: int, multiple: int) -> int:
    """Round `value` up to the next multiple of `multiple`."""
    return ((value + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class VisionConfig:
    """SigLIP-SO400M / NaViT visual encoder geometry from `config.json`."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    padded_intermediate_size: int = 4352
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    head_dim: int = 72
    fa2_padded_head_dim: int = 128
    num_channels: int = 3
    image_size: int = 384
    patch_size: int = 14
    pos_grid_side: int = 27
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    layer_norm_eps: float = 1e-6
    projector_pre_norm_eps: float = 1e-5
    hidden_act: str = "gelu_pytorch_tanh"
    rope_theta: float = 10000.0
    min_pixels: int = 112_896
    max_pixels: int = 1_003_520

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size  # 588

    @property
    def bracketed_patch_features(self) -> int:
        # Helios PATCH_MERGE_IMAGE_PREPARATION uploads temporal-duplicated [3, 2, 14, 14] = 1176 floats/patch.
        return self.num_channels * 2 * self.patch_size * self.patch_size  # 1176

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.spatial_merge_size * self.spatial_merge_size  # 4608

    @property
    def num_positions(self) -> int:
        return self.pos_grid_side * self.pos_grid_side  # 729

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5


@dataclass(frozen=True)
class TextConfig:
    """ERNIE-4.5-0.3B language decoder geometry from `config.json`."""

    vocab_size: int = 103_424
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 18
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 131_072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    rope_is_neox_style: bool = True
    mrope_section: tuple[int, int, int] = (16, 24, 24)
    hidden_act: str = "silu"
    use_bias: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int = PAD_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    image_token_id: int = IMAGE_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID

    @property
    def hidden(self) -> int:
        return self.hidden_size

    @property
    def q_proj_dim(self) -> int:
        return self.num_attention_heads * self.head_dim  # 2048

    @property
    def kv_proj_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim  # 256

    @property
    def qkv_proj_dim(self) -> int:
        return self.q_proj_dim + 2 * self.kv_proj_dim  # 2560

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads  # 8

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5

    def kv_bytes_per_token(self, kv_dtype: KvDtype = "fp8") -> int:
        if kv_dtype == "bf16":
            return self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2  # 18,432 B
        if kv_dtype == "fp8":
            return self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 1  # 9,216 B
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")


@dataclass(frozen=True)
class PaddleOCRVLConfig:
    """Validated structural contract for PaddleOCR-VL-1.8 (NaViT + mlp_AR + ERNIE-4.5-0.3B)."""

    text: TextConfig
    vision: VisionConfig

    @classmethod
    def default(cls) -> PaddleOCRVLConfig:
        return cls(text=TextConfig(), vision=VisionConfig())

    @classmethod
    def load(cls, snapshot: str | Path) -> PaddleOCRVLConfig:
        snapshot = Path(snapshot)
        raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        if raw.get("architectures") != ["PaddleOCRVLForConditionalGeneration"]:
            raise ValueError(
                f"Expected PaddleOCRVLForConditionalGeneration, got {raw.get('architectures')!r}"
            )
        if raw.get("model_type") != "paddleocr_vl":
            raise ValueError(f"Expected model_type='paddleocr_vl', got {raw.get('model_type')!r}")

        vraw = raw["vision_config"]
        if vraw["hidden_size"] != 1152 or vraw["num_attention_heads"] != 16:
            raise ValueError(
                "PaddleOCR-VL-1.8 vision requires hidden_size=1152, num_attention_heads=16 (head_dim=72)"
            )
        if vraw["patch_size"] != 14 or vraw["spatial_merge_size"] != 2:
            raise ValueError("PaddleOCR-VL-1.8 vision requires patch_size=14, spatial_merge_size=2")
        if raw["use_bias"] is not False or raw["tie_word_embeddings"] is not False:
            raise ValueError("PaddleOCR-VL-1.8 ERNIE-4.5-0.3B requires use_bias=False and untied embeddings")
        if int(raw["head_dim"]) != 128:
            raise ValueError(f"PaddleOCR-VL-1.8 ERNIE-4.5-0.3B requires head_dim=128, got {raw['head_dim']!r}")

        prep_path = snapshot / "preprocessor_config.json"
        prep = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}

        mrope = tuple(int(x) for x in raw["rope_scaling"]["mrope_section"])
        if mrope != (16, 24, 24):
            raise ValueError(f"PaddleOCR-VL-1.8 requires mrope_section=(16, 24, 24), got {mrope!r}")

        text = TextConfig(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            rope_is_neox_style=bool(raw.get("rope_is_neox_style", True)),
            mrope_section=mrope,
            hidden_act=str(raw["hidden_act"]),
            use_bias=bool(raw["use_bias"]),
            tie_word_embeddings=bool(raw["tie_word_embeddings"]),
            pad_token_id=int(raw["pad_token_id"]),
            eos_token_id=int(raw.get("eos_token_id", EOS_TOKEN_ID)),
            image_token_id=int(raw["image_token_id"]),
            vision_start_token_id=int(raw["vision_start_token_id"]),
            vision_end_token_id=int(raw["vision_end_token_id"]),
            video_token_id=int(raw["video_token_id"]),
        )
        v_inter = int(vraw["intermediate_size"])
        vision = VisionConfig(
            hidden_size=int(vraw["hidden_size"]),
            intermediate_size=v_inter,
            padded_intermediate_size=pad_to_multiple(v_inter, 128),
            num_hidden_layers=int(vraw["num_hidden_layers"]),
            num_attention_heads=int(vraw["num_attention_heads"]),
            head_dim=int(vraw["hidden_size"]) // int(vraw["num_attention_heads"]),
            num_channels=int(vraw["num_channels"]),
            image_size=int(vraw["image_size"]),
            patch_size=int(vraw["patch_size"]),
            pos_grid_side=int(vraw["image_size"]) // int(vraw["patch_size"]),
            spatial_merge_size=int(vraw["spatial_merge_size"]),
            temporal_patch_size=int(prep.get("temporal_patch_size", 1)),
            layer_norm_eps=float(vraw["layer_norm_eps"]),
            hidden_act=str(vraw["hidden_act"]),
            min_pixels=int(prep.get("min_pixels", 112_896)),
            max_pixels=int(prep.get("max_pixels", 1_003_520)),
        )
        return cls(text=text, vision=vision)
