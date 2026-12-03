# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Mini configuration and visit schedule."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

PAGE_TOKENS = 128
DEFAULT_PREFILL_CHUNK = 128


@dataclass(frozen=True)
class LoopConfig:
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int


@dataclass(frozen=True)
class DraftConfig:
    """Inkling-2-Mini DSpark 3-layer block-8 drafter + recurrent Markov head config."""

    hidden: int
    intermediate: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    local_layers: frozenset[int]
    sliding_window: int
    block_size: int
    markov_rank: int
    target_layers: tuple[int, ...]
    rope_theta: float
    rms_norm_eps: float
    max_position_embeddings: int

    @classmethod
    def from_dict(cls, mc: dict, num_visits: int) -> DraftConfig:
        if mc.get("markov_head_type") != "rnn_hidden":
            raise ValueError(f"Unsupported markov_head_type: {mc.get('markov_head_type')!r}")
        taps = tuple(int(i) for i in mc["target_layer_ids"])
        if len(taps) < 2 or taps[-1] != num_visits:
            raise ValueError(f"Invalid target_layer_ids {taps} for {num_visits} visits")
        return cls(
            hidden=int(mc["hidden_size"]),
            intermediate=int(mc["intermediate_size"]),
            num_layers=int(mc["num_hidden_layers"]),
            num_heads=int(mc["num_attention_heads"]),
            num_kv_heads=int(mc["num_key_value_heads"]),
            head_dim=int(mc["head_dim"]),
            local_layers=frozenset(int(i) for i in mc["local_layer_ids"]),
            sliding_window=int(mc["sliding_window_size"]),
            block_size=int(mc["block_size"]),
            markov_rank=int(mc["markov_rank"]),
            target_layers=taps,
            rope_theta=float(mc["rope_theta"]),
            rms_norm_eps=float(mc["rms_norm_eps"]),
            max_position_embeddings=int(mc.get("max_position_embeddings", 1048576)),
        )



@dataclass(frozen=True)
class VisionConfig:
    """Inkling-2-Mini 23-layer ViT + 2x2 merger vision tower configuration."""

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    patch_size: int = 20
    num_channels: int = 3
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    text_hidden_size: int = 2304
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    projector_bias: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_features(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def num_position_embeddings(self) -> int:
        return self.posemb_grid_size * self.posemb_grid_size

    @classmethod
    def from_dict(cls, vc: dict, *, text_hidden_size: int | None = None) -> VisionConfig:
        hidden = int(vc.get("hidden_size", 1024))
        mlp_ratio = float(vc.get("mlp_ratio", 4.0))
        intermediate = int(vc.get("intermediate_size", round(hidden * mlp_ratio)))
        rope = vc.get("rope_parameters") or {}
        return cls(
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_hidden_layers=int(vc.get("num_hidden_layers", 23)),
            num_attention_heads=int(vc.get("num_attention_heads", 16)),
            patch_size=int(vc.get("native_patch_size", vc.get("patch_size", 20))),
            num_channels=int(vc.get("num_channels", 3)),
            spatial_merge_size=int(vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2))),
            posemb_grid_size=int(vc.get("posemb_grid_size", 32)),
            projection_hidden_dim=int(vc.get("projection_hidden_dim", 4096)),
            text_hidden_size=int(vc.get("text_hidden_size", text_hidden_size or 2304)),
            layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
            rope_theta=float(rope.get("rope_theta", vc.get("rope_theta", 10000.0))),
            projector_bias=bool(vc.get("projector_bias", False)),
        )

@dataclass(frozen=True)
class Inkling2MiniConfig:
    name: str
    architecture: str
    hidden: int
    intermediate: int
    layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    sliding_window: int
    local_layers: frozenset[int]
    num_experts: int
    experts_per_token: int
    route_scale: float
    mlp_gate_softcap: float
    mlp_up_softcap: float
    final_logit_softcapping: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    log_scaling_alpha: float
    log_scaling_n_floor: float
    residual_block: int
    sconv_kernel_size: int
    rms_norm_eps: float
    vocab_size: int
    valid_vocabulary: int
    eos_token_id: int
    context_length: int
    loop: LoopConfig
    expert_rotation: str
    draft: DraftConfig | None = None
    vision: VisionConfig | None = None

    @property
    def visits(self) -> tuple[tuple[int, int], ...]:
        """Ordered (physical_layer, pass_index) logical visits."""
        lc = self.loop
        out: list[tuple[int, int]] = [(i, 0) for i in range(lc.core_start)]
        for p in range(lc.num_passes):
            for i in range(lc.core_start, lc.core_end):
                out.append((i, p))
        for i in range(lc.core_end, self.layers):
            out.append((i, 0))
        return tuple(out)

    def is_local(self, physical_layer: int) -> bool:
        return physical_layer in self.local_layers

    @property
    def num_global_visits(self) -> int:
        return sum(1 for idx, _ in self.visits if not self.is_local(idx))

    @property
    def num_local_visits(self) -> int:
        return sum(1 for idx, _ in self.visits if self.is_local(idx))

    def ring_len(self, prefill_chunk: int = DEFAULT_PREFILL_CHUNK) -> int:
        return self.sliding_window + prefill_chunk

    @classmethod
    def from_snapshot(cls, snapshot: Path) -> Inkling2MiniConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        if raw.get("model_type") != "inkling2_loop":
            raise ValueError(f"Expected model_type='inkling2_loop', got {raw.get('model_type')!r}")
        qc = raw.get("quantization_config") or {}
        if qc.get("quant_method") != "quatrain_ptq1_0_fwht128":
            raise ValueError(
                f"Expected quantization_config.quant_method='quatrain_ptq1_0_fwht128', got {qc.get('quant_method')!r}"
            )
        t = raw["text_config"]
        lc = t["loop_config"]
        if lc.get("is_varloop", False):
            raise ValueError("Variable-loop Inkling-2 is not supported by this recipe")
        return cls(
            name=Path(snapshot).name,
            architecture="inkling2_loop_ptq1_fwht128",
            hidden=int(t["hidden_size"]),
            intermediate=int(t["intermediate_size"]),
            layers=int(t["num_hidden_layers"]),
            num_heads=int(t["num_attention_heads"]),
            num_kv_heads=int(t["num_key_value_heads"]),
            head_dim=int(t["head_dim"]),
            d_rel=int(t["d_rel"]),
            rel_extent=int(t["rel_extent"]),
            sliding_window=int(t["sliding_window_size"]),
            local_layers=frozenset(int(i) for i in t["local_layer_ids"]),
            num_experts=int(t["n_routed_experts"]),
            experts_per_token=int(t["num_experts_per_tok"]),
            route_scale=float(t["route_scale"]),
            mlp_gate_softcap=float(t["mlp_gate_softcap"]),
            mlp_up_softcap=float(t["mlp_up_softcap"]),
            final_logit_softcapping=float(t["final_logit_softcapping"]),
            qk_l2_clip_threshold=float(t["qk_l2_clip_threshold"]),
            rel_l2_clip_threshold=float(t["rel_l2_clip_threshold"]),
            log_scaling_alpha=float(t["log_scaling_alpha"]),
            log_scaling_n_floor=float(t["log_scaling_n_floor"]),
            residual_block=int(t["n_layers_per_attn_res_block"]),
            sconv_kernel_size=int(t["sconv_kernel_size"]),
            rms_norm_eps=float(t["rms_norm_eps"]),
            vocab_size=int(t["vocab_size"]),
            valid_vocabulary=int(t["unpadded_vocab_size"]),
            eos_token_id=int(raw["eos_token_id"]),
            context_length=int(t.get("model_max_length", 262144)),
            loop=LoopConfig(
                core_start=int(lc["core_start"]),
                core_end=int(lc["core_end"]),
                num_passes=int(lc["num_passes"]),
                gate_rank=int(lc["gate_rank"]),
            ),
            expert_rotation=str(qc.get("expert_rotation", "fwht_128")),
            draft=(
                DraftConfig.from_dict(
                    raw["mtp_config"],
                    int(lc["core_start"])
                    + int(lc["num_passes"]) * (int(lc["core_end"]) - int(lc["core_start"]))
                    + (int(t["num_hidden_layers"]) - int(lc["core_end"])),
                )
                if raw.get("mtp_config") is not None and (Path(snapshot) / "mtp.safetensors").is_file()
                else None
            ),
            vision=(
                VisionConfig.from_dict(raw["vision_config"], text_hidden_size=int(t["hidden_size"]))
                if raw.get("vision_config") is not None
                else None
            ),
        )
