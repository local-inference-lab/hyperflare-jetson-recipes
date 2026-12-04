# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the pinned Qwen3.8 checkpoint directly into Breeze weights (single-GPU TP1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

import torch

from ignition.preparation.quantization import expert_format

from hyperflare_jetson_recipes.components.breeze_ops import BreezeExpertsWeight, BreezeLinearWeight
from hyperflare_jetson_recipes.components.breeze_weights import BreezeWeightLoader
from .checkpoint import CheckpointManifest
from .checkpoint_schema import TEXT_PREFIX


def _expert_ids(layer: int, expert_ids: Sequence[int] | None) -> tuple[int, ...]:
    if type(layer) is not int or not 0 <= layer < 48:
        raise ValueError("decoder layer must be an integer in [0, 48)")
    ids = tuple(range(512)) if expert_ids is None else tuple(expert_ids)
    if not ids or any(type(i) is not int or not 0 <= i < 512 for i in ids):
        raise ValueError("expert IDs must be a nonempty sequence of integers in [0, 512)")
    if len(set(ids)) != len(ids):
        raise ValueError("expert IDs must be unique")
    return ids


def _expert_scale_vectors(sources: Mapping[str, torch.Tensor], layer: int, ids: tuple[int, ...], *, prefix: str | None = None):
    w13, w2, a1, a2 = [], [], [], []
    root = prefix or f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
    for expert in ids:
        ep = f"{root}.{expert}"
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{ep}.{projection}.{suffix}"
                if name not in sources:
                    raise ValueError(f"{name} is required for calibrated NVFP4 activations")
                value = sources[name]
                if value.device.type != "cpu" or value.dtype != torch.float32 or value.numel() != 1:
                    raise ValueError(f"{name} requires a CPU float32 scalar")
                scalar = value.item()
                if not isfinite(scalar) or scalar <= 0:
                    raise ValueError(f"{name} must be finite and positive")
                values[projection, suffix] = scalar
        for suffix in ("weight_scale_2", "input_scale"):
            if values["gate_proj", suffix] != values["up_proj", suffix]:
                raise ValueError(f"{ep}: gate/up {suffix} differ; fused NVFP4 requires equal scales")
        w13.append(values["up_proj", "weight_scale_2"])
        w2.append(values["down_proj", "weight_scale_2"])
        a1.append(values["up_proj", "input_scale"])
        a2.append(values["down_proj", "input_scale"])
    vectors = (
        torch.tensor(w13, dtype=torch.float32),
        torch.tensor(w2, dtype=torch.float32),
        torch.tensor(a1, dtype=torch.float32).reciprocal(),
        torch.tensor(a2, dtype=torch.float32).reciprocal(),
    )
    if any(not bool(torch.isfinite(vector).all()) for vector in vectors):
        raise ValueError("expert activation reciprocal scales must remain finite in float32")
    return vectors


class QwenWeightLoader(BreezeWeightLoader):
    """Stream Qwen3.8 checkpoint tensors directly into Breeze TP1 weights (excluding MTP/PLE tables)."""

    def _selected_names(self) -> set[str]:
        return {
            name for name, tensor in self.manifest.tensors.items()
            if tensor.component not in ("mtp", "ple_tables")
            and (self.prefixes is None or name.startswith(self.prefixes))
        }

    def load_gdn_projections(self, prefix: str) -> dict[str, BreezeLinearWeight | torch.Tensor]:
        return {
            "in_proj_qkvz": self.load_linear_group((f"{prefix}.in_proj_qkv", f"{prefix}.in_proj_z")),
            "in_proj_ba": self.load_linear_group((f"{prefix}.in_proj_b", f"{prefix}.in_proj_a")),
            "out_proj": self.load_linear(f"{prefix}.out_proj"),
        }

    def load_qsa_projections(self, prefix: str) -> dict[str, BreezeLinearWeight | torch.Tensor]:
        return {
            "qkv_proj": self.load_linear_group(tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj"))),
            "o_proj": self.load_linear(f"{prefix}.o_proj"),
            "indexer.index_qk_proj": self.load_linear(f"{prefix}.indexer.index_qk_proj"),
        }

    def load_experts(self, layer: int, *, expert_ids: Sequence[int] | None = None) -> BreezeExpertsWeight:
        self._require_open()
        ids = _expert_ids(layer, expert_ids)
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt not in ("nvfp4", "nvfp4_csf"):
            raise ValueError(f"Qwen3.8 Breeze experts require NVFP4 or NVFP4-CSF storage (got {fmt!r})")
        return self.load_breeze_nvfp4_experts(
            tuple(f"{prefix}.{expert}" for expert in ids),
            hidden_size=2560,
            intermediate_size=640,
            csf=(fmt == "nvfp4_csf"),
            activation_mode=mode,
            scale_vectors=_expert_scale_vectors(self._sources, layer, ids) if (fmt == "nvfp4_csf" or mode == "a4") else None,
            top_k=10,
        )
