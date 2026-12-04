# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stored BF16 and NVFP4 weights for the checkpoint's single MTP layer (TP1 Breeze)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import torch

from ignition.preparation.checkpoint import CheckpointError
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_cat
from ignition.preparation.quantization import expert_format
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinearWeight, nvfp4_draft_head
from .checkpoint import CheckpointManifest
from .checkpoint_schema import require_transformers_version
from .hyperconnection import prepare_breeze_mix
from .moe import QwenMoeWeights, SharedExpertWeights
from .weights import QwenWeightLoader, _expert_ids, _expert_scale_vectors


class MTPWeightLoader(QwenWeightLoader):
    """Stream stored ``mtp.*`` tensors directly into Breeze TP1 weights."""

    def _selected_names(self) -> set[str]:
        return {
            name for name, tensor in self.manifest.tensors.items()
            if tensor.component == "mtp"
            and (self.prefixes is None or name.startswith(self.prefixes))
        }

    def load_experts(self, *, expert_ids=None):
        self._require_open()
        ids = _expert_ids(0, expert_ids)
        prefix = "mtp.layers.0.mlp.experts"
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt != "nvfp4":
            raise ValueError(f"Qwen MTP Breeze experts require ordinary NVFP4 storage (got {fmt!r})")
        return self.load_breeze_nvfp4_experts(
            tuple(f"{prefix}.{expert}" for expert in ids),
            hidden_size=2560,
            intermediate_size=640,
            csf=False,
            activation_mode=mode,
            scale_vectors=_expert_scale_vectors(self._sources, 0, ids, prefix=prefix) if mode == "a4" else None,
            top_k=10,
        )

    def load_shared(self) -> SharedExpertWeights:
        prefix = "mtp.layers.0.mlp"
        gate_up = persistent_cat(
            self.load_tensors(tuple(f"{prefix}.shared_expert.{p}.weight" for p in ("gate_proj", "up_proj")), temporary=True)
        )
        return SharedExpertWeights(
            gate_up,
            self.load_tensor(f"{prefix}.shared_expert.down_proj.weight"),
            self.load_tensor(f"{prefix}.shared_expert_gate.weight"),
        )


def create_mtp_modules(manifest: CheckpointManifest) -> torch.nn.Module:
    """Create canonical HC/QSA parameter owners without duplicating the target model."""
    require_transformers_version("MTP preparation")
    raw = (manifest.snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.metadata_sha256["config.json"]:
        raise CheckpointError("config.json changed after checkpoint inspection")
    from transformers import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention,
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextRMSNorm,
    )

    config = Qwen4ExpConfig.from_dict(json.loads(raw)).text_config
    if config.mtp_num_hidden_layers != 1 or config.hc_count != 4 or config.hidden_size != 2560:
        raise ValueError("MTP requires one layer and four 2560-wide streams")
    with torch.device("meta"):
        module = torch.nn.Module()
        module.config = config
        module.fc_embedding = torch.nn.Linear(2560, 2560, bias=False)
        module.fc_hidden = torch.nn.Linear(2560, 2560, bias=False)
        module.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(2560, eps=config.rms_norm_eps)
        module.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(10240, eps=config.rms_norm_eps)
        module.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        layer = torch.nn.Module()
        layer.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.self_attn = Qwen4ExpTextAttention(config, layer_idx=48)
        module.layers = torch.nn.ModuleList([layer])
    module.eval().requires_grad_(False)
    return module


@weight_container(("module", "attention", "moe", "embedding", "lm_head", "draft_head"))
@dataclass(frozen=True)
class MTPWeights:
    module: torch.nn.Module
    attention: dict[str, torch.Tensor]
    moe: QwenMoeWeights
    embedding: torch.Tensor
    lm_head: torch.Tensor
    stored_bytes: int
    allocated_bytes: int
    draft_head: BreezeLinearWeight | None = None

    @classmethod
    def load(
        cls,
        manifest: CheckpointManifest,
        device,
        *,
        embedding_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        progress=None,
        max_rows: int = 4096,
        draft_max_rows: int = 64,
    ) -> MTPWeights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("MTP weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        for label, tensor in (("embedding", embedding_weight), ("lm_head", lm_head_weight)):
            if (tensor.shape != (248320, 2560) or tensor.dtype != torch.bfloat16
                    or tensor.device != device or not tensor.is_contiguous()):
                raise ValueError(f"shared MTP {label} must be contiguous BF16 [248320, 2560] on {device}")
        stored = sum(t.nbytes for t in manifest.tensors.values() if t.component == "mtp")
        module = create_mtp_modules(manifest)
        before = allocated_tensor_bytes(device)
        with MTPWeightLoader(manifest, device, progress=progress, progress_label="Load MTP weights", max_rows=max_rows) as loader:
            names = tuple(name for name, _ in module.named_parameters())
            temporary_names = {f"layers.0.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj")}
            for temporary in (False, True):
                selected = tuple(name for name in names if (name in temporary_names) == temporary)
                if not selected:
                    continue
                values = loader.load_tensors(tuple(f"mtp.{name}" for name in selected), temporary=temporary)
                for name, value in zip(selected, values, strict=True):
                    parent, _, attribute = name.rpartition(".")
                    setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))
                del values
            for mixer in (
                module.layers[0].attn_hyper_connection,
                module.layers[0].mlp_hyper_connection,
                module.hyper_connection_mixer,
            ):
                prepare_breeze_mix(mixer, max_rows=max_rows)
            shared = loader.load_shared()
            moe = QwenMoeWeights(loader.load_tensor("mtp.layers.0.mlp.gate.weight"), loader.load_experts(), shared)
        attention_module = module.layers[0].self_attn
        qkv = persistent_cat([attention_module.get_submodule(name).weight.detach() for name in ("q_proj", "k_proj", "v_proj")])
        for name, value in zip(("q_proj", "k_proj", "v_proj"), qkv.split((12288, 512, 512)), strict=True):
            attention_module.get_submodule(name).weight = torch.nn.Parameter(value, requires_grad=False)
        attention_module.register_buffer("packed_qkv", qkv, persistent=False)
        attention = {
            "qkv_proj": qkv,
            **{name: attention_module.get_submodule(name).weight for name in ("o_proj", "indexer.index_qk_proj")},
        }
        draft_head = nvfp4_draft_head(lm_head_weight, max_rows=draft_max_rows)
        torch.cuda.synchronize(device)
        return cls(
            module, attention, moe, embedding_weight, lm_head_weight,
            stored, allocated_tensor_bytes(device) - before, draft_head,
        )
