# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 E2B/E4B QAT weight loading into Breeze INT4 W4A16 and BF16 owners."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from ignition.preparation.checkpoint import IndexedCheckpoint, inspect_indexed_checkpoint
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinearWeight
from hyperflare_jetson_recipes.components.breeze_weights import BreezeWeightLoader
from .config import DraftConfig, ModelConfig


def _linear_shape(weight) -> tuple[int, int]:
    if isinstance(weight, torch.Tensor):
        return (int(weight.shape[0]), int(weight.shape[1]))
    if isinstance(weight, BreezeLinearWeight):
        return (int(weight.out_features), int(weight.in_features))
    raise TypeError(f"unsupported linear weight type: {type(weight)!r}")


@weight_container(("projection", "norm"))
@dataclass(frozen=True)
class PLEProjections:
    """Resident PLE projection and norm; embed_tokens_per_layer stays on SSD."""

    projection: BreezeLinearWeight | torch.Tensor
    norm: torch.Tensor


@weight_container(("pre_projection", "post_projection", "norm", "head", "layers", "centroids", "token_ordering"))
@dataclass(frozen=True)
class DraftWeights:
    pre_projection: torch.Tensor
    post_projection: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[dict, ...]
    centroids: torch.Tensor | None = None
    token_ordering: torch.Tensor | None = None

    @classmethod
    def load(
        cls,
        snapshot,
        config: DraftConfig,
        device: torch.device | str,
        *,
        progress=None,
        max_rows: int = 64,
    ) -> DraftWeights:
        manifest = inspect_indexed_checkpoint(Path(snapshot).resolve())
        with DraftWeightLoader(manifest, device, config=config, progress=progress, max_rows=max_rows) as loader:
            return loader.load_all()


class DraftWeightLoader(BreezeWeightLoader):
    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        config: DraftConfig,
        progress=None,
        max_rows: int = 64,
    ) -> None:
        self.config = config
        super().__init__(manifest, device, progress=progress, progress_label="Load draft weights", max_rows=max_rows)

    def _matrix(self, name: str, expected_shape: tuple[int, int], *, temporary: bool = False) -> torch.Tensor:
        tensor = self.load_tensor(name, temporary=temporary)
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Gemma 4 Assistant {name}: expected BF16 {expected_shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if not temporary:
            record_numeric_tensor(tensor)
        return tensor

    def load_all(self) -> DraftWeights:
        c = self.config
        bh = c.backbone_hidden_size
        pre_proj = self._matrix("pre_projection.weight", (c.hidden, 2 * bh))
        post_proj = self._matrix("post_projection.weight", (bh, c.hidden))
        norm = self.load_tensor("model.norm.weight")
        if norm.dtype != torch.bfloat16 or tuple(norm.shape) != (c.hidden,):
            raise ValueError("Gemma 4 Assistant model.norm.weight shape or dtype differs from configuration")
        record_numeric_tensor(norm)

        if c.use_ordered_embeddings:
            centroids = self._matrix("masked_embedding.centroids.weight", (c.num_centroids, c.hidden))
            ordering_dtype = self._sources["masked_embedding.token_ordering"].dtype
            if ordering_dtype.is_floating_point or ordering_dtype == torch.bool:
                raise ValueError(
                    f"Gemma 4 Assistant token_ordering requires an integer dtype, got {ordering_dtype}"
                )
            ordering = self.load_tensor("masked_embedding.token_ordering", dtype=torch.int64)
            if tuple(ordering.shape) != (c.vocabulary,):
                raise ValueError("Gemma 4 Assistant token_ordering shape differs from vocabulary")
            if bool(((ordering < 0) | (ordering >= c.vocabulary)).any()):
                raise ValueError("Gemma 4 Assistant token_ordering contains out-of-range token IDs")
            seen = torch.zeros(c.vocabulary, dtype=torch.bool, device=ordering.device)
            seen.index_fill_(0, ordering, True)
            if not bool(seen.all()):
                raise ValueError("Gemma 4 Assistant token_ordering must be a permutation of the vocabulary")
            record_numeric_tensor(ordering)
            raw_head = self._matrix("model.embed_tokens.weight", (c.vocabulary, c.hidden), temporary=True)
            head = persistent_empty(raw_head.shape, dtype=raw_head.dtype, device=raw_head.device)
            torch.index_select(raw_head, 0, ordering, out=head)
            del raw_head
            record_numeric_tensor(head)
        else:
            head = self._matrix("model.embed_tokens.weight", (c.vocabulary, c.hidden))
            centroids = None
            ordering = None

        layers = []
        for index in range(c.num_layers):
            prefix = f"model.layers.{index}"
            dim = c.layer_head_dim(index)
            q_dim = c.heads * dim
            inter = c.layer_intermediate_size(index)
            in_norm = self.load_tensor(f"{prefix}.input_layernorm.weight")
            post_attn_norm = self.load_tensor(f"{prefix}.post_attention_layernorm.weight")
            pre_ff_norm = self.load_tensor(f"{prefix}.pre_feedforward_layernorm.weight")
            post_ff_norm = self.load_tensor(f"{prefix}.post_feedforward_layernorm.weight")
            scalar = self.load_tensor(f"{prefix}.layer_scalar")
            q_norm = self.load_tensor(f"{prefix}.self_attn.q_norm.weight")
            for t in (in_norm, post_attn_norm, pre_ff_norm, post_ff_norm):
                if tuple(t.shape) != (c.hidden,):
                    raise ValueError(f"{prefix}: layernorm shape differs from hidden_size")
                record_numeric_tensor(t)
            if tuple(scalar.shape) != (1,) or tuple(q_norm.shape) != (dim,):
                raise ValueError(f"{prefix}: scalar or q_norm shape differs from configuration")
            record_numeric_tensor(scalar)
            record_numeric_tensor(q_norm)
            gate_name = f"{prefix}.mlp.gate_proj.weight"
            up_name = f"{prefix}.mlp.up_proj.weight"
            gate_src, up_src = self._sources[gate_name], self._sources[up_name]
            for name, src in ((gate_name, gate_src), (up_name, up_src)):
                if src.dtype != torch.bfloat16 or tuple(src.shape) != (inter, c.hidden):
                    raise ValueError(
                        f"{name}: expected BF16 {(inter, c.hidden)}, got {src.dtype} {tuple(src.shape)}"
                    )
            gate_up = persistent_empty((2 * inter, c.hidden), dtype=torch.bfloat16, device=self.device)
            self._copy(gate_up[:inter], gate_src)
            self._copy(gate_up[inter:], up_src)
            self._session.flush()
            from ignition.preparation import provenance

            provenance.record_sources(
                gate_up,
                (
                    dict(tensor=gate_name, ranges=((0, inter), (0, c.hidden))),
                    dict(tensor=up_name, ranges=((0, inter), (0, c.hidden))),
                ),
                packing="bfloat16",
                concatenation_axis=0,
            )
            record_numeric_tensor(gate_up)
            layers.append({
                "input_layernorm": in_norm,
                "post_attention_layernorm": post_attn_norm,
                "pre_feedforward_layernorm": pre_ff_norm,
                "post_feedforward_layernorm": post_ff_norm,
                "layer_scalar": scalar,
                "q_norm": q_norm,
                "q_proj": self._matrix(f"{prefix}.self_attn.q_proj.weight", (q_dim, c.hidden)),
                "o_proj": self._matrix(f"{prefix}.self_attn.o_proj.weight", (c.hidden, q_dim)),
                "gate_up_proj": gate_up,
                "down_proj": self._matrix(f"{prefix}.mlp.down_proj.weight", (c.hidden, inter)),
            })
        return DraftWeights(
            pre_projection=pre_proj,
            post_projection=post_proj,
            norm=norm,
            head=head,
            layers=tuple(layers),
            centroids=centroids,
            token_ordering=ordering,
        )


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    embedding: torch.Tensor
    norm: torch.Tensor
    head: BreezeLinearWeight | torch.Tensor
    layers: tuple[dict, ...]
    allocated_bytes: int
    ple: PLEProjections | None = None
    head_aliased: bool = False
    draft: DraftWeights | None = None

    @classmethod
    def load(
        cls,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        progress=None,
        max_rows: int = 4096,
        draft_checkpoint=None,
    ) -> ModelWeights:
        config = ModelConfig.load(manifest.snapshot)
        if draft_checkpoint is not None:
            config = replace(config, draft=DraftConfig.load(draft_checkpoint, config))
        prefix = config.text_prefix
        before = allocated_tensor_bytes(device)
        with Gemma4WeightLoader(manifest, device, config=config, progress=progress, max_rows=max_rows) as loader:
            embedding = loader.load_tensor(f"{prefix}.embed_tokens.weight")
            norm = loader.load_tensor(f"{prefix}.norm.weight")
            if embedding.dtype != torch.bfloat16 or tuple(embedding.shape) != (config.vocabulary, config.hidden):
                raise ValueError("Gemma 4 requires a BF16 embed_tokens matching (vocab_size, hidden_size)")
            if norm.dtype != torch.bfloat16 or tuple(norm.shape) != (config.hidden,):
                raise ValueError("Gemma 4 final norm weight shape or dtype differs from configuration")
            record_numeric_tensor(embedding)
            record_numeric_tensor(norm)

            head_aliased = False
            if config.tie_word_embeddings and "lm_head" not in config.quantization:
                if "lm_head.weight" not in manifest.tensors or loader.matches_tensor("lm_head.weight", embedding):
                    head = embedding
                    head_aliased = True
                else:
                    head = loader.load_checked_linear("lm_head", (config.vocabulary, config.hidden))
            elif "lm_head.weight" in manifest.tensors or "lm_head" in config.quantization:
                head = loader.load_checked_linear("lm_head", (config.vocabulary, config.hidden))
            else:
                head = embedding
                head_aliased = True

            if _linear_shape(head) != (config.vocabulary, config.hidden):
                raise ValueError("Gemma 4 vocabulary projection shape differs from configuration")

            ple = loader.load_ple_projections() if config.ple_dim > 0 else None
            layers = tuple(loader.load_layer(index) for index in range(config.num_layers))

        draft = (
            None
            if config.draft is None
            else DraftWeights.load(draft_checkpoint, config.draft, device, progress=progress)
        )
        return cls(
            config=config,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            ple=ple,
            head_aliased=head_aliased,
            draft=draft,
        )


class Gemma4WeightLoader(BreezeWeightLoader):
    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        config: ModelConfig,
        progress=None,
        max_rows: int = 4096,
    ) -> None:
        self.config = config
        prefixes = [config.text_prefix + "."]
        if any(name.startswith("lm_head.") for name in manifest.tensors):
            prefixes.append("lm_head.")
        super().__init__(manifest, device, prefixes=tuple(prefixes), progress=progress, max_rows=max_rows)

    def _selected_names(self) -> set[str]:
        prefix = self.config.text_prefix + "."
        skip_ple = f"{prefix}embed_tokens_per_layer."
        return {
            name
            for name in super()._selected_names()
            if (name.startswith(prefix) or name.startswith("lm_head.")) and not name.startswith(skip_ple)
        }

    def matches_tensor(self, name: str, reference: torch.Tensor, *, chunk_rows: int = 16384) -> bool:
        """Verify chunk-by-chunk whether a checkpoint tensor is byte-identical to ``reference``."""
        self._require_open()
        source = self._sources.get(name)
        if source is None or tuple(source.shape) != tuple(reference.shape) or source.dtype != reference.dtype:
            return False
        rows = int(reference.shape[0])
        cols = int(reference.shape[1])
        scratch = torch.empty((min(chunk_rows, rows), cols), dtype=reference.dtype, device=self.device)
        for start in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - start)
            view = scratch[:count]
            self._copy(view, source[start : start + count])
            self._session.flush()
            if not torch.equal(view.view(torch.uint8), reference[start : start + count].view(torch.uint8)):
                return False
        return True

    def load_checked_linear(self, name: str, expected_shape: tuple[int, int]):
        spec = self.config.quantization.get(name)
        if spec is None:
            weight = self.load_tensor(f"{name}.weight")
            if weight.dtype != torch.bfloat16:
                raise ValueError(f"{name}.weight: expected BF16 tensor, got {weight.dtype}")
            record_numeric_tensor(weight)
        elif spec["quant_algo"] == "INT4_PACK_GROUP":
            weight = self.load_compressed_int4_linear(name, group_size=int(spec["group_size"]))
        else:
            raise ValueError(f"{name}: unsupported quantization algorithm {spec!r}")
        if _linear_shape(weight) != expected_shape:
            raise ValueError(f"{name}: expected shape {expected_shape}, got {_linear_shape(weight)}")
        return weight

    def load_checked_linear_group(
        self, names: Sequence[str], each_shapes: Sequence[tuple[int, int]]
    ) -> BreezeLinearWeight | torch.Tensor:
        self._require_open()
        if not names or len(names) != len(each_shapes):
            raise ValueError("load_checked_linear_group requires matching non-empty names and each_shapes")
        specs = [self.config.quantization.get(n) for n in names]
        if any(s != specs[0] for s in specs[1:]):
            raise ValueError(f"{names}: mismatched quantization specs ({specs!r})")
        spec = specs[0]
        total_out = sum(s[0] for s in each_shapes)
        hidden = each_shapes[0][1]
        if any(s[1] != hidden for s in each_shapes):
            raise ValueError(f"{names}: fused linears must share input dimension ({each_shapes!r})")
        if spec is None:
            srcs = []
            for name, shape in zip(names, each_shapes, strict=True):
                wname = f"{name}.weight"
                src = self._sources[wname]
                if src.dtype != torch.bfloat16 or tuple(src.shape) != shape:
                    raise ValueError(f"{wname}: expected BF16 {shape}, got {src.dtype} {tuple(src.shape)}")
                srcs.append((wname, src, shape[0]))
            weight = persistent_empty((total_out, hidden), dtype=torch.bfloat16, device=self.device)
            offset = 0
            sources = []
            for wname, src, rows in srcs:
                self._copy(weight[offset : offset + rows], src)
                sources.append(dict(tensor=wname, ranges=((0, rows), (0, hidden))))
                offset += rows
            self._session.flush()
            from ignition.preparation import provenance

            provenance.record_sources(
                weight,
                sources,
                packing="bfloat16",
                concatenation_axis=0 if len(sources) > 1 else None,
            )
            record_numeric_tensor(weight)
        elif spec["quant_algo"] == "INT4_PACK_GROUP":
            weight = self.load_compressed_int4_linear_group(
                names,
                group_size=int(spec["group_size"]),
                expected_shapes=each_shapes,
            )
        else:
            raise ValueError(f"{names}: unsupported quantization algorithm {spec!r}")
        if _linear_shape(weight) != (total_out, hidden):
            raise ValueError(f"{names}: expected shape {(total_out, hidden)}, got {_linear_shape(weight)}")
        return weight

    def load_checked_linear_pair(
        self, first: str, second: str, each_shape: tuple[int, int]
    ) -> BreezeLinearWeight | torch.Tensor:
        return self.load_checked_linear_group((first, second), (each_shape, each_shape))

    def load_ple_projections(self) -> PLEProjections:
        c = self.config
        prefix = c.text_prefix
        total_ple = c.num_layers * c.ple_dim
        norm = self.load_tensor(f"{prefix}.per_layer_projection_norm.weight")
        if norm.dtype != torch.bfloat16 or tuple(norm.shape) != (c.ple_dim,):
            raise ValueError("Gemma 4 per_layer_projection_norm shape or dtype differs from configuration")
        record_numeric_tensor(norm)
        projection = self.load_checked_linear(f"{prefix}.per_layer_model_projection", (total_ple, c.hidden))
        return PLEProjections(projection=projection, norm=norm)

    def load_layer(self, index: int) -> dict:
        c = self.config
        prefix = f"{c.text_prefix}.layers.{index}"
        dim = c.layer_head_dim(index)
        q_dim = c.heads * dim
        kv_dim = c.layer_kv_heads(index) * dim
        inter = c.layer_intermediate_size(index)
        shared_kv = c.is_kv_shared(index)

        names = [
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            f"{prefix}.pre_feedforward_layernorm.weight",
            f"{prefix}.post_feedforward_layernorm.weight",
            f"{prefix}.layer_scalar",
            f"{prefix}.self_attn.q_norm.weight",
        ]
        if not shared_kv:
            names.append(f"{prefix}.self_attn.k_norm.weight")
        if c.ple_dim > 0:
            names.append(f"{prefix}.post_per_layer_input_norm.weight")

        loaded = {name: self.load_tensor(name) for name in names}
        for tensor in loaded.values():
            record_numeric_tensor(tensor)

        for key in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            if tuple(loaded[f"{prefix}.{key}"].shape) != (c.hidden,):
                raise ValueError(f"{prefix}.{key}: shape differs from hidden_size")
        if tuple(loaded[f"{prefix}.layer_scalar"].shape) != (1,):
            raise ValueError(f"{prefix}.layer_scalar: expected shape (1,)")
        if tuple(loaded[f"{prefix}.self_attn.q_norm.weight"].shape) != (dim,):
            raise ValueError(f"{prefix}.self_attn.q_norm.weight: shape differs from head_dim")

        layer: dict = {
            "input_layernorm": loaded[f"{prefix}.input_layernorm.weight"],
            "post_attention_layernorm": loaded[f"{prefix}.post_attention_layernorm.weight"],
            "pre_feedforward_layernorm": loaded[f"{prefix}.pre_feedforward_layernorm.weight"],
            "post_feedforward_layernorm": loaded[f"{prefix}.post_feedforward_layernorm.weight"],
            "layer_scalar": loaded[f"{prefix}.layer_scalar"],
            "q_norm": loaded[f"{prefix}.self_attn.q_norm.weight"],
            "o_proj": self.load_checked_linear(f"{prefix}.self_attn.o_proj", (c.hidden, q_dim)),
            "down_proj": self.load_checked_linear(f"{prefix}.mlp.down_proj", (c.hidden, inter)),
        }
        gate_name, up_name = f"{prefix}.mlp.gate_proj", f"{prefix}.mlp.up_proj"
        if c.quantization.get(gate_name) == c.quantization.get(up_name):
            layer["gate_up_proj"] = self.load_checked_linear_pair(gate_name, up_name, (inter, c.hidden))
        else:
            layer["gate_proj"] = self.load_checked_linear(gate_name, (inter, c.hidden))
            layer["up_proj"] = self.load_checked_linear(up_name, (inter, c.hidden))
        if not shared_kv:
            k_norm = loaded[f"{prefix}.self_attn.k_norm.weight"]
            if tuple(k_norm.shape) != (dim,):
                raise ValueError(f"{prefix}.self_attn.k_norm.weight: shape differs from head_dim")
            layer["k_norm"] = k_norm
            q_name = f"{prefix}.self_attn.q_proj"
            k_name = f"{prefix}.self_attn.k_proj"
            has_v = c.layer_has_v_proj(index)
            v_name = f"{prefix}.self_attn.v_proj"
            qkv_names = (q_name, k_name, v_name) if has_v else (q_name, k_name)
            qkv_shapes = ((q_dim, c.hidden), (kv_dim, c.hidden), (kv_dim, c.hidden)) if has_v else ((q_dim, c.hidden), (kv_dim, c.hidden))
            qkv_specs = [c.quantization.get(n) for n in qkv_names]
            if all(s == qkv_specs[0] for s in qkv_specs[1:]):
                layer["qkv_proj"] = self.load_checked_linear_group(qkv_names, qkv_shapes)
                layer["qkv_has_v"] = has_v
            else:
                layer["q_proj"] = self.load_checked_linear(q_name, (q_dim, c.hidden))
                layer["k_proj"] = self.load_checked_linear(k_name, (kv_dim, c.hidden))
                if has_v:
                    layer["v_proj"] = self.load_checked_linear(v_name, (kv_dim, c.hidden))
        else:
            layer["q_proj"] = self.load_checked_linear(f"{prefix}.self_attn.q_proj", (q_dim, c.hidden))
        if c.ple_dim > 0:
            ple_norm = loaded[f"{prefix}.post_per_layer_input_norm.weight"]
            if tuple(ple_norm.shape) != (c.hidden,):
                raise ValueError(f"{prefix}.post_per_layer_input_norm.weight: shape differs from hidden_size")
            layer["post_per_layer_input_norm"] = ple_norm
            layer["per_layer_input_gate"] = self.load_checked_linear(
                f"{prefix}.per_layer_input_gate", (c.ple_dim, c.hidden)
            )
            layer["per_layer_projection"] = self.load_checked_linear(
                f"{prefix}.per_layer_projection", (c.hidden, c.ple_dim)
            )
        return layer
