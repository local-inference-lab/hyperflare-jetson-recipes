# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze Qwen3.8 48-layer hybrid decoder (TP1 SM110)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from ignition.components.sampling import PreparedCompletion, PreparedSampling
from ignition.preparation.host_memory import device_memory_info
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.breeze_gdn import BreezeGDN, GDNLayerRecords, GDNScratch, GDNState
from hyperflare_jetson_recipes.components.breeze_ops import BreezeEmbedding, BreezeLinear
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from .attention import PreparedQSA, QSAScratch, prepare_breeze_qsa_routing
from .checkpoint import CheckpointManifest
from .checkpoint_schema import TEXT_PREFIX
from .hyperconnection import HyperconnectionScratch, PreparedHyperconnection, prepare_breeze_mix
from .model import create_model_tree
from .moe import PreparedQwenMoe, QwenMoeScratch, QwenMoeWeights
from .ple import PLEScratch, PreparedPLE
from .vision import VisionWeights
from .weights import QwenWeightLoader


@weight_container(("attention", "moe"))
@dataclass(frozen=True)
class DecoderLayerWeights:
    attention: dict[str, object]
    moe: QwenMoeWeights


@dataclass(frozen=True)
class DecoderAuxiliary:
    residual: torch.Tensor
    draft_features: torch.Tensor | None = None


torch.utils._pytree.register_dataclass(DecoderAuxiliary)


class PreparedDecoderForward:
    def __init__(self, decoder: PreparedDecoder) -> None:
        self.decoder = decoder

    def __call__(self) -> None:
        decoder = self.decoder
        errors = None if decoder.embedding_injection is None else decoder.embedding_injection.validate()
        runtime = decoder.state.begin_runtime()
        runtime.injection_errors = errors
        decoder(runtime)


@dataclass(frozen=True)
class ModelWeights:
    """Own the canonical tree and every Breeze GPU weight used by the Qwen3.8 recipe."""

    tree: torch.nn.Module
    layers: tuple[DecoderLayerWeights, ...]
    vision: VisionWeights
    allocated_bytes: int

    @classmethod
    def load(
        cls,
        manifest: CheckpointManifest,
        device: torch.device,
        *,
        progress: Callable[[str], None] | None = None,
        max_rows: int = 4096,
    ) -> ModelWeights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("model weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if torch.cuda.get_device_capability(device) != (11, 0):
            raise ValueError("Jetson Qwen3.8 Breeze recipe requires an SM110 (Jetson Thor) GPU")
        free_bytes, _ = device_memory_info(device)
        stored = sum(t.nbytes for t in manifest.tensors.values() if t.component not in ("mtp", "ple_tables"))
        if free_bytes < stored + (8 << 30):
            raise MemoryError(
                f"model weight loading requires at least {stored + (8 << 30)} free CUDA bytes; found {free_bytes}"
            )
        tree = create_model_tree(manifest)
        before = allocated_tensor_bytes(device)
        layers = []
        with QwenWeightLoader(manifest, device, progress=progress, max_rows=max_rows) as loader:
            def parameters(paths):
                for path, value in zip(paths, loader.load_tensors(paths), strict=True):
                    parent, _, attribute = path.rpartition(".")
                    setattr(tree.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))

            def hyperconnection(prefix: str):
                names = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
                if tree.get_submodule(prefix).block_inject_weight is not None:
                    names += ("block_inject_weight",)
                parameters(tuple(f"{prefix}.{name}.weight" for name in names))
                prepare_breeze_mix(tree.get_submodule(prefix), max_rows=max_rows)

            parameters((f"{TEXT_PREFIX}.embed_tokens.weight", "lm_head.weight"))
            hyperconnection(f"{TEXT_PREFIX}.hyper_connection_mixer")
            for layer in range(48):
                prefix = f"{TEXT_PREFIX}.layers.{layer}"
                hyperconnection(f"{prefix}.attn_hyper_connection")
                hyperconnection(f"{prefix}.mlp_hyper_connection")
                if layer % 4 == 3:
                    attention_prefix = f"{prefix}.self_attn"
                    parameters(tuple(f"{attention_prefix}.{name}" for name in (
                        "q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight",
                    )))
                    attention = loader.load_qsa_projections(attention_prefix)
                else:
                    attention_prefix = f"{prefix}.linear_attn"
                    parameters(tuple(f"{attention_prefix}.{name}" for name in (
                        "A_log", "dt_bias", "conv1d.weight", "norm.weight",
                    )))
                    attention = loader.load_gdn_projections(attention_prefix)
                moe = QwenMoeWeights.load(loader, layer)
                module = tree.get_submodule(f"{prefix}.mlp")
                module.gate.weight = torch.nn.Parameter(moe.router, requires_grad=False)
                module.shared_expert_gate.weight = torch.nn.Parameter(moe.shared.gate, requires_grad=False)
                layers.append(DecoderLayerWeights(attention, moe))

            prefix = f"{TEXT_PREFIX}.layers.1.ple"
            parameters(tuple(f"{prefix}.{name}" for name in (
                "key_proj.weight", "value_proj.weight", "conv1d.weight",
                "norm_key.weight", "norm_query.weight", "norm_conv.weight",
            )))
            vision = VisionWeights.load(tree.model.visual, loader)
        torch.cuda.synchronize(device)
        return cls(tree, tuple(layers), vision, allocated_tensor_bytes(device) - before)


@dataclass(frozen=True)
class DecoderScratch:
    """Tensor examples used to declare and tune decoder operations."""

    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    sample_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: HyperconnectionScratch
    gdn: GDNScratch
    qsa: QSAScratch
    ple: PLEScratch
    moe: QwenMoeScratch

    @classmethod
    def allocate(cls, tokens: int, device, *, sample_rows: int = 4) -> DecoderScratch:
        if type(tokens) is not int or tokens <= 0 or type(sample_rows) is not int or sample_rows <= 0:
            raise ValueError("decoder capacities must be positive integers")

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        embedding, residual, hidden = zeros(tokens, 2560), zeros(tokens, 10240), zeros(tokens, 2560)
        sample_hidden, logits = zeros(sample_rows, 2560), zeros(sample_rows, 248320)
        block_input, block_output = zeros(tokens, 2560), zeros(tokens, 2560)
        return cls(
            embedding, residual, hidden, sample_hidden, logits,
            HyperconnectionScratch.allocate(tokens, device, block_input=block_input),
            GDNScratch.allocate(tokens, device, output=block_output),
            QSAScratch.allocate(tokens, device, output=block_output),
            PLEScratch.allocate(tokens, device),
            QwenMoeScratch.allocate(tokens, device, intermediate=640, output=block_output),
        )

    def rows(self, tokens: int, sequences: int) -> DecoderScratch:
        if (type(tokens) is not int or type(sequences) is not int
                or not 0 < tokens <= self.embedding.shape[0]
                or not 1 <= sequences <= self.sample_hidden.shape[0]):
            raise ValueError("decoder view exceeds persistent scratch capacity")

        def ple_rows(value: PLEScratch) -> PLEScratch:
            return PLEScratch(*(getattr(value, f)[:tokens] for f in PLEScratch.__dataclass_fields__))

        return DecoderScratch(
            self.embedding[:tokens], self.residual[:tokens], self.hidden[:tokens],
            self.sample_hidden[:sequences], self.logits[:sequences],
            self.hyperconnection.rows(tokens), self.gdn.rows(tokens),
            self.qsa.rows(tokens), ple_rows(self.ple), self.moe.rows(tokens),
        )


class PreparedDecoder:
    """Single-GPU 48-layer hybrid Qwen3.8 decoder (36 BreezeGDN + 12 PreparedQSA + layer-1 PLE)."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: DecoderScratch,
        state,
        qsa_states,
        rotary,
        ple_table,
        completion,
        frame_index,
        submission_sequence,
        *,
        session: BreezeSession,
        name: str,
        embedding_injection=None,
        max_cache_pages: int | None = None,
        verification: bool = False,
        residual_output: torch.Tensor | None = None,
        gdn_records: GDNLayerRecords | None = None,
        gdn_in_place: bool = False,
        scoring=None,
        sample: bool = True,
        lookahead_inputs=None,
        progress=None,
    ) -> None:
        self.state = state
        self.scratch: DecoderScratch | None = scratch
        self.qsa_states = qsa_states
        self.embedding_injection = embedding_injection
        self.verification = bool(verification)
        self.sample = bool(sample)
        self.residual_output = residual_output
        self.record_layout = (
            None if gdn_records is None else (
                tuple(gdn_records.layers), gdn_records.delta.shape[1],
                gdn_records.keys.shape[2], gdn_records.delta.shape[2], gdn_records.delta.shape[3],
            )
        )
        language = weights.tree.model.language_model
        source = scratch.hyperconnection.block_input
        self.embedding = BreezeEmbedding(
            language.embed_tokens.weight, state.ple.token_ids, scratch.embedding,
            num_rows=state.gdn.num_tokens, session=session, name=f"{name}.embedding",
        )
        self._qsa_batch = int(state.qsa.main_block_table.shape[0])
        self._qsa_tokens = int(state.tokens)
        self.layers = []
        for index, (module, layer_weights) in enumerate(zip(language.layers, weights.layers, strict=True)):
            prefix = f"{name}.layer{index}"
            attn_hc = PreparedHyperconnection(module.attn_hyper_connection, scratch.hyperconnection, session=session, name=f"{prefix}.attn_hc")
            mlp_hc = PreparedHyperconnection(module.mlp_hyper_connection, scratch.hyperconnection, session=session, name=f"{prefix}.mlp_hc")
            if index % 4 == 3:
                attention = PreparedQSA(
                    module.self_attn, layer_weights.attention, source, scratch.qsa,
                    qsa_states[index], state.qsa, rotary, session=session, name=f"{prefix}.qsa",
                    cache_page_capacity=max_cache_pages, fixed_stride=verification,
                )
            else:
                gdn_state = GDNState(
                    state.pool.reserved_region(f"gdn.{index}.convolution"),
                    state.pool.reserved_region(f"gdn.{index}.recurrent"),
                )
                attention = BreezeGDN(
                    module.linear_attn, layer_weights.attention, source, scratch.gdn, gdn_state, state.gdn,
                    mode=state.mode, session=session, name=f"{prefix}.gdn",
                    records=None if gdn_records is None else gdn_records[index], in_place=gdn_in_place,
                )
            moe = PreparedQwenMoe(source, layer_weights.moe, session=session, name=f"{prefix}.moe", scratch=scratch.moe)
            self.layers.append((attn_hc, attention, mlp_hc, moe))
            if progress is not None:
                progress(f"prepared {name} layer {index + 1}/48")

        ple_module = language.layers[1].ple
        self.ple = PreparedPLE(
            ple_module,
            {key: getattr(ple_module, key).weight for key in ("key_proj", "value_proj")},
            ple_table,
            scratch.residual,
            scratch.ple,
            state.pool.reserved_region("ple_convolution"),
            state.ple,
            mode=state.mode,
            session=session,
            name=f"{name}.ple",
            lookahead_inputs=lookahead_inputs if state.mode == "prefill" else None,
        )
        self.final_mixer = (
            PreparedHyperconnection(
                language.hyper_connection_mixer,
                replace(scratch.hyperconnection, block_input=scratch.hidden),
                session=session, name=f"{name}.final_mixer",
            )
            if self.sample else None
        )
        for index, (attn_hc, _, mlp_hc, _) in enumerate(self.layers):
            attn_hc.prepare_combine_norm(mlp_hc, priming_state=scratch.residual, session=session, name=f"{name}.layer{index}.attn_combine_norm")
            if index != 0 and (self.sample or index + 1 < len(self.layers)):
                following = self.layers[index + 1][0] if index + 1 < len(self.layers) else self.final_mixer
                mlp_hc.prepare_combine_norm(following, priming_state=scratch.residual, session=session, name=f"{name}.layer{index}.mlp_combine_norm")

        if self.sample:
            state.prepare_hidden(scratch.hidden, scratch.sample_hidden)
        else:
            state.prepare_rope_delta()
        state.prepare_residual(scratch.residual)
        self.lm_head = (
            BreezeLinear(scratch.sample_hidden, weights.tree.lm_head.weight, scratch.logits, session=session, name=f"{name}.lm_head")
            if self.sample else None
        )
        self.scoring = (
            None if scoring is None else scoring.prepare(
                scratch.hidden, weights.tree.lm_head.weight, vocabulary=248320, session=session, name=f"{name}.prompt",
            )
        )
        self.sampler = None
        self.completion_recorder = None
        if not verification:
            inputs = self.state.inputs
            if self.sample:
                self.sampler = PreparedSampling(
                    scratch.logits, state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence,
                    sample_enabled=inputs.sample_enabled[:state.rows],
                )
                self.sampler.prepare()
            else:
                self.completion_recorder = PreparedCompletion(
                    state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence,
                )
                self.completion_recorder.prepare()

    def functional(self, *, session=None) -> PreparedDecoder:
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self.embedding.functional(session=session, dynamic_inputs=True)
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            attn_hc.functional(session=session)
            if index % 4 != 3:
                attention.functional(session=session, dynamic_metadata=True)
            else:
                attention.functional(session=session)
            mlp_hc.functional(session=session)
            moe.functional(session=session)
        self.ple.functional(session=session)
        if self.final_mixer is not None:
            self.final_mixer.functional(session=session)
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        if self.sampler is not None:
            self.sampler.functional(session=session)
        if self.embedding_injection is not None:
            self.embedding_injection.functional()
        return self

    def release_outputs(self) -> None:
        self.state.functional()
        self.scratch = None
        self.residual_output = None

    def __call__(self, runtime):
        self.ple.publish_lookahead(runtime.ple)
        self.ple.embedding_lookup.publish(runtime.ple)
        embedding = self.embedding(token_ids=runtime.ple.token_ids, num_rows=runtime.gdn.num_tokens)
        if self.embedding_injection is not None:
            self.embedding_injection.inject(embedding, runtime.injection_errors)
        residual = torch.empty((embedding.shape[0], 10240), dtype=embedding.dtype, device=embedding.device)
        residual.view(-1, 4, 2560).copy_(embedding[:, None, :])
        records = None
        if self.record_layout is not None:
            layers, rows, key_heads, value_heads, width = self.record_layout
            records = GDNLayerRecords.allocate(
                layers, rows, embedding.device, key_heads=key_heads, value_heads=value_heads, width=width,
            )
        qsa_routing = prepare_breeze_qsa_routing(
            runtime.qsa, batch=self._qsa_batch, tokens=self._qsa_tokens, fixed_stride=self.verification,
        )
        normalized = None
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            if index == 1:
                residual.add_(self.ple(residual, runtime.ple))
                normalized = None
            mixed, injection = attn_hc.mix_runtime(residual, normalized)
            if index % 4 != 3:
                layer_records = None if records is None or index not in records.layers else records[index]
                block = attention(mixed, records=layer_records, metadata=runtime.gdn)
            else:
                block = attention(mixed, runtime.qsa, routing=qsa_routing)
            residual, normalized = attn_hc.combine_norm_runtime(residual, block, injection)
            mixed, injection = mlp_hc.mix_runtime(residual, normalized)
            block = moe(mixed)
            if index == 0 or (not self.sample and index + 1 == len(self.layers)):
                residual = mlp_hc.combine_runtime(residual, block, injection)
                normalized = None
            else:
                residual, normalized = mlp_hc.combine_norm_runtime(residual, block, injection)
        if not self.sample:
            self.state.finish_runtime(runtime, None, residual)
            if self.completion_recorder is not None:
                self.completion_recorder()
            return None, None, DecoderAuxiliary(residual), records
        hidden, _ = self.final_mixer.mix_runtime(residual, normalized)
        if self.scoring is not None:
            self.scoring(hidden)
        sample = self.state.finish_runtime(runtime, hidden, residual)
        logits = self.lm_head(sample)
        if self.sampler is not None:
            self.sampler.run(logits)
        return sample, logits, DecoderAuxiliary(residual), records
