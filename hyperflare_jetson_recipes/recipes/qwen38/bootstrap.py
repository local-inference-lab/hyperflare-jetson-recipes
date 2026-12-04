# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the complete Jetson Thor (SM110 Breeze) Qwen3.8 graph catalog."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import batch_capacities, request_capacity, serving_modes, speculative_token_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.readiness import ReadinessTimings
from ignition.components.sampling import AdmissionBuffers
from ignition.parameters import PromptLogprobsParameters, VisionParameters
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.contract import history_region
from ignition.preparation.deferred import deferred_mode
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation.host_memory import device_memory_info, release_page_cache
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
)
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession, breeze_cache
from .attention import QSAState, RotaryTables
from .checkpoint import inspect_qwen38_checkpoint, serving_context
from .checkpoint_schema import FRONTEND_SHA256, MAX_SCALED_CONTEXT, MODEL_ID, REVISION
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, ModelWeights, PreparedDecoder, PreparedDecoderForward
from .decoder_state import DecoderInputs, PreparedDecoderState, PreparedResume
from .export import disposable_ranges
from .maintenance import PreparedMaintenance
from .ple import LookaheadInputs, PLETable
from .recipe import Qwen38Parameters, RECIPE
from .sampling import DeviceRequestState
from .state import HybridStateLayout, HybridStatePool, StateTransferMetadata
from .vision import PreparedVision, VisionScratch


def _default_parameters() -> Qwen38Parameters:
    return Qwen38Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=None,
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _terminal_prefill_capacities(prefill_capacities: tuple[int, ...], *, has_terminal_op: bool) -> tuple[int, ...]:
    if not has_terminal_op or not prefill_capacities or prefill_capacities[-1] < 512:
        return ()
    return (prefill_capacities[-1],)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen38Parameters = field(default_factory=_default_parameters)
    device: int = 0
    pages: int | None = None

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Qwen38Parameters):
            raise TypeError("Qwen3.8 PreparationConfig requires Qwen38Parameters")
        if self.mtp_only and (not self.mtp or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled MTP speculation with positive draft depth")
        request_capacity(self.max_active)
        for name in ("device", "context", "prefill_chunk_size", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.device < 0 or not 64 <= self.context <= MAX_SCALED_CONTEXT or self.context % 64:
            raise ValueError(f"device must be nonnegative and context must be 64-aligned in [64, {MAX_SCALED_CONTEXT}]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64, context]")
        if self.pages is not None and (type(self.pages) is not int or self.pages <= 0):
            raise ValueError("explicit page capacity must be a positive integer")
        minimum_snapshot = HybridStateLayout.build(speculative_tokens=7 if self.mtp else 0).row_bytes
        if self.snapshot_budget_bytes < minimum_snapshot or self.headroom_bytes < 0:
            raise ValueError("snapshot budget requires at least one state row; headroom must be nonnegative")
        widths = self.speculative_widths
        if (not isinstance(widths, tuple) or not widths or widths[0] != 1
                or any(type(w) is not int or not 1 <= w <= 8 for w in widths)
                or tuple(sorted(set(widths))) != widths):
            raise ValueError("speculative widths must be an increasing subset of 1 through 8 including one")
        if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int or self.speculative_fixed_width not in widths):
            raise ValueError("fixed verification width must belong to the prepared catalog")

    @property
    def preparation_pages(self) -> int:
        return self.pages if self.pages is not None else self.prefill_chunk_size // 64 + 2 * self.request_capacity

    @property
    def preparation_state_rows(self) -> int:
        return 1 + 2 * self.request_capacity

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return batch_capacities(self.max_active)

    @property
    def token_capacity(self) -> int:
        return max(
            self.prefill_chunk_size,
            max((b * w for b, w in self.speculative_shapes), default=0) if self.mtp else self.request_capacity,
        )

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        from ignition.components.capacity import speculative_shapes

        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        from ignition.components.capacity import prefill_capacities

        return prefill_capacities(self.prefill_chunk_size)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.mtp else 1


def _identity(manifest, *, config: PreparationConfig | None = None) -> str:
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}
    components = Path(__file__).parents[2] / "components"
    sources.update({f"components/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(components.glob("*.py"))})
    prep = Path(__file__).parents[2] / "preparation"
    sources.update({f"preparation/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(prep.glob("*.py"))})
    value = {
        "checkpoint": REVISION,
        "headers": manifest.headers_sha256,
        "config": manifest.metadata_sha256["config.json"],
        "recipe": sources,
        "kv_dtype": "float8_e4m3fn",
        "page_size": 64,
        "world_size": 1,
        "kernel_library": "breeze",
    }
    if config is not None:
        value["draft"] = {"method": "mtp"} if config.mtp else None
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@torch.no_grad()
def prepare_model(
    snapshot: Path,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    compile_decoder: bool = True,
    core_storage=None,
) -> PreparedModel:
    config = PreparationConfig() if config is None else config
    transient = contextlib.ExitStack()
    try:
        with breeze_cache(config.kernel_cache):
            prepared = _prepare_model(
                snapshot, config, progress=progress, compile_decoder=compile_decoder,
                core_storage=core_storage, transient=transient,
            )
    except BaseException as error:
        try:
            transient.close()
        except BaseException as cleanup_error:
            error.add_note(f"transient allocation scope cleanup failed: {cleanup_error!r}")
        raise
    else:
        transient.close()
        return prepared


def _validate_rotary_context(text_config, context: int) -> None:
    ceiling = serving_context({"rope_parameters": dict(text_config.rope_parameters)})
    if context > ceiling:
        raise ValueError(
            f"context {context:,} exceeds the {ceiling:,} tokens the checkpoint's rotary configuration serves"
        )


@with_autotune_effort
def _prepare_model(
    snapshot: Path,
    config: PreparationConfig,
    *,
    transient: contextlib.ExitStack,
    progress=None,
    compile_decoder: bool = True,
    core_storage=None,
) -> PreparedModel:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    from .vision_state import (
        PreparedEmbeddingInjection,
        PreparedVisionGeneration,
        PreparedVisionHandoff,
        VisionFeatureState,
        VisionInputs,
    )

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_qwen38_checkpoint(snapshot)
    if core_storage is not None:
        transient.enter_context(core_storage.transient())

    weights = ModelWeights.load(manifest, device, progress=progress, max_rows=config.token_capacity)
    if torch.cuda.get_device_properties(device).is_integrated:
        release_page_cache(manifest.shard_paths)

    mtp_weights = None
    if config.mtp:
        from .mtp_weights import MTPWeights

        mtp_weights = MTPWeights.load(
            manifest, device,
            embedding_weight=weights.tree.model.language_model.embed_tokens.weight,
            lm_head_weight=weights.tree.lm_head.weight,
            progress=progress,
            max_rows=config.token_capacity,
            draft_max_rows=config.request_capacity,
        )

    host_storage = {} if core_storage is None else {"host_allocator": core_storage.host_allocate}
    table = PLETable.load(manifest, device, tokens=config.token_capacity, progress=progress, **host_storage)
    sample_rows = max(batch * width for batch, width in config.speculative_shapes) if config.mtp else config.request_capacity

    session = BreezeSession(
        device,
        checkpoint=REVISION,
        workload_schema="qwen38_jetson_breeze",
        autotune_effort=config.autotune_effort,
        compile_workers=config.compile_workers,
        headroom_bytes=config.headroom_bytes,
        lock_gpu_clocks=config.lock_gpu_clocks,
        default_max_rows=config.token_capacity,
        benchmark_storage=core_storage,
        namespace_extra={
            "config": manifest.metadata_sha256["config.json"],
            "headers": manifest.headers_sha256,
            "mtp": config.mtp,
        },
    )
    session.__enter__()
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    try:
        with phase(progress, "Allocate model state"):
            speculative_tokens = 7 if config.mtp else 0
            layout = HybridStateLayout.build(speculative_tokens=speculative_tokens)
            snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
            slots = config.request_capacity
            state_rows = snapshots + slots
            state = HybridStatePool.allocate(
                state_rows + 1, device,
                speculative_tokens=speculative_tokens,
                storage=core_storage,
                backed_slots=(min(state_rows + 1, config.preparation_state_rows) if core_storage is not None else None),
            )
            requests = DeviceRequestState.allocate(device, capacity=slots)
            inputs = DecoderInputs.allocate(device, context=config.context, tokens=config.token_capacity, capacity=slots)
            scratch = DecoderScratch.allocate(config.token_capacity, device, sample_rows=sample_rows)
            text_config = weights.tree.config.text_config
            _validate_rotary_context(text_config, config.context)
            rotary = RotaryTables.allocate(text_config, config.context, device)
            cache = {
                index: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=speculative_tokens)
                for index in (*range(3, 48, 4), *((48,) if config.mtp else ()))
            }
            page_bytes = sum(
                sum(getattr(value, name).nbytes for name in ("main_k_cache", "main_v_cache", "compressed_k_cache"))
                for value in cache.values()
            )
            planned_pages = torch.cuda.mem_get_info(device)[1] // page_bytes
            admission = AdmissionBuffers.allocate(device, vocab_size=248320, capacity=slots)
            transfer = StateTransferMetadata.allocate(slots, device)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            table.sequence = sequence
            table.timings = ReadinessTimings.allocate(frame, 1)
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
            features = VisionFeatureState.allocate(
                device, capacity=slots, image_slots=config.image_concurrency, feature_slot=inputs.vision_feature_slot,
            )
            vision_inputs = VisionInputs.allocate(device)
            vision_scratch = {}
            lookahead_inputs = (
                LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
                if table.prefetch_mailbox is not None else None
            )
            buffers = {
                **inputs.buffers(),
                **table.buffers(),
                **(lookahead_inputs.buffers() if lookahead_inputs is not None else {}),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                **{f"state_{name}": getattr(transfer, name) for name in transfer.__dataclass_fields__},
                **{name: getattr(vision_inputs, name) for name in vision_inputs.__dataclass_fields__},
                "frame_index": frame,
                "submission_sequence": sequence,
                **completion.buffers(),
                "sampling_grammar_mask": requests.grammar_mask,
                "state_pool": state.backing,
                "memory_capacity": state.memory_capacity,
            }
            functions, signatures, decoders, owners = {}, {}, [], []
            speculation = None
            if config.mtp:
                from .speculative_model import SpeculativePreparation

                speculation = SpeculativePreparation(
                    weights=weights, mtp_weights=mtp_weights, pool=state, requests=requests, inputs=inputs,
                    scratch=scratch, rotary=rotary, cache=cache, table=table, session=session,
                    completion=completion, frame=frame, sequence=sequence, context=config.context,
                    prefill_capacity=config.token_capacity, max_cache_pages=planned_pages,
                    verification_width=max(config.speculative_widths),
                )
                buffers.update(speculation.buffers())

        scoring = PromptScoring.allocate(config, device, buffers, frame=frame)
        graph_modes = serving_modes(config.mtp, config.mtp_only)
        terminal_capacities = _terminal_prefill_capacities(
            config.prefill_capacities, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
        graph_count = (
            4
            + len(graph_modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                                  + len(terminal_capacities)
                                  + 4 * len(config.batch_capacities))
            + (len(config.batch_capacities) if False in graph_modes else 0)
            + (len(config.speculative_shapes) if config.mtp else 0)
        )

        with phase(progress, "Construct graph catalog", total=graph_count) as stage:
            def add(name, function, kind, batch, tokens, fields, *, enabled=None):
                if kind == "scored_prefill":
                    function = PreparedScoredPrefill(function, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                functions[name] = function
                signatures[name] = GraphSignature(kind, batch, tokens, tuple(fields), speculation_enabled=enabled)
                stage.update(advance=1)

            vision_fields = (*vision_inputs.__dataclass_fields__, "vision_feature_slot")
            for capacity in (16384, 4096, 1024, 256):
                s = vision_scratch[capacity] = VisionScratch.allocate(capacity, device)
                handoff = PreparedVisionHandoff(vision_inputs, features, requests, s.output, completion, frame, sequence, pixels=s.patches)
                handoff.prepare()
                with torch.device("meta"):
                    module = Qwen4ExpVisionModel(weights.tree.config.vision_config)
                module.eval().requires_grad_(False)
                encoder = PreparedVision(module, s, handoff.metadata, weights.vision, session=session, name=f"vision{capacity}")
                handoff.functional()
                encoder.functional(session=session)
                add(f"vision{capacity}", PreparedVisionGeneration(handoff, encoder), "vision", 1, capacity, vision_fields)
                owners.extend((handoff, encoder))

            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*inputs.buffers(), "sampling_grammar_mask", *(("draft_page_tables",) if enabled and config.mtp else ()))
                modes = prefill_modes(config.prefill_capacities, () if enabled else reversed(config.batch_capacities), scoring)
                for kind, mode, capacities in modes:
                    for capacity in capacities:
                        variants = (
                            (("prefill", False), ("terminal_prefill", True))
                            if kind == "prefill" and capacity in terminal_capacities
                            else ((kind, True),)
                        )
                        for graph_kind, sample in variants:
                            rows = 1 if mode == "prefill" else capacity
                            name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                            metadata = PreparedDecoderState(
                                inputs, requests, state, tokens=capacity, rows=rows, mode=mode,
                                maintain_draft_state=enabled and config.mtp,
                            )
                            s = scratch.rows(capacity, rows)
                            injection = None
                            if mode == "prefill":
                                injection = PreparedEmbeddingInjection(
                                    features, requests, inputs.vision_token_indices[:capacity],
                                    inputs.row_slot_ids, inputs.row_generations, inputs.query_lengths, inputs.live_rows,
                                    s.embedding, rows=rows,
                                )
                                injection.prepare()
                            decoder = PreparedDecoder(
                                weights, s, metadata, cache, rotary, table, completion, frame, sequence,
                                session=session, name=name, embedding_injection=injection,
                                max_cache_pages=planned_pages,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                sample=sample,
                                lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None,
                            )
                            if enabled:
                                forward = speculation.prefill(decoder, name)
                                forward.functional(session=session)
                            else:
                                decoder.functional(session=session)
                                decoder.release_outputs()
                                forward = PreparedDecoderForward(decoder)
                            fields = forward_fields
                            if graph_kind == "prefill" and lookahead_inputs is not None:
                                fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                            add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
                            decoders.append(decoder)

            if speculation is not None:
                forward_fields = (*inputs.buffers(), "sampling_grammar_mask", "draft_page_tables")
                fields = (*forward_fields, *(name for name in speculation.buffers() if name != "draft_page_tables"))
                for batch, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                    name = f"speculative{batch}x{width}"
                    operation = speculation.round(batch, width, name)
                    operation.prepare()
                    operation.functional(session=session)
                    add(name, operation, "speculative", batch, width, fields, enabled=True)
                decoders.extend(speculation.decoders)
                owners.append(speculation)

            state_fields = tuple(f"state_{name}" for name in transfer.__dataclass_fields__ if name != "errors")
            admission_fields = tuple(admission.__dataclass_fields__)
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*inputs.buffers(), "sampling_grammar_mask", *(("draft_page_tables",) if enabled and config.mtp else ()))
                for capacity in reversed(config.batch_capacities):
                    name = f"resume{capacity}" + suffix
                    resume = PreparedResume(
                        inputs, requests, state, scratch.sample_hidden[:capacity],
                        scratch.logits[:capacity], weights.tree.lm_head.weight,
                        completion, frame, sequence, session=session, name=name,
                    )
                    resume.functional(session=session)
                    add(name, resume, "resume", capacity, 1, forward_fields, enabled=enabled)
                    owners.append(resume)
                    for mode in ("init", "restore", "snapshot"):
                        maintenance = PreparedMaintenance(
                            mode, requests, state, transfer, completion, frame, sequence,
                            admission_buffers=admission, forward_inputs=inputs,
                            qsa_states=tuple(value for index, value in cache.items() if index < 48),
                            capacity=capacity, speculation=speculation if enabled else None,
                        )
                        maintenance.prepare()
                        fields = state_fields + (forward_fields if mode == "snapshot" else ("request_state_rows", *admission_fields))
                        if mode == "restore":
                            fields += ("page_tables", *(("draft_page_tables",) if enabled and config.mtp else ()))
                        add(f"{mode}{capacity}" + suffix, maintenance, mode, capacity, 1, fields, enabled=enabled)
                        owners.append(maintenance)

        if speculation is not None:
            speculation.release_examples()
        with phase(progress, "Prepare and tune kernels") as stage, transient:
            tuning = session.tune(progress=report, show_progress=progress is not None, console=stage.console)
        scratch = s = None
        vision_scratch.clear()
        report(f"selected Breeze kernels: {tuning['selection_counts']}")

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        compiled_functions = {}
        page_capacity = config.preparation_pages

        def rebind_cache(pages) -> None:
            for decoder in decoders:
                for index in range(3, 48, 4):
                    decoder.layers[index][1].rebind_pages_for_preparation(pages[index])
                decoder.qsa_states = pages
            if speculation is not None:
                speculation.rebind_pages_for_preparation(pages)

        if compile_decoder:
            mode = deferred_mode()
            rebind_cache({
                index: value.resize_pages_for_preparation(planned_pages if core_storage is not None else page_capacity, metadata_mode=mode)
                for index, value in cache.items()
            })

        final_cache = None

        def materialize_cache() -> None:
            nonlocal final_cache
            with phase(progress, "Allocate preparation KV cache"):
                free = device_memory_info(device)[0]
                if page_capacity * page_bytes + config.headroom_bytes > free:
                    raise MemoryError("insufficient memory for preparation KV pages and configured headroom")
                if core_storage is not None:
                    final_cache = {
                        index: value.resize_pages_for_preparation(
                            planned_pages, storage=core_storage, prefix=f"kv-{index}-", backed_pages=page_capacity,
                        )
                        for index, value in cache.items()
                    }
                else:
                    final_cache = {
                        index: value.resize_pages_for_preparation(page_capacity)
                        for index, value in cache.items()
                    }
                report(f"{page_capacity * page_bytes / (1 << 20):.1f} MiB · {page_capacity:,} pages")
                rebind_cache(final_cache)
                for owner in owners:
                    if isinstance(owner, PreparedMaintenance):
                        owner.rebind_pages_for_preparation(final_cache)
                state.memory_capacity[1] = page_capacity

        captured, compiled = capture_forwards(
            functions, signatures, session=session, device=device, stream=stream, pool=graph_pool,
            compile_decoder=compile_decoder, materialize=materialize_cache, progress=progress,
            label="Prepare serving graphs", cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs, warmup_storage=core_storage,
        )
        graphs.update(captured)
        compiled_functions.update(compiled)
        session.freeze()

        free, total = device_memory_info(device)
        ws_bytes = 0 if session.workspace is None else session.workspace.nbytes
        memory = {
            "weights_bytes": weights.allocated_bytes,
            "ngram_request_bytes": table.mailbox.host_view.nbytes,
            "hybrid_state_bytes": state.backing.nbytes,
            "state_rows": state_rows,
            "preparation_state_bytes": state.backed_slots * layout.row_bytes,
            "preparation_state_rows": state.backed_slots,
            "pages": page_capacity,
            "page_bytes": page_bytes,
            "kv_bytes": page_capacity * page_bytes,
            "cached_token_capacity": page_capacity * 64,
            "headroom_bytes": config.headroom_bytes,
            "page_tokens": 64,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": ws_bytes,
            "graphs": len(graphs),
            "tuning": tuning,
            "prefill_chunk_size": config.prefill_chunk_size,
            "prefill_capacities": config.prefill_capacities,
            "compiled_decoder": compile_decoder,
            "rank": 0,
            "world_size": 1,
        }
        if scoring is not None:
            memory.update(scoring.memory_report())
        if speculation is not None:
            memory.update(
                mtp_weights_bytes=0 if mtp_weights is None else mtp_weights.allocated_bytes,
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active, max(config.speculative_widths), config.speculative_token_capacity,
                ),
                speculative_shapes=config.speculative_shapes,
                speculative_method="mtp",
                speculative_state_columns=8,
                draft_raw_ring_capacity=layout.draft_ring_capacity,
                speculative_fixed_width=config.speculative_fixed_width,
            )

        hashes = {"tokenizer": ("tokenizer.json", FRONTEND_SHA256["tokenizer.json"])}
        cache_regions = [
            history_region(
                buffers, f"cache.{layer}.{name}", getattr(value, name),
                contract_proto.PAGED_KEY_VALUE, tokens_per_record=4 if name == "compressed_k_cache" else 1,
            )
            for layer, value in (final_cache or cache).items()
            for name in ("main_k_cache", "main_v_cache", "compressed_k_cache")
        ]
        buffers["request_pending_token"] = requests.pending_token
        server_config = {
            "model_id": MODEL_ID,
            "identity": _identity(manifest, config=config),
            "max_sequence_tokens": config.context,
            "prefill_chunk_size": config.prefill_chunk_size,
            "pages": page_capacity,
            "state_rows": state_rows,
            "snapshots": snapshots,
            "page_tokens": 64,
            "frontend": prepare_frontend(manifest.snapshot, eos_token_ids=[248046, 248044], image_profile="qwen"),
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "model_contract": prepare_contract(
                signatures, buffers, state, image_slots=config.image_concurrency, page_tokens=64,
                draft_lag=1 if config.mtp else None, embedding_tables=(0,), regions=cache_regions,
            ),
            "assets": {
                name: {"path": str((manifest.snapshot / filename).resolve()), "sha256": digest}
                for name, (filename, digest) in hashes.items()
            },
        }
        server_config["assets"]["chat_template"] = annotated_template_asset(
            (manifest.snapshot / "chat_template.jinja").read_bytes(),
            Path(__file__).with_name("assets") / "chat_template.patch.json",
        )
        if speculation is not None:
            server_config.update(
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active, max(config.speculative_widths), config.speculative_token_capacity,
                ),
                speculative_fixed_width=config.speculative_fixed_width,
            )

        resources = (
            scoring, weights, table, session, state, requests, inputs, lookahead_inputs, rotary,
            cache, final_cache, admission, transfer, features, vision_inputs,
            functions, compiled_functions, decoders, owners, stream, graph_pool, speculation, mtp_weights,
        )
        report(f"prepared {len(graphs)} graphs with {page_capacity} preparation KV pages")
        export_zero_ranges = disposable_ranges(cache=final_cache)
        return PreparedModel(
            rebuild_weights=declare_weights(
                {"weights": weights, "mtp": mtp_weights},
                components={
                    "tree.model.language_model.embed_tokens": "embedding",
                    "tree.model.language_model.hyper_connection_mixer": "hyper-connection",
                    "tree.lm_head": "head",
                    "vision": "vision",
                    "mtp": "mtp",
                },
                layers=("layers", "tree.model.language_model.layers"),
            ),
            device=device.index,
            max_active=config.max_active,
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            export_zero_ranges=(
                *export_zero_ranges,
                *(() if scoring is None else scoring.zero_ranges()),
                *completion.zero_ranges(),
                *((t.data_ptr(), t.nbytes) for t in table.buffers().values()),
            ),
            export_events=table.events(),
            core_data=table,
            resources=resources,
            server_config=server_config,
            memory_report=memory,
            session=session,
            close_resources=(table, *((scoring,) if scoring is not None else ())),
        )
    except BaseException:
        torch.cuda.synchronize(device)
        for graph in graphs.values():
            graph.reset()
        session.close()
        table.close()
        raise
