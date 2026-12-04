# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Gemma 4 E2B/E4B QAT graphs with Breeze, SSD-staged PLE, and Assistant MTP."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.readiness import ReadinessTimings
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import device_memory_info, release_page_cache
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.progress import phase

from hyperflare_jetson_recipes.components.breeze_ops import BreezeVocabularyProjection
from hyperflare_jetson_recipes.components.prompt_logprobs import (
    BLOCK_ROWS as PROMPT_SCORING_BLOCK_ROWS,
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
)
from hyperflare_jetson_recipes.components.runtime_helpers import (
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    SingleTableBatchInputs,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession, breeze_cache, require_breeze
from .config import PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, softcap_logits
from .frontend import chat_template_asset
from .ple import Gemma4PLETable, LookaheadInputs
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import Gemma4Parameters, RECIPE
from .speculative import PreparedRound
from .weights import ModelWeights


class _ResumeProjector:
    """Lightweight head-only projector consumed by ``PreparedResume``."""

    def __init__(
        self,
        weights: ModelWeights,
        rows: int,
        *,
        session: BreezeSession,
        name: str,
        examples: dict,
        max_rows: int | None = None,
    ) -> None:
        self.config = weights.config
        self._softcap = weights.config.final_logit_softcapping
        device = weights.embedding.device
        hidden = declaration_tensor(examples, "resume.hidden", (rows, weights.config.hidden), torch.bfloat16, device)
        logits = declaration_tensor(examples, "resume.logits", (rows, weights.config.vocabulary), torch.bfloat16, device)
        self.head = BreezeVocabularyProjection(
            hidden, weights.head, logits, session=session, name=name, max_rows=max_rows,
        )
        self.head.functional(session=session)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return softcap_logits(self.head(hidden), self._softcap)


def _default_parameters() -> Gemma4Parameters:
    return RECIPE.parameters


def _collect_eos_token_ids(snapshot: Path, text_config: dict) -> list[int]:
    raw_eos: list[int] = []
    gen_path = snapshot / "generation_config.json"
    if gen_path.is_file():
        gen_eos = json.loads(gen_path.read_text()).get("eos_token_id")
        if gen_eos is not None:
            raw_eos.extend(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    text_eos = text_config.get("eos_token_id")
    if text_eos is not None:
        raw_eos.extend(text_eos if isinstance(text_eos, list) else [text_eos])
    tokenizer_cfg = json.loads((snapshot / "tokenizer_config.json").read_text())
    eos_text = tokenizer_cfg["eos_token"]
    if isinstance(eos_text, dict):
        eos_text = eos_text["content"]
    from tokenizers import Tokenizer

    tokenizer_eos = Tokenizer.from_file(str(snapshot / "tokenizer.json")).token_to_id(eos_text)
    if tokenizer_eos is not None:
        raw_eos.append(tokenizer_eos)
    return list(dict.fromkeys(int(v) for v in raw_eos))


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Gemma4Parameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None
    draft_checkpoint: Path | str | None = None

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        return (
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if self.draft_checkpoint is not None
            else ()
        )

    @property
    def completion_token_capacity(self) -> int:
        if self.draft_checkpoint is None:
            return 1
        return max(max(self.speculative_widths, default=1), 1)

    @property
    def preparation_pages(self) -> int:
        slots = request_capacity(self.max_active)
        return max(self.minimum_pages, (self.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots)

    @property
    def preparation_state_rows(self) -> int:
        return 1 + 2 * request_capacity(self.max_active)

    def __post_init__(self):
        if not isinstance(self.parameters, Gemma4Parameters):
            raise TypeError("Gemma 4 PreparationConfig requires Gemma4Parameters")
        if max(self.speculative_widths, default=1) > 8:
            raise ValueError("Gemma 4 speculative width cannot exceed 8 (max_draft_tokens=7)")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("Gemma 4 speculative_fixed_width must be in speculative_widths")
        if self.mtp_only and (
            self.draft_checkpoint is None
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("Gemma 4 mtp_only requires a draft checkpoint and speculative width > 1")
        if self.device < 0:
            raise ValueError("Gemma 4 preparation requires a nonnegative CUDA device")
        if self.minimum_pages <= 0:
            raise ValueError("Gemma 4 preparation requires a positive minimum page count")


def prepare(
    snapshot,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    require_breeze()
    config = config or PreparationConfig()
    with breeze_cache(config.kernel_cache):
        return _prepare(snapshot, config, progress=progress, core_storage=core_storage)


def _prepare(
    snapshot,
    config: PreparationConfig,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)
    snapshot_path = Path(snapshot).resolve()
    drafting = config.draft_checkpoint is not None

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot_path)

    transient = contextlib.ExitStack()
    session: BreezeSession | None = None
    table: Gemma4PLETable | None = None
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    try:
        if core_storage is not None:
            transient.enter_context(core_storage.transient())

        slots = request_capacity(config.max_active)
        spec_shapes = config.speculative_shapes if drafting else ()
        max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
        ple_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)

        weights = ModelWeights.load(
            manifest,
            device,
            progress=progress,
            max_rows=ple_tokens,
            draft_checkpoint=config.draft_checkpoint if drafting else None,
        )
        cfg = weights.config
        if torch.cuda.get_device_properties(device).is_integrated:
            release_page_cache(manifest.shard_paths)

        effective_context = (min(config.context, int(cfg.text["max_position_embeddings"])) // PAGE_TOKENS) * PAGE_TOKENS
        if effective_context < PAGE_TOKENS:
            raise ValueError(f"Gemma 4 context {effective_context} is smaller than one {PAGE_TOKENS}-token page")
        if config.prefill_chunk_size > effective_context:
            raise ValueError(
                f"prefill_chunk_size {config.prefill_chunk_size} exceeds Gemma 4 context {effective_context}"
            )

        host_storage = {} if core_storage is None else {"host_allocator": core_storage.host_allocate}
        table = (
            Gemma4PLETable.load(
                manifest,
                cfg,
                device,
                tokens=ple_tokens,
                progress=progress,
                **host_storage,
            )
            if cfg.ple_dim > 0
            else None
        )

        identity = hashlib.sha256(
            json.dumps(
                {
                    "architecture": cfg.architecture,
                    "config": cfg.text,
                    "draft": (
                        {
                            "text": cfg.draft.text,
                            "use_ordered_embeddings": cfg.draft.use_ordered_embeddings,
                            "num_centroids": cfg.draft.num_centroids,
                            "centroid_intermediate_top_k": cfg.draft.centroid_intermediate_top_k,
                        }
                        if drafting and cfg.draft is not None
                        else None
                    ),
                    "quantization": cfg.quantization,
                    "headers": [s.header_sha256 for s in manifest.shards],
                    "contract": "gemma4.jetson.breeze.v2",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        session = BreezeSession(
            device,
            checkpoint=identity,
            workload_schema="gemma4_jetson_breeze",
            autotune_effort=config.autotune_effort,
            compile_workers=config.compile_workers,
            headroom_bytes=config.headroom_bytes,
            lock_gpu_clocks=config.lock_gpu_clocks,
            default_max_rows=ple_tokens,
            benchmark_storage=core_storage,
        )
        session.__enter__()

        with phase(progress, "Allocate model state"):
            layout = continuation_layout(cfg)
            snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
            state_rows = snapshots + slots
            bytes_per_page = page_bytes(cfg)
            total_device = device_memory_info(device)[1]
            prep_pages = config.preparation_pages

            kv_va_budget = total_device
            row_va_budget = total_device
            if core_storage is not None:
                remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
                if remaining_va < 2 * total_device:
                    plane_slack = (2 * cfg.first_kv_shared_layer + 2) * (2 << 20)
                    usable_va = max(0, remaining_va - (256 << 20) - plane_slack)
                    row_va_budget = min(total_device, usable_va // 4)
                    snapshots = min(snapshots, max(1, (row_va_budget // layout.row_bytes) - slots - 1))
                    state_rows = snapshots + slots
                    reserved_rows_va = (state_rows + 1) * layout.row_bytes
                    kv_va_budget = min(total_device, max(0, usable_va - reserved_rows_va))

            planned_pages = max(prep_pages, kv_va_budget // bytes_per_page)
            maximum_rows = max(state_rows + 1, row_va_budget // layout.row_bytes)
            backed_slots = (
                min(state_rows + 1, config.preparation_state_rows) if core_storage is not None else None
            )
            pool = ContinuationPool.for_model(
                cfg,
                state_rows + 1,
                prep_pages,
                device,
                storage=core_storage,
                maximum_pages=planned_pages,
                maximum_rows=maximum_rows,
                backed_slots=backed_slots,
            )
            blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
            requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
            inputs = SingleTableBatchInputs.allocate(ple_tokens, blocks, device, capacity=slots)
            commands = StateCommands.allocate(device, capacity=slots)
            admission = AdmissionBuffers.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            completion = CompletionOutputs.allocate(
                (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
                device=device,
            )
            lookahead_inputs = None
            if table is not None:
                table.sequence = sequence
                table.timings = ReadinessTimings.allocate(frame, 1)
                if table.prefetch_mailbox is not None:
                    lookahead_inputs = LookaheadInputs.allocate(config.prefill_chunk_size, slots, device)

            spec_rng = SpeculativeRngState.allocate(device, capacity=slots) if drafting else None
            draft_offset = torch.zeros(slots, dtype=torch.int64, device=device) if drafting else None
            draft_generation = torch.zeros(slots, dtype=torch.int64, device=device) if drafting else None

            buffers: dict[str, torch.Tensor] = {
                **inputs.buffers(),
                **commands.buffers(),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                **(table.buffers() if table is not None else {}),
                **(lookahead_inputs.buffers() if lookahead_inputs is not None else {}),
                "state_pool": pool.backing,
                "memory_capacity": pool.memory_capacity,
                "request_pending_token": requests.pending_token,
                "sampling_grammar_mask": requests.grammar_mask,
                "frame_index": frame,
                "submission_sequence": sequence,
                **completion.buffers(),
            }

        scoring = PromptScoring.allocate(config, device, buffers, frame=frame)
        prefill_sizes = prefill_capacities(config.prefill_chunk_size)
        batch_sizes = batch_capacities(config.max_active)
        draft_max_rows = max((b for b, w in spec_shapes if w > 1), default=max(batch_sizes, default=1))
        scoring_max_rows = min(PROMPT_SCORING_BLOCK_ROWS, config.prefill_chunk_size) if scoring is not None else 0
        head_max_rows = max(max(batch_sizes, default=1), max_spec_tokens, scoring_max_rows)
        modes = serving_modes(drafting, config.mtp_only)
        # Gemma 4's Assistant draft model does not touch prefill, resume, or state maintenance,
        # so one shared set of graphs (speculation_enabled=None when dual-mode) serves both MTP and --no-mtp.
        shared_spec: bool | None = None if len(modes) > 1 else modes[0]
        total_graphs = (
            prefill_graph_count(prefill_sizes, scoring)
            + 4 * len(batch_sizes)
            + (len(batch_sizes) if False in modes else 0)
            + len(spec_shapes)
        )

        forwards, signatures = {}, {}
        examples: dict = {}
        inv_freqs = (
            persistent_copy(cfg.rotary_inverse("sliding_attention", device)),
            persistent_copy(cfg.rotary_inverse("full_attention", device)),
        )
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        decode_inputs = tuple(f for f in forward_inputs if f not in ("token_ids", "query_lengths"))
        speculative_inputs = tuple(f for f in forward_inputs if f != "token_ids")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        resume_inputs = (*row_inputs, "sampling_grammar_mask")
        state_fields = tuple(f for f in commands.buffers() if f != "state_errors")
        admission_fields = tuple(admission.__dataclass_fields__)

        with phase(progress, "Construct graph catalog", total=total_graphs) as stage:
            def add(name, forward, kind, rows, tokens_count, fields, *, enabled: bool | None):
                if kind == "scored_prefill":
                    forward = PreparedScoredPrefill(forward, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                forwards[name] = forward
                signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
                stage.update(advance=1)

            target_weights = replace(weights, draft=None)
            for kind, mode, sizes in prefill_modes(
                prefill_sizes, reversed(batch_sizes) if False in modes else (), scoring
            ):
                enabled = shared_spec if mode == "prefill" else False
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}"
                    decoder = PreparedDecoder(
                        target_weights,
                        capacity,
                        rows,
                        pool,
                        table,
                        mode=mode,
                        session=session,
                        name=name,
                        examples=examples,
                        inv_freqs=inv_freqs,
                        scoring=scoring if kind == "scored_prefill" else None,
                        lookahead_inputs=lookahead_inputs if kind == "prefill" else None,
                        head_max_rows=head_max_rows,
                    )
                    decoder.functional(session=session)
                    batch = PreparedBatch(inputs, requests, rows=rows, tokens=capacity, mode=mode, pool=pool)
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence,
                        vocabulary=cfg.vocabulary, device=device, session=session,
                    )
                    fields = forward_inputs if mode == "prefill" else decode_inputs
                    if kind == "prefill" and lookahead_inputs is not None:
                        fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                    add(name, gen, kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

            for capacity in reversed(batch_sizes):
                resume_head = _ResumeProjector(
                    target_weights,
                    capacity,
                    session=session,
                    name=f"resume{capacity}.head",
                    examples=examples,
                    max_rows=head_max_rows,
                )
                resume = PreparedResume(
                    resume_head, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, vocabulary=cfg.vocabulary, device=device, session=session,
                )
                add(f"resume{capacity}", resume, "resume", capacity, 1, resume_inputs, enabled=shared_spec)

                for mode in ("init", "restore", "snapshot"):
                    maintenance = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=False,
                    )
                    fields = state_fields + (
                        (*row_inputs, "page_tables")
                        if mode == "snapshot"
                        else ("request_state_rows", *admission_fields, "page_tables")
                    )
                    add(f"{mode}{capacity}", maintenance, mode, capacity, 1, fields, enabled=shared_spec)

            if drafting:
                for batch, width in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                    name = f"speculative{batch}x{width}"
                    round_op = PreparedRound(
                        weights=weights,
                        pool=pool,
                        table=table,
                        inputs=inputs,
                        requests=requests,
                        completion=completion,
                        frame=frame,
                        sequence=sequence,
                        rng=spec_rng,
                        draft_offset=draft_offset,
                        draft_generation=draft_generation,
                        batch=batch,
                        width=width,
                        session=session,
                        name=name,
                        examples=examples,
                        inv_freqs=inv_freqs,
                        head_max_rows=head_max_rows,
                        draft_max_rows=draft_max_rows,
                    )
                    add(name, round_op, "speculative", batch, width, speculative_inputs, enabled=True)

        with phase(progress, "Prepare and tune kernels") as stage, transient:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        examples.clear()

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        captured, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            compile_decoder=config.compile_decoder,
            materialize=pool.clear_for_preparation,
            progress=progress,
            label="Prepare serving graphs",
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            warmup_storage=core_storage,
        )
        pool.clear_for_preparation()
        graphs.update(captured)
        session.freeze()

        free, total = device_memory_info(device)
        ws_bytes = 0 if session.workspace is None else session.workspace.nbytes
        memory = {
            "weights_bytes": weights.allocated_bytes,
            "state_bytes": pool.backing.nbytes,
            "state_rows": state_rows,
            "pages": prep_pages,
            "page_bytes": bytes_per_page,
            "kv_bytes": prep_pages * bytes_per_page,
            "cached_token_capacity": prep_pages * PAGE_TOKENS,
            "headroom_bytes": config.headroom_bytes,
            "page_tokens": PAGE_TOKENS,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": ws_bytes,
            "graphs": len(graphs),
            "tuning": tuning,
            "prefill_chunk_size": config.prefill_chunk_size,
            "compiled_decoder": config.compile_decoder,
            "rank": 0,
            "world_size": 1,
        }
        if scoring is not None:
            memory.update(scoring.memory_report())
        if drafting:
            memory.update(
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active, max(config.speculative_widths), config.speculative_token_capacity
                ),
                speculative_shapes=spec_shapes,
                speculative_method="mtp",
                speculative_fixed_width=config.speculative_fixed_width,
            )

        tokenizer_path = (snapshot_path / "tokenizer.json").resolve()
        tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        eos_ids = _collect_eos_token_ids(snapshot_path, cfg.text)
        embedding_tables = (0,) if table is not None else ()
        server_config = {
            "model_id": snapshot_path.name,
            "identity": identity,
            "max_sequence_tokens": effective_context,
            "prefill_chunk_size": config.prefill_chunk_size,
            "pages": prep_pages,
            "state_rows": state_rows,
            "snapshots": snapshots,
            "page_tokens": PAGE_TOKENS,
            "frontend": prepare_frontend(snapshot_path, eos_token_ids=eos_ids),
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "model_contract": prepare_contract(
                signatures,
                buffers,
                pool,
                vocabulary=cfg.vocabulary,
                embedding_tables=embedding_tables,
                mtp=drafting,
            ),
            "assets": {
                "tokenizer": {"path": str(tokenizer_path), "sha256": tokenizer_sha},
                "chat_template": chat_template_asset(snapshot_path, cfg.hidden, cache_dir=config.hub_cache),
            },
        }
        if drafting:
            server_config.update(
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active, max(config.speculative_widths), config.speculative_token_capacity
                ),
                speculative_fixed_width=config.speculative_fixed_width,
            )

        head_aliases = (("weights.head", "weights.embedding"),) if weights.head_aliased else ()
        rebuild_weights = declare_weights(
            {"weights": weights},
            components={
                "embedding": "embedding",
                "norm": "final-norm",
                "head": "head",
                "ple": "ple",
                "draft": "draft",
            },
            layers=("layers",),
            aliases=head_aliases,
        )

        export_zero_ranges = (
            *(() if scoring is None else scoring.zero_ranges()),
            *completion.zero_ranges(),
            *(() if table is None else storage_ranges(table.buffers())),
        )
        resources = (
            scoring, weights, table, session, pool, requests, inputs, lookahead_inputs,
            commands, admission, frame, sequence, completion, forwards, compiled, stream, graph_pool,
            inv_freqs, spec_rng, draft_offset, draft_generation,
        )
        close_resources = tuple(r for r in (table, scoring) if r is not None)
        return PreparedModel(
            rebuild_weights=rebuild_weights,
            device=device.index,
            max_active=config.max_active,
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            export_zero_ranges=export_zero_ranges,
            export_events={} if table is None else table.events(),
            core_data=table,
            resources=resources,
            server_config=server_config,
            memory_report=memory,
            session=session,
            close_resources=close_resources,
        )
    except BaseException:
        transient.close()
        torch.cuda.synchronize(device)
        for graph in graphs.values():
            graph.reset()
        if session is not None:
            session.close()
        if table is not None:
            table.close()
        raise
