# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Ternary Bonsai 2.5 27B PTQ1_0 GGUF for Helios on Jetson SM87."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream, capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_jetson_recipes.components.image_specs import QWEN35_IMAGE_SPEC
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.gated_delta_sm87 import GDNSpecRecords
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    BatchInputs,
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    RotaryMTPBatchInputs,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

from .config import BonsaiConfig, IMAGE_TOKEN_ID, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, PreparedBonsaiDecoder
from .mtp import PreparedBonsaiMTP, PreparedSpeculativePrefill, PreparedSpeculativeRound
from .pool import ContinuationPool, continuation_layout, page_bytes
from .tokenizer_export import materialize_bonsai_frontend_assets
from .vision import FEATURES, PATCHES, PATCH_CAPACITIES, PreparedBonsaiVision, PreparedVisionGeneration, VisionInputs
from .weights import BonsaiWeights


@dataclass(frozen=True)
class TernaryBonsaiParameters(RecipeParameters):
    """Preparation parameters for Ternary Bonsai 2.5 27B on Jetson SM87."""


def _default_parameters() -> TernaryBonsaiParameters:
    from .recipe import RECIPE
    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: TernaryBonsaiParameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None
    mmproj_path: Path | None = None

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def vision_enabled(self) -> bool:
        return self.image_concurrency > 0

    @property
    def speculative_shapes(self):
        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.mtp else 1


@with_autotune_effort
@torch.no_grad()
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    mtp_enabled = config.mtp
    vision_enabled = config.vision_enabled
    patches = PATCH_CAPACITIES if vision_enabled else ()
    transient_ctx = nullcontext if core_storage is None else core_storage.transient
    # Seed cuBLAS/cuBLASLt workspaces on the dedicated warmup stream before any weight-load
    # calibration or empty_cache() runs, keeping all non-capture BLAS state above EXTERNAL_FLOOR.
    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    # Route loading/calibration temporaries (MTP Q4 repacking + ViT GPTQ Hessians) through
    # core_storage.transient() on the warmup stream so only persistent_* weights land in the fixed arena.
    with phase(progress, "Load Ternary Bonsai GGUF weights"), transient_ctx(), torch.cuda.stream(warm):
        weights = BonsaiWeights.load(
            snapshot,
            device,
            load_mtp=mtp_enabled,
            load_vision=vision_enabled,
            mmproj_path=config.mmproj_path,
        )
        warm.synchronize()
    cfg: BonsaiConfig = weights.config
    if mtp_enabled and weights.mtp is None:
        raise ValueError("MTP requested, but GGUF checkpoint contains no blk.64 MTP weights")
    if vision_enabled and weights.vision is None:
        raise ValueError("Vision requested, but no mmproj GGUF was loaded")

    effective_context = min(config.context, cfg.context_length)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(cfg, mtp=mtp_enabled, rotary_offset=vision_enabled)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    # Reserve only the minimum KV page count for preparation; Helios grows to fill free VRAM at runtime.
    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, mtp=mtp_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    if core_storage is not None:
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if remaining_va < 2 * total_memory:
            usable_va = max(0, remaining_va - (256 << 20))
            kv_va_budget = min(total_memory, (usable_va * 3) // 4)
            row_va_budget = min(total_memory, usable_va // 4)

    spec_shapes = config.speculative_shapes if mtp_enabled else ()
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate hybrid GDN + KV + vision state"):
        pool = ContinuationPool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            mtp=mtp_enabled,
            rotary_offset=vision_enabled,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
        inputs_cls = RotaryMTPBatchInputs if vision_enabled else BatchInputs
        inputs = inputs_cls.allocate(
            max(config.prefill_chunk_size, slots, max_spec_tokens), blocks, device, capacity=slots,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)

        vision_inputs = vision_prefill = vision_state = None
        if vision_enabled:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=FEATURES,
                hidden=cfg.hidden,
                image_slots=config.image_concurrency,
            )
            # Move the 5 MiB feature arena into PersistentTensorArena (still in export_zero_ranges)
            # so zero > 1 MiB retained tensors sit in PyTorch's 20 MiB large-slab self.pool.
            old_arena = vision_state.arena
            new_arena = persistent_empty(old_arena.shape, old_arena.dtype, device)
            new_arena.zero_()
            vision_state.arena = new_arena
            del old_arena
            torch.cuda.empty_cache()
            if core_storage is not None:
                core_storage.seal_low_window()

        # Chunked prefill dequantization limit (20 MiB BF16 chunk — keeps 64-layer FX graph small for Inductor
        # while fitting prefill256 and vision2048 inside one shared graph pool under largest-first capture).
        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        max_dequant_elems = 2048 * cfg.hidden
        ptq1_ws = PTQ1Workspace(
            device,
            max_tokens=max_tokens,
            max_k=max(2 * cfg.hidden, cfg.ssm_inner_size, cfg.intermediate),
            max_dequant_elems=max_dequant_elems,
        )
        # Prefill >= 128 and ragged vision FA2 disable split-KV (0 B float workspace); size float_buf by split-KV graphs only.
        # Export a single prefill graph at prefill_chunk_size to save ~150 MiB of CUDA graph driver RAM on 8 GB Jetson Nano.
        prefill_sizes = (config.prefill_chunk_size,)
        split_kv_tokens = max(slots, max_spec_tokens, *(c for c in prefill_sizes if c < 128))
        fi_float_bytes = (2 << 20) if split_kv_tokens <= 64 else (4 << 20)
        fi_ws = FA2SM87Workspace(device, float_bytes=fi_float_bytes, int_bytes=256 << 10)
        decoder_scratch = DecoderScratch(cfg, max_tokens, device)

        gdn_layers: tuple[int, ...] = ()
        spec_rng = None
        draft_generation = None
        draft_offset = None
        if mtp_enabled:
            gdn_layers = tuple(i for i, k in enumerate(cfg.layers) if k == "linear_attention")
            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            draft_generation = torch.zeros_like(requests.generation)
            draft_offset = torch.zeros_like(requests.generation)

    identity = hashlib.sha256(
        json.dumps(
            {
                "architecture": cfg.architecture,
                "name": cfg.name,
                "gguf": cfg.gguf_path.name,
                "size": cfg.gguf_path.stat().st_size,
                "mmproj": None if cfg.vision is None else (cfg.vision.mmproj_path.name, cfg.vision.mmproj_path.stat().st_size),
                "vision_slots": config.image_concurrency,
                "vision_patches": PATCHES if vision_enabled else 0,
                "vision_features": FEATURES if vision_enabled else 0,
                "contract": "ternary_bonsai.sm87.v6",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="ternary_bonsai",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
        **({} if not vision_enabled else {**vision_inputs.buffers(), **vision_prefill.buffers()}),
    )

    prefill_sizes = (config.prefill_chunk_size,)
    batch_sizes = batch_capacities(config.max_active)
    forwards, signatures = {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    decode_inputs = tuple(f for f in forward_inputs if f != "prefill_positions")
    prefill_vision_fields = tuple(vision_prefill.buffers()) if vision_enabled else ()
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    graph_modes = (True,) if (mtp_enabled and config.mtp_only) else ((True, False) if mtp_enabled else (False,))

    total_graphs = (
        len(graph_modes) * (len(prefill_sizes) + len(batch_sizes) * 4)
        + (len(batch_sizes) if False in graph_modes else 0)
        + len(spec_shapes)
        + len(patches)
    )
    vision_owners = []
    with phase(progress, "Construct graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        for enabled in graph_modes:
            suffix = "-no-mtp" if (mtp_enabled and not enabled) else ""
            mode_prefill_inputs = tuple(
                f for f in (*forward_inputs, *prefill_vision_fields) if enabled or f != "draft_page_tables"
            )
            mode_decode_inputs = tuple(f for f in decode_inputs if enabled or f != "draft_page_tables")

            for capacity in prefill_sizes:
                decoder = PreparedBonsaiDecoder(
                    weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                    vision_state=vision_state,
                )
                batch = PreparedBatch(
                    inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool,
                    validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                )
                gen = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session,
                )
                if enabled:
                    absorb = PreparedBonsaiMTP(
                        weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, cache_only=True, scratch=decoder_scratch,
                    )
                    gen = PreparedSpeculativePrefill(gen, absorb, inputs, requests, pool, vision_state=vision_state)
                add(f"prefill{capacity}{suffix}", gen, "prefill", 1, capacity, mode_prefill_inputs, enabled=enabled)

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedBonsaiDecoder(
                        weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session,
                    )
                    decode_fields = tuple(f for f in mode_decode_inputs if f not in ("token_ids", "query_lengths"))
                    add(f"decode{capacity}", gen, "decode", capacity, 1, decode_fields, enabled=False)

            for capacity in reversed(batch_sizes):
                decoder = PreparedBonsaiDecoder(
                    weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                )
                resume = PreparedResume(
                    decoder, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, vocabulary=cfg.vocabulary, device=device, session=session,
                )
                add(f"resume{capacity}{suffix}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    maint = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=enabled,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    draft_field = ("draft_page_tables",) if enabled else ()
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *draft_field, *commands.buffers()), enabled=enabled)

        if vision_enabled:
            assert cfg.vision is not None and weights.vision is not None
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            for capacity in reversed(patches):
                encoder = PreparedBonsaiVision(
                    cfg.vision, weights.vision, capacity=capacity, ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
                )
                vision_owners.append(encoder)
                vgen = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(f"vision{capacity}", vgen, "vision", 1, capacity, vision_fields, enabled=None)

        if mtp_enabled:
            spec_inputs = tuple(f for f in decode_inputs if f != "token_ids")
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                op = PreparedSpeculativeRound(
                    weights, pool, requests, inputs, completion, frame, sequence,
                    batch=b, width=w, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws,
                    gdn_layers=gdn_layers, rng=spec_rng,
                    draft_generation=draft_generation, draft_offset=draft_offset,
                    device=device, session=session, decoder_scratch=decoder_scratch,
                )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    # Compile compute forwards via ignition's compile_forward (make_fx + flare::storage_call +
    # standalone_compile) so Inductor plans all in-forward temporaries into one shared graph pool
    # without cloning sparse CoreStorage backing views, and without requiring PyTorch 2.10's aot_compile.
    compiled_inprocess = {}
    capture_targets = dict(forwards)
    peak_bytes = {}
    if config.compile_decoder:
        from ignition.preparation.compilation import compile_forward

        compile_kinds = ("prefill", "decode", "resume", "speculative", "vision")
        to_compile = [name for name, sig in signatures.items() if sig.kind in compile_kinds]
        with phase(progress, "Compile forwards with Inductor", total=len(to_compile)) as stage:
            with transient_ctx(), torch.cuda.stream(warm):
                for name in to_compile:
                    pool.clear_for_preparation()
                    cf = compile_forward(forwards[name])
                    warm.synchronize()
                    # Measure the compiled forward's actual transient pool peak so capture
                    # runs largest-pool-first and avoids splitting CUDACachingAllocator blocks.
                    pool.clear_for_preparation()
                    torch.cuda.reset_peak_memory_stats(device)
                    base_alloc = torch.cuda.memory_allocated(device)
                    cf()
                    warm.synchronize()
                    peak_bytes[name] = max(0, torch.cuda.max_memory_allocated(device) - base_alloc)
                    compiled_inprocess[name] = cf
                    capture_targets[name] = cf
                    stage.update(advance=1)
        torch.cuda.empty_cache()
        release_unused()

    capture_order = tuple(
        sorted(
            capture_targets,
            key=lambda n: (
                peak_bytes.get(n, 0),
                signatures[n].batch_capacity * signatures[n].token_capacity,
                signatures[n].kind == "prefill",
            ),
            reverse=True,
        )
    )

    graphs, compiled = capture_forwards(
        capture_targets,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        capture_names=capture_order,
        compile_kinds=(),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    # Synthesize HuggingFace tokenizer.json / tokenizer_config.json / chat_template.jinja (+ Qwen3.5 vision configs) from GGUF.
    assets_dir = cfg.gguf_path.parent / ".bonsai-frontend-assets"
    _, assets = materialize_bonsai_frontend_assets(cfg, assets_dir, vision=vision_enabled)
    eos_ids = [cfg.eos_token_id]
    if cfg.bos_token_id != cfg.eos_token_id:
        eos_ids.append(cfg.bos_token_id)

    frontend_cfg = prepare_frontend(
        assets_dir,
        eos_token_ids=eos_ids,
        image_spec=QWEN35_IMAGE_SPEC if vision_enabled else None,
    )
    if vision_enabled:
        # Cap auto-resize area to the prepared patch ceiling (2048 * 16^2 = 524,288 pixels)
        # so Helios automatically downscales larger photos instead of rejecting them.
        frontend_cfg["image"]["qwen"]["max_pixels"] = PATCHES * 256

    server_config = dict(
        identity=identity,
        model_id=cfg.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend_cfg,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=cfg.vocabulary,
            draft_lag=1 if mtp_enabled else None,
            image_slots=config.image_concurrency,
        ),
    )

    if mtp_enabled:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

    scratch_zero_tensors = [
        *ptq1_ws.scratch_tensors(),
        *fi_ws.scratch_tensors(),
        *decoder_scratch.scratch_tensors(),
        *[t for enc in vision_owners for t in enc.scratch_tensors()],
        *(() if vision_state is None else (vision_state.arena,)),
    ]

    rebuild_components = ["token_embd", "output_norm", "output_head", "hadamard_signs"]
    if mtp_enabled:
        rebuild_components.append("mtp")
    if vision_enabled:
        rebuild_components.append("vision")

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=tuple(rebuild_components),
            layers=("layers",),
        ),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=(),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            ptq1_ws, fi_ws, decoder_scratch, spec_rng, draft_generation, draft_offset,
            vision_inputs, vision_prefill, vision_state, tuple(vision_owners),
            forwards, compiled_inprocess, compiled, stream, graph_pool, session,
        ),
    )
