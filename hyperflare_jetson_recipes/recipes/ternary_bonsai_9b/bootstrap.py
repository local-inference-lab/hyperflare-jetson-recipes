# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Ternary Bonsai 2 9B (PQ2_0 + Q2/Q4 GPTQ ViT + Q4_0 DFlash2 + K4V8) for Helios on Jetson SM87."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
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
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.image_specs import QWEN35_IMAGE_SPEC
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    RotaryBatchInputs,
    SingleTableBatchInputs,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

from .config import Bonsai9BConfig, IMAGE_TOKEN_ID, PAGE_TOKENS
from .contract import PATCH_CAPACITIES, prepare as prepare_contract
from .decoder import PreparedBonsai9BDecoder
from .dflash2 import PreparedDFlash2Context, PreparedDFlash2Prefill, PreparedDFlash2Round
from .pool import ContinuationPool, continuation_layout, page_bytes
from .tokenizer_export import materialize_bonsai9b_frontend_assets
from .vision import FEATURES, PATCHES, PreparedBonsai9BVision, PreparedVisionGeneration, VisionInputs
from .weights import Bonsai9BWeights


@dataclass(frozen=True)
class TernaryBonsai9BParameters(RecipeParameters):
    """Preparation parameters for Ternary Bonsai 2 9B on Jetson SM87."""


def _default_parameters() -> TernaryBonsai9BParameters:
    from .recipe import RECIPE
    return RECIPE.parameters


_SPARSE_SPECULATIVE_WIDTHS = (1, 2, 4, 6, 8, 12, 16)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: TernaryBonsai9BParameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None
    mmproj_path: Path | None = None
    dflash_path: Path | None = None

    @property
    def dflash(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def vision_enabled(self) -> bool:
        return self.image_concurrency > 0

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        base = super().speculative_widths
        max_w = base[-1]
        if max_w <= 4:
            return base
        return tuple(sorted({*(w for w in _SPARSE_SPECULATIVE_WIDTHS if w <= max_w), max_w}))

    @property
    def speculative_shapes(self):
        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.dflash else 1


@with_autotune_effort
@torch.no_grad()
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    dflash_enabled = config.dflash
    vision_enabled = config.vision_enabled
    patches = PATCH_CAPACITIES if vision_enabled else ()
    transient_ctx = nullcontext if core_storage is None else core_storage.transient
    # Seed cuBLAS/cuBLASLt workspaces on the dedicated warmup stream before any weight-load
    # calibration or empty_cache() runs, keeping all non-capture BLAS state above EXTERNAL_FLOOR.
    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    # Route loading/calibration temporaries through core_storage.transient(). Trunk and DFlash2
    # repacking stay on default stream 0 (strictly ordered with DeviceRegion.grow()'s stream-0 memset);
    # vision GPTQ cuBLAS/Cholesky calibration runs on warm above EXTERNAL_FLOOR.
    with phase(progress, "Load Ternary Bonsai 2 9B GGUF weights"), transient_ctx():
        weights = Bonsai9BWeights.load(
            snapshot,
            device,
            load_vision=vision_enabled,
            load_dflash=dflash_enabled,
            mmproj_path=config.mmproj_path,
            dflash_path=config.dflash_path,
            vision_stream=warm,
        )
        torch.cuda.synchronize(device)
    cfg: Bonsai9BConfig = weights.config
    if dflash_enabled and weights.dflash is None:
        raise ValueError("DFlash2 requested, but no DFlash2 GGUF was loaded")
    if vision_enabled and weights.vision is None:
        raise ValueError("Vision requested, but no mmproj GGUF was loaded")

    effective_context = min(config.context, cfg.context_length)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(cfg, dflash=dflash_enabled, rotary_offset=vision_enabled)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, dflash=dflash_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    if core_storage is not None:
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if remaining_va < 2 * total_memory:
            usable_va = max(0, remaining_va - (512 << 20))
            kv_va_budget = min(total_memory, (usable_va * 3) // 4)
            row_va_budget = min(total_memory, usable_va // 4)

    spec_shapes = config.speculative_shapes if dflash_enabled else ()
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate hybrid GDN + KV + vision state"):
        pool = ContinuationPool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            dflash=dflash_enabled,
            rotary_offset=vision_enabled,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
        inputs_cls = RotaryBatchInputs if vision_enabled else SingleTableBatchInputs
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
            # Move the 4 MiB feature arena into PersistentTensorArena (still in export_zero_ranges)
            # so zero > 1 MiB retained tensors sit in PyTorch's 20 MiB large-slab self.pool.
            old_arena = vision_state.arena
            new_arena = persistent_empty(old_arena.shape, old_arena.dtype, device)
            new_arena.zero_()
            vision_state.arena = new_arena
            del old_arena
            torch.cuda.empty_cache()
            if core_storage is not None:
                core_storage.seal_low_window()

        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        max_dequant_elems = 2048 * cfg.hidden
        ptq1_ws = PTQ1Workspace(
            device,
            max_tokens=max_tokens,
            max_k=max(cfg.hidden, cfg.ssm_inner_size, cfg.intermediate),
            max_dequant_elems=max_dequant_elems,
        )
        # Export a single prefill graph at prefill_chunk_size (prefill >= 256 disables split-KV).
        prefill_sizes = (config.prefill_chunk_size,)
        split_kv_tokens = max(slots, max_spec_tokens, *(c for c in prefill_sizes if c < 256))
        fi_float_bytes = (2 << 20) if split_kv_tokens <= 64 else (4 << 20)
        fi_int_bytes = 256 << 10
        fi_ws = FA2SM87Workspace(device, float_bytes=fi_float_bytes, int_bytes=fi_int_bytes)

        gdn_layers: tuple[int, ...] = ()
        spec_rng = None
        draft_generation = None
        draft_offset = None
        if dflash_enabled:
            gdn_layers = tuple(i for i, k in enumerate(cfg.layers) if k == "linear_attention")
            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            draft_generation = torch.zeros_like(requests.generation)
            draft_offset = torch.zeros_like(requests.generation)

    identity_payload = {
        "architecture": cfg.architecture,
        "name": cfg.name,
        "gguf": cfg.gguf_path.name,
        "size": cfg.gguf_path.stat().st_size,
        "mmproj": None if cfg.vision is None else (cfg.vision.mmproj_path.name, cfg.vision.mmproj_path.stat().st_size),
        "dflash": None if cfg.dflash is None else (cfg.dflash.dflash_path.name, cfg.dflash.dflash_path.stat().st_size),
        "vision_slots": config.image_concurrency,
        "vision_patches": PATCHES if vision_enabled else 0,
        "vision_features": FEATURES if vision_enabled else 0,
        "contract": "ternary_bonsai_9b.sm87.v7",
    }
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="ternary_bonsai_9b",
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
    graph_modes = (True,) if (dflash_enabled and config.mtp_only) else ((True, False) if dflash_enabled else (False,))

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
            suffix = "-no-mtp" if (dflash_enabled and not enabled) else ""
            target_taps = cfg.dflash.target_layers if (enabled and cfg.dflash is not None) else ()

            for capacity in prefill_sizes:
                decoder = PreparedBonsai9BDecoder(
                    weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
                    vision_state=vision_state,
                    capture_target_layers=target_taps,
                )
                batch = PreparedBatch(
                    inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool,
                    validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                )
                gen = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session,
                )
                if enabled:
                    ctx = PreparedDFlash2Context(weights, pool, tokens=capacity, ptq1_ws=ptq1_ws, device=device)
                    gen = PreparedDFlash2Prefill(gen, ctx, pool)
                add(
                    f"prefill{capacity}{suffix}",
                    gen,
                    "prefill",
                    1,
                    capacity,
                    (*forward_inputs, *prefill_vision_fields),
                    enabled=enabled,
                )

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedBonsai9BDecoder(
                        weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session,
                    )
                    decode_fields = tuple(f for f in decode_inputs if f not in ("token_ids", "query_lengths"))
                    add(f"decode{capacity}", gen, "decode", capacity, 1, decode_fields, enabled=False)

            for capacity in reversed(batch_sizes):
                decoder = PreparedBonsai9BDecoder(
                    weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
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
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

        if vision_enabled:
            assert cfg.vision is not None and weights.vision is not None
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            for capacity in reversed(patches):
                encoder = PreparedBonsai9BVision(
                    cfg.vision, weights.vision, capacity=capacity, ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
                )
                vision_owners.append(encoder)
                vgen = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(f"vision{capacity}", vgen, "vision", 1, capacity, vision_fields, enabled=None)

        if dflash_enabled:
            spec_inputs = tuple(f for f in decode_inputs if f != "token_ids")
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                op = PreparedDFlash2Round(
                    weights, pool, requests, inputs, completion, frame, sequence,
                    batch=b, width=w, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws,
                    gdn_layers=gdn_layers, rng=spec_rng,
                    draft_generation=draft_generation, draft_offset=draft_offset,
                    device=device, session=session,
                )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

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

    assets_dir = cfg.gguf_path.parent / ".bonsai9b-frontend-assets"
    _, assets = materialize_bonsai9b_frontend_assets(cfg, assets_dir, vision=vision_enabled)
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
            signatures, buffers, pool, vocabulary=cfg.vocabulary, image_slots=config.image_concurrency,
        ),
    )

    if dflash_enabled:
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
        *[t for enc in vision_owners for t in enc.scratch_tensors()],
        *(() if vision_state is None else (vision_state.arena,)),
    ]

    rebuild_components = ["token_embd", "output_norm", "output_head", "hadamard_signs"]
    if vision_enabled:
        rebuild_components.append("vision")
    if dflash_enabled:
        rebuild_components.append("dflash")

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
            ptq1_ws, fi_ws, spec_rng, draft_generation, draft_offset,
            vision_inputs, vision_prefill, vision_state, tuple(vision_owners),
            forwards, compiled_inprocess, compiled, stream, graph_pool, session,
        ),
    )
