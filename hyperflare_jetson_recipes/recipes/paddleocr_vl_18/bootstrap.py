# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export PaddleOCR-VL-1.8 (Q4_0 NaViT + ERNIE-4.5-0.3B) for Helios on Jetson SM87."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import struct

import torch

from ignition.components.capacity import batch_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream, capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    CO_RESIDENT_PATCH_CAPACITIES,
    DEFAULT_PATCH_CAPACITIES,
    IMAGE_TOKEN_ID,
    KvDtype,
    PAGE_TOKENS,
    PaddleOCRVLConfig,
    QuantMode,
)
from .contract import prepare as prepare_contract
from .decoder import PreparedPaddleOCRDecoder
from .frontend import prepare as prepare_frontend_settings, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import PaddleOCRVLParameters
from .vision import MAX_IMAGES, PreparedPaddleOCRVision, PreparedVisionGeneration, VisionInputs
from .weights import PREPACKED_Q4_FILENAME, load_weights


def _default_parameters() -> PaddleOCRVLParameters:
    from .recipe import RECIPE

    return RECIPE.parameters


def _compute_vmm_va_budgets(core_storage, total_memory: int) -> tuple[int, int]:
    """Compute bounded KV-page and state-row virtual address budgets under CoreStorage."""
    if core_storage is None:
        return total_memory, total_memory
    remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
    if remaining_va >= 2 * total_memory:
        return total_memory, total_memory
    usable_va = max(0, remaining_va - (256 << 20))
    return min(total_memory, (usable_va * 3) // 4), min(total_memory, usable_va // 4)


def _safetensors_header_sha256(path: Path) -> str:
    """Hash the 8-byte length prefix and JSON tensor-table header of a `.safetensors` shard."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > (64 << 20):
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header = handle.read(header_len)
        if len(header) != header_len:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    digest = hashlib.sha256()
    digest.update(prefix)
    digest.update(header)
    return digest.hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: PaddleOCRVLParameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 16
    quant_mode: QuantMode = "q4_0"
    kv_dtype: KvDtype = "fp8"
    prepacked_path: Path | None = None

    @property
    def vision_enabled(self) -> bool:
        return self.image_concurrency > 0

    @property
    def patch_capacities(self) -> tuple[int, ...]:
        if not self.vision_enabled:
            return ()
        return CO_RESIDENT_PATCH_CAPACITIES if self.parameters.co_resident else DEFAULT_PATCH_CAPACITIES

    @property
    def max_vision_pixels(self) -> int:
        return (max(self.patch_capacities) // 4) * 28 * 28 if self.vision_enabled else 0


def _checkpoint_identity_payload(snapshot: Path, config: PreparationConfig) -> dict[str, object]:
    """Build a deterministic identity payload incorporating checkpoint files and preparation geometry."""
    weight_path = config.prepacked_path
    if weight_path is None and config.quant_mode == "q4_0":
        candidate = snapshot / PREPACKED_Q4_FILENAME
        if candidate.is_file():
            weight_path = candidate
    if weight_path is None:
        weight_path = snapshot / "model.safetensors"
    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint safetensors file: {weight_path}")
    cfg_bytes = (snapshot / "config.json").read_bytes()
    return {
        "model_type": "paddleocr_vl",
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "weights_name": weight_path.name,
        "weights_size": weight_path.stat().st_size,
        "weights_header_sha256": _safetensors_header_sha256(weight_path),
        "quant_mode": config.quant_mode,
        "kv_dtype": config.kv_dtype,
        "co_resident": config.parameters.co_resident,
        "vision_slots": config.image_concurrency,
        "patch_capacities": list(config.patch_capacities),
        "contract": "paddleocr_vl_18.sm87.v1",
    }


@with_autotune_effort
@torch.no_grad()
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    if config.quant_mode not in ("q4_0", "bf16"):
        raise ValueError(f"Unsupported quant_mode: {config.quant_mode!r}")
    if config.kv_dtype != "fp8":
        raise ValueError(f"PaddleOCR-VL-1.8 SM87 preparation requires kv_dtype='fp8', got {config.kv_dtype!r}")

    from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
    from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
    from hyperflare_jetson_recipes.components.runtime_helpers import (
        PreparedBatch,
        PreparedGeneration,
        PreparedMaintenance,
        PreparedResume,
        SingleTableBatchInputs,
    )

    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    vision_enabled = config.vision_enabled
    patches = config.patch_capacities
    max_patches = max(patches) if patches else 0
    max_features = max_patches // 4
    kv_dtype = config.kv_dtype
    transient_ctx = nullcontext if core_storage is None else core_storage.transient

    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    cfg = PaddleOCRVLConfig.load(snapshot)
    identity_payload = _checkpoint_identity_payload(snapshot, config)
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    with phase(progress, "Load PaddleOCR-VL-1.8 weights"), transient_ctx():
        weights = load_weights(
            snapshot,
            cfg,
            device=device,
            quant_mode=config.quant_mode,
            load_vision=vision_enabled,
            persistent=True,
            prepacked_path=config.prepacked_path,
        )
        torch.cuda.synchronize(device)

    effective_context = min(config.context, cfg.text.max_position_embeddings)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(cfg.text, kv_dtype=kv_dtype)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg.text, kv_dtype=kv_dtype)
    kv_va_budget, row_va_budget = _compute_vmm_va_budgets(core_storage, total_memory)

    with phase(progress, "Allocate KV, MRoPE state, and vision arena"):
        pool = ContinuationPool.for_model(
            cfg.text,
            state_rows + 1,
            pages,
            device,
            kv_dtype=kv_dtype,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.text.vocab_size, capacity=slots)
        inputs = SingleTableBatchInputs.allocate(
            max(config.prefill_chunk_size, slots), blocks, device, capacity=slots
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.text.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)

        vision_inputs = vision_prefill = vision_state = vision_grid_meta = None
        if vision_enabled:
            vision_inputs = VisionInputs.allocate(
                device, max_patches=max_patches, patch_features=cfg.vision.bracketed_patch_features
            )
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=max_features,
                hidden=cfg.text.hidden_size,
                image_slots=config.image_concurrency,
            )
            old_arena = vision_state.arena
            new_arena = persistent_empty(old_arena.shape, old_arena.dtype, device)
            new_arena.zero_()
            vision_state.arena = new_arena
            del old_arena
            vision_grid_meta = persistent_empty((vision_state.arena.shape[0], max_features, 4), torch.int32, device)
            vision_grid_meta.zero_()
            torch.cuda.empty_cache()
            if core_storage is not None:
                core_storage.seal_low_window()

        ptq1_ws = PTQ1Workspace(
            device,
            max_tokens=max(config.prefill_chunk_size, slots, max_patches),
            max_k=max(cfg.vision.merged_dim, cfg.vision.padded_intermediate_size, cfg.text.intermediate_size),
            max_dequant_elems=256 * cfg.vision.padded_intermediate_size,
        )
        fi_ws = FA2SM87Workspace(device, float_bytes=4 << 20, int_bytes=256 << 10)

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="paddleocr_vl_18",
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
    prefill_vision_fields = tuple(vision_prefill.buffers()) if vision_enabled else ()
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    vision_owners = []

    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)

        # Capture vision graphs first so their attention/MLP slabs define and share the CUDA graph pool.
        if vision_enabled:
            assert weights.vision is not None and vision_grid_meta is not None
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            for capacity in reversed(patches):
                encoder = PreparedPaddleOCRVision(
                    cfg.vision, weights.vision, capacity=capacity, ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device
                )
                vision_owners.append(encoder)
                vgen = PreparedVisionGeneration(
                    encoder, vision_inputs, vision_state, vision_grid_meta, completion, frame, sequence
                )
                add(f"vision{capacity}", vgen, "vision", 1, capacity, vision_fields, enabled=None)

        for capacity in prefill_sizes:
            decoder = PreparedPaddleOCRDecoder(
                weights,
                pool,
                tokens=capacity,
                rows=1,
                max_pages=blocks,
                mode="prefill",
                ptq1_ws=ptq1_ws,
                fi_ws=fi_ws,
                device=device,
                vision_state=vision_state,
                vision_grid_meta=vision_grid_meta,
                kv_dtype=kv_dtype,
            )
            batch = PreparedBatch(
                inputs,
                requests,
                rows=1,
                tokens=capacity,
                mode="prefill",
                pool=pool,
                validate_prefill=None if vision_state is None else vision_state.validate_prefill,
            )
            gen = PreparedGeneration(
                decoder, batch, completion, frame, sequence, vocabulary=cfg.text.vocab_size, device=device, session=session
            )
            add(f"prefill{capacity}", gen, "prefill", 1, capacity, (*forward_inputs, *prefill_vision_fields))

        for capacity in reversed(batch_sizes):
            decoder = PreparedPaddleOCRDecoder(
                weights,
                pool,
                tokens=capacity,
                rows=capacity,
                max_pages=blocks,
                mode="decode",
                ptq1_ws=ptq1_ws,
                fi_ws=fi_ws,
                device=device,
                kv_dtype=kv_dtype,
            )
            batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
            gen = PreparedGeneration(
                decoder, batch, completion, frame, sequence, vocabulary=cfg.text.vocab_size, device=device, session=session
            )
            decode_fields = tuple(f for f in forward_inputs if f not in ("token_ids", "query_lengths"))
            add(f"decode{capacity}", gen, "decode", capacity, 1, decode_fields)

            resume = PreparedResume(
                decoder, requests, pool, inputs, completion, frame, sequence,
                rows=capacity, vocabulary=cfg.text.vocab_size, device=device, session=session,
            )
            add(f"resume{capacity}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"))

            for mode in ("init", "restore", "snapshot"):
                maint = PreparedMaintenance(
                    mode, requests, pool, commands, inputs, completion, frame, sequence,
                    capacity=capacity, admission_buffers=admission, mtp=False,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(f"{mode}{capacity}", maint, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()))

    with phase(progress, "Prepare and tune kernels"):
        if getattr(session, "_recorded_requests", None):
            tuning = session.tune(show_progress=progress is not None)
        else:
            for callback in session._finalizers:
                callback()
            session.synchronize()
            session._tune_status = "ready"
            tuning = {
                "workload_schema": "paddleocr_vl_18",
                "autotune_effort": config.autotune_effort,
                "requests": 0,
                "selections": [],
            }

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    compiled_inprocess = {}
    capture_targets = dict(forwards)
    if config.compile_decoder:
        from ignition.preparation.compilation import compile_forward

        compile_kinds = ("prefill", "decode", "resume", "vision")
        to_compile = [name for name, sig in signatures.items() if sig.kind in compile_kinds]
        with phase(progress, "Compile forwards with Inductor", total=len(to_compile)) as stage:
            with transient_ctx(), torch.cuda.stream(warm):
                for name in to_compile:
                    pool.clear_for_preparation()
                    cf = compile_forward(forwards[name])
                    warm.synchronize()
                    compiled_inprocess[name] = cf
                    capture_targets[name] = cf
                    stage.update(advance=1)
        torch.cuda.empty_cache()
        release_unused()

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
        compile_kinds=(),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    model_contract = prepare_contract(
        signatures,
        buffers,
        pool,
        vocabulary=cfg.text.vocab_size,
        image_slots=config.image_concurrency if vision_enabled else 0,
        patch_capacities=patches if vision_enabled else (),
        max_images=MAX_IMAGES,
    )
    frontend_settings = prepare_frontend_settings(
        snapshot, vision=vision_enabled, max_pixels=config.max_vision_pixels if vision_enabled else None
    )
    assets = runtime_assets(snapshot)

    server_config = dict(
        identity=identity,
        model_id=RECIPE.served_model_name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend_settings,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=model_contract,
    )

    scratch = [
        *ptq1_ws.scratch_tensors(),
        *fi_ws.scratch_tensors(),
        *[t for owner in vision_owners for t in owner.scratch_tensors()],
    ]
    if vision_enabled and vision_state is not None and vision_grid_meta is not None:
        scratch.extend((vision_state.arena, vision_grid_meta))
    export_zero = (*completion.zero_ranges(), *storage_ranges(scratch))

    rebuild_components = ["embed_tokens", "final_norm_weight", "lm_head"]
    if vision_enabled:
        rebuild_components.append("vision")

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights.total_nbytes(),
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
        free_device_bytes=free_bytes,
        total_device_bytes=total_bytes,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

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
        export_zero_ranges=export_zero,
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            ptq1_ws, fi_ws, vision_inputs, vision_prefill, vision_state, vision_grid_meta,
            tuple(vision_owners), forwards, compiled_inprocess, compiled, stream, graph_pool, session,
        ),
    )
