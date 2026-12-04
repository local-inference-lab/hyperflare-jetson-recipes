# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone Breeze preparation session, AOT cache scoping, and shared 256B buffers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
import importlib.metadata
import importlib.util
from pathlib import Path
import time

import torch

from ignition.preparation.persistent import persistent_zeros

BREEZE_BUFFER_ALIGN = 256


def require_breeze() -> None:
    """Raise a clear error when Breeze is unavailable."""
    if importlib.util.find_spec("breeze") is None:
        raise RuntimeError(
            "Breeze is required for Jetson SM110/Breeze preparation; install it from "
            "https://github.com/NVIDIA-AI-IOT/breeze"
        )


def _breeze_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("breeze", "breeze-aot"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


@contextmanager
def breeze_cache(kernel_cache):
    """Scope Breeze's AOT binary, plan, and pick cache under Flare's kernel cache."""
    if kernel_cache is None or importlib.util.find_spec("breeze") is None:
        yield
        return
    from breeze.runtime import aot as breeze_aot

    with breeze_aot.directory(Path(kernel_cache) / "breeze"):
        yield


def breeze_op_key(prepared: object) -> torch.Tensor:
    """Register ``torch.ops.breeze`` operators and return the key tensor for ``prepared``."""
    import breeze.torch_ops as breeze_ops

    return breeze_ops.key(prepared)


class _Namespace:
    """Minimal namespace object matching Core ``capture_forwards``'s ``.to_dict()`` contract."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def to_dict(self) -> dict[str, object]:
        return dict(self._values)


class BreezeBuffers:
    """Resolve one Breeze operator's 256B-aligned workspace and persistent state slices at finalization.

    After finalization this object holds only plain tensors (no session or closure references),
    so forwards containing it pickle cleanly for ``CompilePool``.
    """

    def __init__(self, session: BreezeSession, sizes_fn: Callable[[], tuple[int, int]]) -> None:
        self._session: BreezeSession | None = session
        self._sizes_fn: Callable[[], tuple[int, int]] | None = sizes_fn
        self._finalized = False
        self.ws_bytes = 0
        self.state_bytes = 0
        self.workspace: torch.Tensor | None = None
        self.persistent_state: torch.Tensor | None = None
        session.register_workspace_sizer(lambda fn=sizes_fn: int(fn()[0]))
        session.register_state_sizer(lambda fn=sizes_fn: int(fn()[1]))
        session.register_finalizer(self.finalize)

    def finalize(self) -> None:
        if self._finalized:
            return
        if self._session is None or not self._session._finalizing:
            raise RuntimeError("BreezeBuffers.finalize() may only run during BreezeSession finalization")
        ws, state = self._sizes_fn()
        self.ws_bytes = int(ws)
        self.state_bytes = int(state)
        self.workspace = self._session.workspace_buffer(self.ws_bytes)
        self.persistent_state = self._session.state_buffer(self.state_bytes)
        self._finalized = True
        self._session = None
        self._sizes_fn = None

    def get(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self._finalized:
            raise RuntimeError("Breeze operator buffers require completed session.tune() before execution")
        return self.workspace, self.persistent_state


class BreezeSession:
    """Own Breeze prepared-op reuse, tuning entries, finalizers, and shared 256B-aligned buffers.

    Implements the session surface consumed by Ignition's ``capture_forwards()`` and
    ``PreparedModel`` without depending on ``b12x.preparation.PreparationSession``.
    """

    def __init__(
        self,
        device: torch.device | str | int,
        *,
        checkpoint: str = "",
        workload_schema: str = "",
        autotune_effort: str = "default",
        compile_workers: int | None = None,
        headroom_bytes: int = 0,
        lock_gpu_clocks: bool = False,
        default_max_rows: int = 4096,
        benchmark_storage=None,
        namespace_extra: dict[str, object] | None = None,
    ) -> None:
        require_breeze()
        from ignition.preparation.tuning import _prepare_compiler_toolchain

        _prepare_compiler_toolchain()
        self.device = torch.device("cuda", device) if type(device) is int else torch.device(device)
        if autotune_effort not in ("off", "default", "audit"):
            raise ValueError(f"unsupported autotune_effort: {autotune_effort!r}")
        self.autotune_effort = autotune_effort
        self.autotune = autotune_effort != "off"
        self.requested_compile_workers = compile_workers
        self.headroom_bytes = int(headroom_bytes)
        self.lock_gpu_clocks = bool(lock_gpu_clocks)
        self.default_max_rows = int(default_max_rows)
        self._coordinator = None
        self._graph_pool = None if benchmark_storage is None else benchmark_storage.graph_pool

        ns: dict[str, object] = {
            "checkpoint": checkpoint,
            "workload_schema": workload_schema,
            "autotune_effort": autotune_effort,
            "breeze_versions": _breeze_versions(),
        }
        if namespace_extra:
            ns.update(namespace_extra)
        self.namespace = _Namespace(ns)

        self._cache: dict[tuple, object] = {}
        self._row_caps: dict[tuple, int] = {}
        self._owners: list[object] = []
        self._key_refs: list[object] = []
        self._entries: list[object] = []
        self._workspace_sizers: list[Callable[[], int]] = []
        self._state_sizers: list[Callable[[], int]] = []
        self._finalizers: list[Callable[[], None]] = []
        self._buffers_allocated = False
        self._finalizing = False
        self._capturing = False
        self._frozen = False
        self._closed = False
        self.workspace: torch.Tensor | None = None
        self.persistent_state: torch.Tensor | None = None
        self.tuning_report: dict[str, object] | None = None

    def __enter__(self) -> BreezeSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.close()

    def __del__(self) -> None:
        # Having __del__ also ensures Core's _ForwardPickler neutralizes any accidental
        # forward reference to BreezeSession into _Unavailable rather than pickling it.
        pass

    def prepare(self, *args, **kwargs):
        raise RuntimeError("BreezeSession does not accept b12x PreparationSession.prepare() calls")

    def declare(self, entries) -> None:
        if self._capturing or self._frozen or self._closed:
            raise RuntimeError("Breeze tuning entries cannot be declared after tuning or capture begins")
        self._entries.extend(entries)

    def register_finalizer(self, callback: Callable[[], None]) -> None:
        if self._finalizing or self._frozen or self._closed:
            raise RuntimeError("finalizers cannot be registered after session finalization begins")
        self._finalizers.append(callback)

    def retain(self, *objects: object) -> None:
        """Retain strong references to prepared Breeze objects until ``close()``."""
        self._owners.extend(objects)

    def get_or_prepare(
        self, cache_key: tuple, factory: Callable[[], object], *, keep: Sequence[object] = ()
    ) -> object:
        if self._capturing or self._frozen or self._closed:
            raise RuntimeError("Breeze operators cannot be prepared during capture or after freeze/close")
        if not isinstance(cache_key, tuple):
            raise TypeError(f"Breeze cache key must be a tuple (got {type(cache_key).__name__})")
        cached = self._cache.get(cache_key)
        if cached is None:
            cached = factory()
            self._cache[cache_key] = cached
            self._owners.append(cached)
            if keep:
                self._key_refs.extend(keep)
        return cached

    def get_or_prepare_rows(
        self,
        cache_key: tuple,
        min_rows: int,
        factory: Callable[[int], object],
        *,
        capacity_of: Callable[[object], int] | None = None,
        keep: Sequence[object] = (),
        exact: bool = False,
    ) -> object:
        """Reuse a prepared operator whose row capacity covers ``min_rows``.

        When ``exact=True``, prepares for ``min_rows`` instead of clamping up to
        ``default_max_rows``. Callers sharing a weight across capacities with ``exact=True``
        should supply the maximum required row count on first preparation to avoid retaining
        duplicate packed weight copies on architectures that repack weights.
        """
        if self._capturing or self._frozen or self._closed:
            raise RuntimeError("Breeze operators cannot be prepared during capture or after freeze/close")
        if not isinstance(cache_key, tuple):
            raise TypeError(f"Breeze cache key must be a tuple (got {type(cache_key).__name__})")
        cached = self._cache.get(cache_key)
        existing_cap = (
            capacity_of(cached)
            if cached is not None and capacity_of is not None
            else self._row_caps.get(cache_key, -1)
        )
        if cached is None or existing_cap < min_rows:
            target = int(min_rows) if exact else max(int(min_rows), self.default_max_rows)
            cached = factory(target)
            self._cache[cache_key] = cached
            self._row_caps[cache_key] = target
            # Keep every prepared owner alive until close() so earlier torch_ops keys stay valid.
            self._owners.append(cached)
            if keep:
                self._key_refs.extend(keep)
        return cached

    def buffers(self, sizes_fn: Callable[[], tuple[int, int]]) -> BreezeBuffers:
        return BreezeBuffers(self, sizes_fn)

    def register_workspace_sizer(self, sizer: Callable[[], int]) -> None:
        if self._buffers_allocated or self._capturing:
            raise RuntimeError("Breeze workspace sizers cannot be registered after buffers are allocated")
        self._workspace_sizers.append(sizer)

    def register_state_sizer(self, sizer: Callable[[], int]) -> None:
        if self._buffers_allocated or self._capturing:
            raise RuntimeError("Breeze state sizers cannot be registered after buffers are allocated")
        self._state_sizers.append(sizer)

    def allocate_buffers(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Allocate shared 256B-aligned workspace and zeroed persistent counter buffer once."""
        if self._buffers_allocated:
            return self.workspace, self.persistent_state
        max_ws = max((int(sizer()) for sizer in self._workspace_sizers), default=0)
        max_state = max((int(sizer()) for sizer in self._state_sizers), default=0)
        workspace = None
        if max_ws > 0:
            scope = (
                nullcontext()
                if self._graph_pool is None
                else torch.cuda.use_mem_pool(self._graph_pool, device=self.device.index)
            )
            with scope:
                workspace = torch.empty((max_ws,), dtype=torch.uint8, device=self.device)
            if self.device.type == "cuda" and workspace.data_ptr() % BREEZE_BUFFER_ALIGN != 0:
                raise RuntimeError(
                    f"Breeze workspace base pointer {workspace.data_ptr():#x} is not "
                    f"{BREEZE_BUFFER_ALIGN}-byte aligned"
                )
        state = None
        if max_state > 0:
            state = persistent_zeros(
                (max_state,), dtype=torch.uint8, device=self.device, alignment=BREEZE_BUFFER_ALIGN
            )
            if self.device.type == "cuda" and state.data_ptr() % BREEZE_BUFFER_ALIGN != 0:
                raise RuntimeError(
                    f"Breeze persistent state base pointer {state.data_ptr():#x} is not "
                    f"{BREEZE_BUFFER_ALIGN}-byte aligned"
                )
        self.workspace = workspace
        self.persistent_state = state
        self._buffers_allocated = True
        return self.workspace, self.persistent_state

    def workspace_buffer(self, nbytes: int) -> torch.Tensor | None:
        nbytes = int(nbytes)
        if nbytes <= 0:
            return None
        workspace, _ = self.allocate_buffers()
        if workspace is None or workspace.numel() < nbytes:
            have = 0 if workspace is None else workspace.numel()
            raise RuntimeError(
                f"Breeze workspace ({have} bytes) cannot satisfy {nbytes}-byte request"
            )
        return workspace[:nbytes]

    def state_buffer(self, nbytes: int) -> torch.Tensor | None:
        nbytes = int(nbytes)
        if nbytes <= 0:
            return None
        _, state = self.allocate_buffers()
        if state is None or state.numel() < nbytes:
            have = 0 if state is None else state.numel()
            raise RuntimeError(
                f"Breeze persistent state ({have} bytes) cannot satisfy {nbytes}-byte request"
            )
        return state[:nbytes]

    def tune(self, *, progress=None, show_progress: bool = False, console=None) -> dict[str, object]:
        """Tune/plan all declared Breeze entries, allocate shared buffers, and run finalizers."""
        del show_progress, console
        if self._closed or self._frozen:
            raise RuntimeError("BreezeSession cannot tune after freeze or close")
        selections: list[dict[str, object]] = []
        elapsed = 0.0
        if self._entries:
            from breeze import tune as breeze_tune

            if progress is not None:
                mode = "tuning" if self.autotune else "planning"
                unique_count = len({(entry.op, entry.key) for entry in self._entries})
                progress(f"Breeze: {mode} {unique_count} entries")
            started = time.monotonic()
            if self.autotune:
                clock_scope = nullcontext()
                if self.lock_gpu_clocks and self.device.type == "cuda":
                    from ignition.preparation.clocks import locked_gpu_clocks

                    uuid = f"GPU-{torch.cuda.get_device_properties(self.device).uuid}"
                    clock_scope = locked_gpu_clocks(uuid)
                with clock_scope:
                    records = breeze_tune.prepare(self._entries, cache=self.autotune_effort != "audit")
            else:
                records = breeze_tune.plan(self._entries)
            elapsed = time.monotonic() - started
            source = "breeze" if self.autotune else "default"
            selections = [
                {
                    "name": f"breeze.{entry['op']}.{entry['key']}",
                    "component": f"breeze.{entry['op']}",
                    "source": source,
                    "config": entry["picks"],
                    "coverage": {},
                }
                for entry in records["entries"]
            ]

        self.allocate_buffers()
        self._finalizing = True
        try:
            for callback in self._finalizers:
                callback()
        finally:
            self._finalizing = False
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        source_counts: dict[str, int] = {}
        for item in selections:
            src = str(item["source"])
            source_counts[src] = source_counts.get(src, 0) + 1
        self.tuning_report = {
            "autotune_effort": self.autotune_effort,
            "requests": len(selections),
            "elapsed_seconds": elapsed,
            "selection_counts": source_counts,
            "selections": selections,
        }
        self._entries.clear()
        self._workspace_sizers.clear()
        self._state_sizers.clear()
        self._finalizers.clear()
        return self.tuning_report

    @contextmanager
    def capture(self):
        """Guard CUDA graph capture against late Breeze preparation."""
        if not self._buffers_allocated and (self._workspace_sizers or self._state_sizers):
            raise RuntimeError("BreezeSession.tune() must complete before capture()")
        self._capturing = True
        try:
            yield
        finally:
            self._capturing = False

    def freeze(self) -> None:
        """Mark preparation complete while retaining Breeze op owners until ``close()``."""
        self._frozen = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._entries.clear()
        self._workspace_sizers.clear()
        self._state_sizers.clear()
        self._finalizers.clear()
        self._cache.clear()
        self._row_caps.clear()
        self._owners.clear()
        self._key_refs.clear()
        self._buffers_allocated = False
        self.workspace = None
        self.persistent_state = None
