# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU bounded safetensors streaming straight into Breeze weight owners."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from functools import cached_property
import json
from math import prod
import sys

import torch

from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import active_core_storage, persistent_empty, persistent_zeros
from ignition.preparation.quantization import linear_format, projection_group_format, quantized_layers
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .breeze_ops import (
    BreezeExpertsWeight,
    BreezeLinearWeight,
    prepare_breeze_nvfp4_csf_experts,
    prepare_breeze_nvfp4_experts,
    prepare_int4_linear,
    prepare_mxfp8_linear,
    prepare_nvfp4_linear,
)


def _aligned_range(bounds: tuple[int, int] | None, limit: int, alignment: int) -> tuple[int, int]:
    if bounds is None:
        return 0, limit
    first, last = bounds
    if (type(first) is not int or type(last) is not int or not 0 <= first < last <= limit
            or first % alignment or (last - first) % alignment):
        raise ValueError(f"slice {bounds} does not fit [0, {limit}] with alignment {alignment}")
    return first, last


class BreezeWeightLoader:
    """Bounded checkpoint streamer into Breeze linear, expert, and plain CUDA tensors.

    Uses ``b12x.loader.DirectWeightSession(read_mode='bounce')`` (or ``RemoteWeightSession``)
    so large safetensors shards stream without filling Linux page cache on unified memory.
    """

    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        prefixes: Sequence[str] | None = None,
        progress=None,
        progress_label: str = "Load weights",
        max_rows: int = 4096,
    ) -> None:
        self.manifest = manifest
        self.device = device
        self.max_rows = int(max_rows)
        self.prefixes = None if prefixes is None else tuple(prefixes)
        if self.prefixes is not None and not self.prefixes:
            raise ValueError("prefixes must be nonempty when supplied")
        self.progress = progress
        self.progress_label = progress_label
        self._display = None
        self._load_stats = None
        self._session = None
        self._sources: dict[str, torch.Tensor] = {}
        self._stack: ExitStack | None = None

    @cached_property
    def quantization(self):
        return quantized_layers(json.loads((self.manifest.metadata_path / "config.json").read_text()))

    def _selected_names(self) -> set[str]:
        return {
            name for name in self.manifest.tensors
            if self.prefixes is None or name.startswith(self.prefixes)
        }

    @contextmanager
    def _loading_display(self):
        from ignition.progress import phase

        stats: dict[str, object] = {}
        with phase(self.progress, self.progress_label):
            yield stats

    def __enter__(self) -> BreezeWeightLoader:
        from b12x.loader import DirectWeightSession
        from ignition.preparation.checkpoint_source import source_for

        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        stack = ExitStack()
        try:
            if self.progress is not None:
                self._load_stats = stack.enter_context(self._loading_display())
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            selected = self._selected_names()
            shards = {self.manifest.tensors[name].shard for name in selected}
            source = source_for(self.manifest.snapshot)
            if source is None:
                self._session = stack.enter_context(DirectWeightSession(device=self.device.index, read_mode="bounce"))
            else:
                from ignition.preparation.remote_weights import RemoteWeightSession

                self._session = stack.enter_context(RemoteWeightSession(source, self.manifest, device=self.device.index))
            paths = [self.manifest.snapshot / shard for shard in sorted(shards)]
            with torch.inference_mode(False):
                self._sources = dict(self._session.weights(
                    paths,
                    index_path=self.manifest.index_path,
                    skip=lambda name: name not in selected,
                    needs_values=lambda entry: (
                        entry.name.endswith((
                            ".weight_scale_2", ".input_scale", ".weight_global_scale", ".input_global_scale",
                            "_weight_scale_2", "_input_scale",
                        ))
                        or (entry.name.endswith(".weight_scale") and prod(entry.shape) == 1)
                    ),
                ))
            if self._sources.keys() != selected:
                raise ValueError("direct loader tensor coverage differs from the inspected checkpoint")
            self._stack = stack
            return self
        except BaseException:
            stack.__exit__(*sys.exc_info())
            self._session = None
            self._load_stats = None
            self._sources.clear()
            raise

    def __exit__(self, *exc):
        try:
            return self._stack.__exit__(*exc)
        finally:
            self._stack = None
            self._session = None
            self._load_stats = None
            self._sources.clear()

    def _require_open(self) -> None:
        if self._session is None:
            raise RuntimeError(f"weight loading requires an open {type(self).__name__} context")

    def _copy(self, destination: torch.Tensor, source: torch.Tensor, *, numeric: bool = True) -> None:
        if not self._session(destination, source):
            raise RuntimeError("DirectWeightSession rejected the weight transfer")
        if numeric:
            record_numeric_tensor(destination)

    def _queue_tensor(self, name: str, *, dtype=None, extent=None, temporary: bool = False) -> torch.Tensor:
        from ignition.preparation import provenance

        self._require_open()
        source = self._sources[name]
        if extent is not None:
            source = source[extent]
        empty = torch.empty if temporary else persistent_empty
        target = empty(source.shape, dtype=source.dtype if dtype is None else dtype, device=self.device)
        self._copy(target, source)
        provenance.record(
            target,
            tensor_name=name,
            ranges=provenance.ranges_of(extent, self._sources[name].shape),
            packing=str(target.dtype).removeprefix("torch."),
        )
        return target

    def load_tensor(self, name: str, *, dtype=None, extent=None, temporary: bool = False) -> torch.Tensor:
        target = self._queue_tensor(name, dtype=dtype, extent=extent, temporary=temporary)
        self._session.flush()
        return target

    def load_tensors(
        self, names: Sequence[str], *, extents=None, temporary: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        self._require_open()
        if extents is None:
            extents = (None,) * len(names)
        targets = tuple(
            self._queue_tensor(name, extent=extent, temporary=temporary)
            for name, extent in zip(names, extents, strict=True)
        )
        self._session.flush()
        return targets

    def linear_format(self, prefix: str) -> str:
        if prefix in self.quantization:
            return linear_format(self.quantization, prefix)
        weight = self._sources[f"{prefix}.weight"]
        if (weight.dtype not in (torch.bfloat16, torch.float32) or weight.ndim != 2
                or any(name.startswith(prefix + ".") and name not in (prefix + ".weight", prefix + ".bias")
                       for name in self._sources)):
            raise ValueError(f"{prefix}: missing quantized_layers declaration for non-plain weight storage")
        return str(weight.dtype).removeprefix("torch.")

    def load_linear(
        self, prefix: str, *, rows=None, columns=None, temporary: bool = False, max_rows: int | None = None,
    ) -> BreezeLinearWeight | torch.Tensor:
        self._require_open()
        return self.load_linear_group(
            (prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary, max_rows=max_rows,
        )

    def _nvfp4_calibration(self, prefix: str):
        algorithm = self.quantization[prefix]["quant_algo"]
        names = ("weight_scale_2", "input_scale") if algorithm == "NVFP4" else ("weight_scale_2",)
        values = []
        for name in names:
            scalar = self._sources[f"{prefix}.{name}"]
            if (scalar.dtype != torch.float32 or scalar.numel() != 1
                    or not bool((torch.isfinite(scalar) & (scalar > 0)).all())):
                raise ValueError(f"{prefix}.{name} must be a positive finite FP32 scalar")
            values.append(float(scalar.item()))
        return algorithm, tuple(values)

    def _load_nvfp4_group(
        self, prefixes: tuple[str, ...], *, row_ranges, columns=None, temporary: bool = False, max_rows: int | None = None,
    ) -> BreezeLinearWeight:
        from ignition.preparation import provenance

        calibration = self._nvfp4_calibration(prefixes[0])
        if any(self._nvfp4_calibration(prefix) != calibration for prefix in prefixes[1:]):
            raise ValueError("fused NVFP4 projections require identical weight and activation calibration")
        parts, sources = [], []
        for prefix, rows in zip(prefixes, row_ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            scale = self._sources[f"{prefix}.weight_scale"]
            if source.ndim != 2 or source.dtype != torch.uint8:
                raise ValueError(f"{prefix}: NVFP4 weight must be a packed uint8 matrix")
            n, packed_k = source.shape
            k = packed_k * 2
            if (k % 16 or scale.ndim != 2 or scale.dtype != torch.float8_e4m3fn
                    or scale.shape[0] < n or scale.shape[1] < k // 16):
                raise ValueError(f"{prefix}: NVFP4 block scale geometry or dtype mismatch")
            r0, r1 = _aligned_range(rows, n, 1)
            c0, c1 = _aligned_range(columns, k, 16)
            parts.append((source[r0:r1, c0 // 2:c1 // 2], scale[r0:r1, c0 // 16:c1 // 16]))
            sources.append(dict(tensor=f"{prefix}.weight", ranges=((r0, r1), (c0 // 2, c1 // 2))))
        logical_k = parts[0][0].shape[1] * 2
        if any(part.shape[1] * 2 != logical_k for part, _ in parts):
            raise ValueError("packed projections must share input width")
        total_rows = sum(part.shape[0] for part, _ in parts)
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        values = zeros((total_rows, logical_k // 2), dtype=torch.uint8, device=self.device)
        scales = zeros((total_rows, logical_k // 16), dtype=torch.float8_e4m3fn, device=self.device)
        offset = 0
        for source, scale in parts:
            end = offset + source.shape[0]
            self._copy(values[offset:end], source)
            self._copy(scales[offset:end], scale)
            offset = end
        scalar = self._sources[f"{prefixes[0]}.weight_scale_2"]
        gain = empty((1,), dtype=torch.float32, device=self.device)
        self._copy(gain.view(scalar.shape), scalar)
        activation_scale = None
        if calibration[0] == "NVFP4":
            activation = self._sources[f"{prefixes[0]}.input_scale"]
            if not bool(torch.isfinite(activation).all() & (activation > 0).all()):
                raise ValueError(f"{prefixes[0]}.input_scale must be finite and positive")
            activation_scale = empty((1,), dtype=torch.float32, device=self.device)
            self._copy(activation_scale.view(activation.shape), activation)
        self._session.flush()
        provenance.record_sources(
            values, sources, packing="nvfp4", statistics_domain="tensor",
            concatenation_axis=0 if len(sources) > 1 else None,
            packing_parameters=dict(format="nvfp4", group_size=16),
        )
        in_place = total_rows % 128 == 0 and logical_k % 64 == 0
        if not in_place and not temporary and activation_scale is not None and active_core_storage() is not None:
            raise ValueError(
                f"Breeze W4A4 NVFP4 export requires 128-aligned rows and 64-aligned columns "
                f"(got {total_rows}x{logical_k})"
            )
        return prepare_nvfp4_linear(
            values, scales, gain,
            input_scale=activation_scale,
            max_rows=self.max_rows if max_rows is None else max_rows,
            in_place=in_place,
            dtype=torch.bfloat16,
        )

    def load_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges=None,
        column_range=None,
        scale_name: str = "weight_scale",
        temporary: bool = False,
        max_rows: int | None = None,
    ) -> BreezeLinearWeight | torch.Tensor:
        from ignition.preparation import provenance

        self._require_open()
        prefixes = tuple(prefixes)
        if all(prefix in self.quantization for prefix in prefixes):
            projection_group_format(self.quantization, prefixes)
        formats = tuple(self.linear_format(prefix) for prefix in prefixes)
        if not formats or len(set(formats)) != 1:
            raise ValueError("fused projections must use the same quantization format")
        fmt = formats[0]
        if row_ranges is None:
            row_ranges = (None,) * len(prefixes)
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        if fmt in ("bfloat16", "float32"):
            dtype = getattr(torch, fmt)
            sources, provenance_sources = [], []
            for prefix, rows in zip(prefixes, row_ranges, strict=True):
                source = self._sources[prefix + ".weight"]
                if source.ndim != 2 or source.dtype != dtype:
                    raise ValueError(f"{prefix}: weight dtype disagrees with {fmt} storage")
                n, k = source.shape
                r0, r1 = _aligned_range(rows, n, 1)
                c0, c1 = _aligned_range(column_range, k, 1)
                sources.append(source[r0:r1, c0:c1])
                provenance_sources.append(dict(tensor=prefix + ".weight", ranges=((r0, r1), (c0, c1))))
            if any(source.shape[1] != sources[0].shape[1] for source in sources):
                raise ValueError("packed projections must share input width")
            rows, columns = sum(source.shape[0] for source in sources), sources[0].shape[1]
            values = empty((rows, columns), dtype=dtype, device=self.device)
            offset = 0
            for source in sources:
                stop = offset + source.shape[0]
                self._copy(values[offset:stop], source)
                offset = stop
            self._session.flush()
            provenance.record_sources(
                values, provenance_sources,
                packing=fmt if len(sources) > 1 else str(dtype).removeprefix("torch."),
                concatenation_axis=0 if len(sources) > 1 else None,
                statistics_domain="tensor",
            )
            return values
        if fmt == "nvfp4":
            return self._load_nvfp4_group(
                prefixes, row_ranges=row_ranges, columns=column_range, temporary=temporary, max_rows=max_rows,
            )
        if fmt == "mxfp8":
            weights, block_scales = [], []
            for prefix, row_range in zip(prefixes, row_ranges, strict=True):
                weight = self._sources[f"{prefix}.weight"]
                scale = self._sources[f"{prefix}.{scale_name}"]
                if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"{prefix}: MXFP8 weight must be a float8_e4m3fn matrix")
                rows, columns = weight.shape
                r0, r1 = _aligned_range(row_range, rows, 1)
                c0, c1 = _aligned_range(column_range, columns, 32)
                if (scale.ndim != 2 or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                        or scale.shape[0] < rows or scale.shape[1] < columns // 32):
                    raise ValueError(f"{prefix}: MXFP8 block scale geometry mismatch")
                weights.append(weight[r0:r1, c0:c1])
                block_scales.append(scale[r0:r1, c0 // 32:c1 // 32].view(torch.uint8))
            columns = weights[0].shape[1]
            if any(weight.shape[1] != columns for weight in weights):
                raise ValueError("packed projections must share input width")
            rows = sum(weight.shape[0] for weight in weights)
            values = zeros((rows, columns), dtype=torch.float8_e4m3fn, device=self.device)
            scales = empty((rows, columns // 32), dtype=torch.uint8, device=self.device).fill_(127)
            offset = 0
            for weight, scale in zip(weights, block_scales, strict=True):
                end = offset + weight.shape[0]
                self._copy(values[offset:end], weight)
                self._copy(scales[offset:end], scale)
                offset = end
            self._session.flush()
            return prepare_mxfp8_linear(
                values, scales,
                max_rows=self.max_rows if max_rows is None else max_rows,
                in_place=(rows % 128 == 0 and columns % 128 == 0),
            )
        raise ValueError(f"BreezeWeightLoader does not support linear format {fmt!r}")

    def load_compressed_int4_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        group_size: int = 32,
        expected_shapes: Sequence[tuple[int, int]] | None = None,
        temporary: bool = False,
        max_rows: int | None = None,
    ) -> BreezeLinearWeight:
        """Stream and row-concatenate symmetric compressed-tensors ``pack-quantized`` INT4 linears into one Breeze linear."""
        from ignition.preparation import provenance

        self._require_open()
        if not prefixes:
            raise ValueError("load_compressed_int4_linear_group requires at least one prefix")
        if expected_shapes is not None and len(expected_shapes) != len(prefixes):
            raise ValueError("expected_shapes must match prefixes length")
        packed_srcs, scale_srcs, row_counts = [], [], []
        packed_k = None
        for idx, prefix in enumerate(prefixes):
            if f"{prefix}.weight_g_idx" in self._sources:
                raise ValueError(f"{prefix}: actorder / weight_g_idx is not supported by Breeze INT4")
            if f"{prefix}.weight_zero_point" in self._sources:
                zp_src = self._sources[f"{prefix}.weight_zero_point"]
                zp_buf = torch.empty(zp_src.shape, dtype=zp_src.dtype, device=self.device)
                self._copy(zp_buf, zp_src)
                self._session.flush()
                if bool((zp_buf != 0).any()):
                    raise ValueError(f"{prefix}: nonzero weight_zero_point is not supported on symmetric INT4")
            packed_src = self._sources[f"{prefix}.weight_packed"]
            scale_src = self._sources[f"{prefix}.weight_scale"]
            if packed_src.ndim != 2 or packed_src.dtype != torch.int32:
                raise ValueError(
                    f"{prefix}: compressed-tensors INT4 weight_packed must be 2D int32, "
                    f"got {packed_src.dtype} {tuple(packed_src.shape)}"
                )
            n, pk = int(packed_src.shape[0]), int(packed_src.shape[1])
            if packed_k is None:
                packed_k = pk
            elif pk != packed_k:
                raise ValueError(f"{prefix}: packed INT4 group must share input width ({pk} != {packed_k})")
            k = pk * 8
            if expected_shapes is not None and (n, k) != expected_shapes[idx]:
                raise ValueError(f"{prefix}: expected INT4 shape {expected_shapes[idx]}, got {(n, k)}")
            if k % group_size != 0:
                raise ValueError(f"{prefix}: K={k} is not divisible by group_size={group_size}")
            if (
                scale_src.ndim != 2
                or tuple(scale_src.shape) != (n, k // group_size)
                or scale_src.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"{prefix}: compressed-tensors INT4 weight_scale must be BF16 "
                    f"({n}, {k // group_size}), got {scale_src.dtype} {tuple(scale_src.shape)}"
                )
            if f"{prefix}.weight_shape" in self._sources:
                shape_src = self._sources[f"{prefix}.weight_shape"]
                shape_buf = torch.empty(shape_src.shape, dtype=shape_src.dtype, device=self.device)
                self._copy(shape_buf, shape_src)
                self._session.flush()
                if tuple(int(v) for v in shape_buf.tolist()) != (n, k):
                    raise ValueError(
                        f"{prefix}: weight_shape {shape_buf.tolist()} disagrees with packed ({n}, {k})"
                    )
            packed_srcs.append(packed_src)
            scale_srcs.append(scale_src)
            row_counts.append(n)
        assert packed_k is not None
        total_n = sum(row_counts)
        k = packed_k * 8
        empty = torch.empty if temporary else persistent_empty
        codes = empty((total_n, packed_k), dtype=torch.int32, device=self.device)
        scales = empty((total_n, k // group_size), dtype=torch.bfloat16, device=self.device)
        offset = 0
        sources = []
        scale_sources = []
        for prefix, packed_src, scale_src, n in zip(prefixes, packed_srcs, scale_srcs, row_counts, strict=True):
            end = offset + n
            self._copy(codes[offset:end], packed_src)
            self._copy(scales[offset:end], scale_src)
            sources.append(dict(tensor=f"{prefix}.weight_packed", ranges=((0, n), (0, packed_k))))
            scale_sources.append(dict(tensor=f"{prefix}.weight_scale", ranges=((0, n), (0, k // group_size))))
            offset = end
        self._session.flush()
        provenance.record_sources(
            codes,
            sources,
            packing="int4",
            concatenation_axis=0 if len(sources) > 1 else None,
            statistics_domain="tensor",
            packing_parameters=dict(format="int4", group_size=group_size),
        )
        provenance.record_sources(
            scales,
            scale_sources,
            packing="bfloat16",
            concatenation_axis=0 if len(scale_sources) > 1 else None,
        )
        return prepare_int4_linear(
            codes,
            scales,
            max_rows=self.max_rows if max_rows is None else max_rows,
            in_place=True,
        )

    def load_compressed_int4_linear(
        self,
        prefix: str,
        *,
        group_size: int = 32,
        temporary: bool = False,
        max_rows: int | None = None,
    ) -> BreezeLinearWeight:
        """Stream one symmetric compressed-tensors ``pack-quantized`` INT4 linear into Breeze."""
        return self.load_compressed_int4_linear_group(
            (prefix,),
            group_size=group_size,
            temporary=temporary,
            max_rows=max_rows,
        )

    def load_breeze_nvfp4_experts(
        self,
        prefixes: Sequence[str],
        *,
        hidden_size: int,
        intermediate_size: int,
        csf: bool,
        activation_mode: str,
        scale_vectors=None,
        top_k: int,
        renormalize: bool = True,
        shared_add: bool = True,
    ) -> BreezeExpertsWeight:
        """Load routed NVFP4 or NVFP4-CSF experts directly into Breeze without scale expansion."""
        self._require_open()
        if top_k <= 0:
            raise ValueError("Breeze experts require a positive top_k count")
        if csf and activation_mode != "a4":
            raise ValueError(f"Breeze CSF routed experts require activation_mode 'a4' (got {activation_mode!r})")
        if not csf and activation_mode not in ("a4", "a16"):
            raise ValueError(f"Breeze routed experts require activation_mode 'a4' or 'a16' (got {activation_mode!r})")
        prefixes = tuple(prefixes)
        count = len(prefixes)
        if count == 0:
            raise ValueError("Breeze experts require nonempty prefixes")
        device = self.device
        hidden = int(hidden_size)
        inter = int(intermediate_size)
        has_input = activation_mode == "a4"
        if (csf or has_input) and scale_vectors is None:
            raise ValueError("NVFP4 A4 experts require weight and activation scale vectors")
        if scale_vectors is not None:
            if len(scale_vectors) != 4 or any(
                scale.device.type != "cpu" or scale.dtype != torch.float32 or scale.shape != (count,)
                or not bool((torch.isfinite(scale) & (scale > 0)).all()) for scale in scale_vectors
            ):
                raise ValueError("expert scales require four positive finite CPU float32 vectors")
            gs_w13 = scale_vectors[0][:, None].expand(count, 2).contiguous()
            gs_w2 = scale_vectors[1].contiguous()
            if has_input:
                is_w13 = scale_vectors[2].reciprocal()[:, None].expand(count, 2).contiguous()
                is_w2 = scale_vectors[3].reciprocal().contiguous()
                if not bool((torch.isfinite(is_w13) & (is_w13 > 0)).all()
                            and (torch.isfinite(is_w2) & (is_w2 > 0)).all()):
                    raise ValueError("Breeze expert input scales must remain finite and positive")
            else:
                is_w13 = is_w2 = None
        else:
            gs_w13 = torch.empty((count, 2), dtype=torch.float32)
            gs_w2 = torch.empty((count,), dtype=torch.float32)
            is_w13 = is_w2 = None

        w13 = persistent_empty((count, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
        w2 = persistent_empty((count, hidden, inter // 2), dtype=torch.uint8, device=device)
        for i, ep in enumerate(prefixes):
            self._copy(w13[i, :inter], self._sources[f"{ep}.gate_proj.weight"])
            self._copy(w13[i, inter:], self._sources[f"{ep}.up_proj.weight"])
            self._copy(w2[i], self._sources[f"{ep}.down_proj.weight"])
            if scale_vectors is None:
                gs_w13[i, 0] = self._sources[f"{ep}.gate_proj.weight_scale_2"].item()
                gs_w13[i, 1] = self._sources[f"{ep}.up_proj.weight_scale_2"].item()
                gs_w2[i] = self._sources[f"{ep}.down_proj.weight_scale_2"].item()
        if scale_vectors is None:
            for label, vec in (("weight_scale_2 (w13)", gs_w13), ("weight_scale_2 (w2)", gs_w2)):
                if not bool(torch.isfinite(vec).all() & (vec > 0).all()):
                    raise ValueError(f"Breeze expert {label} must be finite and positive")

        global_w13 = persistent_empty((count, 2), dtype=torch.float32, device=device).copy_(gs_w13)
        global_w2 = persistent_empty((count,), dtype=torch.float32, device=device).copy_(gs_w2)
        input_w13 = None if is_w13 is None else persistent_empty((count, 2), dtype=torch.float32, device=device).copy_(is_w13)
        input_w2 = None if is_w2 is None else persistent_empty((count,), dtype=torch.float32, device=device).copy_(is_w2)

        if csf:
            if f"{prefixes[0]}.gate_proj.weight_scale.nvfp4_csf_fixed" not in self._sources:
                raise ValueError("Breeze CSF experts require nvfp4_csf_fixed and nvfp4_csf_exceptions slab storage")
            slab13 = 16 * (1 + hidden // 32)
            slab2 = 16 * (1 + inter // 32)
            s13_fixed = persistent_empty((count, (2 * inter) // 16, slab13), dtype=torch.uint8, device=device)
            s2_fixed = persistent_empty((count, hidden // 16, slab2), dtype=torch.uint8, device=device)
            off13, off2, up_spans = [0], [0], []
            for ep in prefixes:
                gn = int(self._sources[f"{ep}.gate_proj.weight_scale.nvfp4_csf_exceptions"].shape[0])
                un = int(self._sources[f"{ep}.up_proj.weight_scale.nvfp4_csf_exceptions"].shape[0])
                dn = int(self._sources[f"{ep}.down_proj.weight_scale.nvfp4_csf_exceptions"].shape[0])
                u0 = off13[-1] + gn
                u1 = u0 + un
                if un > 0:
                    up_spans.append((u0, u1))
                off13.append(u1)
                off2.append(off2[-1] + dn)
            s13_exc = persistent_empty((off13[-1],), dtype=torch.int32, device=device)
            s2_exc = persistent_empty((off2[-1],), dtype=torch.int32, device=device)
            half_slabs = inter // 16
            for i, ep in enumerate(prefixes):
                self._copy(s13_fixed[i, :half_slabs], self._sources[f"{ep}.gate_proj.weight_scale.nvfp4_csf_fixed"])
                self._copy(s13_fixed[i, half_slabs:], self._sources[f"{ep}.up_proj.weight_scale.nvfp4_csf_fixed"])
                self._copy(s2_fixed[i], self._sources[f"{ep}.down_proj.weight_scale.nvfp4_csf_fixed"])
                g_src = self._sources[f"{ep}.gate_proj.weight_scale.nvfp4_csf_exceptions"]
                u_src = self._sources[f"{ep}.up_proj.weight_scale.nvfp4_csf_exceptions"]
                d_src = self._sources[f"{ep}.down_proj.weight_scale.nvfp4_csf_exceptions"]
                g0, g1, u1 = off13[i], off13[i] + int(g_src.shape[0]), off13[i + 1]
                if g1 > g0:
                    self._copy(s13_exc[g0:g1].view(torch.uint32), g_src)
                if u1 > g1:
                    self._copy(s13_exc[g1:u1].view(torch.uint32), u_src)
                d0, d1 = off2[i], off2[i + 1]
                if d1 > d0:
                    self._copy(s2_exc[d0:d1].view(torch.uint32), d_src)
            self._session.flush()
            if up_spans:
                shift = torch.zeros((off13[-1],), dtype=torch.int32)
                up_offset = inter * (hidden // 16)
                for u0, u1 in up_spans:
                    shift[u0:u1] = up_offset
                s13_exc.add_(shift.to(device))
            s13_offsets = persistent_empty((count + 1,), dtype=torch.int32, device=device).copy_(
                torch.tensor(off13, dtype=torch.int32)
            )
            s2_offsets = persistent_empty((count + 1,), dtype=torch.int32, device=device).copy_(
                torch.tensor(off2, dtype=torch.int32)
            )
            return prepare_breeze_nvfp4_csf_experts(
                w13=w13, s13_fixed=s13_fixed, s13_exceptions=s13_exc, s13_offsets=s13_offsets,
                w2=w2, s2_fixed=s2_fixed, s2_exceptions=s2_exc, s2_offsets=s2_offsets,
                global_scale_w13=global_w13, global_scale_w2=global_w2,
                input_scale_w13=input_w13, input_scale_w2=input_w2,
                top_k=top_k, max_rows=self.max_rows, renormalize=renormalize, shared_add=shared_add,
            )

        s13 = persistent_empty((count, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        s2 = persistent_empty((count, hidden, inter // 16), dtype=torch.float8_e4m3fn, device=device)
        for i, ep in enumerate(prefixes):
            self._copy(s13[i, :inter], self._sources[f"{ep}.gate_proj.weight_scale"])
            self._copy(s13[i, inter:], self._sources[f"{ep}.up_proj.weight_scale"])
            self._copy(s2[i], self._sources[f"{ep}.down_proj.weight_scale"])
        self._session.flush()
        return prepare_breeze_nvfp4_experts(
            w13=w13, s13=s13, w2=w2, s2=s2,
            global_scale_w13=global_w13, global_scale_w2=global_w2,
            input_scale_w13=input_w13, input_scale_w2=input_w2,
            top_k=top_k, max_rows=self.max_rows, renormalize=renormalize, shared_add=shared_add,
        )
