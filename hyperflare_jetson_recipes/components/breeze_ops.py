# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Breeze operators (linear, MoE, MLP, RMSNorm, varlen attention, short conv, vocab)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Register torch.ops.breeze.* at module import time so CompilePool spawn workers have
# every operator registered before unpickling traced forwards.
import breeze.torch_ops  # noqa: F401

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_jetson_recipes.preparation.breeze import BreezeBuffers, BreezeSession, breeze_op_key


def _record_breeze_tensors(tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    for tensor in tensors:
        record_numeric_tensor(tensor)
    return tensors


@weight_container(("tensors",))
@dataclass(frozen=True, eq=False)
class BreezeLinearWeight:
    """One prepared Breeze linear weight owning its stored device tensors."""

    linear: object
    tensors: tuple[torch.Tensor, ...]
    out_features: int
    in_features: int
    has_bias: bool = False

    @property
    def device(self) -> torch.device:
        return self.linear.device

    @property
    def dtype(self) -> torch.dtype:
        return self.linear.out_dtype


def prepare_bf16_linear(
    weight: torch.Tensor,
    *,
    max_rows: int,
    bias: torch.Tensor | None = None,
) -> BreezeLinearWeight:
    from breeze import linear

    prepared = linear.prepare(linear.Bf16(weight=weight, bias=bias), max_rows=max_rows)
    return BreezeLinearWeight(
        linear=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.stored.tensors())),
        out_features=int(weight.shape[0]),
        in_features=int(weight.shape[1]),
        has_bias=bias is not None,
    )


def prepare_mxfp8_linear(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    max_rows: int,
    bias: torch.Tensor | None = None,
    in_place: bool = True,
) -> BreezeLinearWeight:
    from breeze import linear

    prepared = linear.prepare(
        linear.Mxfp8(weight=weight, scale=scale, in_place=in_place, bias=bias),
        max_rows=max_rows,
    )
    return BreezeLinearWeight(
        linear=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.stored.tensors())),
        out_features=int(weight.shape[0]),
        in_features=int(weight.shape[1]),
        has_bias=bias is not None,
    )


def prepare_nvfp4_linear(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    max_rows: int,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    in_place: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> BreezeLinearWeight:
    from breeze import linear

    prepared = linear.prepare(
        linear.Nvfp4(
            packed=packed,
            block_scale=block_scale,
            global_scale=global_scale,
            input_scale=input_scale,
            in_place=in_place,
            dtype=dtype,
            bias=bias,
        ),
        max_rows=max_rows,
    )
    return BreezeLinearWeight(
        linear=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.stored.tensors())),
        out_features=int(packed.shape[0]),
        in_features=int(packed.shape[1]) * 2,
        has_bias=bias is not None,
    )


def prepare_int4_linear(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    max_rows: int,
    zeros: torch.Tensor | None = None,
    in_place: bool = True,
) -> BreezeLinearWeight:
    from breeze import linear

    prepared = linear.prepare(
        linear.Int4(codes=codes, scales=scales, zeros=zeros, in_place=in_place),
        max_rows=max_rows,
    )
    return BreezeLinearWeight(
        linear=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.stored.tensors())),
        out_features=int(codes.shape[0]),
        in_features=int(codes.shape[1]) * 8,
        has_bias=False,
    )


class BreezeLinear:
    """Prepared Breeze linear projection with bound or functional forward execution."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: BreezeLinearWeight | torch.Tensor,
        output: torch.Tensor,
        *,
        session: BreezeSession,
        name: str = "",
        bias: torch.Tensor | None = None,
        max_rows: int | None = None,
    ) -> None:
        del name
        from breeze import linear

        self.output: torch.Tensor | None = output
        self.output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)
        self.rows = source.numel() // source.shape[-1]
        target_rows = self.rows if max_rows is None else max(self.rows, int(max_rows))
        if isinstance(weight, BreezeLinearWeight):
            prepared = weight.linear
            if self.rows > prepared.problem.max_rows:
                raise ValueError(
                    f"projection rows {self.rows} exceed prepared Breeze max_rows {prepared.problem.max_rows}"
                )
            session.retain(weight, prepared)
            self.post_bias = None if weight.has_bias else bias
        else:
            record_numeric_tensor(weight)
            if bias is not None:
                record_numeric_tensor(bias)
            bias_key = 0 if bias is None else bias.data_ptr()
            cache_key = ("linear.bf16", weight.data_ptr(), tuple(weight.shape), bias_key)
            owner = session.get_or_prepare_rows(
                cache_key,
                target_rows,
                lambda prepared_max: prepare_bf16_linear(weight, max_rows=prepared_max, bias=bias),
                capacity_of=lambda obj: int(obj.linear.problem.max_rows),
                keep=(weight,) if bias is None else (weight, bias),
                exact=max_rows is not None,
            )
            prepared = owner.linear
            session.retain(owner, prepared)
            self.post_bias = None
        if self.post_bias is not None:
            record_numeric_tensor(self.post_bias)
        self._key = breeze_op_key(prepared)
        session.declare((linear.tune_entry(prepared, (self.rows,)),))
        self._buffers = session.buffers(
            lambda w=prepared, r=self.rows: (
                (s := linear.sizes(w, rows=r)).workspace,
                s.state,
            ),
        )

    def functional(self, *, session=None) -> BreezeLinear:
        del session
        self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        workspace, state = self._buffers.get()
        torch.ops.breeze.linear(source, self._key, output, workspace, state)
        if self.post_bias is not None:
            output.add_(self.post_bias)
        return output


@weight_container(("tensors",))
@dataclass(frozen=True, eq=False)
class BreezeExpertsWeight:
    """Prepared Breeze routed experts owning their stored device tensors."""

    experts: object
    tensors: tuple[torch.Tensor, ...]
    num_experts: int
    hidden_size: int
    intermediate_size: int
    has_shared_add: bool = True
    has_csf_blocks: bool = False


def prepare_breeze_nvfp4_csf_experts(
    *,
    w13: torch.Tensor,
    s13_fixed: torch.Tensor,
    s13_exceptions: torch.Tensor,
    s13_offsets: torch.Tensor,
    w2: torch.Tensor,
    s2_fixed: torch.Tensor,
    s2_exceptions: torch.Tensor,
    s2_offsets: torch.Tensor,
    global_scale_w13: torch.Tensor,
    global_scale_w2: torch.Tensor,
    input_scale_w13: torch.Tensor | None = None,
    input_scale_w2: torch.Tensor | None = None,
    top_k: int,
    max_rows: int,
    renormalize: bool = True,
    shared_add: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> BreezeExpertsWeight:
    from breeze import moe

    input_scale = (
        None
        if input_scale_w13 is None or input_scale_w2 is None
        else moe.Pair(w13=input_scale_w13, w2=input_scale_w2)
    )
    prepared = moe.prepare(
        moe.Nvfp4Csf(
            w13=w13,
            s13=moe.CsfScales(fixed=s13_fixed, exceptions=s13_exceptions, offsets=s13_offsets),
            w2=w2,
            s2=moe.CsfScales(fixed=s2_fixed, exceptions=s2_exceptions, offsets=s2_offsets),
            global_scale=moe.Pair(w13=global_scale_w13, w2=global_scale_w2),
            input_scale=input_scale,
        ),
        activation=moe.Activation.SILU,
        top_k=top_k,
        max_rows=max_rows,
        dtype=dtype,
        routing=moe.Routing(renormalize=renormalize),
        shared_add=shared_add,
    )
    return BreezeExpertsWeight(
        experts=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.layer.tensors)),
        num_experts=int(w13.shape[0]),
        hidden_size=int(w2.shape[1]),
        intermediate_size=int(w2.shape[2]) * 2,
        has_shared_add=shared_add,
        has_csf_blocks=True,
    )


def prepare_breeze_nvfp4_experts(
    *,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    global_scale_w13: torch.Tensor,
    global_scale_w2: torch.Tensor,
    input_scale_w13: torch.Tensor | None = None,
    input_scale_w2: torch.Tensor | None = None,
    top_k: int,
    max_rows: int,
    renormalize: bool = True,
    shared_add: bool = True,
    in_place: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> BreezeExpertsWeight:
    from breeze import moe

    input_scale = (
        None
        if input_scale_w13 is None or input_scale_w2 is None
        else moe.Pair(w13=input_scale_w13, w2=input_scale_w2)
    )
    prepared = moe.prepare(
        moe.Nvfp4(
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            global_scale=moe.Pair(w13=global_scale_w13, w2=global_scale_w2),
            input_scale=input_scale,
            in_place=in_place,
        ),
        activation=moe.Activation.SILU,
        top_k=top_k,
        max_rows=max_rows,
        dtype=dtype,
        routing=moe.Routing(renormalize=renormalize),
        shared_add=shared_add,
    )
    return BreezeExpertsWeight(
        experts=prepared,
        tensors=_record_breeze_tensors(tuple(prepared.layer.tensors)),
        num_experts=int(w13.shape[0]),
        hidden_size=int(w2.shape[1]),
        intermediate_size=int(w2.shape[2]) * 2,
        has_shared_add=shared_add,
        has_csf_blocks=False,
    )


class BreezeRoutedExperts:
    """Fused routing + routed-expert MoE + optional gated shared-expert add backed by ``breeze.moe``."""

    def __init__(
        self,
        source: torch.Tensor,
        experts: BreezeExpertsWeight,
        output: torch.Tensor,
        *,
        session: BreezeSession,
        name: str = "",
    ) -> None:
        del name
        from breeze import moe

        if not isinstance(experts, BreezeExpertsWeight):
            raise TypeError(f"BreezeRoutedExperts requires BreezeExpertsWeight (got {type(experts).__name__})")
        self.rows = int(source.shape[0])
        if self.rows > experts.experts.problem.max_rows:
            raise ValueError(
                f"MoE rows {self.rows} exceed prepared Breeze max_rows {experts.experts.problem.max_rows}"
            )
        self.output: torch.Tensor | None = output
        self.output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)
        self.has_shared_add = bool(experts.has_shared_add)
        prepared = experts.experts
        session.retain(experts, prepared)
        self._key = breeze_op_key(prepared)
        session.declare((moe.tune_entry(prepared, (self.rows,)),))
        self._buffers = session.buffers(
            lambda e=prepared: (
                (s := moe.sizes(e)).workspace,
                s.state,
            ),
        )

    def functional(self, *, session=None) -> BreezeRoutedExperts:
        del session
        self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        router_logits: torch.Tensor,
        shared_rows: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (shared_rows is not None or shared_gate is not None) and not self.has_shared_add:
            raise ValueError("shared_rows/shared_gate require BreezeExpertsWeight prepared with shared_add=True")
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        workspace, state = self._buffers.get()
        torch.ops.breeze.moe(
            source,
            self._key,
            output,
            workspace,
            state,
            logits=router_logits,
            shared_rows=shared_rows,
            shared_gate=shared_gate,
        )
        return output


@weight_container(("gate_up", "down"))
@dataclass(frozen=True)
class MLPWeights:
    gate_up: BreezeLinearWeight | torch.Tensor
    down: BreezeLinearWeight | torch.Tensor


@dataclass(frozen=True)
class MLPScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, hidden: int, intermediate: int, device, *, buffers=None) -> MLPScratch:
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("MLP scratch dimensions must be positive integers")
        return cls(*(
            (torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
             if buffers is None else buffers.zeros((tokens, width), torch.bfloat16))
            for width in (2 * intermediate, intermediate, hidden)
        ))

    def rows(self, tokens: int) -> MLPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("MLP rows exceed scratch capacity")
        return MLPScratch(self.gate_up[:tokens], self.intermediate[:tokens], self.output[:tokens])


class BreezeMLP:
    """SwiGLU dense or shared-expert MLP using Breeze linear projections and ``breeze.activation``."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: MLPWeights,
        gate_up: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        session: BreezeSession,
        name: str = "",
        swiglu_limit: float = float("inf"),
        round_silu: bool = True,
        clamp_after_silu: bool = False,
        gate_up_bias: torch.Tensor | None = None,
        down_bias: torch.Tensor | None = None,
    ) -> None:
        from breeze import activation

        if source.ndim != 2 or intermediate.ndim != 2:
            raise ValueError("MLP input and intermediate must be matrices")
        tokens, hidden = source.shape
        width = intermediate.shape[1]
        for tensor, shape in (
            (source, (tokens, hidden)),
            (gate_up, (tokens, 2 * width)),
            (intermediate, (tokens, width)),
            (output, (tokens, hidden)),
        ):
            if (tensor.dtype != torch.bfloat16 or tensor.shape != shape
                    or tensor.device != source.device or not tensor.is_contiguous()):
                raise ValueError("MLP buffers require contiguous BF16 storage with matching geometry and device")
        self.gate_up: torch.Tensor | None = gate_up
        self.intermediate: torch.Tensor | None = intermediate
        self.output: torch.Tensor | None = output
        self.up_projection = BreezeLinear(
            source, weights.gate_up, gate_up, session=session, name=f"{name}.gate_up", bias=gate_up_bias,
        )
        self.down_projection = BreezeLinear(
            intermediate, weights.down, output, session=session, name=f"{name}.down", bias=down_bias,
        )
        cache_key = ("swiglu", int(width), float(swiglu_limit), bool(clamp_after_silu), bool(round_silu))
        swiglu = session.get_or_prepare_rows(
            cache_key,
            tokens,
            lambda max_rows: activation.prepare(
                inter=int(width),
                max_rows=max_rows,
                limit=float(swiglu_limit),
                clamp_after_silu=bool(clamp_after_silu),
                round_silu=bool(round_silu),
                device=source.device,
            ),
        )
        self._swiglu_key = breeze_op_key(swiglu)
        self._functional_layout: tuple | None = None

    def functional(self, *, session=None) -> BreezeMLP:
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.intermediate.shape),
                tuple(self.intermediate.stride()),
                self.intermediate.dtype,
            )
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.gate_up = self.intermediate = self.output = None
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        if self._functional_layout is not None:
            gate_up = self.up_projection(source)
            shape, stride, dtype = self._functional_layout
            intermediate = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            torch.ops.breeze.swiglu(gate_up, self._swiglu_key, intermediate)
            return self.down_projection(intermediate)
        self.up_projection(source)
        torch.ops.breeze.swiglu(self.gate_up, self._swiglu_key, self.intermediate)
        return self.down_projection(self.intermediate)


class BreezeRMSNorm:
    """Plain or gated RMSNorm backed by ``breeze.norm``."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        eps: float,
        session: BreezeSession,
        name: str = "",
        zero_centered: bool = False,
        residual: torch.Tensor | None = None,
        group: int | None = None,
        form_name: str | None = None,
        rows: int | None = None,
    ) -> None:
        del name
        from breeze import norm

        chosen_form = form_name or ("full" if residual is not None else "plain")
        forms = {"plain": norm.Form.PLAIN, "gated": norm.Form.GATED}
        if chosen_form not in forms:
            raise ValueError(f"unsupported Breeze norm form: {chosen_form!r}")
        if chosen_form == "plain" and residual is not None:
            raise ValueError("plain Breeze RMSNorm does not accept a residual tensor")
        source_row_aligned = (
            source.ndim == 2
            and source.stride(1) == 1
            and (source.numel() == 0 or source.data_ptr() % 16 == 0)
            and (
                source.shape[0] <= 1
                or (source.stride(0) >= source.shape[1] and (source.stride(0) * source.element_size()) % 16 == 0)
            )
        )
        output_aligned = output.is_contiguous() and (output.numel() == 0 or output.data_ptr() % 16 == 0)
        source_contiguous_aligned = source.is_contiguous() and (source.numel() == 0 or source.data_ptr() % 16 == 0)
        if (source.ndim != 2 or output.ndim != 2
                or source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or source.device.type != "cuda" or weight.device != source.device or output.device != source.device
                or not (weight.is_contiguous() and output_aligned)
                or (chosen_form == "gated" and not source_contiguous_aligned)
                or (chosen_form == "plain" and not source_row_aligned)):
            raise ValueError("Breeze RMSNorm requires CUDA BF16 row-aligned activations and supported weight dtypes")
        if eps <= 0 or not float(eps) < float("inf"):
            raise ValueError("RMSNorm requires a finite positive eps")
        if chosen_form == "plain":
            if source.shape != output.shape:
                raise ValueError("plain RMSNorm requires matching source/output shapes")
            shared_group = (
                group is not None
                and group > 0
                and source.shape[1] % group == 0
                and weight.shape == (group,)
            )
            if weight.shape != source.shape[1:] and not shared_group:
                raise ValueError("plain RMSNorm requires weight width matching source width or group size")
        if chosen_form == "gated" and weight.shape != output.shape[1:]:
            raise ValueError("gated RMSNorm requires weight width matching output width")
        if residual is not None and (
                residual.shape != output.shape or residual.dtype != output.dtype
                or residual.device != output.device or not residual.is_contiguous()):
            raise ValueError("RMSNorm residual must match output shape, dtype, and CUDA device")

        record_numeric_tensor(weight)
        self.form_name = chosen_form
        self.output: torch.Tensor | None = output
        self.output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)
        cache_key = (
            "norm", weight.data_ptr(), tuple(weight.shape), weight.dtype,
            float(eps), chosen_form, bool(zero_centered), group,
        )
        prepared = session.get_or_prepare(
            cache_key,
            lambda: norm.prepare(
                weight,
                eps=float(eps),
                form=forms[chosen_form],
                zero_centered=bool(zero_centered),
                group=group,
            ),
            keep=(weight,),
        )
        self._key = breeze_op_key(prepared)
        n_rows = int(rows) if rows is not None else (
            int(source.shape[0]) * (int(source.shape[1]) // int(group) if group is not None else 1)
        )
        session.declare((norm.tune_entry(prepared, (n_rows,)),))

    def functional(self, *, session=None) -> BreezeRMSNorm:
        del session
        self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        scale_logits: torch.Tensor | None = None,
    ):
        if self.form_name == "gated":
            if residual is None or scale_logits is None:
                raise ValueError("gated Breeze RMSNorm requires residual and scale_logits tensors")
            residual_out = torch.empty_like(residual)
            use_bound = self.output is not None and self.output.data_ptr() != residual.data_ptr()
            out = self.output if use_bound else torch.empty_like(residual)
            torch.ops.breeze.norm_gated(source, self._key, out, residual, residual_out, scale_logits)
            return residual_out, out
        if residual is not None or scale_logits is not None:
            raise ValueError("plain Breeze RMSNorm does not accept residual or scale_logits")
        out = (
            torch.empty(source.shape, dtype=source.dtype, device=source.device)
            if self.output is None
            else self.output
        )
        torch.ops.breeze.norm(source, self._key, out)
        return out


class BreezePagedKVWriter:
    """Paged KV cache writer backed by ``breeze.kv_cache`` (SM87 & SM110)."""

    def __init__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        session: BreezeSession,
        input_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from breeze import kv_cache

        if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
            raise ValueError("BreezePagedKVWriter requires matching 4D [pages, page, kv_heads, head_dim] caches")
        if k_cache.dtype != v_cache.dtype or k_cache.device != v_cache.device:
            raise ValueError("BreezePagedKVWriter requires matching K/V cache dtype and device")
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.cache_page_capacity = int(k_cache.shape[0])
        self.page_size = int(k_cache.shape[1])
        self.kv_heads = int(k_cache.shape[2])
        self.head_dim = int(k_cache.shape[3])
        self.device = k_cache.device
        writer = session.get_or_prepare(
            ("kv_cache", self.kv_heads, self.head_dim, self.page_size, k_cache.dtype, input_dtype, str(self.device)),
            lambda: kv_cache.prepare(
                head_dim=self.head_dim,
                kv_heads=self.kv_heads,
                page_size=self.page_size,
                cache_dtype=k_cache.dtype,
                input_dtype=input_dtype,
                device=self.device,
            ),
        )
        self._key = breeze_op_key(writer)

    def functional(self, *, session=None) -> BreezePagedKVWriter:
        del session
        return self

    def __call__(self, key: torch.Tensor, value: torch.Tensor, slots: torch.Tensor) -> None:
        torch.ops.breeze.kv_cache(key, self._key, value, self.k_cache, self.v_cache, slots)


class BreezePagedAttention:
    """Standard causal/sliding-window GQA paged attention backed by ``breeze.attention`` (SM87 & SM110)."""

    def __init__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        batch: int,
        mode: str,
        session: BreezeSession,
        window: int = 0,
        scale: float | None = None,
        name: str = "",
        zero_inactive: bool = True,
    ) -> None:
        del name
        from breeze import attention

        if q.ndim != 3:
            raise ValueError("BreezePagedAttention requires 3D [tokens, q_heads, head_dim] query tensor")
        if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
            raise ValueError("BreezePagedAttention requires matching 4D [pages, page, kv_heads, head_dim] caches")
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.cache_page_capacity = int(k_cache.shape[0])
        self.tokens = int(q.shape[0])
        self.q_heads = int(q.shape[1])
        self.head_dim = int(q.shape[2])
        self.page_size = int(k_cache.shape[1])
        self.kv_heads = int(k_cache.shape[2])
        self.device = q.device
        self.window = int(window)
        self.scale = scale
        self._zero_inactive = bool(zero_inactive)
        if int(k_cache.shape[3]) != self.head_dim:
            raise ValueError("BreezePagedAttention query and cache head_dim mismatch")
        self._is_request = (
            mode in ("decode", "verify")
            and int(batch) == 1
            and self.tokens <= attention.DECODE_MAX
        )
        kind_tag = "attention.request" if self._is_request else "attention.batch"
        attn_key = (
            kind_tag, self.q_heads, self.kv_heads, self.head_dim, self.page_size,
            self.window, True, self.scale, k_cache.dtype, str(self.device),
        )
        if self._is_request:
            req_max = min(max(self.tokens, 8), attention.DECODE_MAX)
            attn = session.get_or_prepare(
                (*attn_key, req_max),
                lambda: attention.prepare_request(
                    q_heads=self.q_heads,
                    kv_heads=self.kv_heads,
                    head_dim=self.head_dim,
                    page_size=self.page_size,
                    window=self.window,
                    causal=True,
                    scale=self.scale,
                    cache_dtype=k_cache.dtype,
                    kv_layout=attention.CacheForm.SEPARATE,
                    max_rows=req_max,
                    device=self.device,
                ),
            )
            tune_rows = tuple(range(1, req_max + 1))
        else:
            attn = session.get_or_prepare_rows(
                attn_key,
                self.tokens,
                lambda max_rows: attention.prepare_batch(
                    q_heads=self.q_heads,
                    kv_heads=self.kv_heads,
                    head_dim=self.head_dim,
                    page_size=self.page_size,
                    window=self.window,
                    causal=True,
                    scale=self.scale,
                    cache_dtype=k_cache.dtype,
                    kv_layout=attention.CacheForm.SEPARATE,
                    max_rows=max_rows,
                    device=self.device,
                ),
            )
            tune_rows = (self.tokens,)
        self._key = breeze_op_key(attn)
        session.declare((attention.tune_entry(attn, tune_rows),))
        self._buffers = session.buffers(
            lambda a=attn: ((sz := attention.sizes(a)).workspace, sz.state),
        )

    def functional(self, *, session=None) -> BreezePagedAttention:
        del session
        return self

    def __call__(
        self,
        q: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        workspace, state = self._buffers.get()
        if self._is_request:
            out = torch.empty_like(q)
            # Breeze request kernels apply bottom-right causal attention over all `self.tokens` rows
            # and trap on seq_lens < self.tokens or out-of-range/negative page IDs. For partial verify
            # (1 <= nq < T), req_len = (seq_len - nq) + T = before + T places live rows 0..nq-1 at exact
            # positions before..before+nq-1 (attending only to keys <= before+nq-1). Zero every column
            # at or beyond ceil(seq_len / page_size) so stale positive IDs in unvalidated trailing columns
            # never reach Breeze, and append ceil((T - 1) / page_size) zero pad columns for page boundaries.
            nq = cu_seqlens[1:2] - cu_seqlens[:1]
            active = (nq > 0) & (nq <= self.tokens) & (seq_lens[:1] >= nq)
            req_len = (seq_lens[:1] - nq) + self.tokens
            safe_lens = torch.where(active, req_len, self.tokens)
            valid_pages = (seq_lens[:1] + (self.page_size - 1)) // self.page_size
            cols = torch.arange(page_table.shape[1], device=page_table.device, dtype=valid_pages.dtype)
            col_valid = active[:, None] & (cols[None, :] < valid_pages[:, None])
            safe_table = torch.where(col_valid, page_table[:1], 0).clamp(min=0)
            pad_cols = (self.tokens - 1 + self.page_size - 1) // self.page_size
            if pad_cols > 0:
                pad = torch.zeros((1, pad_cols), dtype=page_table.dtype, device=page_table.device)
                safe_table = torch.cat((safe_table, pad), dim=1)
            torch.ops.breeze.attention_request(
                q, self._key, self.k_cache, self.v_cache, safe_table, safe_lens, out,
                workspace=workspace, state=state,
            )
            if not self._zero_inactive:
                return out
            row_active = active & (torch.arange(self.tokens, device=q.device, dtype=nq.dtype) < nq)
            return torch.where(row_active.view(self.tokens, 1, 1), out, 0)
        # Zero-initialize batch outputs so inactive/padded trailing rows never carry garbage/NaN.
        out = torch.zeros_like(q)
        torch.ops.breeze.attention_batch(
            q, self._key, self.k_cache, self.v_cache, page_table, seq_lens, out, cu_seqlens,
            workspace=workspace, state=state,
        )
        return out


class BreezeVarlenAttention:
    """Variable-length bidirectional attention (vision encoder) backed by ``breeze.attention``."""

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu: torch.Tensor,
        out: torch.Tensor,
        *,
        session: BreezeSession,
        name: str = "",
        sequences: int = 1,
        max_rows: int | None = None,
    ) -> None:
        del name
        from breeze import attention

        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("Breeze varlen attention requires 3D [tokens, heads, head_dim] Q/K/V tensors")
        self.q: torch.Tensor | None = q
        self.k: torch.Tensor | None = k
        self.v: torch.Tensor | None = v
        self.cu: torch.Tensor | None = cu
        self.out: torch.Tensor | None = out
        self.tokens = int(q.shape[0])
        self.q_heads = int(q.shape[1])
        self.head_dim = int(q.shape[2])
        if (int(k.shape[1]) != self.q_heads or int(v.shape[1]) != self.q_heads
                or int(k.shape[2]) != self.head_dim or int(v.shape[2]) != self.head_dim):
            raise ValueError("Breeze varlen attention requires equal Q/K/V head counts and head dimensions")
        self.padded_dim = ((self.head_dim + 15) // 16) * 16
        self.scale = float(self.head_dim ** -0.5)
        target_rows = self.tokens if max_rows is None else max(self.tokens, int(max_rows))
        cache_key = ("attention.varlen", self.q_heads, self.padded_dim, q.dtype, self.scale, int(sequences))
        prepared = session.get_or_prepare_rows(
            cache_key,
            target_rows,
            lambda prepared_rows: attention.prepare_varlen(
                q_heads=self.q_heads,
                kv_heads=self.q_heads,
                head_dim=self.padded_dim,
                dtype=q.dtype,
                max_rows=prepared_rows,
                sequences=sequences,
                scale=self.scale,
                device=q.device,
            ),
        )
        self._key = breeze_op_key(prepared)
        session.declare((attention.tune_entry(prepared, (self.tokens,)),))

    def functional(self, *, session=None) -> BreezeVarlenAttention:
        del session
        self.q = self.k = self.v = self.cu = self.out = None
        return self

    def __call__(
        self,
        q: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        cu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q if q is None else q
        k = self.k if k is None else k
        v = self.v if v is None else v
        cu = self.cu if cu is None else cu
        if self.padded_dim == self.head_dim:
            out = torch.zeros_like(q) if self.out is None else self.out.zero_()
            torch.ops.breeze.attention_varlen(q, self._key, k, v, cu, out)
            return out
        pad = self.padded_dim - self.head_dim
        q_pad = torch.nn.functional.pad(q, (0, pad))
        k_pad = torch.nn.functional.pad(k, (0, pad))
        v_pad = torch.nn.functional.pad(v, (0, pad))
        out_pad = torch.zeros_like(q_pad)
        torch.ops.breeze.attention_varlen(q_pad, self._key, k_pad, v_pad, cu, out_pad)
        result = out_pad[..., :self.head_dim].contiguous()
        if self.out is not None:
            self.out.copy_(result)
            return self.out
        return result


class BreezeShortConv:
    """Depthwise causal conv + SiLU (with optional dilation and residual add) backed by ``breeze.conv``."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        state_shape: tuple[int, int, int],
        rows: int,
        session: BreezeSession,
        dilation: int = 1,
        index_dtype: torch.dtype = torch.int64,
        has_state_dtype: torch.dtype | None = torch.bool,
        accepted_dtype: torch.dtype | None = torch.int32,
        residual: bool = False,
        null_slot: int = 0,
        max_rows: int | None = None,
    ) -> None:
        from breeze import conv

        record_numeric_tensor(weight)
        self.rows = int(rows)
        self.null_slot = int(null_slot)
        target_rows = self.rows if max_rows is None else max(self.rows, int(max_rows))
        cache_key = (
            "conv", weight.data_ptr(), tuple(weight.shape),
            (int(state_shape[1]), int(state_shape[2])), int(dilation),
            index_dtype, has_state_dtype, accepted_dtype, bool(residual),
        )
        prepared = session.get_or_prepare_rows(
            cache_key,
            target_rows,
            lambda prepared_max: conv.prepare(
                weight,
                calls=conv.Calls(
                    dtype=weight.dtype,
                    state_shape=tuple(int(v) for v in state_shape),
                    index_dtype=index_dtype,
                    has_state_dtype=has_state_dtype,
                    accepted_dtype=accepted_dtype,
                    residual=residual,
                ),
                max_rows=prepared_max,
                dilation=int(dilation),
            ),
            capacity_of=lambda obj: int(obj.max_rows),
            keep=(weight,),
        )
        self._key = breeze_op_key(prepared)
        session.declare((conv.tune_entry(prepared, (self.rows,)),))

    def functional(self, *, session=None) -> BreezeShortConv:
        del session
        return self

    def __call__(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        slots: torch.Tensor,
        has_state: torch.Tensor | None = None,
        num_accepted: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Breeze leaves padding / null_slot output rows untouched; zero-init defines them.
        out = torch.zeros_like(x)
        torch.ops.breeze.conv(
            x,
            self._key,
            conv_state,
            out,
            cu_seqlens,
            slots,
            has_state=has_state,
            num_accepted=num_accepted,
            null_slot=self.null_slot,
            residual=residual,
        )
        return out


class BreezeEmbedding:
    """Gather token rows with safe bounds clamping and zeroing of inactive rows."""

    def __init__(
        self,
        weight: torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        session=None,
        name: str = "",
        num_rows: torch.Tensor | None = None,
    ) -> None:
        del session, name
        record_numeric_tensor(weight)
        self.weight = weight
        self.ids: torch.Tensor | None = ids
        self.output: torch.Tensor | None = output
        self.num_rows: torch.Tensor | None = num_rows

    def functional(self, *, session=None, dynamic_inputs: bool = False) -> BreezeEmbedding:
        del session
        self.output = None
        if dynamic_inputs:
            self.ids = self.num_rows = None
        return self

    def __call__(
        self,
        ids: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        num_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        ids = self.ids if ids is None else ids
        num_rows = self.num_rows if num_rows is None else num_rows
        vocab = self.weight.shape[0]
        gathered = torch.index_select(self.weight, 0, ids.clamp(0, vocab - 1))
        valid = (ids >= 0) & (ids < vocab)
        if num_rows is not None:
            valid = valid & (
                torch.arange(ids.shape[0], dtype=torch.int32, device=ids.device) < num_rows.to(torch.int32)
            )
        result = torch.where(valid[:, None], gathered, 0)
        if self.output is not None:
            self.output.copy_(result)
            return self.output
        return result


class BreezeVocabularyProjection:
    """Single-GPU vocabulary projection with optional row-index expansion."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: BreezeLinearWeight | torch.Tensor,
        output: torch.Tensor,
        *,
        session: BreezeSession,
        name: str = "",
        row_indices: torch.Tensor | None = None,
        max_rows: int | None = None,
    ) -> None:
        self.row_indices: torch.Tensor | None = row_indices
        if row_indices is not None:
            local_out = torch.empty(
                (source.shape[0], output.shape[1]), dtype=output.dtype, device=output.device,
            )
            self.projection = BreezeLinear(
                source, weight, local_out, session=session, name=f"{name}.projection", max_rows=max_rows,
            )
            self.output: torch.Tensor | None = output
        else:
            self.projection = BreezeLinear(
                source, weight, output, session=session, name=f"{name}.projection", max_rows=max_rows,
            )
            self.output = output

    def functional(self, *, session=None, dynamic_indices: bool = False) -> BreezeVocabularyProjection:
        if dynamic_indices:
            self.row_indices = None
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source: torch.Tensor, *, row_indices: torch.Tensor | None = None) -> torch.Tensor:
        row_indices = self.row_indices if row_indices is None else row_indices
        projected = self.projection(source)
        if row_indices is None:
            return projected
        expanded = projected[row_indices]
        if self.output is not None:
            self.output.copy_(expanded)
            return self.output
        return expanded


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


@torch.no_grad()
def nvfp4_draft_head(
    weight: torch.Tensor, *, rows_per_chunk: int = 1024, max_rows: int = 64,
) -> BreezeLinearWeight:
    """Quantize a BF16 [vocab, hidden] head to NVFP4 for draft proposals (verification stays BF16)."""
    rows, columns = weight.shape
    if weight.dtype != torch.bfloat16 or columns % 128 or rows % 64 or not weight.is_contiguous():
        raise ValueError("NVFP4 draft head requires a contiguous BF16 head of 64-aligned rows and 128-aligned columns")
    global_scale = (6.0 * 448.0) / weight.abs().amax().float().clamp_min(1e-8)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=weight.device)
    scales = persistent_empty((rows, columns // 16), dtype=torch.float8_e4m3fn, device=weight.device)
    bounds = torch.tensor(_E2M1_BOUNDS, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        block = weight[start:start + rows_per_chunk].float().view(-1, columns // 16, 16)
        scale = (block.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
        effective = scale.float() / global_scale
        quantized = block / torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
        codes = (torch.bucketize(quantized.abs(), bounds) | ((quantized < 0).long() << 3)).to(torch.uint8)
        codes = codes.view(-1, columns)
        values[start:start + rows_per_chunk] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:start + rows_per_chunk] = scale.view(-1, columns // 16)
    gain = persistent_empty((1,), dtype=torch.float32, device=weight.device)
    gain.copy_((1.0 / global_scale).reshape(1).float())
    return prepare_nvfp4_linear(values, scales, gain, max_rows=max_rows, in_place=True, dtype=torch.bfloat16)
