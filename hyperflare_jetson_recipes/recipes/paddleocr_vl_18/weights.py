# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming SM87 Q4_0 / BF16 weight loader, dead-tensor pruner, and offline packer for PaddleOCR-VL-1.8.

Design invariants for 8 GiB Jetson Orin Nano (`ga10b` / SM87):
1. Prunes 101.06 MiB of unused BF16 checkpoint weights at load and pack time:
   - `visual.vision_model.embeddings.packing_position_embedding.weight` (`[32768, 1152]`, 72.00 MiB)
   - `visual.vision_model.head.*` (11 tensors, 29.06 MiB)
2. Zero-pads vision MLP `4304 -> 4352` (+48 zero rows on `fc1` and bias, +48 zero columns on `fc2`)
   so every vision projection input width (`1152`, `4352`, `4608`) is divisible by `128` for SM87
   `Q4_0 x Q8_32` Tensor Core GEMM while preserving `gelu_tanh(0) == 0`.
3. Packs GGML/SM87 `Q4_0` (`qs` int32 `[N * (K // 32) * 4]`, `scales` fp16 `[N * (K // 32)]`)
   compatible with `pq2_q8_ops.cu`.
4. Loads either raw `model.safetensors` or offline-packed `paddleocr_vl_18_q4_0.safetensors`
   (~490.1 MiB) directly into persistent device storage.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from .config import PaddleOCRVLConfig, QuantMode

DEAD_TENSOR_PREFIXES: tuple[str, ...] = (
    "visual.vision_model.embeddings.packing_position_embedding.",
    "visual.vision_model.head.",
)

PREPACKED_Q4_FILENAME = "paddleocr_vl_18_q4_0.safetensors"


def is_dead_tensor(name: str) -> bool:
    """Return True if a checkpoint tensor belongs to an unused vision subtree."""
    return any(name.startswith(prefix) for prefix in DEAD_TENSOR_PREFIXES)


@dataclass(frozen=True)
class Q4PackedWeight:
    """SM87 Q4_0 layout (`K % 32 == 0`, 18 B per 32 elements = 4.5 bpp; int32 qs + fp16 scales)."""

    qs: torch.Tensor       # int32 [out_features * (in_features // 32) * 4]
    scales: torch.Tensor   # float16 [out_features * (in_features // 32)]
    out_features: int
    in_features: int

    @property
    def nbytes(self) -> int:
        return self.qs.numel() * self.qs.element_size() + self.scales.numel() * self.scales.element_size()


@dataclass(frozen=True)
class Q4SwiGLUPackedWeight:
    """Row-interleaved `(up, gate)` Q4_0 weights (`2*r = up[r]`, `2*r+1 = gate[r]`) for `Q4SwiGLU`."""

    up_gate_qs: torch.Tensor
    up_gate_scales: torch.Tensor
    out_features: int
    in_features: int

    @property
    def nbytes(self) -> int:
        return (
            self.up_gate_qs.numel() * self.up_gate_qs.element_size()
            + self.up_gate_scales.numel() * self.up_gate_scales.element_size()
        )


@dataclass(frozen=True)
class VisionLayerWeights:
    layer_norm1_weight: torch.Tensor
    layer_norm1_bias: torch.Tensor
    qkv: Q4PackedWeight | torch.Tensor
    qkv_bias: torch.Tensor
    out_proj: Q4PackedWeight | torch.Tensor
    out_bias: torch.Tensor
    layer_norm2_weight: torch.Tensor
    layer_norm2_bias: torch.Tensor
    fc1: Q4PackedWeight | torch.Tensor
    fc1_bias: torch.Tensor
    fc2: Q4PackedWeight | torch.Tensor
    fc2_bias: torch.Tensor


@dataclass(frozen=True)
class VisionWeights:
    patch_weight: torch.Tensor
    patch_bias: torch.Tensor
    position_embedding: torch.Tensor
    layers: tuple[VisionLayerWeights, ...]
    post_layernorm_weight: torch.Tensor
    post_layernorm_bias: torch.Tensor
    projector_pre_norm_weight: torch.Tensor
    projector_pre_norm_bias: torch.Tensor
    projector_linear_1: Q4PackedWeight | torch.Tensor
    projector_linear_1_bias: torch.Tensor
    projector_linear_2: Q4PackedWeight | torch.Tensor
    projector_linear_2_bias: torch.Tensor


@dataclass(frozen=True)
class DecoderLayerWeights:
    input_layernorm_weight: torch.Tensor
    qkv: Q4PackedWeight | torch.Tensor
    o_proj: Q4PackedWeight | torch.Tensor
    post_attention_layernorm_weight: torch.Tensor
    mlp_up_gate: Q4SwiGLUPackedWeight | tuple[torch.Tensor, torch.Tensor]
    mlp_down: Q4PackedWeight | torch.Tensor


@dataclass(frozen=True)
class PaddleOCRVLWeights:
    config: PaddleOCRVLConfig
    vision: VisionWeights | None
    embed_tokens: Q4PackedWeight | torch.Tensor
    layers: tuple[DecoderLayerWeights, ...]
    final_norm_weight: torch.Tensor
    lm_head: Q4PackedWeight | torch.Tensor
    quant_mode: QuantMode = "q4_0"

    def total_nbytes(self) -> int:
        total = 0

        def _acc(obj: Any) -> None:
            nonlocal total
            if obj is None:
                return
            if isinstance(obj, torch.Tensor):
                total += obj.numel() * obj.element_size()
            elif isinstance(obj, (Q4PackedWeight, Q4SwiGLUPackedWeight)):
                total += obj.nbytes
            elif isinstance(obj, tuple):
                for item in obj:
                    _acc(item)
            elif hasattr(obj, "__dataclass_fields__"):
                for name in obj.__dataclass_fields__:
                    if name in ("config", "quant_mode"):
                        continue
                    _acc(getattr(obj, name))

        _acc(self)
        return total


def _drop_page_cache(path: Path) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def quantize_bf16_to_q4_0_reference(weight_bf16: torch.Tensor) -> Q4PackedWeight:
    """Pack a 2D BF16 matrix into SM87 `Q4_0` (`max_abs / 7.0`, split-half nibbles, int32 `qs`)."""
    if weight_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight_bf16.shape)}")
    out_features, in_features = weight_bf16.shape
    if in_features <= 0 or in_features % 32 != 0:
        raise ValueError(f"Q4_0 requires positive in_features % 32 == 0, got {in_features}")

    w = weight_bf16.float().view(out_features, in_features // 32, 32)
    max_abs = w.abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 7.0
    inv_scale = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
    # Convert to signed int32 before shifting +8 into [0..15] to avoid ARM64 unsigned float saturation.
    q = torch.round(w * inv_scale).clamp(-8, 7).to(torch.int32) + 8

    lo = q[..., :16]
    hi = q[..., 16:]
    packed_u8 = (lo | (hi << 4)).to(torch.uint8).contiguous()
    qs = packed_u8.view(torch.int32).reshape(-1).contiguous()
    scales = scale.squeeze(-1).to(torch.float16).reshape(-1).contiguous()
    return Q4PackedWeight(qs=qs, scales=scales, out_features=out_features, in_features=in_features)


def dequantize_q4_0_reference(packed: Q4PackedWeight) -> torch.Tensor:
    """CPU inverse of `quantize_bf16_to_q4_0_reference` matching SM87 `unpack_q4_half16`."""
    n, k = packed.out_features, packed.in_features
    nb32 = k // 32
    raw_u8 = packed.qs.contiguous().view(torch.uint8).view(n, nb32, 16)
    lo = (raw_u8 & 0x0F).to(torch.float32) - 8.0
    hi = ((raw_u8 >> 4) & 0x0F).to(torch.float32) - 8.0
    q = torch.cat([lo, hi], dim=-1)
    d = packed.scales.float().view(n, nb32, 1)
    return (q * d).view(n, k)


def pad_vision_fc1(
    weight: torch.Tensor,
    bias: torch.Tensor,
    target_inter: int = 4352,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad vision MLP `fc1` rows `[4304, 1152] -> [4352, 1152]` and bias `[4304] -> [4352]`."""
    pad_rows = target_inter - weight.shape[0]
    if pad_rows == 0:
        return weight, bias
    if pad_rows < 0:
        raise ValueError(f"target_inter={target_inter} < weight.shape[0]={weight.shape[0]}")
    w_pad = F.pad(weight, (0, 0, 0, pad_rows), value=0.0).contiguous()
    b_pad = F.pad(bias, (0, pad_rows), value=0.0).contiguous()
    return w_pad, b_pad


def pad_vision_fc2(weight: torch.Tensor, target_inter: int = 4352) -> torch.Tensor:
    """Zero-pad vision MLP `fc2` input columns `[1152, 4304] -> [1152, 4352]` (`K % 128 == 0`)."""
    pad_cols = target_inter - weight.shape[1]
    if pad_cols == 0:
        return weight
    if pad_cols < 0:
        raise ValueError(f"target_inter={target_inter} < weight.shape[1]={weight.shape[1]}")
    return F.pad(weight, (0, pad_cols, 0, 0), value=0.0).contiguous()


def _copy_to_persistent(tensor: torch.Tensor, device: torch.device, *, persistent: bool) -> torch.Tensor:
    if not persistent or device.type != "cuda":
        return tensor.to(device=device).contiguous()
    from ignition.preparation.persistent import persistent_copy

    return persistent_copy(tensor.to(device=device).contiguous())


def pack_prepacked_q4_weights(snapshot: str | Path, output_path: str | Path) -> Path:
    """Prune unused vision weights, pad `4304 -> 4352`, and write `paddleocr_vl_18_q4_0.safetensors`."""
    snapshot = Path(snapshot)
    output = Path(output_path)
    if output.is_dir():
        output = output / PREPACKED_Q4_FILENAME
    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = PaddleOCRVLConfig.load(snapshot)
    st_path = snapshot / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint safetensors file: {st_path}")

    out_tensors: dict[str, torch.Tensor] = {}

    def pack_q4(name: str, w: torch.Tensor) -> None:
        packed = quantize_bf16_to_q4_0_reference(w.to(dtype=torch.bfloat16).contiguous())
        out_tensors[f"{name}.qs"] = packed.qs
        out_tensors[f"{name}.scales"] = packed.scales

    def keep_bf16(name: str, t: torch.Tensor) -> None:
        out_tensors[name] = t.to(dtype=torch.bfloat16).contiguous()

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        dead_tensors = sum(1 for k in f.keys() if is_dead_tensor(k))
        keep_bf16(
            "vision.patch_w",
            f.get_tensor("visual.vision_model.embeddings.patch_embedding.weight").reshape(
                cfg.vision.hidden_size, cfg.vision.patch_dim
            ),
        )
        keep_bf16("vision.patch_b", f.get_tensor("visual.vision_model.embeddings.patch_embedding.bias"))
        keep_bf16("vision.pos_emb", f.get_tensor("visual.vision_model.embeddings.position_embedding.weight"))

        pad_i = cfg.vision.padded_intermediate_size
        for idx in range(cfg.vision.num_hidden_layers):
            src = f"visual.vision_model.encoder.layers.{idx}"
            dst = f"vision.layers.{idx}"
            keep_bf16(f"{dst}.ln1_w", f.get_tensor(f"{src}.layer_norm1.weight"))
            keep_bf16(f"{dst}.ln1_b", f.get_tensor(f"{src}.layer_norm1.bias"))
            qkv_w = torch.cat(
                [
                    f.get_tensor(f"{src}.self_attn.q_proj.weight"),
                    f.get_tensor(f"{src}.self_attn.k_proj.weight"),
                    f.get_tensor(f"{src}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            qkv_b = torch.cat(
                [
                    f.get_tensor(f"{src}.self_attn.q_proj.bias"),
                    f.get_tensor(f"{src}.self_attn.k_proj.bias"),
                    f.get_tensor(f"{src}.self_attn.v_proj.bias"),
                ],
                dim=0,
            )
            pack_q4(f"{dst}.qkv", qkv_w)
            keep_bf16(f"{dst}.qkv_b", qkv_b)
            pack_q4(f"{dst}.out_proj", f.get_tensor(f"{src}.self_attn.out_proj.weight"))
            keep_bf16(f"{dst}.out_b", f.get_tensor(f"{src}.self_attn.out_proj.bias"))
            keep_bf16(f"{dst}.ln2_w", f.get_tensor(f"{src}.layer_norm2.weight"))
            keep_bf16(f"{dst}.ln2_b", f.get_tensor(f"{src}.layer_norm2.bias"))
            fc1_w, fc1_b = pad_vision_fc1(
                f.get_tensor(f"{src}.mlp.fc1.weight"),
                f.get_tensor(f"{src}.mlp.fc1.bias"),
                target_inter=pad_i,
            )
            fc2_w = pad_vision_fc2(f.get_tensor(f"{src}.mlp.fc2.weight"), target_inter=pad_i)
            pack_q4(f"{dst}.fc1", fc1_w)
            keep_bf16(f"{dst}.fc1_b", fc1_b)
            pack_q4(f"{dst}.fc2", fc2_w)
            keep_bf16(f"{dst}.fc2_b", f.get_tensor(f"{src}.mlp.fc2.bias"))

        keep_bf16("vision.post_ln_w", f.get_tensor("visual.vision_model.post_layernorm.weight"))
        keep_bf16("vision.post_ln_b", f.get_tensor("visual.vision_model.post_layernorm.bias"))
        keep_bf16("vision.proj_pre_ln_w", f.get_tensor("mlp_AR.pre_norm.weight"))
        keep_bf16("vision.proj_pre_ln_b", f.get_tensor("mlp_AR.pre_norm.bias"))
        pack_q4("vision.proj_l1", f.get_tensor("mlp_AR.linear_1.weight"))
        keep_bf16("vision.proj_l1_b", f.get_tensor("mlp_AR.linear_1.bias"))
        pack_q4("vision.proj_l2", f.get_tensor("mlp_AR.linear_2.weight"))
        keep_bf16("vision.proj_l2_b", f.get_tensor("mlp_AR.linear_2.bias"))

        pack_q4("llm.embed_tokens", f.get_tensor("model.embed_tokens.weight"))
        for idx in range(cfg.text.num_hidden_layers):
            src = f"model.layers.{idx}"
            dst = f"llm.layers.{idx}"
            keep_bf16(f"{dst}.input_ln_w", f.get_tensor(f"{src}.input_layernorm.weight"))
            qkv_w = torch.cat(
                [
                    f.get_tensor(f"{src}.self_attn.q_proj.weight"),
                    f.get_tensor(f"{src}.self_attn.k_proj.weight"),
                    f.get_tensor(f"{src}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            pack_q4(f"{dst}.qkv", qkv_w)
            pack_q4(f"{dst}.o_proj", f.get_tensor(f"{src}.self_attn.o_proj.weight"))
            keep_bf16(f"{dst}.post_attn_ln_w", f.get_tensor(f"{src}.post_attention_layernorm.weight"))
            up_w = f.get_tensor(f"{src}.mlp.up_proj.weight")
            gate_w = f.get_tensor(f"{src}.mlp.gate_proj.weight")
            interleaved = torch.stack([up_w, gate_w], dim=1).reshape(-1, cfg.text.hidden_size)
            pack_q4(f"{dst}.mlp_up_gate", interleaved)
            pack_q4(f"{dst}.mlp_down", f.get_tensor(f"{src}.mlp.down_proj.weight"))
        keep_bf16("llm.final_norm_w", f.get_tensor("model.norm.weight"))
        pack_q4("llm.lm_head", f.get_tensor("lm_head.weight"))

    save_file(
        out_tensors,
        str(output),
        metadata={
            "format": "hyperflare_sm87_q4_0",
            "model": "PaddlePaddle/PaddleOCR-VL-1.8",
            "vision_mlp_padded_intermediate": str(cfg.vision.padded_intermediate_size),
            "pruned_dead_tensors": str(dead_tensors),
        },
    )
    return output


def load_prepacked_q4_weights(
    prepacked_path: str | Path,
    cfg: PaddleOCRVLConfig,
    *,
    device: torch.device | str = "cuda",
    load_vision: bool = True,
    persistent: bool = False,
) -> PaddleOCRVLWeights:
    """Load offline-packed `paddleocr_vl_18_q4_0.safetensors` directly into device or persistent storage."""
    path = Path(prepacked_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing prepacked Q4_0 safetensors: {path}")
    dev = torch.device(device)

    with safe_open(str(path), framework="pt", device="cpu") as f:
        def get_t(name: str) -> torch.Tensor:
            return _copy_to_persistent(f.get_tensor(name), dev, persistent=persistent)

        def get_q4(prefix: str, out_f: int, in_f: int) -> Q4PackedWeight:
            return Q4PackedWeight(
                qs=get_t(f"{prefix}.qs"),
                scales=get_t(f"{prefix}.scales"),
                out_features=out_f,
                in_features=in_f,
            )

        vision = None
        if load_vision:
            vcfg = cfg.vision
            pad_i = vcfg.padded_intermediate_size
            vis_layers = []
            for idx in range(vcfg.num_hidden_layers):
                p = f"vision.layers.{idx}"
                vis_layers.append(VisionLayerWeights(
                    layer_norm1_weight=get_t(f"{p}.ln1_w"),
                    layer_norm1_bias=get_t(f"{p}.ln1_b"),
                    qkv=get_q4(f"{p}.qkv", 3 * vcfg.hidden_size, vcfg.hidden_size),
                    qkv_bias=get_t(f"{p}.qkv_b"),
                    out_proj=get_q4(f"{p}.out_proj", vcfg.hidden_size, vcfg.hidden_size),
                    out_bias=get_t(f"{p}.out_b"),
                    layer_norm2_weight=get_t(f"{p}.ln2_w"),
                    layer_norm2_bias=get_t(f"{p}.ln2_b"),
                    fc1=get_q4(f"{p}.fc1", pad_i, vcfg.hidden_size),
                    fc1_bias=get_t(f"{p}.fc1_b"),
                    fc2=get_q4(f"{p}.fc2", vcfg.hidden_size, pad_i),
                    fc2_bias=get_t(f"{p}.fc2_b"),
                ))
            vision = VisionWeights(
                patch_weight=get_t("vision.patch_w"),
                patch_bias=get_t("vision.patch_b"),
                position_embedding=get_t("vision.pos_emb"),
                layers=tuple(vis_layers),
                post_layernorm_weight=get_t("vision.post_ln_w"),
                post_layernorm_bias=get_t("vision.post_ln_b"),
                projector_pre_norm_weight=get_t("vision.proj_pre_ln_w"),
                projector_pre_norm_bias=get_t("vision.proj_pre_ln_b"),
                projector_linear_1=get_q4("vision.proj_l1", vcfg.merged_dim, vcfg.merged_dim),
                projector_linear_1_bias=get_t("vision.proj_l1_b"),
                projector_linear_2=get_q4("vision.proj_l2", cfg.text.hidden_size, vcfg.merged_dim),
                projector_linear_2_bias=get_t("vision.proj_l2_b"),
            )

        tcfg = cfg.text
        embed_tokens = get_q4("llm.embed_tokens", tcfg.vocab_size, tcfg.hidden_size)
        dec_layers = []
        for idx in range(tcfg.num_hidden_layers):
            p = f"llm.layers.{idx}"
            dec_layers.append(DecoderLayerWeights(
                input_layernorm_weight=get_t(f"{p}.input_ln_w"),
                qkv=get_q4(f"{p}.qkv", tcfg.qkv_proj_dim, tcfg.hidden_size),
                o_proj=get_q4(f"{p}.o_proj", tcfg.hidden_size, tcfg.q_proj_dim),
                post_attention_layernorm_weight=get_t(f"{p}.post_attn_ln_w"),
                mlp_up_gate=Q4SwiGLUPackedWeight(
                    up_gate_qs=get_t(f"{p}.mlp_up_gate.qs"),
                    up_gate_scales=get_t(f"{p}.mlp_up_gate.scales"),
                    out_features=tcfg.intermediate_size,
                    in_features=tcfg.hidden_size,
                ),
                mlp_down=get_q4(f"{p}.mlp_down", tcfg.hidden_size, tcfg.intermediate_size),
            ))
        final_norm = get_t("llm.final_norm_w")
        lm_head = get_q4("llm.lm_head", tcfg.vocab_size, tcfg.hidden_size)

    _drop_page_cache(path)
    return PaddleOCRVLWeights(
        config=cfg,
        vision=vision,
        embed_tokens=embed_tokens,
        layers=tuple(dec_layers),
        final_norm_weight=final_norm,
        lm_head=lm_head,
        quant_mode="q4_0",
    )


def load_weights(
    snapshot: str | Path,
    cfg: PaddleOCRVLConfig,
    *,
    device: torch.device | str = "cuda",
    quant_mode: QuantMode = "q4_0",
    load_vision: bool = True,
    persistent: bool = False,
    prepacked_path: str | Path | None = None,
    q4_packer: Callable[[torch.Tensor], Q4PackedWeight] = quantize_bf16_to_q4_0_reference,
) -> PaddleOCRVLWeights:
    """Stream `model.safetensors` or prepacked `paddleocr_vl_18_q4_0.safetensors` into SM87 weights."""
    if quant_mode not in ("q4_0", "bf16"):
        raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")

    snapshot = Path(snapshot)
    if prepacked_path is None and quant_mode == "q4_0":
        candidate = snapshot / PREPACKED_Q4_FILENAME
        if candidate.is_file():
            prepacked_path = candidate
    if prepacked_path is not None and quant_mode == "q4_0":
        return load_prepacked_q4_weights(
            prepacked_path, cfg, device=device, load_vision=load_vision, persistent=persistent
        )

    st_path = snapshot / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing checkpoint safetensors file: {st_path}")

    dev = torch.device(device)
    use_q4 = quant_mode == "q4_0"

    def _keep_bf16(t: torch.Tensor) -> torch.Tensor:
        return _copy_to_persistent(t.to(dtype=torch.bfloat16), dev, persistent=persistent)

    def _pack_linear(t: torch.Tensor) -> Q4PackedWeight | torch.Tensor:
        if not use_q4:
            return _keep_bf16(t)
        packed = q4_packer(t.to(dtype=torch.bfloat16).contiguous())
        return Q4PackedWeight(
            qs=_copy_to_persistent(packed.qs, dev, persistent=persistent),
            scales=_copy_to_persistent(packed.scales, dev, persistent=persistent),
            out_features=packed.out_features,
            in_features=packed.in_features,
        )

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        def get(name: str) -> torch.Tensor:
            if is_dead_tensor(name):
                raise RuntimeError(f"Attempted to load pruned dead tensor: {name}")
            return f.get_tensor(name)

        vision = None
        if load_vision:
            patch_w = _keep_bf16(
                get("visual.vision_model.embeddings.patch_embedding.weight").reshape(
                    cfg.vision.hidden_size, cfg.vision.patch_dim
                )
            )
            patch_b = _keep_bf16(get("visual.vision_model.embeddings.patch_embedding.bias"))
            pos_emb = _keep_bf16(get("visual.vision_model.embeddings.position_embedding.weight"))

            vis_layers: list[VisionLayerWeights] = []
            pad_i = cfg.vision.padded_intermediate_size if use_q4 else cfg.vision.intermediate_size
            for idx in range(cfg.vision.num_hidden_layers):
                p = f"visual.vision_model.encoder.layers.{idx}"
                qkv_w = torch.cat(
                    [
                        get(f"{p}.self_attn.q_proj.weight"),
                        get(f"{p}.self_attn.k_proj.weight"),
                        get(f"{p}.self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
                qkv_b = torch.cat(
                    [
                        get(f"{p}.self_attn.q_proj.bias"),
                        get(f"{p}.self_attn.k_proj.bias"),
                        get(f"{p}.self_attn.v_proj.bias"),
                    ],
                    dim=0,
                )
                fc1_w, fc1_b = pad_vision_fc1(
                    get(f"{p}.mlp.fc1.weight"), get(f"{p}.mlp.fc1.bias"), target_inter=pad_i
                )
                fc2_w = pad_vision_fc2(get(f"{p}.mlp.fc2.weight"), target_inter=pad_i)
                vis_layers.append(VisionLayerWeights(
                    layer_norm1_weight=_keep_bf16(get(f"{p}.layer_norm1.weight")),
                    layer_norm1_bias=_keep_bf16(get(f"{p}.layer_norm1.bias")),
                    qkv=_pack_linear(qkv_w),
                    qkv_bias=_keep_bf16(qkv_b),
                    out_proj=_pack_linear(get(f"{p}.self_attn.out_proj.weight")),
                    out_bias=_keep_bf16(get(f"{p}.self_attn.out_proj.bias")),
                    layer_norm2_weight=_keep_bf16(get(f"{p}.layer_norm2.weight")),
                    layer_norm2_bias=_keep_bf16(get(f"{p}.layer_norm2.bias")),
                    fc1=_pack_linear(fc1_w),
                    fc1_bias=_keep_bf16(fc1_b),
                    fc2=_pack_linear(fc2_w),
                    fc2_bias=_keep_bf16(get(f"{p}.mlp.fc2.bias")),
                ))

            vision = VisionWeights(
                patch_weight=patch_w,
                patch_bias=patch_b,
                position_embedding=pos_emb,
                layers=tuple(vis_layers),
                post_layernorm_weight=_keep_bf16(get("visual.vision_model.post_layernorm.weight")),
                post_layernorm_bias=_keep_bf16(get("visual.vision_model.post_layernorm.bias")),
                projector_pre_norm_weight=_keep_bf16(get("mlp_AR.pre_norm.weight")),
                projector_pre_norm_bias=_keep_bf16(get("mlp_AR.pre_norm.bias")),
                projector_linear_1=_pack_linear(get("mlp_AR.linear_1.weight")),
                projector_linear_1_bias=_keep_bf16(get("mlp_AR.linear_1.bias")),
                projector_linear_2=_pack_linear(get("mlp_AR.linear_2.weight")),
                projector_linear_2_bias=_keep_bf16(get("mlp_AR.linear_2.bias")),
            )

        embed_tokens = _pack_linear(get("model.embed_tokens.weight"))
        dec_layers: list[DecoderLayerWeights] = []
        for idx in range(cfg.text.num_hidden_layers):
            p = f"model.layers.{idx}"
            qkv_w = torch.cat(
                [
                    get(f"{p}.self_attn.q_proj.weight"),
                    get(f"{p}.self_attn.k_proj.weight"),
                    get(f"{p}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            up_w = get(f"{p}.mlp.up_proj.weight")
            gate_w = get(f"{p}.mlp.gate_proj.weight")
            if use_q4:
                interleaved = torch.stack([up_w, gate_w], dim=1).reshape(-1, cfg.text.hidden_size)
                packed_ug = _pack_linear(interleaved)
                assert isinstance(packed_ug, Q4PackedWeight)
                mlp_up_gate: Q4SwiGLUPackedWeight | tuple[torch.Tensor, torch.Tensor] = Q4SwiGLUPackedWeight(
                    up_gate_qs=packed_ug.qs,
                    up_gate_scales=packed_ug.scales,
                    out_features=cfg.text.intermediate_size,
                    in_features=cfg.text.hidden_size,
                )
            else:
                mlp_up_gate = (_keep_bf16(up_w), _keep_bf16(gate_w))

            dec_layers.append(DecoderLayerWeights(
                input_layernorm_weight=_keep_bf16(get(f"{p}.input_layernorm.weight")),
                qkv=_pack_linear(qkv_w),
                o_proj=_pack_linear(get(f"{p}.self_attn.o_proj.weight")),
                post_attention_layernorm_weight=_keep_bf16(get(f"{p}.post_attention_layernorm.weight")),
                mlp_up_gate=mlp_up_gate,
                mlp_down=_pack_linear(get(f"{p}.mlp.down_proj.weight")),
            ))

        final_norm = _keep_bf16(get("model.norm.weight"))
        lm_head = _pack_linear(get("lm_head.weight"))

    _drop_page_cache(st_path)
    return PaddleOCRVLWeights(
        config=cfg,
        vision=vision,
        embed_tokens=embed_tokens,
        layers=tuple(dec_layers),
        final_norm_weight=final_norm,
        lm_head=lm_head,
        quant_mode=quant_mode,
    )
