# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q4_0 NaViT (27-layer SigLIP-SO400M) and mlp_AR visual encoder for PaddleOCR-VL-1.8.

Consumes Helios `PATCH_MERGE_IMAGE_PREPARATION` and `BRACKETED_IMAGE_LAYOUT` uploads:
- Extracts single-frame `[P, 588]` patches from temporal-duplicated `[P, 1176]` uploads.
- Computes `27x27` bilinear position interpolation on GPU via `op_vision_pos_interp_add_bf16`.
- Applies fused QKV bias, 2D split-half NeoX RoPE (`dim=36, theta=10000`), and `D=72 -> 128`
  zero-padding in `op_vit_qkv_rope2d_pad_bf16`, followed by `FA2SM87RaggedAttention(sm_scale=72^-0.5)`
  reusing four preallocated attention slabs across all 27 layers.
- Runs `4304 -> 4352` zero-padded MLP blocks with `gelu_pytorch_tanh` in chunks, then
  `post_layernorm` -> `mlp_AR.pre_norm` (before `2x2` spatial merge) -> `linear_1` -> exact `erf` GELU -> `linear_2`.
- Records per-feature `(h_m, w_m, max_dim, is_start)` into `grid_meta` for on-GPU 3D MRoPE.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy, persistent_empty

from hyperflare_jetson_recipes.components.paddleocr_sm87 import (
    op_vision_pos_interp_add_bf16,
    op_vision_record_grid_meta,
    op_vit_qkv_rope2d_pad_bf16,
)

from .config import DEFAULT_PATCH_CAPACITIES, VisionConfig
from .weights import Q4PackedWeight, VisionWeights, dequantize_q4_0_reference

MAX_IMAGES = 4


@dataclass(frozen=True)
class VisionInputs:
    """Helios `BRACKETED_IMAGE_LAYOUT` upload buffers (`packing.rs::merged_grid_upload`)."""

    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_pixel_values: torch.Tensor    # float32 [max_patches, 1176]
    vision_position_ids: torch.Tensor    # int64   [max_patches, 2]
    vision_cu_seqlens: torch.Tensor      # int32   [2]
    vision_num_patches: torch.Tensor     # int32   [1]
    vision_num_features: torch.Tensor    # int32   [1]
    vision_feature_offset: torch.Tensor  # int32   [1]

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        max_patches: int = max(DEFAULT_PATCH_CAPACITIES),
        patch_features: int = 1176,
    ) -> VisionInputs:
        if device.type == "cuda":
            pixels = persistent_empty((max_patches, patch_features), torch.float32, device)
            pixels.zero_()
            positions = persistent_empty((max_patches, 2), torch.int64, device)
            positions.zero_()
        else:
            pixels = torch.zeros((max_patches, patch_features), dtype=torch.float32, device=device)
            positions = torch.zeros((max_patches, 2), dtype=torch.int64, device=device)
        return cls(
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros((1,), dtype=torch.int64, device=device),
            vision_pixel_values=pixels,
            vision_position_ids=positions,
            vision_cu_seqlens=torch.zeros((2,), dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_num_features=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def _make_q4_or_bf16_linear(
    weight: Q4PackedWeight | torch.Tensor,
    bias: torch.Tensor | None,
    *,
    ptq1_ws,
    use_cuda_q4: bool,
):
    if isinstance(weight, Q4PackedWeight) and use_cuda_q4:
        from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear

        return Q4Linear(
            weight.qs,
            weight.scales,
            weight.out_features,
            weight.in_features,
            workspace=ptq1_ws,
            bias=bias,
        )

    def _cpu_or_bf16_linear(x: torch.Tensor) -> torch.Tensor:
        w = dequantize_q4_0_reference(weight).to(device=x.device, dtype=x.dtype) if isinstance(weight, Q4PackedWeight) else weight
        return F.linear(x, w, bias)

    return _cpu_or_bf16_linear


class PreparedPaddleOCRVision:
    """Captured SM87 (and CPU-testable) 27-layer NaViT + mlp_AR vision encoder for one patch capacity."""

    def __init__(
        self,
        config: VisionConfig,
        weights: VisionWeights,
        *,
        capacity: int,
        ptq1_ws=None,
        fi_ws=None,
        device: torch.device | str = "cuda",
        mlp_chunk_patches: int = 256,
    ):
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError(f"Vision patch capacity must be a positive multiple of 4, got {capacity}")
        self.config = config
        self.weights = weights
        self.capacity = capacity
        self.device = torch.device(device)
        self.mlp_chunk_patches = min(capacity, mlp_chunk_patches)
        self.padded_head_dim = config.fa2_padded_head_dim  # 128

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim // 2, 2, dtype=torch.float32) / (config.head_dim // 2)))
        if self.device.type == "cuda":
            self.inv_freq = persistent_copy(inv_freq.to(self.device))
            self.grid_hw_buf = persistent_empty((2,), torch.int32, self.device)
            self.grid_hw_buf.zero_()
            from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87RaggedAttention

            self.fa2_ragged = FA2SM87RaggedAttention(
                num_qo_heads=config.num_attention_heads,
                num_kv_heads=config.num_attention_heads,
                head_dim=self.padded_head_dim,
                max_tokens=capacity,
                batch_size=1,
                workspace=fi_ws,
                causal=False,
                sm_scale=config.attn_scale,
            )
        else:
            self.inv_freq = inv_freq.to(self.device)
            self.grid_hw_buf = torch.zeros((2,), dtype=torch.int32, device=self.device)
            self.fa2_ragged = None

        use_cuda_q4 = self.device.type == "cuda" and ptq1_ws is not None
        self.layer_ops = tuple(
            {
                "qkv": _make_q4_or_bf16_linear(lw.qkv, None, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "out": _make_q4_or_bf16_linear(lw.out_proj, lw.out_bias, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "fc1": _make_q4_or_bf16_linear(lw.fc1, lw.fc1_bias, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
                "fc2": _make_q4_or_bf16_linear(lw.fc2, lw.fc2_bias, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4),
            }
            for lw in weights.layers
        )
        self.proj_l1 = _make_q4_or_bf16_linear(
            weights.projector_linear_1, weights.projector_linear_1_bias, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4
        )
        self.proj_l2 = _make_q4_or_bf16_linear(
            weights.projector_linear_2, weights.projector_linear_2_bias, ptq1_ws=ptq1_ws, use_cuda_q4=use_cuda_q4
        )

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        base: tuple[torch.Tensor, ...] = (self.grid_hw_buf,)
        if self.fa2_ragged is not None:
            return (*base, *self.fa2_ragged.scratch_tensors())
        return base

    def extract_single_frame_patches(self, pixels: torch.Tensor) -> torch.Tensor:
        """Accept either `[P, 1176]` (Helios PatchMerge temporal-duplicate) or `[P, 588]` single-frame patches."""
        n = pixels.shape[0]
        if pixels.shape[1] == self.config.bracketed_patch_features:
            return pixels.view(n, 3, 2, self.config.patch_size * self.config.patch_size)[:, :, 0, :].reshape(
                n, self.config.patch_dim
            ).contiguous()
        if pixels.shape[1] == self.config.patch_dim:
            return pixels.contiguous()
        raise ValueError(
            f"Expected vision_pixel_values width 1176 or 588, got {pixels.shape[1]}"
        )

    def _ragged_attention(
        self,
        q_pad: torch.Tensor,
        k_pad: torch.Tensor,
        v_pad: torch.Tensor,
        cu_seqlens: torch.Tensor,
        num_patches: torch.Tensor,
        attn_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n, h, d_pad = q_pad.shape
        if self.fa2_ragged is not None:
            if attn_pad is None:
                attn_pad = torch.empty((n, h, d_pad), dtype=torch.bfloat16, device=self.device)
            self.fa2_ragged(q_pad, k_pad, v_pad, cu_seqlens, attn_pad, already_planned=True)
            return attn_pad[:, :, : self.config.head_dim].reshape(n, self.config.hidden_size).contiguous()

        live = max(0, min(int(num_patches.item()), n))
        out = torch.zeros((n, h, self.config.head_dim), dtype=torch.bfloat16, device=self.device)
        if live > 0:
            q = q_pad[:live, :, : self.config.head_dim].transpose(0, 1).float()
            k = k_pad[:live, :, : self.config.head_dim].transpose(0, 1).float()
            v = v_pad[:live, :, : self.config.head_dim].transpose(0, 1).float()
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.config.attn_scale
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v).transpose(0, 1).to(torch.bfloat16)
            out[:live].copy_(attn)
        return out.reshape(n, self.config.hidden_size).contiguous()

    def forward(
        self,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[capacity, 1176|588]` patches into `[capacity // 4, 1024]` language-model features."""
        cfg = self.config
        w = self.weights
        n = self.capacity
        hid = cfg.hidden_size
        h_heads = cfg.num_attention_heads

        patches_588 = self.extract_single_frame_patches(pixel_values[:n]).to(torch.bfloat16)
        hidden = F.linear(patches_588, w.patch_weight, w.patch_bias)
        op_vision_pos_interp_add_bf16(
            hidden, w.position_embedding, position_ids[:n], self.grid_hw_buf, num_patches, cfg.pos_grid_side
        )

        if self.fa2_ragged is not None:
            self.fa2_ragged.plan_device(cu_seqlens)

        q_pad = torch.empty((n, h_heads, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
        k_pad = torch.empty((n, h_heads, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
        v_pad = torch.empty((n, h_heads, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
        attn_pad = torch.empty((n, h_heads, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
        for idx, lw in enumerate(w.layers):
            ops = self.layer_ops[idx]
            x1 = F.layer_norm(hidden, (hid,), lw.layer_norm1_weight, lw.layer_norm1_bias, cfg.layer_norm_eps)
            qkv = ops["qkv"](x1)
            del x1
            op_vit_qkv_rope2d_pad_bf16(
                qkv, lw.qkv_bias, position_ids[:n], self.inv_freq, num_patches, q_pad, k_pad, v_pad
            )
            del qkv
            attn_flat = self._ragged_attention(q_pad, k_pad, v_pad, cu_seqlens, num_patches, attn_pad=attn_pad)
            hidden.add_(ops["out"](attn_flat))
            del attn_flat

            for start in range(0, n, self.mlp_chunk_patches):
                end = min(start + self.mlp_chunk_patches, n)
                x2 = F.layer_norm(
                    hidden[start:end], (hid,), lw.layer_norm2_weight, lw.layer_norm2_bias, cfg.layer_norm_eps
                )
                mlp = F.gelu(ops["fc1"](x2), approximate="tanh")
                del x2
                hidden[start:end].add_(ops["fc2"](mlp))
                del mlp
        del q_pad, k_pad, v_pad, attn_pad

        hidden = F.layer_norm(hidden, (hid,), w.post_layernorm_weight, w.post_layernorm_bias, cfg.layer_norm_eps)
        pre_merged = F.layer_norm(
            hidden, (hid,), w.projector_pre_norm_weight, w.projector_pre_norm_bias, cfg.projector_pre_norm_eps
        )
        merged = pre_merged.view(n // 4, cfg.merged_dim)
        proj = F.gelu(self.proj_l1(merged), approximate="none")
        result = self.proj_l2(proj)

        output_rows = torch.arange(n // 4, device=self.device)
        result = result.masked_fill((output_rows >= num_patches // 4)[:, None], 0)
        return result

    __call__ = forward


class PreparedVisionGeneration:
    """Validate bracketed vision uploads, run NaViT + mlp_AR, record 3D MRoPE metadata, and publish features."""

    def __init__(
        self,
        encoder: PreparedPaddleOCRVision,
        inputs: VisionInputs,
        state,
        grid_meta: torch.Tensor,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.grid_meta = grid_meta
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= i.vision_num_features == features
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < capacity))).all()
        errors = (~valid).to(torch.int32)

        safe_pixels = torch.where(valid & live[:, None], pixels, 0.0)
        safe_pos = torch.where(valid & live[:, None], positions, 0)
        safe_cu = torch.where(valid, i.vision_cu_seqlens, 0)
        safe_count = torch.where(valid, count, 0)

        output = e(safe_pixels, safe_pos, safe_cu, safe_count)
        live_features = safe_count // 4
        feature_live = torch.arange(capacity // 4, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64

        op_vision_record_grid_meta(
            safe_pos, e.grid_hw_buf, safe_count, s.feature_slot, offset, errors, self.grid_meta
        )
        self.publish(output, live_features, errors)
        return errors

    __call__ = forward
