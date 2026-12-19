# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal SM87 Q2_K16 / Q4_A64 GPTQ Qwen3.5 vision encoder for Ternary Bonsai 2 9B."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import active_core_storage, persistent_copy, persistent_empty

from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87RaggedAttention,
    FA2SM87Workspace,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.vit_q2q4 import (
    Q2K16Linear,
    Q2K16Weight,
    Q4A64Linear,
    Q4A64Weight,
    op_vit_bias_add_inplace_bf16,
    op_vit_rope_pad_72_to_128_bf16,
    quantize_q2_k16_gptq_persistent,
    quantize_q4_a64_gptq_persistent,
)
from hyperflare_jetson_recipes.gguf_reader import GGUFReader

from .config import Bonsai9BVisionConfig

# Single vision2048 graph (512 merged vision tokens: ~704x704 or 960x544, up to 2 images)
# keeps crisp OCR resolution while saving ~38 MiB fixed/graph RAM and ~2x vision encode time on Orin Nano.
FEATURES = 512
PATCHES = 2048
MAX_IMAGES = 2
PATCH_CAPACITIES = (2048,)

# Early visual feature blocks (0..4) + final block (26) stay in Q4_A64 (4.5 bpp);
# middle blocks (5..25) and wide spatial merger (mm.0, mm.2) use Q2_K16 (2.625 bpp) with GPTQ.
Q4_VIT_BLOCKS = frozenset((0, 1, 2, 3, 4, 26))


@dataclass
class Bonsai9BVisionBlockWeights:
    ln1_weight: torch.Tensor                  # F32 [1152]
    ln1_bias: torch.Tensor                    # F32 [1152]
    ln2_weight: torch.Tensor                  # F32 [1152]
    ln2_bias: torch.Tensor                    # F32 [1152]
    attn_qkv: Q2K16Weight | Q4A64Weight       # [3456, 1152]
    attn_qkv_bias: torch.Tensor               # BF16 [3456]
    attn_out: Q2K16Weight | Q4A64Weight       # [1152, 1152]
    attn_out_bias: torch.Tensor               # BF16 [1152]
    ffn_up: Q2K16Weight | Q4A64Weight         # [4304, 1152]
    ffn_up_bias: torch.Tensor                 # BF16 [4304]
    ffn_down: Q2K16Weight | Q4A64Weight       # [1152, 4304]
    ffn_down_bias: torch.Tensor               # BF16 [1152]


@dataclass
class Bonsai9BVisionWeights:
    patch_embd_weight: torch.Tensor           # BF16 [1152, 1536]
    patch_embd_bias: torch.Tensor             # BF16 [1152]
    position_embd_weight: torch.Tensor        # BF16 [2304, 1152]
    blocks: tuple[Bonsai9BVisionBlockWeights, ...]
    post_ln_weight: torch.Tensor              # F32 [1152]
    post_ln_bias: torch.Tensor                # F32 [1152]
    mm_0: Q2K16Weight | Q4A64Weight           # [4608, 4608]
    mm_0_bias: torch.Tensor                   # BF16 [4608]
    mm_2: Q2K16Weight | Q4A64Weight           # [4096, 4608]
    mm_2_bias: torch.Tensor                   # BF16 [4096]
    allocated_bytes: int


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cf, sf = cos.float(), sin.float()
    qf = q.float()
    q_rot = (qf * cf + _rotate_half(qf) * sf).to(q.dtype)
    del qf
    kf = k.float()
    k_rot = (kf * cf + _rotate_half(kf) * sf).to(k.dtype)
    del kf
    return q_rot, k_rot


def _build_gptq_calibration_images(
    device: torch.device,
    *,
    num_images: int = 12,
    side_patches: int = 24,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic multi-scale calibration set (shapes, strokes, gradients, textures)."""
    H = W = side_patches * 16
    y = torch.linspace(-1.0, 1.0, H, device=device)[:, None].expand(H, W)
    x = torch.linspace(-1.0, 1.0, W, device=device)[None, :].expand(H, W)
    gen = torch.Generator(device=device).manual_seed(12345)

    imgs = []
    for k in range(num_images):
        img = torch.zeros((3, H, W), device=device)
        coeffs = torch.randn((3, 3), generator=gen, device=device) * 0.4
        for c in range(3):
            img[c] = coeffs[c, 0] * x + coeffs[c, 1] * y + coeffs[c, 2]
        for _ in range(18):
            cx, cy = (torch.rand(2, generator=gen, device=device) * 1.8 - 0.9).tolist()
            rw, rh = (torch.rand(2, generator=gen, device=device) * 0.45 + 0.03).tolist()
            col = torch.rand(3, generator=gen, device=device) * 2.0 - 1.0
            mask = (torch.abs(x - cx) < rw) & (torch.abs(y - cy) < rh)
            img = torch.where(mask[None], col[:, None, None], img)
        for _ in range(8):
            cx, cy = (torch.rand(2, generator=gen, device=device) * 1.6 - 0.8).tolist()
            rad = (torch.rand(1, generator=gen, device=device) * 0.3 + 0.05).item()
            col = torch.rand(3, generator=gen, device=device) * 2.0 - 1.0
            mask = ((x - cx).pow(2) + (y - cy).pow(2)) < rad * rad
            img = torch.where(mask[None], col[:, None, None], img)
        f1 = 5.0 + k * 4.3
        f2 = 7.0 + k * 3.7
        img = (
            img
            + 0.25 * torch.sin(x * f1 + y * f2)[None]
            + 0.08 * torch.randn((3, H, W), generator=gen, device=device)
        ).clamp(-1.0, 1.0)
        imgs.append(img)

    gh = gw = side_patches
    merge, side = 2, 48
    pos_ids, interp_idx, interp_w = [], [], []

    def iaxis(idx: int, size: int):
        src = idx * (side - 1) / max(1, size - 1)
        fl = int(math.floor(src))
        dist = src - fl
        return (fl, min(fl + 1, side - 1)), (1.0 - dist, 1.0 - abs(dist - 1.0))

    for by in range(gh // merge):
        for bx in range(gw // merge):
            for dy in range(merge):
                for dx in range(merge):
                    row, col = by * merge + dy, bx * merge + dx
                    pos_ids.append((row, col))
                    yi, yw = iaxis(row, gh)
                    xi, xw = iaxis(col, gw)
                    interp_idx.append((yi[0] * side + xi[0], yi[0] * side + xi[1], yi[1] * side + xi[0], yi[1] * side + xi[1]))
                    interp_w.append((yw[0] * xw[0], yw[0] * xw[1], yw[1] * xw[0], yw[1] * xw[1]))

    pos_ids_t = torch.tensor(pos_ids, dtype=torch.int64, device=device)
    interp_idx_t = torch.tensor(interp_idx, dtype=torch.int64, device=device)
    interp_w_t = torch.tensor(interp_w, dtype=torch.float32, device=device)

    packed = []
    for img in imgs:
        p = img.view(3, gh // 2, 2, 16, gw // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).contiguous()
        p = p.view(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(-1, 1536).to(torch.bfloat16).contiguous()
        packed.append(p)
    return packed, pos_ids_t, interp_idx_t, interp_w_t


@torch.no_grad()
def load_vision_weights_q2q4_gptq(
    cfg: Bonsai9BVisionConfig,
    device: torch.device,
    *,
    q4_blocks: frozenset[int] = Q4_VIT_BLOCKS,
    merger_q4: bool = False,
) -> Bonsai9BVisionWeights:
    """Load mmproj GGUF (F16/BF16/Q8_0), calibrate input Hessians block-by-block, and pack persistent Q2_K16/Q4_A64."""
    alloc = 0

    def move_persistent(t: torch.Tensor) -> torch.Tensor:
        nonlocal alloc
        src = t.to(device=device)
        out = persistent_empty(src.shape, src.dtype, device)
        cur = torch.cuda.current_stream(device)
        default = torch.cuda.default_stream(device)
        if cur != default:
            cur.wait_stream(default)
        out.copy_(src)
        alloc += out.nbytes
        return out

    def quantize_proj(w_bf16: torch.Tensor, H: torch.Tensor, name: str, *, use_q4: bool):
        nonlocal alloc
        if use_q4:
            qw = quantize_q4_a64_gptq_persistent(w_bf16, H, name)
        else:
            qw = quantize_q2_k16_gptq_persistent(w_bf16, H, name)
        alloc += qw.nbytes
        return qw

    with GGUFReader(cfg.mmproj_path) as r:
        pw0 = r.read_tensor("v.patch_embd.weight").float()
        pw1 = r.read_tensor("v.patch_embd.weight.1").float()
        patch_w = torch.stack((pw0, pw1), dim=2).reshape(cfg.hidden_size, -1).to(torch.bfloat16).contiguous()
        del pw0, pw1
        patch_embd_weight = move_persistent(patch_w)
        patch_embd_bias = move_persistent(r.read_tensor("v.patch_embd.bias").to(torch.bfloat16))
        position_embd_weight = move_persistent(r.read_tensor("v.position_embd.weight").to(torch.bfloat16))
        post_ln_weight = move_persistent(r.read_tensor("v.post_ln.weight").float())
        post_ln_bias = move_persistent(r.read_tensor("v.post_ln.bias").float())

        calib_imgs, pos_ids, interp_idx, interp_w = _build_gptq_calibration_images(device)
        spatial_dim = cfg.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim))
        freqs = torch.cat(
            (pos_ids[:, 0].float()[:, None] * inv_freq[None, :], pos_ids[:, 1].float()[:, None] * inv_freq[None, :]),
            dim=-1,
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)
        del inv_freq, freqs, emb

        states = []
        for pixels in calib_imgs:
            h = torch.mm(pixels, patch_embd_weight.t())
            op_vit_bias_add_inplace_bf16(h, patch_embd_bias)
            pos_acc = position_embd_weight[interp_idx[:, 0]].float() * interp_w[:, 0:1]
            for c in range(1, 4):
                pos_acc = pos_acc + position_embd_weight[interp_idx[:, c]].float() * interp_w[:, c : c + 1]
            states.append((h + pos_acc.to(torch.bfloat16)).contiguous())
        del calib_imgs, pos_ids, interp_idx, interp_w

        H_h, D, hid, eps = cfg.num_heads, cfg.head_dim, cfg.hidden_size, cfg.eps
        blocks: list[Bonsai9BVisionBlockWeights] = []
        for i in range(cfg.depth):
            p = f"v.blk.{i}."
            ln1_w = move_persistent(r.read_tensor(p + "ln1.weight").float())
            ln1_b = move_persistent(r.read_tensor(p + "ln1.bias").float())
            ln2_w = move_persistent(r.read_tensor(p + "ln2.weight").float())
            ln2_b = move_persistent(r.read_tensor(p + "ln2.bias").float())
            qkv_b = move_persistent(r.read_tensor(p + "attn_qkv.bias").to(torch.bfloat16))
            out_b = move_persistent(r.read_tensor(p + "attn_out.bias").to(torch.bfloat16))
            up_b = move_persistent(r.read_tensor(p + "ffn_up.bias").to(torch.bfloat16))
            dn_b = move_persistent(r.read_tensor(p + "ffn_down.bias").to(torch.bfloat16))

            qkv_bf16 = r.read_tensor(p + "attn_qkv.weight").to(dtype=torch.bfloat16, device=device)
            out_bf16 = r.read_tensor(p + "attn_out.weight").to(dtype=torch.bfloat16, device=device)
            up_bf16 = r.read_tensor(p + "ffn_up.weight").to(dtype=torch.bfloat16, device=device)
            dn_bf16 = r.read_tensor(p + "ffn_down.weight").to(dtype=torch.bfloat16, device=device)

            H_qkv = torch.zeros((hid, hid), dtype=torch.float32, device=device)
            H_out = torch.zeros((hid, hid), dtype=torch.float32, device=device)
            H_up = torch.zeros((hid, hid), dtype=torch.float32, device=device)
            H_dn = torch.zeros((cfg.intermediate_size, cfg.intermediate_size), dtype=torch.float32, device=device)

            next_states = []
            for hidden in states:
                N = hidden.shape[0]
                x = F.layer_norm(hidden.float(), (hid,), ln1_w, ln1_b, eps).to(torch.bfloat16)
                xf = x.float()
                H_qkv.addmm_(xf.t(), xf)
                del xf
                qkv_lin = torch.mm(x, qkv_bf16.t())
                op_vit_bias_add_inplace_bf16(qkv_lin, qkv_b)
                qkv = qkv_lin.view(N, 3, H_h, D)
                q, k = _apply_vision_rope(qkv[:, 0], qkv[:, 1], cos, sin)
                v = qkv[:, 2]
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                ).squeeze(0).transpose(0, 1).reshape(N, hid)
                af = attn.float()
                H_out.addmm_(af.t(), af)
                del af
                out_lin = torch.mm(attn, out_bf16.t())
                op_vit_bias_add_inplace_bf16(out_lin, out_b)
                hidden = hidden + out_lin

                x2 = F.layer_norm(hidden.float(), (hid,), ln2_w, ln2_b, eps).to(torch.bfloat16)
                x2f = x2.float()
                H_up.addmm_(x2f.t(), x2f)
                del x2f
                up_lin = torch.mm(x2, up_bf16.t())
                op_vit_bias_add_inplace_bf16(up_lin, up_b)
                mlp = F.gelu(up_lin, approximate="tanh")
                mf = mlp.float()
                H_dn.addmm_(mf.t(), mf)
                del mf
                dn_lin = torch.mm(mlp, dn_bf16.t())
                op_vit_bias_add_inplace_bf16(dn_lin, dn_b)
                next_states.append((hidden + dn_lin).contiguous())
            states = next_states

            use_q4 = i in q4_blocks
            qkv_w = quantize_proj(qkv_bf16, H_qkv, p + "attn_qkv.weight", use_q4=use_q4)
            out_w = quantize_proj(out_bf16, H_out, p + "attn_out.weight", use_q4=use_q4)
            up_w = quantize_proj(up_bf16, H_up, p + "ffn_up.weight", use_q4=use_q4)
            dn_w = quantize_proj(dn_bf16, H_dn, p + "ffn_down.weight", use_q4=use_q4)
            del qkv_bf16, out_bf16, up_bf16, dn_bf16, H_qkv, H_out, H_up, H_dn

            blocks.append(
                Bonsai9BVisionBlockWeights(
                    ln1_weight=ln1_w,
                    ln1_bias=ln1_b,
                    ln2_weight=ln2_w,
                    ln2_bias=ln2_b,
                    attn_qkv=qkv_w,
                    attn_qkv_bias=qkv_b,
                    attn_out=out_w,
                    attn_out_bias=out_b,
                    ffn_up=up_w,
                    ffn_up_bias=up_b,
                    ffn_down=dn_w,
                    ffn_down_bias=dn_b,
                )
            )

        mm0_b = move_persistent(r.read_tensor("mm.0.bias").to(torch.bfloat16))
        mm2_b = move_persistent(r.read_tensor("mm.2.bias").to(torch.bfloat16))
        mm0_bf16 = r.read_tensor("mm.0.weight").to(dtype=torch.bfloat16, device=device)
        mm2_bf16 = r.read_tensor("mm.2.weight").to(dtype=torch.bfloat16, device=device)

        m_dim = hid * (cfg.spatial_merge_size ** 2)
        H_mm0 = torch.zeros((m_dim, m_dim), dtype=torch.float32, device=device)
        H_mm2 = torch.zeros((m_dim, m_dim), dtype=torch.float32, device=device)
        for hidden in states:
            N = hidden.shape[0]
            merged = F.layer_norm(hidden.float(), (hid,), post_ln_weight, post_ln_bias, eps).to(torch.bfloat16)
            merged = merged.view(N // 4, m_dim)
            mf0 = merged.float()
            H_mm0.addmm_(mf0.t(), mf0)
            del mf0
            m0_lin = torch.mm(merged, mm0_bf16.t())
            op_vit_bias_add_inplace_bf16(m0_lin, mm0_b)
            m1 = F.gelu(m0_lin)
            mf2 = m1.float()
            H_mm2.addmm_(mf2.t(), mf2)
            del mf2, m1, m0_lin
        del states, cos, sin

        mm0_w = quantize_proj(mm0_bf16, H_mm0, "mm.0.weight", use_q4=merger_q4)
        mm2_w = quantize_proj(mm2_bf16, H_mm2, "mm.2.weight", use_q4=merger_q4)
        del mm0_bf16, mm2_bf16, H_mm0, H_mm2
        torch.cuda.empty_cache()
        storage = active_core_storage()
        if storage is not None:
            storage.seal_low_window()

    return Bonsai9BVisionWeights(
        patch_embd_weight=patch_embd_weight,
        patch_embd_bias=patch_embd_bias,
        position_embd_weight=position_embd_weight,
        blocks=tuple(blocks),
        post_ln_weight=post_ln_weight,
        post_ln_bias=post_ln_bias,
        mm_0=mm0_w,
        mm_0_bias=mm0_b,
        mm_2=mm2_w,
        mm_2_bias=mm2_b,
        allocated_bytes=alloc,
    )


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        # Pack the 12 MiB FP32 pixel upload buffer into PersistentTensorArena (0 B PyTorch 20 MiB slab slack).
        pixel_values = persistent_empty((PATCHES, 1536), torch.float32, device)
        pixel_values.zero_()
        return cls(
            pixel_values,
            zeros((PATCHES, 4), torch.int64),
            zeros((PATCHES, 4), torch.float32),
            zeros((PATCHES, 2), torch.int64),
            zeros(2, torch.int32),
            zeros(1, torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros(1, torch.int64),
            zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def _make_vit_linear(w: Q2K16Weight | Q4A64Weight, workspace: PTQ1Workspace, bias: torch.Tensor):
    if isinstance(w, Q4A64Weight):
        return Q4A64Linear(w, workspace=workspace, bias=bias)
    return Q2K16Linear(w, workspace=workspace, bias=bias)


class PreparedBonsai9BVision:
    """Captured Qwen3.5 27-block ViT + merger on SM87 using Q2_K16/Q4_A64 and vendored FA2SM87 ragged FA2."""

    def __init__(
        self,
        config: Bonsai9BVisionConfig,
        weights: Bonsai9BVisionWeights,
        *,
        capacity: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
    ):
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("vision patch capacity must be positive and divisible by 4")
        self.config = config
        self.weights = weights
        self.capacity = capacity
        self.device = device

        spatial_dim = config.head_dim // 2  # 36
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))

        # Pad head_dim 72 -> 128 for vendored SM87 FA2 ragged attention with exact sm_scale = 1 / sqrt(72).
        self.padded_head_dim = 128
        self.head_pad = self.padded_head_dim - config.head_dim
        self.fa2_ragged = FA2SM87RaggedAttention(
            num_qo_heads=config.num_heads,
            num_kv_heads=config.num_heads,
            head_dim=self.padded_head_dim,
            max_tokens=capacity,
            batch_size=1,
            workspace=fi_ws,
            causal=False,
            sm_scale=1.0 / math.sqrt(config.head_dim),
        )

        self.block_ops = []
        for blk in weights.blocks:
            self.block_ops.append(
                {
                    "w": blk,
                    "qkv": _make_vit_linear(blk.attn_qkv, ptq1_ws, blk.attn_qkv_bias),
                    "out": _make_vit_linear(blk.attn_out, ptq1_ws, blk.attn_out_bias),
                    "ffn_up": _make_vit_linear(blk.ffn_up, ptq1_ws, blk.ffn_up_bias),
                    "ffn_down": _make_vit_linear(blk.ffn_down, ptq1_ws, blk.ffn_down_bias),
                }
            )

        self.mm_0 = _make_vit_linear(weights.mm_0, ptq1_ws, weights.mm_0_bias)
        self.mm_2 = _make_vit_linear(weights.mm_2, ptq1_ws, weights.mm_2_bias)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.fa2_ragged.scratch_tensors()

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        cfg = self.config
        w = self.weights
        N = self.capacity
        H = cfg.num_heads
        D = cfg.head_dim

        hidden = torch.mm(pixels.to(torch.bfloat16), w.patch_embd_weight.t())
        op_vit_bias_add_inplace_bf16(hidden, w.patch_embd_bias)
        pos_acc = (
            w.position_embd_weight[metadata.interpolation_indices[:, 0]].float()
            * metadata.interpolation_weights[:, 0:1]
        )
        for corner in range(1, 4):
            pos_acc = pos_acc + (
                w.position_embd_weight[metadata.interpolation_indices[:, corner]].float()
                * metadata.interpolation_weights[:, corner : corner + 1]
            )
        hidden = hidden + pos_acc.to(torch.bfloat16)
        del pos_acc

        freqs_h = metadata.position_ids[:, 0].float()[:, None] * self.inv_freq[None, :]
        freqs_w = metadata.position_ids[:, 1].float()[:, None] * self.inv_freq[None, :]
        freqs = torch.cat((freqs_h, freqs_w), dim=-1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().contiguous()
        sin = emb.sin().contiguous()
        del freqs_h, freqs_w, freqs, emb

        self.fa2_ragged.plan_device(metadata.cu_seqlens)
        hid = cfg.hidden_size
        mlp_chunk = 1024 if N > 1024 else N

        for ops in self.block_ops:
            blk = ops["w"]
            x = F.layer_norm(hidden.float(), (hid,), blk.ln1_weight, blk.ln1_bias, cfg.eps).to(torch.bfloat16)
            q_pad = torch.empty((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            k_pad = torch.empty((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            q_raw = ops["qkv"].project_slice(x, 0, hid, apply_bias=False)
            op_vit_rope_pad_72_to_128_bf16(q_raw, blk.attn_qkv_bias[:hid].contiguous(), cos, sin, q_pad, True)
            del q_raw
            k_raw = ops["qkv"].project_slice(x, hid, 2 * hid, apply_bias=False)
            op_vit_rope_pad_72_to_128_bf16(k_raw, blk.attn_qkv_bias[hid : 2 * hid].contiguous(), cos, sin, k_pad, True)
            del k_raw
            v_raw = ops["qkv"].project_slice(x, 2 * hid, 3 * hid, apply_bias=False)
            del x
            v_pad = torch.empty((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            op_vit_rope_pad_72_to_128_bf16(v_raw, blk.attn_qkv_bias[2 * hid : 3 * hid].contiguous(), cos, sin, v_pad, False)
            del v_raw
            attn_pad = torch.empty((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            self.fa2_ragged(q_pad, k_pad, v_pad, metadata.cu_seqlens, attn_pad, already_planned=True)
            del q_pad, k_pad, v_pad
            attn_flat = attn_pad[:, :, :D].reshape(N, hid).contiguous()
            del attn_pad
            hidden = hidden + ops["out"](attn_flat)
            del attn_flat

            if mlp_chunk < N:
                mlp_outs = []
                for start in range(0, N, mlp_chunk):
                    end = min(start + mlp_chunk, N)
                    x2 = F.layer_norm(
                        hidden[start:end].float(), (hid,), blk.ln2_weight, blk.ln2_bias, cfg.eps
                    ).to(torch.bfloat16)
                    mlp = F.gelu(ops["ffn_up"](x2), approximate="tanh")
                    del x2
                    mlp_outs.append(ops["ffn_down"](mlp))
                    del mlp
                hidden = hidden + torch.cat(mlp_outs, dim=0)
                del mlp_outs
            else:
                x2 = F.layer_norm(hidden.float(), (hid,), blk.ln2_weight, blk.ln2_bias, cfg.eps).to(torch.bfloat16)
                mlp = F.gelu(ops["ffn_up"](x2), approximate="tanh")
                del x2
                hidden = hidden + ops["ffn_down"](mlp)
                del mlp

        merged = F.layer_norm(hidden.float(), (hid,), w.post_ln_weight, w.post_ln_bias, cfg.eps).to(torch.bfloat16)
        merged = merged.view(N // 4, hid * 4)
        merged = F.gelu(self.mm_0(merged))
        result = self.mm_2(merged)

        output_rows = torch.arange(N // 4, device=self.device)
        result = result.masked_fill((output_rows >= metadata.num_patches // 4)[:, None], 0)
        return result


class PreparedVisionGeneration:
    """Validate/sanitize uploaded patches, run PreparedBonsai9BVision, and publish features."""

    def __init__(self, encoder: PreparedBonsai9BVision, inputs: VisionInputs, state, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def __call__(self):
        self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < e.config.num_position_embeddings))).all()
        valid &= (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < PATCHES))).all()
        errors = (~valid).to(torch.int32)
        m = VisionMetadata(
            torch.where(valid & live[:, None], indices, 0),
            torch.where(valid & live[:, None], weights, 0.0),
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        output = e(torch.where(valid & live[:, None], pixels.to(torch.bfloat16), 0.0), m)
        live_features = m.num_patches // 4
        feature_live = torch.arange(capacity // 4, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, live_features, errors)
        del output
        return errors
