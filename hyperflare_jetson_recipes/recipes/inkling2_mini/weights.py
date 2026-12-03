# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load text-only Inkling-2-Mini QAD weights: native packed PTQ1_0 experts + Q4_0 attn/embed/head."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    from .vision import Inkling2VisionWeights

from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    _inkling2_ext,
    _sync_default_stream_if_needed,
    quantize_bf16_to_q4_0_persistent,
)

from .config import Inkling2MiniConfig

CONTROLLER_STREAMS = ("attn", "k", "v", "mlp")


def _drop_page_cache(path: Path) -> None:
    """Advise Linux to evict shard pages from unified-memory page cache after loading."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


@weight_container(("qs", "scales"))
@dataclass
class Q4Weight:
    name: str
    qs: torch.Tensor       # persistent int32 [N * (K // 32) * 4]
    scales: torch.Tensor   # persistent float16 [N * (K // 32)]
    out_features: int
    in_features: int

    @property
    def nbytes(self) -> int:
        return int(self.qs.nbytes + self.scales.nbytes)


@weight_container(("down", "forget_gain"))
@dataclass
class GateControllerWeights:
    down: torch.Tensor         # BF16 [gate_rank, 2*H]
    forget_gain: torch.Tensor  # BF16 [2*H, gate_rank] = cat([forget, gain], dim=0)

    @property
    def nbytes(self) -> int:
        return int(self.down.nbytes + self.forget_gain.nbytes)


@weight_container(("q", "k", "v", "mlp"))
@dataclass
class LayerControllers:
    q: GateControllerWeights
    k: GateControllerWeights
    v: GateControllerWeights
    mlp: GateControllerWeights

    @property
    def nbytes(self) -> int:
        return self.q.nbytes + self.k.nbytes + self.v.nbytes + self.mlp.nbytes


@weight_container((
    "attn_query", "mlp_query", "input_norms", "mlp_norm",
    "wq_gate", "wk_dv", "wv_dv", "wo_ud",
    "wr_sink", "q_l2_clip", "rel_l2_clip", "rpb_rows",
    "k_sconv_static", "v_sconv_static", "k_sconv_proj", "v_sconv_proj",
    "attn_sconv", "mlp_sconv",
    "router_w", "router_bias",
    "w13_weight", "w2_weight", "fwht128_signs_in", "fwht128_signs_down",
    "controllers",
))
@dataclass
class Inkling2MiniLayerWeights:
    index: int
    is_local: bool
    attn_query: torch.Tensor | None       # FP32 [1 or 3, H] pre-scaled by H^-0.5 (None for layer 0)
    mlp_query: torch.Tensor               # FP32 [1, H] pre-scaled by H^-0.5
    input_norms: tuple[torch.Tensor, ...] # (attn_norm,) if local else (q_norm, k_norm, v_norm), FP32 [H]
    mlp_norm: torch.Tensor                # FP32 [H]

    # Attention Q4_0 projections (wq_du and gate_attn fused along output rows -> [6144, 2304])
    wq_gate: Q4Weight
    wk_dv: Q4Weight
    wv_dv: Q4Weight
    wo_ud: Q4Weight

    # Small native-precision attention weights (wr_du [H_q*d_rel, H] + sink_proj [H_q, H] fused along rows)
    wr_sink: torch.Tensor                 # BF16 [H_q * (d_rel + 1), H]
    q_l2_clip: torch.Tensor               # FP32 [H_q, D]
    rel_l2_clip: torch.Tensor             # FP32 [H_q, d_rel]
    rpb_rows: torch.Tensor                # BF16 [rel_extent, d_rel] (transposed from [d_rel, rel_extent])

    # KV short conv: static (local) or dynamic (global)
    k_sconv_static: torch.Tensor          # FP32 [C_kv, 4] if local else FP32 [4, C_kv]
    v_sconv_static: torch.Tensor          # FP32 [C_kv, 4] if local else FP32 [4, C_kv]
    k_sconv_proj: torch.Tensor | None     # BF16 [H_kv * 4, H] if global else None
    v_sconv_proj: torch.Tensor | None     # BF16 [H_kv * 4, H] if global else None

    # Output short convs (always static)
    attn_sconv: torch.Tensor              # FP32 [H, 4]
    mlp_sconv: torch.Tensor               # FP32 [H, 4]

    # MoE router + natively packed block_ptq1_0 experts with FWHT-128 signs
    router_w: torch.Tensor                # BF16 [E, H] (checkpoint-native BF16; saves 13.5 MiB & 2x DRAM)
    router_bias: torch.Tensor             # FP32 [E]
    w13_weight: torch.Tensor              # uint8 [E, 2*I, (H//128)*28]
    w2_weight: torch.Tensor               # uint8 [E, H, (I//128)*28]
    fwht128_signs_in: torch.Tensor        # FP32 [H]
    fwht128_signs_down: torch.Tensor      # FP32 [I]

    # Loop controllers (present for core_start <= index < core_end)
    controllers: LayerControllers | None


@weight_container((
    "qkv", "context_kv", "o_proj", "mlp_up_gate", "mlp_down",
    "q_norm", "k_norm", "dflare_norm", "input_layernorm", "post_attention_layernorm",
))
@dataclass
class DSparkLayerWeights:
    index: int
    qkv: Q4Weight
    context_kv: Q4Weight
    o_proj: Q4Weight
    mlp_up_gate: Q4Weight  # interleaved (up row 2r, gate row 2r+1) for Q4SwiGLU
    mlp_down: Q4Weight
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    dflare_norm: torch.Tensor
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor

    @property
    def nbytes(self) -> int:
        return int(
            self.qkv.nbytes + self.context_kv.nbytes + self.o_proj.nbytes
            + self.mlp_up_gate.nbytes + self.mlp_down.nbytes
            + self.q_norm.nbytes + self.k_norm.nbytes + self.dflare_norm.nbytes
            + self.input_layernorm.nbytes + self.post_attention_layernorm.nbytes
        )


@weight_container(("embedding", "state_weight", "context_weight", "bias", "folded_head", "folded_bias", "context_norm"))
@dataclass
class DSparkRecurrentWeights:
    embedding: Q4Weight         # Q4_0 [valid_vocab, markov_rank]
    state_weight: torch.Tensor  # BF16 [3*rank, 2*rank]
    context_weight: torch.Tensor  # BF16 [3*rank, 2*H]
    bias: torch.Tensor          # FP32 [3*rank]
    folded_head: Q4Weight       # Q4_0 [valid_vocab, markov_rank] = unembed @ hidden_out.weight
    folded_bias: torch.Tensor   # BF16 [valid_vocab] = unembed @ hidden_out.bias
    context_norm: torch.Tensor  # FP32 [H]

    @property
    def nbytes(self) -> int:
        return int(
            self.embedding.nbytes + self.state_weight.nbytes + self.context_weight.nbytes
            + self.bias.nbytes + self.folded_head.nbytes + self.folded_bias.nbytes
            + self.context_norm.nbytes
        )


@weight_container(("alpha", "mask_embedding", "norm", "context_k_norms", "layers", "recurrent"))
@dataclass
class DSparkWeights:
    alpha: torch.Tensor           # BF16 [num_layers + 1, num_taps], softmax-normalized along -1
    mask_embedding: torch.Tensor  # BF16 [H]
    norm: torch.Tensor            # FP32 [H]
    context_k_norms: torch.Tensor # FP32 [num_layers, head_dim]
    layers: tuple[DSparkLayerWeights, ...]
    recurrent: DSparkRecurrentWeights

    @property
    def nbytes(self) -> int:
        return int(
            self.alpha.nbytes + self.mask_embedding.nbytes + self.norm.nbytes
            + self.context_k_norms.nbytes + sum(l.nbytes for l in self.layers)
            + self.recurrent.nbytes
        )


def _fold_and_pack_recurrent_head(
    unembed_cpu_bf16: torch.Tensor,
    hidden_out_cpu_bf16: torch.Tensor,
    hidden_bias_cpu_bf16: torch.Tensor,
    device: torch.device,
    chunk_rows: int = 8192,
) -> tuple[Q4Weight, torch.Tensor]:
    """Fold unembed @ hidden_out in FP64 on GPU in row chunks and pack directly to persistent Q4_0."""
    V, H = int(unembed_cpu_bf16.shape[0]), int(unembed_cpu_bf16.shape[1])
    R = int(hidden_out_cpu_bf16.shape[1])
    if R % 32 != 0:
        raise ValueError(f"DSpark markov_rank={R} must be divisible by 32 for Q4_0")
    nb32_per_row = R // 32
    nb32 = V * nb32_per_row
    qs = persistent_empty((nb32 * 4,), torch.int32, device)
    scales = persistent_empty((nb32,), torch.float16, device)
    folded_bias = persistent_empty((V,), torch.bfloat16, device)
    _sync_default_stream_if_needed(device)
    ext = _inkling2_ext()

    proj_f64 = hidden_out_cpu_bf16.to(device=device, dtype=torch.float64)
    bias_f64 = hidden_bias_cpu_bf16.to(device=device, dtype=torch.float64)
    for start in range(0, V, chunk_rows):
        end = min(start + chunk_rows, V)
        src = unembed_cpu_bf16[start:end].to(device=device, dtype=torch.float64)
        w_chunk = (src @ proj_f64).to(torch.bfloat16).contiguous()
        b_chunk = (src @ bias_f64).to(torch.bfloat16).contiguous()
        b0, b1 = start * nb32_per_row, end * nb32_per_row
        ext.quantize_bf16_to_q4_0(w_chunk, qs[b0 * 4 : b1 * 4], scales[b0:b1])
        folded_bias[start:end].copy_(b_chunk)
        del src, w_chunk, b_chunk
    del proj_f64, bias_f64
    return Q4Weight("dspark.recurrent.folded_head", qs, scales, out_features=V, in_features=R), folded_bias


def _load_dspark(
    snapshot: Path,
    cfg: Inkling2MiniConfig,
    unembed_cpu_bf16: torch.Tensor,
    device: torch.device,
) -> DSparkWeights:
    from safetensors import safe_open

    dc = cfg.draft
    if dc is None:
        raise ValueError("DSpark requested, but snapshot has no mtp_config / mtp.safetensors")
    mtp_path = snapshot / "mtp.safetensors"
    with safe_open(str(mtp_path), framework="pt", device="cpu") as f:
        fuse = f.get_tensor("fuse_weight").float()
        alpha = _persist(fuse.softmax(dim=-1).to(torch.bfloat16).float(), device, torch.float32)
        mask_embedding = _persist(f.get_tensor("mask_embed"), device, torch.bfloat16)
        norm = _persist(f.get_tensor("norm.weight"), device, torch.float32)

        k_ctx_norms = []
        layers: list[DSparkLayerWeights] = []
        for i in range(dc.num_layers):
            pre = f"layers.{i}"
            q = f.get_tensor(f"{pre}.self_attn.q_proj.weight")
            k = f.get_tensor(f"{pre}.self_attn.k_proj.weight")
            v = f.get_tensor(f"{pre}.self_attn.v_proj.weight")
            qkv = _pack_q4_gpu(torch.cat((q, k, v), dim=0), device, f"dspark.{pre}.qkv")
            del q, k, v

            kc = f.get_tensor(f"{pre}.self_attn.k_proj_ctx.weight")
            vc = f.get_tensor(f"{pre}.self_attn.v_proj_ctx.weight")
            ctx_kv = _pack_q4_gpu(torch.cat((kc, vc), dim=0), device, f"dspark.{pre}.context_kv")
            del kc, vc

            o_proj = _pack_q4_gpu(f.get_tensor(f"{pre}.self_attn.o_proj.weight"), device, f"dspark.{pre}.o_proj")

            # Q4SwiGLU expects interleaved (up row 2r, gate row 2r+1)!
            gate = f.get_tensor(f"{pre}.mlp.gate_proj.weight")
            up = f.get_tensor(f"{pre}.mlp.up_proj.weight")
            up_gate = torch.stack((up, gate), dim=1).reshape(2 * up.shape[0], up.shape[1])
            mlp_up_gate = _pack_q4_gpu(up_gate, device, f"dspark.{pre}.mlp_up_gate")
            del gate, up, up_gate

            mlp_down = _pack_q4_gpu(f.get_tensor(f"{pre}.mlp.down_proj.weight"), device, f"dspark.{pre}.mlp_down")

            q_norm = _persist(f.get_tensor(f"{pre}.self_attn.q_norm.weight"), device, torch.float32)
            k_norm = _persist(f.get_tensor(f"{pre}.self_attn.k_norm.weight"), device, torch.float32)
            k_ctx_norms.append(f.get_tensor(f"{pre}.self_attn.k_norm_ctx.weight").float())
            dflare_norm = _persist(f.get_tensor(f"{pre}.dflare_norm.weight"), device, torch.float32)
            in_norm = _persist(f.get_tensor(f"{pre}.input_layernorm.weight"), device, torch.float32)
            post_norm = _persist(f.get_tensor(f"{pre}.post_attention_layernorm.weight"), device, torch.float32)
            layers.append(DSparkLayerWeights(
                index=i, qkv=qkv, context_kv=ctx_kv, o_proj=o_proj,
                mlp_up_gate=mlp_up_gate, mlp_down=mlp_down,
                q_norm=q_norm, k_norm=k_norm, dflare_norm=dflare_norm,
                input_layernorm=in_norm, post_attention_layernorm=post_norm,
            ))

        context_k_norms = _persist(torch.stack(k_ctx_norms, dim=0), device, torch.float32)

        rank = dc.markov_rank
        w1_cpu = f.get_tensor("markov_head.markov_w1.weight")[: cfg.valid_vocabulary]
        emb_q4 = _pack_q4_chunked(w1_cpu, device, "dspark.recurrent.embedding")
        del w1_cpu

        rnn_w = f.get_tensor("markov_head.rnn_proj.weight")
        state_w = _persist(rnn_w[:, : 2 * rank].contiguous(), device, torch.bfloat16)
        ctx_w = _persist(rnn_w[:, 2 * rank :].contiguous(), device, torch.bfloat16)
        del rnn_w
        rnn_bias = _persist(f.get_tensor("markov_head.rnn_proj.bias"), device, torch.float32)
        ctx_norm = _persist(f.get_tensor("markov_head.dflare_norm.weight"), device, torch.float32)

        hidden_out_w = f.get_tensor("markov_head.hidden_out.weight")
        hidden_out_b = f.get_tensor("markov_head.hidden_out.bias")
        folded_head, folded_bias = _fold_and_pack_recurrent_head(
            unembed_cpu_bf16, hidden_out_w, hidden_out_b, device,
        )
        del hidden_out_w, hidden_out_b

    _drop_page_cache(mtp_path)
    return DSparkWeights(
        alpha=alpha,
        mask_embedding=mask_embedding,
        norm=norm,
        context_k_norms=context_k_norms,
        layers=tuple(layers),
        recurrent=DSparkRecurrentWeights(
            embedding=emb_q4,
            state_weight=state_w,
            context_weight=ctx_w,
            bias=rnn_bias,
            folded_head=folded_head,
            folded_bias=folded_bias,
            context_norm=ctx_norm,
        ),
    )


def _pack_q4_chunked(
    w_cpu_bf16: torch.Tensor,
    device: torch.device,
    name: str,
    chunk_rows: int = 16384,
) -> Q4Weight:
    """Pack a large CPU BF16 matrix [N, K] into persistent Q4_0 in row chunks to bound peak VRAM."""
    N, K = int(w_cpu_bf16.shape[0]), int(w_cpu_bf16.shape[1])
    if K % 32 != 0:
        raise ValueError(f"{name}: K={K} must be divisible by 32")
    nb32_per_row = K // 32
    nb32 = N * nb32_per_row
    qs = persistent_empty((nb32 * 4,), torch.int32, device)
    scales = persistent_empty((nb32,), torch.float16, device)
    _sync_default_stream_if_needed(device)
    ext = _inkling2_ext()
    for start in range(0, N, chunk_rows):
        end = min(start + chunk_rows, N)
        chunk = w_cpu_bf16[start:end].to(device=device, dtype=torch.bfloat16, non_blocking=False).contiguous()
        b0, b1 = start * nb32_per_row, end * nb32_per_row
        ext.quantize_bf16_to_q4_0(chunk, qs[b0 * 4 : b1 * 4], scales[b0:b1])
        del chunk
    return Q4Weight(name=name, qs=qs, scales=scales, out_features=N, in_features=K)


def _pack_q4_gpu(w_cpu: torch.Tensor, device: torch.device, name: str) -> Q4Weight:
    w_gpu = w_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
    qs, scales = quantize_bf16_to_q4_0_persistent(w_gpu)
    out_f, in_f = int(w_gpu.shape[0]), int(w_gpu.shape[1])
    del w_gpu
    return Q4Weight(name=name, qs=qs, scales=scales, out_features=out_f, in_features=in_f)


def _persist(t: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    g = t.to(device=device, dtype=dtype if dtype is not None else t.dtype).contiguous()
    p = persistent_copy(g)
    del g
    return p


@dataclass
class Inkling2MiniWeights:
    config: Inkling2MiniConfig
    embed: Q4Weight
    unembed: Q4Weight
    embed_norm: torch.Tensor              # FP32 [H]
    final_norm: torch.Tensor              # FP32 [H]
    output_query: torch.Tensor            # FP32 [1, H] pre-scaled by H^-0.5
    cross_pass_queries_t: torch.Tensor    # FP32 [H, 4 * core_layers] pre-scaled by H^-0.5
    layers: tuple[Inkling2MiniLayerWeights, ...]
    dspark: DSparkWeights | None = None
    vision: Inkling2VisionWeights | None = None

    @property
    def allocated_bytes(self) -> int:
        total = (
            self.embed.nbytes
            + self.unembed.nbytes
            + self.embed_norm.nbytes
            + self.final_norm.nbytes
            + self.output_query.nbytes
            + self.cross_pass_queries_t.nbytes
            + (0 if self.dspark is None else self.dspark.nbytes)
            + (0 if self.vision is None else self.vision.allocated_bytes)
        )
        for lw in self.layers:
            total += (
                (0 if lw.attn_query is None else lw.attn_query.nbytes)
                + lw.mlp_query.nbytes
                + sum(t.nbytes for t in lw.input_norms)
                + lw.mlp_norm.nbytes
                + lw.wq_gate.nbytes + lw.wk_dv.nbytes + lw.wv_dv.nbytes + lw.wo_ud.nbytes
                + lw.wr_sink.nbytes + lw.q_l2_clip.nbytes + lw.rel_l2_clip.nbytes + lw.rpb_rows.nbytes
                + lw.k_sconv_static.nbytes + lw.v_sconv_static.nbytes
                + (0 if lw.k_sconv_proj is None else lw.k_sconv_proj.nbytes)
                + (0 if lw.v_sconv_proj is None else lw.v_sconv_proj.nbytes)
                + lw.attn_sconv.nbytes + lw.mlp_sconv.nbytes
                + lw.router_w.nbytes + lw.router_bias.nbytes
                + lw.w13_weight.nbytes + lw.w2_weight.nbytes
                + lw.fwht128_signs_in.nbytes + lw.fwht128_signs_down.nbytes
                + (0 if lw.controllers is None else lw.controllers.nbytes)
            )
        return int(total)

    @classmethod
    def load(cls, snapshot: Path, device: torch.device, *, load_dspark: bool = False, load_vision: bool = False) -> Inkling2MiniWeights:
        from safetensors import safe_open

        snapshot = Path(snapshot).resolve()
        cfg = Inkling2MiniConfig.from_snapshot(snapshot)
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        weight_map: dict[str, str] = index["weight_map"]

        H = cfg.hidden
        inv_sqrt_h = H ** -0.5

        dspark_weights: DSparkWeights | None = None
        vision_weights: Inkling2VisionWeights | None = None
        frozen_path = snapshot / weight_map["model.llm.embed.weight"]
        with safe_open(str(frozen_path), framework="pt", device="cpu") as f_frozen:
            embed_cpu = f_frozen.get_tensor("model.llm.embed.weight")[: cfg.valid_vocabulary]
            embed = _pack_q4_chunked(embed_cpu, device, "model.llm.embed.weight")
            del embed_cpu

            unembed_cpu = f_frozen.get_tensor("model.llm.unembed.weight")[: cfg.valid_vocabulary]
            unembed = _pack_q4_chunked(unembed_cpu, device, "model.llm.unembed.weight")
            if load_dspark:
                dspark_weights = _load_dspark(snapshot, cfg, unembed_cpu, device)
            del unembed_cpu

            embed_norm = _persist(f_frozen.get_tensor("model.llm.embed_norm.weight"), device, torch.float32)
            final_norm = _persist(f_frozen.get_tensor("model.llm.norm.weight"), device, torch.float32)
            out_q_cpu = f_frozen.get_tensor("model.llm.attn_res.output_query").float().reshape(1, H) * inv_sqrt_h
            output_query = _persist(out_q_cpu, device, torch.float32)

            # Cross-pass queries: 4 streams (attn, k, v, mlp) for each core layer (core_start..core_end-1)
            cp_q = f_frozen.get_tensor("model.llm.middle_cycle_cross_pass_queries").float()
            cp_kv = f_frozen.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float()
            core_layers = cfg.loop.core_end - cfg.loop.core_start
            q_blocks = []
            for k in range(core_layers):
                s = 2 * k
                q_blocks.append(torch.stack((cp_q[s], cp_kv[s], cp_kv[s + 1], cp_q[s + 1]), dim=0))
            cp_all = torch.cat(q_blocks, dim=0) * inv_sqrt_h  # [4 * core_layers, H]
            cross_pass_queries_t = _persist(cp_all.t().contiguous(), device, torch.float32)
            del cp_q, cp_kv, q_blocks, cp_all

            # Load per-layer non-expert tensors from model-frozen.safetensors
            layer_frozen: list[dict[str, object]] = []
            for l in range(cfg.layers):
                prefix = f"model.llm.layers.{l}"
                local = cfg.is_local(l)

                attn_q = None
                if l > 0:
                    aq = f_frozen.get_tensor(f"model.llm.attn_res.attn_queries.{l - 1}").float()
                    aq = aq.reshape(-1, H) * inv_sqrt_h
                    attn_q = _persist(aq, device, torch.float32)
                mq = f_frozen.get_tensor(f"model.llm.attn_res.mlp_queries.{l}").float().reshape(1, H) * inv_sqrt_h
                mlp_q = _persist(mq, device, torch.float32)

                if local:
                    in_norms = (_persist(f_frozen.get_tensor(f"{prefix}.attn_norm.weight"), device, torch.float32),)
                else:
                    in_norms = (
                        _persist(f_frozen.get_tensor(f"{prefix}.q_input_norm.weight"), device, torch.float32),
                        _persist(f_frozen.get_tensor(f"{prefix}.k_input_norm.weight"), device, torch.float32),
                        _persist(f_frozen.get_tensor(f"{prefix}.v_input_norm.weight"), device, torch.float32),
                    )
                mlp_norm = _persist(f_frozen.get_tensor(f"{prefix}.mlp_norm.weight"), device, torch.float32)

                # Fuse wq_du [3072, 2304] + gate_attn [3072, 2304] -> single Q4Weight [6144, 2304]
                wq_cpu = f_frozen.get_tensor(f"{prefix}.attn.wq_du.weight")
                ga_cpu = f_frozen.get_tensor(f"{prefix}.attn.gate_attn.weight")
                wq_gate_cpu = torch.cat((wq_cpu, ga_cpu), dim=0)
                wq_gate = _pack_q4_gpu(wq_gate_cpu, device, f"{prefix}.attn.wq_gate")
                del wq_cpu, ga_cpu, wq_gate_cpu

                wk_dv = _pack_q4_gpu(f_frozen.get_tensor(f"{prefix}.attn.wk_dv.weight"), device, f"{prefix}.attn.wk_dv")
                wv_dv = _pack_q4_gpu(f_frozen.get_tensor(f"{prefix}.attn.wv_dv.weight"), device, f"{prefix}.attn.wv_dv")
                wo_ud = _pack_q4_gpu(f_frozen.get_tensor(f"{prefix}.attn.wo_ud.weight"), device, f"{prefix}.attn.wo_ud")

                wr_du_cpu = f_frozen.get_tensor(f"{prefix}.attn.wr_du.weight")
                sink_cpu = f_frozen.get_tensor(f"{prefix}.attn.attn_sink_proj.weight")
                wr_sink = _persist(torch.cat((wr_du_cpu, sink_cpu), dim=0), device, torch.bfloat16)
                del wr_du_cpu, sink_cpu
                q_l2_clip = _persist(f_frozen.get_tensor(f"{prefix}.attn.q_l2_clip.scale"), device, torch.float32)
                rel_l2_clip = _persist(f_frozen.get_tensor(f"{prefix}.attn.rel_l2_clip.scale"), device, torch.float32)
                rpb_raw = f_frozen.get_tensor(f"{prefix}.attn.rel_logits_proj.proj")  # [d_rel, rel_extent]
                rpb_rows = _persist(rpb_raw.t().contiguous(), device, torch.bfloat16)

                if local:
                    k_sc_s = _persist(f_frozen.get_tensor(f"{prefix}.attn.k_sconv.weight").squeeze(1), device, torch.float32)
                    v_sc_s = _persist(f_frozen.get_tensor(f"{prefix}.attn.v_sconv.weight").squeeze(1), device, torch.float32)
                    k_sc_p = v_sc_p = None
                else:
                    k_sc_s = _persist(f_frozen.get_tensor(f"{prefix}.attn.k_sconv.static_w"), device, torch.float32)
                    v_sc_s = _persist(f_frozen.get_tensor(f"{prefix}.attn.v_sconv.static_w"), device, torch.float32)
                    k_sc_p = _persist(f_frozen.get_tensor(f"{prefix}.attn.k_sconv.weight_proj"), device, torch.bfloat16)
                    v_sc_p = _persist(f_frozen.get_tensor(f"{prefix}.attn.v_sconv.weight_proj"), device, torch.bfloat16)

                attn_sconv = _persist(f_frozen.get_tensor(f"{prefix}.attn_sconv.weight").squeeze(1), device, torch.float32)
                mlp_sconv = _persist(f_frozen.get_tensor(f"{prefix}.mlp_sconv.weight").squeeze(1), device, torch.float32)
                router_w = _persist(f_frozen.get_tensor(f"{prefix}.mlp.gate.weight"), device, torch.bfloat16)
                router_bias = _persist(f_frozen.get_tensor(f"{prefix}.mlp.gate.bias"), device, torch.float32)

                controllers = None
                if cfg.loop.core_start <= l < cfg.loop.core_end:
                    gates = []
                    for sname in CONTROLLER_STREAMS:
                        cpre = f"{prefix}.controllers.{sname}"
                        down = _persist(f_frozen.get_tensor(f"{cpre}.down_weight"), device, torch.bfloat16)
                        forget = f_frozen.get_tensor(f"{cpre}.forget_weight")
                        gain = f_frozen.get_tensor(f"{cpre}.gain_weight")
                        fg = _persist(torch.cat((forget, gain), dim=0), device, torch.bfloat16)
                        gates.append(GateControllerWeights(down=down, forget_gain=fg))
                    controllers = LayerControllers(*gates)

                layer_frozen.append(dict(
                    index=l, is_local=local, attn_query=attn_q, mlp_query=mlp_q,
                    input_norms=in_norms, mlp_norm=mlp_norm,
                    wq_gate=wq_gate, wk_dv=wk_dv, wv_dv=wv_dv, wo_ud=wo_ud,
                    wr_sink=wr_sink, q_l2_clip=q_l2_clip, rel_l2_clip=rel_l2_clip,
                    rpb_rows=rpb_rows,
                    k_sconv_static=k_sc_s, v_sconv_static=v_sc_s, k_sconv_proj=k_sc_p, v_sconv_proj=v_sc_p,
                    attn_sconv=attn_sconv, mlp_sconv=mlp_sconv,
                    router_w=router_w, router_bias=router_bias, controllers=controllers,
                ))
            if load_vision:
                if cfg.vision is None:
                    raise ValueError("Vision requested, but config.json has no vision_config")
                from .vision import load_vision_weights_q4
                vision_weights = load_vision_weights_q4(f_frozen, cfg.vision, device)

        _drop_page_cache(frozen_path)

        # Stream natively packed block_ptq1_0 expert shards one layer at a time (zero re-quantization!)
        layers: list[Inkling2MiniLayerWeights] = []
        for l in range(cfg.layers):
            prefix = f"model.llm.layers.{l}.mlp.experts"
            shard_path = snapshot / weight_map[f"{prefix}.w13_weight"]
            with safe_open(str(shard_path), framework="pt", device="cpu") as f_exp:
                w13 = _persist(f_exp.get_tensor(f"{prefix}.w13_weight"), device, torch.uint8)
                w2 = _persist(f_exp.get_tensor(f"{prefix}.w2_weight"), device, torch.uint8)
                s_in = _persist(f_exp.get_tensor(f"{prefix}.fwht128_signs_in"), device, torch.float32)
                s_dn = _persist(f_exp.get_tensor(f"{prefix}.fwht128_signs_down"), device, torch.float32)
            _drop_page_cache(shard_path)
            layers.append(Inkling2MiniLayerWeights(
                **layer_frozen[l],
                w13_weight=w13,
                w2_weight=w2,
                fwht128_signs_in=s_in,
                fwht128_signs_down=s_dn,
            ))

        return cls(
            config=cfg,
            embed=embed,
            unembed=unembed,
            embed_norm=embed_norm,
            final_norm=final_norm,
            output_query=output_query,
            cross_pass_queries_t=cross_pass_queries_t,
            layers=tuple(layers),
            dspark=dspark_weights,
            vision=vision_weights,
        )
