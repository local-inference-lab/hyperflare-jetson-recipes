# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for the Gemma 4 E2B/E4B QAT recipe and Assistant MTP."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_jetson_recipes.recipes import aliases
from hyperflare_jetson_recipes.recipes.gemma4.config import DraftConfig, ModelConfig
from hyperflare_jetson_recipes.recipes.gemma4.pool import page_bytes
from hyperflare_jetson_recipes.recipes.gemma4.recipe import RECIPE

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _has_breeze_cuda() -> bool:
    return RUN_CUDA and torch.cuda.is_available() and importlib.util.find_spec("breeze") is not None


_CUDA_ONLY = pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")


def _e2b_qat_raw() -> dict:
    layer_types = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(35)]
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "tie_word_embeddings": True,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "kv_cache_scheme": None,
            "ignore": ["lm_head", "model.vision_tower.patch_embedder.input_proj"],
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "actorder": None,
                        "group_size": 32,
                        "num_bits": 4,
                        "strategy": "group",
                        "symmetric": True,
                        "type": "int",
                    },
                }
            },
        },
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "vocab_size": 262144,
            "num_hidden_layers": 35,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": None,
            "num_kv_shared_layers": 20,
            "use_double_wide_mlp": True,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "sliding_window": 512,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
    }


def _draft_raw(
    *,
    backbone_hidden: int = 1536,
    hidden: int = 256,
    inter: int = 2048,
    vocab: int = 262144,
    num_centroids: int = 2048,
    top_k: int = 32,
    layer_types: list[str] | None = None,
) -> dict:
    types = layer_types or ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    return {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": backbone_hidden,
        "use_ordered_embeddings": True,
        "num_centroids": num_centroids,
        "centroid_intermediate_top_k": top_k,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "num_hidden_layers": len(types),
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": None,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 512,
            "rms_norm_eps": 1e-6,
            "attention_k_eq_v": False,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "layer_types": types,
            "rope_parameters": _e2b_qat_raw()["text_config"]["rope_parameters"],
        },
    }


def _rms_ref(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        out = out * w.float()
    return out.to(torch.bfloat16)


def _rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos[:, None, :]) + (rot * sin[:, None, :])


def _e2b_snapshot() -> Path | None:
    env = os.environ.get("FLARE_GEMMA4_E2B_SNAPSHOT")
    if not env:
        return None
    p = Path(env)
    return p if (p / "model.safetensors").is_file() else None


def test_gemma4_registered_and_qat_config_parses():
    assert "gemma-4-e2b-qat" in aliases()
    assert "gemma-4-e4b-qat" in aliases()
    assert RECIPE.name == "gemma4"

    cfg = ModelConfig.from_dict(_e2b_qat_raw())
    assert cfg.first_kv_shared_layer == 15
    assert cfg.sliding_donor_layer == 13
    assert cfg.full_donor_layer == 14
    assert cfg.layer_intermediate_size(0) == 6144
    assert cfg.layer_intermediate_size(15) == 12288
    assert cfg.tie_word_embeddings is True
    assert "lm_head" not in cfg.quantization
    assert cfg.quantization["model.language_model.layers.0.self_attn.q_proj"] == {
        "quant_algo": "INT4_PACK_GROUP",
        "group_size": 32,
    }
    assert cfg.quantization["model.language_model.per_layer_model_projection"] == {
        "quant_algo": "INT4_PACK_GROUP",
        "group_size": 32,
    }
    assert "model.language_model.embed_tokens_per_layer" not in cfg.quantization
    # 12 sliding (hd=256) + 3 full (hd=512), kv_heads=1, 128 tok/page, BF16 separate K&V
    assert page_bytes(cfg) == 2_359_296

    e4b_raw = _e2b_qat_raw()
    e4b_raw["text_config"].update(
        hidden_size=2560,
        intermediate_size=10240,
        num_hidden_layers=42,
        num_key_value_heads=2,
        num_kv_shared_layers=18,
        attention_k_eq_v=True,
        use_double_wide_mlp=False,
        layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(42)],
    )
    e4b_cfg = ModelConfig.from_dict(e4b_raw)
    assert e4b_cfg.first_kv_shared_layer == 24
    assert e4b_cfg.layer_has_v_proj(0) is True
    assert e4b_cfg.layer_has_v_proj(5) is False
    assert e4b_cfg.layer_head_dim(5) == 512
    assert e4b_cfg.layer_kv_heads(5) == 2
    assert page_bytes(e4b_cfg) == 7_340_032


def test_gemma4_config_rejects_asymmetric_or_actorder_int4():
    bad_asym = _e2b_qat_raw()
    bad_asym["quantization_config"]["config_groups"]["group_0"]["weights"]["symmetric"] = False
    with pytest.raises(ValueError, match="unsupported compressed-tensors"):
        ModelConfig.from_dict(bad_asym)

    bad_actorder = _e2b_qat_raw()
    bad_actorder["quantization_config"]["config_groups"]["group_0"]["weights"]["actorder"] = "group"
    with pytest.raises(ValueError, match="unsupported compressed-tensors"):
        ModelConfig.from_dict(bad_actorder)


def test_gemma4_draft_config_binds_donor_layers():
    target = ModelConfig.from_dict(_e2b_qat_raw())
    draft = DraftConfig.from_dict(_draft_raw(), target)
    assert draft.use_ordered_embeddings and draft.cluster_size == 128
    assert draft.kv_source_layer(0) == 13
    assert draft.kv_source_layer(3) == 14
    assert RECIPE.parameters.speculation is not None
    assert RECIPE.parameters.speculation.draft_tokens == 5


@_CUDA_ONLY
def test_gemma4_ple_compiled_publish_and_wait_observes_live_dma(tmp_path):
    from b12x.sequence._shared.disk_table import MappedHostAllocation
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.disposable import storage_ranges
    from ignition.preparation.runtime_core import FileSource
    from hyperflare_jetson_recipes.recipes.gemma4.ple import Gemma4PLELookup, Gemma4PLETable, LookaheadInputs

    device = torch.device("cuda:0")
    tokens, num_layers, ple_dim, rows = 8, 4, 16, 100
    width = num_layers * ple_dim
    ple_file = tmp_path / "ple.bin"
    ple_file.write_bytes(bytes(rows * width * 2))

    mailbox = MappedHostAllocation((tokens + 1,), torch.int64, device)
    prefetch = MappedHostAllocation((tokens + 2,), torch.int64, device)
    try:
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.tensor([42], dtype=torch.int64, device=device)
        ready = torch.cuda.Event(external=True)
        ready.record(torch.cuda.current_stream(device))
        table = Gemma4PLETable(
            rows=rows,
            num_layers=num_layers,
            ple_dim=ple_dim,
            embedding_width=width,
            row_bytes=width * 2,
            weights=torch.zeros((tokens, width * 2), dtype=torch.uint8, device=device),
            hashes=torch.full((tokens, 1), -1, dtype=torch.int64, device=device),
            mailbox=mailbox,
            prefetch_mailbox=prefetch,
            ready=ready,
            source=FileSource(ple_file, 0, rows * width * 2),
            sequence=sequence,
            timings=ReadinessTimings.allocate(frame, 1),
        )
        lookup = Gemma4PLELookup(table, tokens).functional()
        assert storage_ranges(table.buffers())
        lookahead = LookaheadInputs.allocate(tokens, 1, device)
        lookahead.lookahead_token_ids[:3].copy_(torch.tensor([5, 999, 12], dtype=torch.int64, device=device))
        lookahead.lookahead_query_lengths[0] = 3

        def step(toks, live, lengths, anchor):
            lookup.publish_lookahead(lookahead, lengths)
            lookup.publish(toks, live)
            return lookup.wait_and_read(anchor)

        compiled = torch.compile(step, fullgraph=True)
        toks = torch.tensor([7, 150, -3, 2, 99, 99, 99, 99], dtype=torch.int64, device=device)
        live = torch.tensor(4, dtype=torch.int32, device=device)
        lengths = torch.tensor([4], dtype=torch.int32, device=device)
        anchor = torch.ones((tokens, 16), dtype=torch.bfloat16, device=device)

        table.weights.copy_(torch.full((tokens, width), 1.5, dtype=torch.bfloat16, device=device).view(torch.uint8))
        out_a = compiled(toks, live, lengths, anchor)
        torch.cuda.synchronize(device)
        assert torch.all(out_a == 1.5)
        assert mailbox.host_view.tolist() == [7, 0, 0, 2, -1, -1, -1, -1, 42]
        assert prefetch.host_view[:3].tolist() == [5, 0, 12]
        assert prefetch.host_view[-2:].tolist() == [3, 42]

        # External DMA overwrite must be observed on subsequent compiled replays.
        table.weights.copy_(torch.full((tokens, width), -2.25, dtype=torch.bfloat16, device=device).view(torch.uint8))
        out_b = compiled(toks, live, lengths, anchor)
        torch.cuda.synchronize(device)
        assert torch.all(out_b == -2.25)

        meta = table.export_metadata()
        assert meta["tables"][0]["encoding"] == "BF16"
        assert meta["tables"][0]["hash"]["method"] == "IDENTITY"
        assert "scales" not in meta["tables"][0]
    finally:
        prefetch.close()
        mailbox.close()


@_CUDA_ONLY
def test_real_gemma4_e2b_qat_layer_int4_parity():
    """Verify Breeze INT4 g=32 matches compressed-tensors dequant on a real checkpoint layer when provided."""
    snap = _e2b_snapshot()
    if snap is None:
        pytest.skip("set FLARE_GEMMA4_E2B_SNAPSHOT to a local Gemma 4 E2B QAT snapshot")

    from safetensors import safe_open
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinear
    from hyperflare_jetson_recipes.components.breeze_weights import BreezeWeightLoader
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession

    device = torch.device("cuda:0")
    prefix = "model.language_model.layers.0.self_attn.q_proj"
    with safe_open(snap / "model.safetensors", framework="pt", device="cpu") as h:
        wp = h.get_tensor(f"{prefix}.weight_packed").to(device)
        ws = h.get_tensor(f"{prefix}.weight_scale").to(device)
    n, pk = wp.shape
    k = pk * 8
    nibbles = torch.stack([((wp >> (4 * i)) & 0xF) - 8 for i in range(8)], dim=-1).reshape(n, k // 32, 32)
    w_ref = (nibbles.to(torch.bfloat16) * ws.unsqueeze(-1)).reshape(n, k)

    manifest = inspect_indexed_checkpoint(snap)
    with BreezeWeightLoader(manifest, device, prefixes=(prefix + ".",), max_rows=64) as loader:
        w_breeze = loader.load_compressed_int4_linear(prefix, group_size=32, temporary=True, max_rows=64)

    with BreezeSession(device, checkpoint="test-e2b-real", workload_schema="test", autotune_effort="off") as session:
        x = torch.randn((8, k), dtype=torch.bfloat16, device=device)
        out = torch.empty((8, n), dtype=torch.bfloat16, device=device)
        op = BreezeLinear(x, w_breeze, out, session=session).functional(session=session)
        session.tune()
        assert (op(x).float() - (x @ w_ref.T).float()).abs().max().item() < 5e-2


@_CUDA_ONLY
def test_gemma4_draft_loader_validates_token_ordering(tmp_path):
    """Verify DraftWeights validates token_ordering permutation/dtype, reorders head, and records gate_up provenance."""
    from safetensors.torch import save_file
    from ignition.preparation import provenance
    from hyperflare_jetson_recipes.recipes.gemma4.weights import DraftWeights

    vocab, hidden, bh, centroids, inter = 256, 64, 128, 8, 128
    target_raw = _e2b_qat_raw()
    target_raw["text_config"].update(
        hidden_size=bh,
        vocab_size=vocab,
        vocab_size_per_layer_input=vocab,
    )
    target = ModelConfig.from_dict(target_raw)
    draft_raw = _draft_raw(
        backbone_hidden=bh,
        hidden=hidden,
        inter=inter,
        vocab=vocab,
        num_centroids=centroids,
        top_k=4,
        layer_types=["sliding_attention"],
    )
    draft_cfg = DraftConfig.from_dict(draft_raw, target)

    def _write_checkpoint(path: Path, ordering: torch.Tensor, raw_head: torch.Tensor | None = None) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(draft_raw))
        head = torch.zeros((vocab, hidden), dtype=torch.bfloat16) if raw_head is None else raw_head
        save_file(
            {
                "pre_projection.weight": torch.zeros((hidden, 2 * bh), dtype=torch.bfloat16),
                "post_projection.weight": torch.zeros((bh, hidden), dtype=torch.bfloat16),
                "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "model.embed_tokens.weight": head,
                "masked_embedding.centroids.weight": torch.zeros((centroids, hidden), dtype=torch.bfloat16),
                "masked_embedding.token_ordering": ordering,
                "model.layers.0.input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "model.layers.0.post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "model.layers.0.pre_feedforward_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "model.layers.0.post_feedforward_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "model.layers.0.layer_scalar": torch.ones((1,), dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_norm.weight": torch.ones((256,), dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.zeros((1024, hidden), dtype=torch.bfloat16),
                "model.layers.0.self_attn.o_proj.weight": torch.zeros((hidden, 1024), dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.zeros((inter, hidden), dtype=torch.bfloat16),
                "model.layers.0.mlp.up_proj.weight": torch.zeros((inter, hidden), dtype=torch.bfloat16),
                "model.layers.0.mlp.down_proj.weight": torch.zeros((hidden, inter), dtype=torch.bfloat16),
            },
            str(path / "model.safetensors"),
        )

    bad_ordering = torch.arange(vocab, dtype=torch.int64)
    bad_ordering[-1] = 0
    _write_checkpoint(tmp_path / "dup", bad_ordering)
    with pytest.raises(ValueError, match="permutation"):
        DraftWeights.load(tmp_path / "dup", draft_cfg, torch.device("cuda:0"))

    _write_checkpoint(tmp_path / "float_ord", torch.arange(vocab, dtype=torch.float32) + 0.5)
    with pytest.raises(ValueError, match="integer dtype"):
        DraftWeights.load(tmp_path / "float_ord", draft_cfg, torch.device("cuda:0"))

    torch.manual_seed(11)
    perm = torch.randperm(vocab, dtype=torch.int64)
    raw_head = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    _write_checkpoint(tmp_path / "good", perm, raw_head=raw_head)
    loaded = DraftWeights.load(tmp_path / "good", draft_cfg, torch.device("cuda:0"))
    assert torch.equal(loaded.head.cpu(), raw_head.index_select(0, perm))
    assert torch.equal(loaded.token_ordering.cpu(), perm)
    gate_up = loaded.layers[0]["gate_up_proj"]
    assert gate_up.shape == (2 * inter, hidden)
    rec = provenance.lookup(gate_up)
    assert rec is not None and len(rec["sources"]) == 2
    assert all(s["concatenation_axis"] == 0 for s in rec["sources"])
    assert [s["tensor"] for s in rec["sources"]] == [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    ]


@_CUDA_ONLY
def test_gemma4_fused_rmsnorm_add_parity_and_compile():
    from hyperflare_jetson_recipes.recipes.gemma4.fused_ops import fused_rmsnorm_add

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    for hidden in (256, 1536, 2560):
        x = torch.randn((6, hidden), dtype=torch.bfloat16, device=device)
        res = torch.randn((6, hidden), dtype=torch.bfloat16, device=device)
        wp = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
        wn = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
        sc = torch.tensor([0.75], dtype=torch.bfloat16, device=device)
        for use_sc in (False, True):
            for use_wn in (False, True):
                h_ref = res + _rms_ref(x, wp)
                if use_sc:
                    h_ref = h_ref * sc
                n_ref = _rms_ref(h_ref, wn) if use_wn else None
                h_got, n_got = fused_rmsnorm_add(
                    x, res, wp, 1e-6, scalar=sc if use_sc else None, w_next=wn if use_wn else None
                )
                assert (h_got.float() - h_ref.float()).abs().max().item() <= 1e-2
                if use_wn:
                    assert n_got is not None and (n_got.float() - n_ref.float()).abs().max().item() <= 2e-2
                else:
                    assert n_got is None

    xc = torch.randn((6, 256), dtype=torch.bfloat16, device=device)
    rc = torch.randn((6, 256), dtype=torch.bfloat16, device=device)
    wpc = torch.randn((256,), dtype=torch.bfloat16, device=device)
    wnc = torch.randn((256,), dtype=torch.bfloat16, device=device)
    hc_none, nc_none = torch.compile(lambda a, b, w: fused_rmsnorm_add(a, b, w, 1e-6), fullgraph=True)(xc, rc, wpc)
    assert nc_none is None and (hc_none.float() - (rc + _rms_ref(xc, wpc)).float()).abs().max().item() <= 1e-2
    hc_both, nc_both = torch.compile(
        lambda a, b, w1, w2: fused_rmsnorm_add(a, b, w1, 1e-6, w_next=w2), fullgraph=True
    )(xc, rc, wpc, wnc)
    assert nc_both is not None and (nc_both.float() - _rms_ref(hc_both, wnc).float()).abs().max().item() <= 2e-2


@_CUDA_ONLY
@pytest.mark.parametrize("has_v,hd,hkv", [(True, 256, 1), (False, 512, 1), (True, 256, 2), (False, 512, 2)])
def test_gemma4_prepared_attention_donor_kv_write_and_compile(has_v: bool, hd: int, hkv: int):
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.gemma4.attention import CacheBindings, PreparedAttention

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    raw = _e2b_qat_raw()
    raw["text_config"].update(
        hidden_size=256,
        head_dim=256,
        global_head_dim=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=hkv,
        num_kv_shared_layers=0,
        attention_k_eq_v=not has_v,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
    )
    cfg = ModelConfig.from_dict(raw)
    layer_idx = 1 if hd == 512 else 0
    h = cfg.heads
    qkv_cols = (h + (2 if has_v else 1) * hkv) * hd
    w_qkv = torch.randn((qkv_cols, 256), dtype=torch.bfloat16, device=device) * 0.05
    w_o = torch.randn((256, h * hd), dtype=torch.bfloat16, device=device) * 0.05
    qw = torch.randn((hd,), dtype=torch.bfloat16, device=device) * 0.25
    kw = torch.randn((hd,), dtype=torch.bfloat16, device=device) * 0.25
    kc = torch.full((4, 128, hkv, hd), 0.25, dtype=torch.bfloat16, device=device)
    vc = torch.full((4, 128, hkv, hd), 0.25, dtype=torch.bfloat16, device=device)
    pool = SimpleNamespace(attention=lambda layer, _cfg: (kc, vc))

    tokens = 6
    src = torch.randn((tokens, 256), dtype=torch.bfloat16, device=device)
    theta = torch.randn((tokens, hd), dtype=torch.float32, device=device)
    cos, sin = theta.cos().to(torch.bfloat16), theta.sin().to(torch.bfloat16)
    slots = torch.tensor([10, 11, -1, 128, 129, -1], dtype=torch.int64, device=device)
    meta = SimpleNamespace(
        page_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=device),
    )
    cb = CacheBindings(slots=slots, lengths=torch.tensor([130], dtype=torch.int32, device=device))

    with BreezeSession(device, checkpoint=f"test-attn-{has_v}-{hd}-{hkv}", autotune_effort="off", default_max_rows=tokens) as session:
        attn = PreparedAttention(
            layer_idx,
            {"qkv_proj": w_qkv, "qkv_has_v": has_v, "o_proj": w_o, "q_norm": qw, "k_norm": kw},
            cfg, src, 1, pool, mode="verify", session=session, name="test.attn", examples={},
        ).functional(session=session)
        session.tune()
        out = torch.compile(lambda s, c, si: attn(s, c, si, metadata=meta, cache_metadata=cb), fullgraph=True)(src, cos, sin)
        assert out.shape == (tokens, 256) and torch.isfinite(out).all()

    qkv_ref = (src.float() @ w_qkv.float().T).to(torch.bfloat16)
    q_raw = qkv_ref[:, : h * hd].reshape(tokens, h, hd)
    k_raw = qkv_ref[:, h * hd : (h + hkv) * hd].reshape(tokens, hkv, hd)
    v_raw = qkv_ref[:, (h + hkv) * hd :].reshape(tokens, hkv, hd) if has_v else k_raw
    q_ref = _rope_ref(_rms_ref(q_raw, qw), cos, sin)
    k_ref = _rope_ref(_rms_ref(k_raw, kw), cos, sin)
    v_ref = _rms_ref(v_raw, None)

    written = {10: 0, 11: 1, 128: 3, 129: 4}
    for slot_i, row_i in written.items():
        torch.testing.assert_close(kc.view(-1, hkv, hd)[slot_i].float(), k_ref[row_i].float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(vc.view(-1, hkv, hd)[slot_i].float(), v_ref[row_i].float(), rtol=3e-2, atol=3e-2)
    keep_mask = torch.ones((kc.numel() // (hkv * hd),), dtype=torch.bool, device=device)
    for slot_i in written:
        keep_mask[slot_i] = False
    assert torch.all(kc.view(-1, hkv, hd)[keep_mask] == 0.25)
    assert torch.all(vc.view(-1, hkv, hd)[keep_mask] == 0.25)

    kv_len = 130
    k_full = kc.view(-1, hkv, hd)[:kv_len].float().repeat_interleave(h // hkv, dim=1)
    v_full = vc.view(-1, hkv, hd)[:kv_len].float().repeat_interleave(h // hkv, dim=1)
    ctx = torch.einsum("hk,khd->hd", torch.softmax(torch.einsum("hd,khd->hk", q_ref[-1].float(), k_full), dim=-1), v_full)
    out_last_ref = (ctx.to(torch.bfloat16).reshape(1, h * hd).float() @ w_o.float().T).to(torch.bfloat16)[0]
    torch.testing.assert_close(out[-1].float(), out_last_ref.float(), rtol=5e-2, atol=5e-2)


@_CUDA_ONLY
def test_gemma4_prepared_attention_shared_kv_query_only():
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.gemma4.attention import CacheBindings, PreparedAttention

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    raw = _e2b_qat_raw()
    raw["text_config"].update(
        hidden_size=256,
        head_dim=256,
        global_head_dim=512,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=1,
        num_kv_shared_layers=1,
        attention_k_eq_v=False,
        layer_types=["sliding_attention", "full_attention", "full_attention"],
        hidden_size_per_layer_input=0,
    )
    cfg = ModelConfig.from_dict(raw)
    kc = torch.randn((2, 128, 1, 512), dtype=torch.bfloat16, device=device) * 0.1
    vc = torch.randn((2, 128, 1, 512), dtype=torch.bfloat16, device=device) * 0.1
    kc_before, vc_before = kc.clone(), vc.clone()
    w_q = torch.randn((8 * 512, 256), dtype=torch.bfloat16, device=device) * 0.05
    w_o = torch.randn((256, 8 * 512), dtype=torch.bfloat16, device=device) * 0.05
    qw = torch.randn((512,), dtype=torch.bfloat16, device=device)
    src = torch.randn((4, 256), dtype=torch.bfloat16, device=device)
    th = torch.randn((4, 512), dtype=torch.float32, device=device)
    cos, sin = th.cos().to(torch.bfloat16), th.sin().to(torch.bfloat16)
    pool = SimpleNamespace(attention=lambda layer, _cfg: (kc, vc))
    meta = SimpleNamespace(
        page_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
    )
    cb = CacheBindings(slots=torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device), lengths=torch.tensor([16], dtype=torch.int32, device=device))

    with BreezeSession(device, checkpoint="test-attn-shared", autotune_effort="off", default_max_rows=4) as session:
        attn = PreparedAttention(
            2, {"q_proj": w_q, "o_proj": w_o, "q_norm": qw}, cfg, src, 1, pool,
            mode="verify", session=session, name="test.attn_shared", examples={},
        ).functional(session=session)
        session.tune()
        out = torch.compile(lambda s, c, si: attn(s, c, si, metadata=meta, cache_metadata=cb), fullgraph=True)(src, cos, sin)

    assert torch.equal(kc, kc_before) and torch.equal(vc, vc_before)
    q_ref = _rope_ref(_rms_ref((src.float() @ w_q.float().T).to(torch.bfloat16).reshape(4, 8, 512), qw), cos, sin)
    k_full = kc.view(-1, 1, 512)[:16].float().repeat_interleave(8, dim=1)
    v_full = vc.view(-1, 1, 512)[:16].float().repeat_interleave(8, dim=1)
    ctx = torch.einsum("hk,khd->hd", torch.softmax(torch.einsum("hd,khd->hk", q_ref[-1].float(), k_full), dim=-1), v_full)
    out_ref = (ctx.to(torch.bfloat16).reshape(1, 8 * 512).float() @ w_o.float().T).to(torch.bfloat16)[0]
    torch.testing.assert_close(out[-1].float(), out_ref.float(), rtol=5e-2, atol=5e-2)


@_CUDA_ONLY
def test_gemma4_fused_draft_shortlist_pair_parity():
    from hyperflare_jetson_recipes.recipes.gemma4.fused_ops import fused_draft_shortlist

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    for nc, cs, tk, sk, scap, hdim in ((32, 128, 8, 64, 30.0, 256), (32, 128, 8, 64, 0.0, 256), (10, 24, 3, 32, 30.0, 200)):
        vocab_s = nc * cs
        head_w = torch.randn((vocab_s, hdim), dtype=torch.bfloat16, device=device) * 0.05
        ordering = torch.randperm(vocab_s, dtype=torch.int64, device=device)
        inv_ord = torch.empty_like(ordering)
        inv_ord[ordering] = torch.arange(vocab_s, dtype=torch.int64, device=device)
        for b in (1, 4):
            hi = torch.randn((b, hdim), dtype=torch.bfloat16, device=device)
            cl = torch.randn((b, nc), dtype=torch.bfloat16, device=device) * 2.0
            sc_got, id_got = fused_draft_shortlist(
                hi, cl, head_w, ordering,
                softcap=scap, num_centroids=nc, cluster_size=cs, top_clusters_k=tk, shortlist_k=sk,
            )
            top_c = torch.topk(cl, tk, dim=-1).indices
            idx = (top_c.unsqueeze(-1) * cs + torch.arange(cs, device=device)).reshape(b, -1)
            w_sel = head_w.index_select(0, idx.reshape(-1)).view(b, tk * cs, hdim)
            ref_logits = torch.bmm(hi.unsqueeze(1), w_sel.transpose(1, 2)).squeeze(1).float()
            ref_vals, _ = torch.topk(ref_logits, sk, dim=-1)
            if scap > 0.0:
                ref_vals = scap * torch.tanh(ref_vals / scap)
            for row_i in range(b):
                ids_row = id_got[row_i]
                assert len(set(ids_row.tolist())) == sk
                exact_dot = head_w.index_select(0, inv_ord[ids_row]).float() @ hi[row_i].float()
                exact_sc = scap * torch.tanh(exact_dot / scap) if scap > 0.0 else exact_dot
                assert (sc_got[row_i] - exact_sc).abs().max().item() < 5e-2
                gs, _ = torch.sort(sc_got[row_i], descending=True)
                rs, _ = torch.sort(ref_vals[row_i], descending=True)
                assert (gs - rs).abs().max().item() < 5e-2


@_CUDA_ONLY
def test_gemma4_bound_separate_projections_match_functional():
    """Bound-mode separate K/V (tied and distinct) and separate gate/up MLP must match functional refs without aliasing."""
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from hyperflare_jetson_recipes.recipes.gemma4.attention import CacheBindings, PreparedAttention
    from hyperflare_jetson_recipes.recipes.gemma4.decoder import PreparedLayer

    device = torch.device("cuda", 0)
    torch.manual_seed(17)
    raw_tied = _e2b_qat_raw()
    raw_tied["text_config"]["attention_k_eq_v"] = True
    cfg_tied = ModelConfig.from_dict(raw_tied)
    raw_sep = _e2b_qat_raw()
    raw_sep["text_config"]["attention_k_eq_v"] = False
    cfg_sep = ModelConfig.from_dict(raw_sep)
    layer_idx = next(i for i in range(cfg_sep.num_layers) if not cfg_sep.is_sliding(i) and not cfg_sep.is_kv_shared(i))
    hd, kv_h, q_h = cfg_sep.layer_head_dim(layer_idx), cfg_sep.layer_kv_heads(layer_idx), cfg_sep.heads

    w_tied = {
        "q_proj": torch.randn((q_h * hd, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.02,
        "k_proj": torch.randn((kv_h * hd, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.02,
        "o_proj": torch.randn((cfg_sep.hidden, q_h * hd), dtype=torch.bfloat16, device=device) * 0.02,
        "q_norm": torch.randn((hd,), dtype=torch.bfloat16, device=device) + 2.0,
        "k_norm": torch.full((hd,), 7.0, dtype=torch.bfloat16, device=device),
    }
    w_separate = {**w_tied, "v_proj": torch.randn((kv_h * hd, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.05}
    src = torch.randn((4, cfg_sep.hidden), dtype=torch.bfloat16, device=device)
    cos = torch.ones((4, hd), dtype=torch.bfloat16, device=device)
    sin = torch.zeros((4, hd), dtype=torch.bfloat16, device=device)
    meta = SimpleNamespace(
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
    )
    cb = CacheBindings(slots=torch.arange(4, dtype=torch.int64, device=device), lengths=torch.tensor([4], dtype=torch.int32, device=device))

    for tag, case_cfg, w_dict, expect_no_v in (("tied", cfg_tied, w_tied, True), ("separate", cfg_sep, w_separate, False)):
        k_cache_b = torch.zeros((4, 128, kv_h, hd), dtype=torch.bfloat16, device=device)
        v_cache_b = torch.zeros((4, 128, kv_h, hd), dtype=torch.bfloat16, device=device)
        k_cache_f, v_cache_f = torch.zeros_like(k_cache_b), torch.zeros_like(v_cache_b)
        pool_b = SimpleNamespace(attention=lambda idx, c, k=k_cache_b, v=v_cache_b: (k, v))
        pool_f = SimpleNamespace(attention=lambda idx, c, k=k_cache_f, v=v_cache_f: (k, v))
        with BreezeSession(device, checkpoint=f"test-bound-{tag}-kv", autotune_effort="off", default_max_rows=16) as session:
            attn_bound = PreparedAttention(
                layer_idx, w_dict, case_cfg, src, 1, pool_b, mode="prefill", session=session, name=f"b_{tag}", examples={}, linear_max_rows=4,
            )
            attn_func = PreparedAttention(
                layer_idx, w_dict, case_cfg, src, 1, pool_f, mode="prefill", session=session, name=f"f_{tag}", examples={}, linear_max_rows=4,
            ).functional(session=session)
            assert (attn_bound.v_proj is None) is expect_no_v
            session.tune()
            out_bound = attn_bound(src, cos, sin, metadata=meta, cache_metadata=cb)
            out_func = attn_func(src, cos, sin, metadata=meta, cache_metadata=cb)
            assert torch.equal(k_cache_b[0, :4], k_cache_f[0, :4])
            assert torch.equal(v_cache_b[0, :4], v_cache_f[0, :4])
            assert not torch.equal(k_cache_b[0, :4], v_cache_b[0, :4])
            assert torch.equal(out_bound, out_func)
            k_ref = _rms_ref((src.float() @ w_dict["k_proj"].float().T).to(torch.bfloat16).unflatten(-1, (kv_h, hd)), w_dict["k_norm"], case_cfg.rms_norm_eps)
            v_w = w_dict["k_proj"] if expect_no_v else w_dict["v_proj"]
            v_ref = _rms_ref((src.float() @ v_w.float().T).to(torch.bfloat16).unflatten(-1, (kv_h, hd)), None, case_cfg.rms_norm_eps)
            assert torch.allclose(k_cache_b[0, :4].float(), k_ref.float(), rtol=2e-2, atol=2e-2)
            assert torch.allclose(v_cache_b[0, :4].float(), v_ref.float(), rtol=2e-2, atol=2e-2)

    inter = cfg_sep.layer_intermediate_size(layer_idx)
    mlp_w = {
        **w_separate,
        "input_layernorm": torch.ones((cfg_sep.hidden,), dtype=torch.bfloat16, device=device),
        "post_attention_layernorm": torch.ones((cfg_sep.hidden,), dtype=torch.bfloat16, device=device),
        "pre_feedforward_layernorm": torch.ones((cfg_sep.hidden,), dtype=torch.bfloat16, device=device),
        "post_feedforward_layernorm": torch.ones((cfg_sep.hidden,), dtype=torch.bfloat16, device=device),
        "gate_proj": torch.randn((inter, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.02,
        "up_proj": torch.randn((inter, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.05,
        "down_proj": torch.randn((cfg_sep.hidden, inter), dtype=torch.bfloat16, device=device) * 0.02,
        "layer_scalar": torch.tensor(1.0, dtype=torch.bfloat16, device=device),
        "per_layer_input_gate": torch.randn((cfg_sep.ple_dim, cfg_sep.hidden), dtype=torch.bfloat16, device=device) * 0.02,
        "per_layer_projection": torch.randn((cfg_sep.hidden, cfg_sep.ple_dim), dtype=torch.bfloat16, device=device) * 0.02,
        "post_per_layer_input_norm": torch.ones((cfg_sep.hidden,), dtype=torch.bfloat16, device=device),
    }
    pool_m = SimpleNamespace(attention=lambda idx, c: (
        torch.zeros((4, 128, kv_h, hd), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 128, kv_h, hd), dtype=torch.bfloat16, device=device),
    ))
    with BreezeSession(device, checkpoint="test-bound-separate-mlp", autotune_effort="off", default_max_rows=16) as session:
        layer_bound = PreparedLayer(
            layer_idx, mlp_w, cfg_sep, src, 1, pool_m, mode="prefill", session=session, name="lb", examples={}, linear_max_rows=4,
        )
        layer_func = PreparedLayer(
            layer_idx, mlp_w, cfg_sep, src, 1, pool_m, mode="prefill", session=session, name="lf", examples={}, linear_max_rows=4,
        ).functional(session=session)
        session.tune()
        act_bound = layer_bound._mlp_activation(src)
        act_func = layer_func._mlp_activation(src)
        assert torch.equal(act_bound, act_func)
        gate_ref = (src.float() @ mlp_w["gate_proj"].float().T).to(torch.bfloat16)
        up_ref = (src.float() @ mlp_w["up_proj"].float().T).to(torch.bfloat16)
        mlp_act_ref = torch.nn.functional.gelu(gate_ref, approximate="tanh") * up_ref
        assert torch.allclose(act_bound.float(), mlp_act_ref.float(), rtol=2e-2, atol=2e-2)
