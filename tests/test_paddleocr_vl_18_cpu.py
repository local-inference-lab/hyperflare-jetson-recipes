# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unmocked unit tests for the PaddleOCR-VL-1.8 SM87 recipe."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace

from google.protobuf import json_format
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.planning import Gpu, plan
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature

from hyperflare_jetson_recipes.components import paddleocr_sm87
from hyperflare_jetson_recipes.components.paddleocr_sm87 import (
    build_cpp_cflags,
    build_cuda_cflags,
    op_compute_mrope_positions,
    op_llm_qkv_mrope3d_kv_write,
    op_llm_qkv_rope1d_delta_kv_write,
    op_vision_pos_interp_add_bf16,
    op_vision_record_grid_meta,
    op_vit_qkv_rope2d_pad_bf16,
)
from hyperflare_jetson_recipes.components.runtime_helpers import SingleTableBatchInputs
from hyperflare_jetson_recipes.recipes import aliases, recipes, resolve
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18 import (
    CO_RESIDENT_PATCH_CAPACITIES,
    DEFAULT_PATCH_CAPACITIES,
    MODEL_ID,
    PAGE_TOKENS,
    RECIPE,
    REVISION,
    DecoderLayerWeights,
    PaddleOCRVLConfig,
    PaddleOCRVLWeights,
    Q4SwiGLUPackedWeight,
    TextConfig,
    VisionConfig,
    VisionLayerWeights,
    VisionWeights,
    dequantize_q4_0_reference,
    is_dead_tensor,
    load_prepacked_q4_weights,
    load_weights,
    pack_prepacked_q4_weights,
    pad_vision_fc1,
    pad_vision_fc2,
    quantize_bf16_to_q4_0_reference,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.bootstrap import (
    PreparationConfig,
    _checkpoint_identity_payload,
    _compute_vmm_va_budgets,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.config import IMAGE_TOKEN_ID
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.contract import (
    frontend as build_contract_frontend,
    prepare as prepare_contract,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.decoder import PreparedPaddleOCRDecoder
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.frontend import (
    BRACKETED_CHAT_TEMPLATE,
    prepare as prepare_frontend_settings,
    runtime_assets,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.pool import (
    ContinuationPool,
    continuation_layout,
    page_bytes,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.recipe import (
    CO_RESIDENT_GRAPH_BYTES,
    CO_RESIDENT_VISION_BYTES,
    CO_RESIDENT_VISION_SLOT_BYTES,
    DEFAULT_GRAPH_BYTES,
    PaddleOCRVLParameters,
    VISION_BYTES,
    VISION_SLOT_BYTES,
)
from hyperflare_jetson_recipes.recipes.paddleocr_vl_18.vision import (
    PreparedPaddleOCRVision,
    VisionInputs,
)


def _pearson_r(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).to(torch.float64)
    bf = b.reshape(-1).to(torch.float64)
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = am.norm() * bm.norm()
    if float(denom.item()) == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float((torch.dot(am, bm) / denom).clamp(-1.0, 1.0).item())


def _write_minimal_snapshot_metadata(tmp_path: Path) -> Path:
    """Create PaddleOCR-VL-1.8 metadata files for pure-CPU tests."""
    config = {
        "architectures": ["PaddleOCRVLForConditionalGeneration"],
        "model_type": "paddleocr_vl",
        "vocab_size": 103424,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000,
        "rope_is_neox_style": True,
        "rope_scaling": {"mrope_section": [16, 24, 24], "type": "default"},
        "hidden_act": "silu",
        "use_bias": False,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "eos_token_id": 2,
        "image_token_id": 100295,
        "vision_start_token_id": 101305,
        "vision_end_token_id": 101306,
        "video_token_id": 101307,
        "vision_config": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 384,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "layer_norm_eps": 1e-6,
            "hidden_act": "gelu_pytorch_tanh",
        },
    }
    preproc = {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "max_pixels": 1003520,
        "min_pixels": 112896,
        "merge_size": 2,
        "patch_size": 14,
        "resample": 3,
        "rescale_factor": 1.0 / 255.0,
        "temporal_patch_size": 1,
    }
    tok_cfg = {
        "clean_up_tokenization_spaces": False,
        "eos_token": "</s>",
        "bos_token": "<s>",
        "cls_token": "<|begin_of_sentence|>",
        "unk_token": "<unk>",
        "pad_token": "<unk>",
        "added_tokens_decoder": {
            "2": {"content": "</s>", "special": True},
            "100295": {"content": "<|IMAGE_PLACEHOLDER|>", "special": True},
            "101305": {"content": "<|IMAGE_START|>", "special": True},
            "101306": {"content": "<|IMAGE_END|>", "special": True},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(preproc), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return tmp_path


def test_recipe_registration_and_resolution(tmp_path: Path):
    assert RECIPE in recipes()
    assert "paddleocr-vl-1.8" in aliases()
    resolved = resolve("paddleocr-vl-1.8")
    assert resolved.recipe.name == "paddleocr_vl_18"
    assert resolved.checkpoint.repository == MODEL_ID
    assert resolved.checkpoint.revision == REVISION
    assert RECIPE.parameters.max_concurrency == 1
    assert RECIPE.parameters.compiled_forwards is False
    assert RECIPE.sampling_defaults.top_k == 1
    assert dict(RECIPE.sampling_defaults.ranges) == {}

    snap = _write_minimal_snapshot_metadata(tmp_path)
    resolved_dir = resolve(str(snap))
    assert resolved_dir.recipe.name == "paddleocr_vl_18"


def test_config_geometry_and_validation(tmp_path: Path):
    snap = _write_minimal_snapshot_metadata(tmp_path)
    cfg = PaddleOCRVLConfig.load(snap)
    assert cfg.vision.hidden_size == 1152
    assert cfg.vision.head_dim == 72
    assert cfg.vision.intermediate_size == 4304
    assert cfg.vision.padded_intermediate_size == 4352
    assert cfg.vision.patch_dim == 588
    assert cfg.vision.bracketed_patch_features == 1176
    assert cfg.vision.merged_dim == 4608
    assert cfg.vision.num_positions == 729

    assert cfg.text.hidden_size == 1024
    assert cfg.text.hidden == 1024
    assert cfg.text.q_proj_dim == 2048
    assert cfg.text.kv_proj_dim == 256
    assert cfg.text.qkv_proj_dim == 2560
    assert cfg.text.kv_bytes_per_token("fp8") == 9_216
    assert cfg.text.kv_bytes_per_token("bf16") == 18_432
    with pytest.raises(ValueError, match="Unsupported kv_dtype"):
        cfg.text.kv_bytes_per_token("k4v8")  # type: ignore[arg-type]

    bad_dir = tmp_path / "bad_mrope"
    bad_dir.mkdir()
    _write_minimal_snapshot_metadata(bad_dir)
    bad_cfg = json.loads((bad_dir / "config.json").read_text(encoding="utf-8"))
    bad_cfg["rope_scaling"]["mrope_section"] = [20, 20, 24]
    (bad_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="mrope_section"):
        PaddleOCRVLConfig.load(bad_dir)


def test_dead_weight_pruning_and_active_param_budget():
    assert is_dead_tensor("visual.vision_model.embeddings.packing_position_embedding.weight")
    assert is_dead_tensor("visual.vision_model.head.probe")
    assert is_dead_tensor("visual.vision_model.head.mlp.fc1.weight")
    assert not is_dead_tensor("visual.vision_model.embeddings.position_embedding.weight")
    assert not is_dead_tensor("visual.vision_model.encoder.layers.0.mlp.fc1.weight")
    assert not is_dead_tensor("mlp_AR.linear_1.weight")
    assert not is_dead_tensor("lm_head.weight")
    assert 32768 * 1152 * 2 == 72 * 1024 * 1024


def test_q4_0_quantization_bit_layout_and_correlation_r():
    torch.manual_seed(42)
    for shape in [(1024, 1024), (2560, 1024), (4352, 1152), (1024, 4608)]:
        w = (torch.randn(shape, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        packed = quantize_bf16_to_q4_0_reference(w)
        assert packed.qs.dtype == torch.int32
        assert packed.scales.dtype == torch.float16
        nb32 = shape[0] * (shape[1] // 32)
        assert packed.qs.shape == (nb32 * 4,)
        assert packed.scales.shape == (nb32,)
        assert packed.nbytes == nb32 * 18

        deq = dequantize_q4_0_reference(packed)
        assert deq.shape == w.shape
        r = _pearson_r(w.float(), deq)
        assert r >= 0.995, f"Expected high Q4_0 correlation on {shape}, got r={r:.6f}"

    grid_vals = torch.randint(-7, 8, (128, 256), dtype=torch.float32) * 0.125
    grid_vals = grid_vals.view(128, 8, 32)
    grid_vals[:, :, 0] = 7.0 * 0.125
    grid_vals = grid_vals.reshape(128, 256)
    packed_exact = quantize_bf16_to_q4_0_reference(grid_vals.to(torch.bfloat16))
    deq_exact = dequantize_q4_0_reference(packed_exact)
    assert _pearson_r(grid_vals, deq_exact) >= 0.9999
    assert torch.max(torch.abs(grid_vals - deq_exact)).item() < 1e-3

    zero_w = torch.zeros((48, 1152), dtype=torch.bfloat16)
    packed_z = quantize_bf16_to_q4_0_reference(zero_w)
    deq_z = dequantize_q4_0_reference(packed_z)
    assert torch.isfinite(deq_z).all()
    assert torch.equal(deq_z, torch.zeros_like(deq_z))


def test_vision_mlp_4304_to_4352_padding_exact_parity():
    torch.manual_seed(7)
    x = torch.randn(32, 1152, dtype=torch.float32)
    fc1_w = torch.randn(4304, 1152, dtype=torch.float32) * 0.02
    fc1_b = torch.randn(4304, dtype=torch.float32) * 0.01
    fc2_w = torch.randn(1152, 4304, dtype=torch.float32) * 0.02
    fc2_b = torch.randn(1152, dtype=torch.float32) * 0.01

    ref = F.linear(F.gelu(F.linear(x, fc1_w, fc1_b), approximate="tanh"), fc2_w, fc2_b)

    fc1_w_pad, fc1_b_pad = pad_vision_fc1(fc1_w, fc1_b, target_inter=4352)
    fc2_w_pad = pad_vision_fc2(fc2_w, target_inter=4352)
    assert fc1_w_pad.shape == (4352, 1152)
    assert fc1_b_pad.shape == (4352,)
    assert fc2_w_pad.shape == (1152, 4352)
    assert fc2_w_pad.shape[1] % 128 == 0

    got = F.linear(F.gelu(F.linear(x, fc1_w_pad, fc1_b_pad), approximate="tanh"), fc2_w_pad, fc2_b)
    assert torch.max(torch.abs(ref - got)).item() < 1e-6


def test_bilinear_pos_interp_and_coord_clamping():
    torch.manual_seed(11)
    pos_emb = torch.randn(729, 1152, dtype=torch.bfloat16)
    for grid_h, grid_w in [(14, 18), (54, 74), (28, 28)]:
        grid = pos_emb.float().view(27, 27, 1152).permute(2, 0, 1).unsqueeze(0)
        ref = F.interpolate(grid, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        ref = ref.squeeze(0).permute(1, 2, 0).reshape(grid_h * grid_w, 1152)

        rows, cols = [], []
        for by in range(grid_h // 2):
            for bx in range(grid_w // 2):
                for dy in range(2):
                    for dx in range(2):
                        rows.append(by * 2 + dy)
                        cols.append(bx * 2 + dx)
        p_live = grid_h * grid_w
        p_cap = p_live + 16
        pos_hw = torch.zeros((p_cap, 2), dtype=torch.int64)
        pos_hw[:p_live, 0] = torch.tensor(rows, dtype=torch.int64)
        pos_hw[:p_live, 1] = torch.tensor(cols, dtype=torch.int64)
        hidden = torch.zeros((p_cap, 1152), dtype=torch.bfloat16)
        grid_hw_buf = torch.zeros((2,), dtype=torch.int32)
        num_patches = torch.tensor([p_live], dtype=torch.int32)

        op_vision_pos_interp_add_bf16(hidden, pos_emb, pos_hw, grid_hw_buf, num_patches, 27)
        assert tuple(grid_hw_buf.tolist()) == (grid_h, grid_w)
        ref_merged = ref[pos_hw[:p_live, 0] * grid_w + pos_hw[:p_live, 1]].to(torch.bfloat16)
        assert torch.max(torch.abs(hidden[:p_live].float() - ref_merged.float())).item() <= 2e-2
        assert torch.equal(hidden[p_live:], torch.zeros_like(hidden[p_live:]))

    # Oversized int64 coordinates clamp to P without 32-bit signed overflow, and 1x1 grid floors max_dim >= 1.
    bad_pos = torch.tensor([[2_147_483_647, -5], [0, 0], [0, 0], [0, 0]], dtype=torch.int64)
    grid_hw_clamped = torch.zeros((2,), dtype=torch.int32)
    op_vision_pos_interp_add_bf16(
        torch.zeros((4, 1152), dtype=torch.bfloat16), pos_emb, bad_pos, grid_hw_clamped, torch.tensor([4], dtype=torch.int32), 27
    )
    assert tuple(grid_hw_clamped.tolist()) == (4, 1)

    grid_meta_min = torch.zeros((1, 4, 4), dtype=torch.int32)
    op_vision_record_grid_meta(
        torch.zeros((4, 2), dtype=torch.int64),
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        grid_meta_min,
    )
    assert int(grid_meta_min[0, 0, 2].item()) == 1


def test_vit_2d_neox_rope_and_pad_parity():
    torch.manual_seed(19)
    p_live, p_cap = 16, 24
    num_heads, hd, d_pad = 16, 72, 128
    hid = num_heads * hd
    qkv = torch.randn((p_cap, 3 * hid), dtype=torch.bfloat16)
    bias = torch.randn((3 * hid,), dtype=torch.bfloat16)
    pos_hw = torch.zeros((p_cap, 2), dtype=torch.int64)
    for i in range(p_live):
        pos_hw[i, 0] = i // 4
        pos_hw[i, 1] = i % 4
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 36, 2, dtype=torch.float32) / 36.0))
    num_patches = torch.tensor([p_live], dtype=torch.int32)

    q_pad = torch.empty((p_cap, num_heads, d_pad), dtype=torch.bfloat16)
    k_pad = torch.empty((p_cap, num_heads, d_pad), dtype=torch.bfloat16)
    v_pad = torch.empty((p_cap, num_heads, d_pad), dtype=torch.bfloat16)
    op_vit_qkv_rope2d_pad_bf16(qkv, bias, pos_hw, inv_freq, num_patches, q_pad, k_pad, v_pad)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 36:], x[..., :36]), dim=-1)

    b_ref = qkv[:p_live].float() + bias.float()[None, :]
    q_ref = b_ref[:, :hid].view(p_live, num_heads, hd)
    k_ref = b_ref[:, hid : 2 * hid].view(p_live, num_heads, hd)
    v_ref = b_ref[:, 2 * hid : 3 * hid].view(p_live, num_heads, hd)
    freqs = torch.cat([pos_hw[:p_live, 0:1].float() * inv_freq, pos_hw[:p_live, 1:2].float() * inv_freq], dim=-1)
    emb = torch.cat([freqs, freqs], dim=-1)[:, None, :]
    q_exp = (q_ref * emb.cos() + rotate_half(q_ref) * emb.sin()).to(torch.bfloat16)
    k_exp = (k_ref * emb.cos() + rotate_half(k_ref) * emb.sin()).to(torch.bfloat16)

    assert torch.allclose(q_pad[:p_live, :, :hd], q_exp, atol=2e-2, rtol=1e-2)
    assert torch.allclose(k_pad[:p_live, :, :hd], k_exp, atol=2e-2, rtol=1e-2)
    assert torch.allclose(v_pad[:p_live, :, :hd], v_ref.to(torch.bfloat16), atol=2e-2, rtol=1e-2)
    assert torch.equal(q_pad[:, :, hd:], torch.zeros_like(q_pad[:, :, hd:]))
    assert torch.equal(q_pad[p_live:], torch.zeros_like(q_pad[p_live:]))


def test_3d_mrope_strided_pool_chunked_multi_image_and_multiturn_after_decode():
    """Verify strided `pool.mrope_state`, mid-image chunking, decode delta, and multi-turn continuation."""
    tcfg = TextConfig()
    pool = ContinuationPool.for_model(tcfg, slots=4, pages=2, device=torch.device("cpu"), kv_dtype="fp8")
    mrope_state = pool.mrope_state
    assert mrope_state.shape == (4, 4)
    assert mrope_state.stride(0) > 4 and mrope_state.stride(1) == 1

    grid_meta = torch.zeros((2, 32, 4), dtype=torch.int32)
    slot = torch.tensor([0], dtype=torch.int32)
    err = torch.tensor([0], dtype=torch.int32)

    def _record_img(gh: int, gw: int, offset: int):
        pos = [
            [by * 2 + dy, bx * 2 + dx]
            for by in range(gh // 2)
            for bx in range(gw // 2)
            for dy in range(2)
            for dx in range(2)
        ]
        op_vision_record_grid_meta(
            torch.tensor(pos, dtype=torch.int64),
            torch.tensor([gh, gw], dtype=torch.int32),
            torch.tensor([gh * gw], dtype=torch.int32),
            slot,
            torch.tensor([offset], dtype=torch.int32),
            err,
            grid_meta,
        )

    _record_img(4, 6, 0)  # 6 merged features (2x3), max_dim=3
    _record_img(4, 4, 6)  # 4 merged features (2x2), max_dim=2

    mrope_state[0] = torch.tensor([91, 92, 93, 94], dtype=torch.int64)
    mrope_state[2] = torch.tensor([4, 1, 0, -2], dtype=torch.int64)

    vidx_full = [-1, -1, -1, 0, 1, 2, 3, 4, 5, -1, -1, 6, 7, 8, 9, -1, -1, -1]
    pos_c1 = torch.zeros((3, 8), dtype=torch.int64)
    op_compute_mrope_positions(
        torch.tensor(vidx_full[:6] + [-1, -1], dtype=torch.int32),
        slot,
        grid_meta,
        torch.tensor([6], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        mrope_state,
        pos_c1,
    )
    pos_c2 = torch.zeros((3, 12), dtype=torch.int64)
    op_compute_mrope_positions(
        torch.tensor(vidx_full[6:], dtype=torch.int32),
        slot,
        grid_meta,
        torch.tensor([12], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        mrope_state,
        pos_c2,
    )
    pos_all = torch.cat([pos_c1[:, :6], pos_c2], dim=1)

    expected_t = [0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8, 8, 8, 8, 10, 11, 12]
    expected_h = [0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7, 8, 8, 9, 9, 10, 11, 12]
    expected_w = [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12]
    assert pos_all[0].tolist() == expected_t
    assert pos_all[1].tolist() == expected_h
    assert pos_all[2].tolist() == expected_w
    assert mrope_state[1].tolist() == [13, 8, 0, -5]
    assert mrope_state[0].tolist() == [91, 92, 93, 94]
    assert mrope_state[2].tolist() == [4, 1, 0, -2]

    op_compute_mrope_positions(
        torch.full((8,), -1, dtype=torch.int32),
        slot,
        grid_meta,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        mrope_state,
        torch.ones((3, 8), dtype=torch.int64),
    )
    assert mrope_state[1].tolist() == [13, 8, 0, -5]

    mrope_single = torch.zeros((4, 4), dtype=torch.int64)
    pos_single = torch.zeros((3, 18), dtype=torch.int64)
    op_compute_mrope_positions(
        torch.tensor(vidx_full, dtype=torch.int32),
        slot,
        grid_meta,
        torch.tensor([18], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        mrope_single,
        pos_single,
    )
    assert torch.equal(pos_all, pos_single)
    assert torch.equal(mrope_state[1], mrope_single[1])

    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    qkv = torch.randn((2, 2560), dtype=torch.bfloat16)
    q_dec = torch.empty((2, 16, 128), dtype=torch.bfloat16)
    k_cache_dec = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16)
    v_cache_dec = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16)
    op_llm_qkv_rope1d_delta_kv_write(
        qkv,
        torch.tensor([18, -1], dtype=torch.int64),
        torch.tensor([1, 0], dtype=torch.int64),
        mrope_state,
        inv_freq,
        torch.tensor([18, -1], dtype=torch.int64),
        q_dec,
        k_cache_dec,
        v_cache_dec,
    )
    q_ref = torch.empty((1, 16, 128), dtype=torch.bfloat16)
    k_ref = torch.zeros_like(k_cache_dec)
    v_ref = torch.zeros_like(v_cache_dec)
    op_llm_qkv_mrope3d_kv_write(
        qkv[:1],
        torch.tensor([[13], [13], [13]], dtype=torch.int64),
        inv_freq,
        torch.tensor([18], dtype=torch.int64),
        q_ref,
        k_ref,
        v_ref,
    )
    assert torch.equal(q_dec[:1], q_ref)
    assert torch.equal(k_cache_dec, k_ref)
    assert torch.equal(v_cache_dec, v_ref)

    pos_turn2 = torch.zeros((3, 4), dtype=torch.int64)
    op_compute_mrope_positions(
        torch.full((4,), -1, dtype=torch.int32),
        slot,
        grid_meta,
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([23], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        mrope_state,
        pos_turn2,
    )
    assert pos_turn2[0].tolist() == [18, 19, 20, 21]
    assert pos_turn2[1].tolist() == [18, 19, 20, 21]
    assert pos_turn2[2].tolist() == [18, 19, 20, 21]
    assert mrope_state[1].tolist() == [22, 8, 0, -5]


def test_mini_end_to_end_vision_prefill_and_padded_decode_cpu_forward():
    """Run PreparedPaddleOCRVision -> VisionState.inject + 3D MRoPE prefill -> C=4 padded FP8 decode on CPU."""
    torch.manual_seed(123)
    img_tok = 200
    vcfg = VisionConfig(num_hidden_layers=1)
    tcfg = TextConfig(vocab_size=256, num_hidden_layers=1, image_token_id=img_tok)
    cfg = PaddleOCRVLConfig(text=tcfg, vision=vcfg)

    def _q4(n: int, k: int):
        return quantize_bf16_to_q4_0_reference((torch.randn(n, k) * 0.02).to(torch.bfloat16))

    v_layer = VisionLayerWeights(
        layer_norm1_weight=torch.ones(1152, dtype=torch.bfloat16),
        layer_norm1_bias=torch.zeros(1152, dtype=torch.bfloat16),
        qkv=_q4(3456, 1152),
        qkv_bias=torch.zeros(3456, dtype=torch.bfloat16),
        out_proj=_q4(1152, 1152),
        out_bias=torch.zeros(1152, dtype=torch.bfloat16),
        layer_norm2_weight=torch.ones(1152, dtype=torch.bfloat16),
        layer_norm2_bias=torch.zeros(1152, dtype=torch.bfloat16),
        fc1=_q4(4352, 1152),
        fc1_bias=torch.zeros(4352, dtype=torch.bfloat16),
        fc2=_q4(1152, 4352),
        fc2_bias=torch.zeros(1152, dtype=torch.bfloat16),
    )
    vw = VisionWeights(
        patch_weight=(torch.randn(1152, 588) * 0.02).to(torch.bfloat16),
        patch_bias=torch.zeros(1152, dtype=torch.bfloat16),
        position_embedding=(torch.randn(729, 1152) * 0.02).to(torch.bfloat16),
        layers=(v_layer,),
        post_layernorm_weight=torch.ones(1152, dtype=torch.bfloat16),
        post_layernorm_bias=torch.zeros(1152, dtype=torch.bfloat16),
        projector_pre_norm_weight=torch.ones(1152, dtype=torch.bfloat16),
        projector_pre_norm_bias=torch.zeros(1152, dtype=torch.bfloat16),
        projector_linear_1=_q4(4608, 4608),
        projector_linear_1_bias=torch.zeros(4608, dtype=torch.bfloat16),
        projector_linear_2=_q4(1024, 4608),
        projector_linear_2_bias=torch.zeros(1024, dtype=torch.bfloat16),
    )
    ug = _q4(6144, 1024)
    d_layer = DecoderLayerWeights(
        input_layernorm_weight=torch.ones(1024, dtype=torch.bfloat16),
        qkv=_q4(2560, 1024),
        o_proj=_q4(1024, 2048),
        post_attention_layernorm_weight=torch.ones(1024, dtype=torch.bfloat16),
        mlp_up_gate=Q4SwiGLUPackedWeight(ug.qs, ug.scales, 3072, 1024),
        mlp_down=_q4(1024, 3072),
    )
    weights = PaddleOCRVLWeights(
        config=cfg,
        vision=vw,
        embed_tokens=_q4(256, 1024),
        layers=(d_layer,),
        final_norm_weight=torch.ones(1024, dtype=torch.bfloat16),
        lm_head=_q4(256, 1024),
    )

    encoder = PreparedPaddleOCRVision(vcfg, vw, capacity=16, device="cpu")
    single_frame = torch.randn((16, 3, 1, 14, 14), dtype=torch.float32)
    dup_1176 = single_frame.expand(16, 3, 2, 14, 14).reshape(16, 1176).contiguous()
    pos_hw = torch.tensor(
        [[by * 2 + dy, bx * 2 + dx] for by in range(2) for bx in range(2) for dy in range(2) for dx in range(2)],
        dtype=torch.int64,
    )
    vis_out = encoder(dup_1176, pos_hw, torch.tensor([0, 16], dtype=torch.int32), torch.tensor([16], dtype=torch.int32))
    assert vis_out.shape == (4, 1024) and vis_out.dtype == torch.bfloat16
    assert torch.isfinite(vis_out).all()

    cpu = torch.device("cpu")
    inputs = SingleTableBatchInputs.allocate(8, 2, cpu, capacity=4)
    requests = DeviceRequestState.allocate(cpu, vocab_size=256, capacity=4)
    vision_prefill = PrefillVisionInputs.allocate(8, cpu)
    vision_state = VisionState(inputs, vision_prefill, requests, image_token=img_tok, features=8, hidden=1024, image_slots=1)
    vision_state.arena[0, :4].copy_(vis_out)
    vision_prefill.vision_feature_slot[0] = 0
    # 1 text token, 4 image feature tokens (2x2 merged, max_dim=2 -> delta = 2 - 4 = -2), 1 trailing text token.
    vision_prefill.vision_token_indices[:6] = torch.tensor([-1, 0, 1, 2, 3, -1], dtype=torch.int32)
    vision_grid_meta = torch.zeros((1, 8, 4), dtype=torch.int32)
    op_vision_record_grid_meta(
        pos_hw,
        encoder.grid_hw_buf,
        torch.tensor([16], dtype=torch.int32),
        vision_prefill.vision_feature_slot,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        vision_grid_meta,
    )

    pool = ContinuationPool.for_model(tcfg, slots=3, pages=2, device=cpu, kv_dtype="fp8")
    dec_pf = PreparedPaddleOCRDecoder(
        weights,
        pool,
        tokens=6,
        rows=1,
        max_pages=2,
        mode="prefill",
        device="cpu",
        vision_state=vision_state,
        vision_grid_meta=vision_grid_meta,
        kv_dtype="fp8",
    )
    meta_pf = SimpleNamespace(
        token_ids=torch.tensor([1, img_tok, img_tok, img_tok, img_tok, 6], dtype=torch.int64),
        sample_indices=torch.tensor([5], dtype=torch.int64),
        positions=torch.arange(6, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([6], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        requests=torch.zeros(6, dtype=torch.int64),
        page_table=torch.tensor([[0, 1]], dtype=torch.int32),
        token_page_table=torch.tensor([[0, 1]] * 6, dtype=torch.int32),
    )
    sample_hidden, logits = dec_pf(meta_pf)
    assert sample_hidden.shape == (1, 1024) and logits.shape == (1, 256)
    assert torch.isfinite(sample_hidden).all() and torch.isfinite(logits).all()
    assert int(pool.mrope_state[1, 3].item()) == -2

    dec_step = PreparedPaddleOCRDecoder(
        weights, pool, tokens=4, rows=4, max_pages=2, mode="decode", device="cpu", kv_dtype="fp8"
    )
    meta_dec = SimpleNamespace(
        token_ids=torch.tensor([7, 0, 0, 0], dtype=torch.int64),
        sample_indices=torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        positions=torch.tensor([6, -1, -1, -1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32),
        starts=torch.tensor([6, 0, 0, 0], dtype=torch.int64),
        lengths=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
        state_rows=torch.tensor([1, 0, 0, 0], dtype=torch.int64),
        requests=torch.tensor([0, 3, 3, 3], dtype=torch.int64),
        page_table=torch.tensor([[0, 1], [-1, -1], [-1, -1], [-1, -1]], dtype=torch.int32),
        token_page_table=torch.tensor([[0, 1], [-1, -1], [-1, -1], [-1, -1]], dtype=torch.int32),
    )
    h_dec, logits_dec = dec_step(meta_dec)
    assert h_dec.shape == (4, 1024) and logits_dec.shape == (4, 256)
    assert torch.isfinite(logits_dec).all()

    # CUDA paged attention rejects unsupported packed BF16 KV explicitly at construction.
    with pytest.raises(ValueError, match="kv_dtype='fp8'"):
        PreparedPaddleOCRDecoder(
            weights, pool, tokens=1, rows=1, max_pages=2, mode="decode", fi_ws=object(), device="cuda", kv_dtype="bf16"
        )


def test_frontend_contract_and_codec_layout_validation(tmp_path: Path):
    snap = _write_minimal_snapshot_metadata(tmp_path)
    fe = prepare_frontend_settings(snap, vision=True)
    assert fe["eos_token_ids"] == [2]
    assert fe["image"]["patch_merge"]["patch_size"] == 14
    assert fe["image"]["patch_merge"]["min_pixels"] == 112_896
    assert fe["image"]["patch_merge"]["max_pixels"] == 1_003_520
    assert fe["image"]["patch_merge"]["image_token"] == "<|IMAGE_PLACEHOLDER|>"
    assert fe["image"]["patch_merge"]["start_token"] == "<|IMAGE_START|>"
    assert fe["image"]["patch_merge"]["end_token"] == "<|IMAGE_END|>"

    pb_fe = p.FrontendSettings()
    json_format.ParseDict(fe, pb_fe)
    assert pb_fe.image.WhichOneof("profile") == "patch_merge"
    assert pb_fe.image.patch_merge.patch_size == 14

    fe_text = prepare_frontend_settings(snap, vision=False)
    assert "image" not in fe_text

    assets = runtime_assets(snap)
    assert "{%- mark -%}" in assets["chat_template"]["text"]
    assert "<|IMAGE_PLACEHOLDER|>" in assets["chat_template"]["text"]
    assert "<|IMAGE_START|>" not in BRACKETED_CHAT_TEMPLATE
    assert "<|IMAGE_END|>" not in BRACKETED_CHAT_TEMPLATE

    tcfg = TextConfig()
    pool = ContinuationPool.for_model(tcfg, slots=2, pages=4, device=torch.device("cpu"), kv_dtype="fp8")
    v_inputs = VisionInputs.allocate(torch.device("cpu"), max_patches=5120, patch_features=1176)
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros(2, dtype=torch.int64),
        "page_tables": torch.zeros((2, 16), dtype=torch.int32),
        "vision_feature_slot": torch.zeros((1,), dtype=torch.int32),
        **v_inputs.buffers(),
    }
    sigs = {
        "vision5120": GraphSignature("vision", 1, 5120, (*v_inputs.buffers(), "vision_feature_slot"), speculation_enabled=None),
    }
    mc = prepare_contract(
        sigs, buffers, pool, vocabulary=tcfg.vocab_size, image_slots=1, patch_capacities=DEFAULT_PATCH_CAPACITIES
    )
    pb_mc = json_format.ParseDict(mc, p.ModelContract())
    assert pb_mc.vision.patch_features == 1176
    assert pb_mc.vision.patches_per_feature == 4
    assert pb_mc.vision.features_per_request == 1280
    assert pb_mc.frontend.image_preparation == p.PATCH_MERGE_IMAGE_PREPARATION
    assert pb_mc.frontend.image_layout == p.BRACKETED_IMAGE_LAYOUT
    assert pb_mc.frontend.position_dimensions == 0
    assert not pb_mc.frontend.HasField("reasoning")
    assert pb_mc.frontend.prefix_boundary.required_marker == ""
    assert list(pb_mc.frontend.rejected_tokens) == [IMAGE_TOKEN_ID + 1012]

    # Verify Selene codec_layout invariants on state_pool and cache.trunk_kv.
    assert pb_mc.cache.HasField("codec_layout")
    by_key = {(f.buffer, f.offset): f.encoding for f in pb_mc.cache.codec_layout.fields}
    assert by_key[("state_pool", pool.layout.region("last_hidden").offset)] == c.CodecEncoding.BFLOAT16
    assert by_key[("state_pool", pool.layout.region("mrope_state").offset)] == c.CodecEncoding.BYTES
    assert by_key[("cache.trunk_kv", 0)] == c.CodecEncoding.BYTES

    cf_no_vis = build_contract_frontend(vision=False)
    assert cf_no_vis["image_preparation"] is None
    assert cf_no_vis["reasoning"] is None
    assert cf_no_vis["rejected_tokens"] == [100295, 101305, 101306, 101307]


def test_8gb_jetson_planner_graph_bytes_and_vmm_budgets():
    jetson_solo = Gpu(
        index=0,
        name="Orin",
        uuid="GPU-jetson-orin-nano-8gb",
        total_bytes=7_800_000_000,
        free_bytes=6_900_000_000,
        capability=(8, 7),
        integrated=True,
    )
    ckpt = RECIPE.checkpoints[0]
    p_solo = plan(RECIPE, ckpt, (jetson_solo,), parameters=RECIPE.parameters)
    assert p_solo.world_size == 1
    assert p_solo.pages >= 256
    assert p_solo.graph_bytes == DEFAULT_GRAPH_BYTES + VISION_BYTES + VISION_SLOT_BYTES

    p_img2_params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        vision=VisionParameters(separable_encoder=True, image_concurrency=2),
    )
    p_img2 = plan(RECIPE, ckpt, (jetson_solo,), parameters=p_img2_params)
    assert p_img2.graph_bytes == DEFAULT_GRAPH_BYTES + VISION_BYTES + 2 * VISION_SLOT_BYTES

    p_text_params = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )
    p_text = plan(RECIPE, ckpt, (jetson_solo,), parameters=p_text_params)
    assert p_text.graph_bytes == DEFAULT_GRAPH_BYTES

    # Verify CLI argparse resolution for --language-model-only, --co-resident, and conflicting flags.
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)
    parser = argparse.ArgumentParser()
    RECIPE.parameters.add_arguments(parser, ctx)
    ns_lmo = parser.parse_args(["--language-model-only"])
    resolved_lmo = RECIPE.parameters.resolve(ns_lmo, None, ckpt.alias, ctx)
    assert plan(RECIPE, ckpt, (jetson_solo,), parameters=resolved_lmo).graph_bytes == DEFAULT_GRAPH_BYTES

    ns_conflict = parser.parse_args(["--language-model-only", "--max-concurrency", "4", "--image-concurrency", "2"])
    resolved_conflict = RECIPE.parameters.resolve(ns_conflict, None, ckpt.alias, ctx)
    with pytest.raises(UsageError, match="--image-concurrency"):
        plan(RECIPE, ckpt, (jetson_solo,), parameters=resolved_conflict)

    ns_default_conflict = parser.parse_args(["--language-model-only", "--image-concurrency", "1"])
    resolved_default_conflict = RECIPE.parameters.resolve(ns_default_conflict, None, ckpt.alias, ctx)
    with pytest.raises(UsageError, match="--image-concurrency"):
        plan(RECIPE, ckpt, (jetson_solo,), parameters=resolved_default_conflict)

    ns_cores = parser.parse_args(["--co-resident", "--max-concurrency", "1"])
    p_cores_params = RECIPE.parameters.resolve(ns_cores, None, ckpt.alias, ctx)
    p_cores = plan(RECIPE, ckpt, (jetson_solo,), parameters=p_cores_params)
    assert p_cores.graph_bytes == CO_RESIDENT_GRAPH_BYTES + CO_RESIDENT_VISION_BYTES + CO_RESIDENT_VISION_SLOT_BYTES

    fixed_coresident_bytes = ckpt.device_bytes + CO_RESIDENT_VISION_BYTES + CO_RESIDENT_VISION_SLOT_BYTES + CO_RESIDENT_GRAPH_BYTES
    kv_2k_bytes = page_bytes(TextConfig(), kv_dtype="fp8") * (2048 // PAGE_TOKENS)
    assert (fixed_coresident_bytes + kv_2k_bytes) / (1024 * 1024) < 660.0

    prep_cfg = PreparationConfig(parameters=p_cores_params)
    assert prep_cfg.vision_enabled is True
    assert prep_cfg.patch_capacities == CO_RESIDENT_PATCH_CAPACITIES
    assert prep_cfg.max_vision_pixels == 512 * 28 * 28

    fake_storage = SimpleNamespace(DEVICE_BASE=0, RESERVATION_BYTES=10 << 30, _device_cursor=2 << 30)
    kv_va, row_va = _compute_vmm_va_budgets(fake_storage, 8 << 30)
    assert 0 < kv_va < (8 << 30) and 0 < row_va < (8 << 30) and kv_va > row_va


def test_continuation_layout_build_flags_and_prebuilt_loader(monkeypatch: pytest.MonkeyPatch):
    layout = continuation_layout(TextConfig(), kv_dtype="fp8")
    region = layout.region("mrope_state")
    assert region.nbytes == 4 * 8

    monkeypatch.setenv("CXX", "aarch64-linux-gnu-g++")
    assert "-Xcompiler=-mno-outline-atomics" in build_cuda_cflags()
    assert "-mno-outline-atomics" in build_cpp_cflags()

    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    assert "-Xcompiler=-mno-outline-atomics" not in build_cuda_cflags()

    paddleocr_sm87._paddleocr_ext.cache_clear()
    sentinel_mod = types.ModuleType("hyperflare_paddleocr_sm87_cuda")
    monkeypatch.setitem(sys.modules, "hyperflare_paddleocr_sm87_cuda", sentinel_mod)
    try:
        assert paddleocr_sm87._paddleocr_ext() is sentinel_mod
    finally:
        paddleocr_sm87._paddleocr_ext.cache_clear()


def test_prepacked_q4_bf16_roundtrip_and_checkpoint_identity(tmp_path: Path):
    """Verify load_weights, pack_prepacked_q4_weights, load_prepacked_q4_weights, and identity hashing."""
    snap = _write_minimal_snapshot_metadata(tmp_path)
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    raw_cfg["num_hidden_layers"] = 1
    raw_cfg["vocab_size"] = 64
    raw_cfg["vision_config"]["num_hidden_layers"] = 1
    (snap / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    tensors = {
        "visual.vision_model.embeddings.patch_embedding.weight": torch.randn(1152, 3, 14, 14, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.embeddings.patch_embedding.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.embeddings.position_embedding.weight": torch.randn(729, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.embeddings.packing_position_embedding.weight": torch.randn(32, 1152, dtype=torch.bfloat16),
        "visual.vision_model.head.probe": torch.randn(1, 1, 1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.layer_norm1.weight": torch.ones(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.layer_norm1.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.self_attn.q_proj.weight": torch.randn(1152, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.self_attn.q_proj.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.self_attn.k_proj.weight": torch.randn(1152, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.self_attn.k_proj.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.self_attn.v_proj.weight": torch.randn(1152, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.self_attn.v_proj.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.self_attn.out_proj.weight": torch.randn(1152, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.self_attn.out_proj.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.layer_norm2.weight": torch.ones(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.layer_norm2.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.mlp.fc1.weight": torch.randn(4304, 1152, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.mlp.fc1.bias": torch.zeros(4304, dtype=torch.bfloat16),
        "visual.vision_model.encoder.layers.0.mlp.fc2.weight": torch.randn(1152, 4304, dtype=torch.bfloat16) * 0.02,
        "visual.vision_model.encoder.layers.0.mlp.fc2.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "visual.vision_model.post_layernorm.weight": torch.ones(1152, dtype=torch.bfloat16),
        "visual.vision_model.post_layernorm.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "mlp_AR.pre_norm.weight": torch.ones(1152, dtype=torch.bfloat16),
        "mlp_AR.pre_norm.bias": torch.zeros(1152, dtype=torch.bfloat16),
        "mlp_AR.linear_1.weight": torch.randn(4608, 4608, dtype=torch.bfloat16) * 0.02,
        "mlp_AR.linear_1.bias": torch.zeros(4608, dtype=torch.bfloat16),
        "mlp_AR.linear_2.weight": torch.randn(1024, 4608, dtype=torch.bfloat16) * 0.02,
        "mlp_AR.linear_2.bias": torch.zeros(1024, dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.randn(64, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.input_layernorm.weight": torch.ones(1024, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(256, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(256, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(1024, 2048, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(1024, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(3072, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(3072, 1024, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.down_proj.weight": torch.randn(1024, 3072, dtype=torch.bfloat16) * 0.02,
        "model.norm.weight": torch.ones(1024, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 1024, dtype=torch.bfloat16) * 0.02,
    }
    save_file(tensors, str(snap / "model.safetensors"))

    cfg = PaddleOCRVLConfig.load(snap)
    w_stream = load_weights(snap, cfg, device="cpu", quant_mode="q4_0")
    assert w_stream.vision is not None
    assert w_stream.vision.layers[0].fc1.out_features == 4352
    assert w_stream.vision.layers[0].fc2.in_features == 4352

    prep_cfg = PreparationConfig(parameters=PaddleOCRVLParameters())
    id_raw = _checkpoint_identity_payload(snap, prep_cfg)

    packed_file = pack_prepacked_q4_weights(snap, tmp_path / "packed")
    w_pre = load_prepacked_q4_weights(packed_file, cfg, device="cpu")
    assert torch.equal(w_stream.vision.layers[0].fc1.qs, w_pre.vision.layers[0].fc1.qs)
    assert torch.equal(w_stream.layers[0].mlp_up_gate.up_gate_qs, w_pre.layers[0].mlp_up_gate.up_gate_qs)
    assert torch.equal(w_stream.lm_head.scales, w_pre.lm_head.scales)

    id_packed = _checkpoint_identity_payload(snap, PreparationConfig(parameters=PaddleOCRVLParameters(), prepacked_path=packed_file))
    assert id_raw["weights_header_sha256"] != id_packed["weights_header_sha256"]

    w_bf16 = load_weights(snap, cfg, device="cpu", quant_mode="bf16")
    assert isinstance(w_bf16.lm_head, torch.Tensor) and w_bf16.lm_head.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="Unsupported quant_mode"):
        load_weights(snap, cfg, device="cpu", quant_mode="q8_0")  # type: ignore[arg-type]
