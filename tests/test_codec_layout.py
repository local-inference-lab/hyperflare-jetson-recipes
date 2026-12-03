# SPDX-License-Identifier: Apache-2.0

"""Unit tests verifying lossless KV codec_layout declarations for Jetson recipes."""

from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import torch

from ignition.components.state import StateLayout
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_jetson_recipes.recipes.ternary_bonsai import contract as bonsai_contract
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b import contract as bonsai9b_contract


def _assert_selene_plan_invariants(contract_dict, pool):
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")
    layout = parsed.cache.codec_layout
    assert layout.revision == 1
    expected_planes = {
        region.storage.buffer: region.storage.nbytes
        for region in parsed.cache.regions
        if region.kind != wire.CONTINUATION_STATE
    }
    by_buffer = {}
    for field in layout.fields:
        by_buffer.setdefault(field.buffer, []).append(field)
    assert set(by_buffer) == {"state_pool", *expected_planes}
    for buf_name, fields in by_buffer.items():
        unit_bytes = pool.layout.row_bytes if buf_name == "state_pool" else expected_planes[buf_name]
        prev_end = 0
        for field in fields:
            enc = c.CodecEncoding(field.encoding)
            assert field.length > 0
            assert field.offset >= prev_end
            assert field.offset + field.length <= unit_bytes
            assert field.length % enc.block_bytes == 0
            assert field.offset % enc.offset_alignment == 0
            prev_end = field.offset + field.length
    return parsed


def test_ternary_bonsai_and_9b_emit_valid_codec_layouts():
    E = c.CodecEncoding
    layout = StateLayout.from_specs([
        ("layer0.convolution", (3, 6144), torch.bfloat16),
        ("layer0.recurrent", (32, 128, 128), torch.bfloat16),
        ("trunk_kv", (65536,), torch.uint8),
        ("draft_kv", (8192,), torch.uint8),
        ("last_hidden", (3584,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {
        "trunk_kv": torch.zeros((2, 65536), dtype=torch.uint8),
        "draft_kv": torch.zeros((2, 8192), dtype=torch.uint8),
    }
    pool = SimpleNamespace(layout=layout, pages=pages)

    for module, kwargs in (
        (bonsai_contract, dict(vocabulary=248320, draft_lag=1)),
        (bonsai9b_contract, dict(vocabulary=248320)),
    ):
        buffers = {}
        parsed = _assert_selene_plan_invariants(
            module.prepare({}, buffers, pool, **kwargs),
            pool,
        )
        by_key = {(f.buffer, f.offset): f.encoding for f in parsed.cache.codec_layout.fields}
        # BF16 GDN recurrent state must select BFLOAT16, not FLOAT32_MATRIX_128.
        assert by_key[("state_pool", layout.region("layer0.recurrent").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("layer0.convolution").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("last_hidden").offset)] == E.BFLOAT16
        assert by_key[("state_pool", layout.region("consumed_tokens").offset)] == E.BYTES
        assert by_key[("cache.trunk_kv", 0)] == E.BYTES
        assert by_key[("cache.draft_kv", 0)] == E.BYTES
