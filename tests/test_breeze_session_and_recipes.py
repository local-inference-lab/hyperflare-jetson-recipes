# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA integration tests for BreezeSession, recipe registration, pickle purity, and ForwardCache."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import pickletools
import subprocess
import sys

import pytest
import torch

from hyperflare_jetson_recipes.cli import _source_roots
from hyperflare_jetson_recipes.recipes import recipes

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _has_breeze_cuda() -> bool:
    return RUN_CUDA and torch.cuda.is_available() and importlib.util.find_spec("breeze") is not None


def test_recipe_capabilities_and_isolation():
    by_name = {r.name: r for r in recipes()}
    assert set(by_name) == {"ternary_bonsai", "ternary_bonsai_9b", "qwen38", "gemma4"}
    assert by_name["qwen38"].parameters.speculation.supported_methods == ("mtp",)
    assert not hasattr(by_name["qwen38"].parameters, "force_moe_decode_a16")
    assert not hasattr(by_name["qwen38"].parameters, "shard_hyperconnections")
    assert not hasattr(by_name["qwen38"].parameters, "online_mxfp8")


def test_cli_source_roots_tracks_breeze_when_installed():
    roots = dict(_source_roots())
    assert "hyperflare_jetson_recipes" in roots
    if importlib.util.find_spec("breeze") is not None:
        assert "breeze" in roots
        assert roots["breeze"].is_dir()


@pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")
def test_breeze_session_contract_and_guards():
    from hyperflare_jetson_recipes.preparation.breeze import BreezeBuffers, BreezeSession
    from ignition.preparation import forward_metadata

    device = torch.device("cuda", 0)
    with BreezeSession(device, checkpoint="test-ckpt", autotune_effort="off", headroom_bytes=1024) as session:
        ns = session.namespace.to_dict()
        assert ns["checkpoint"] == "test-ckpt"
        assert "breeze" in ns["breeze_versions"]
        assert session.autotune is False
        assert session.headroom_bytes == 1024
        assert session._coordinator is None
        # capture_forwards sets _graph_catalog_reported dynamically on session
        session._graph_catalog_reported = True
        assert session._graph_catalog_reported is True

        with pytest.raises(RuntimeError, match="b12x"):
            session.prepare()

        bufs = BreezeBuffers(session, lambda: (512, 256))
        with pytest.raises(RuntimeError, match="finalization"):
            bufs.finalize()
        with pytest.raises(RuntimeError, match="tune"):
            bufs.get()

        session.tune()
        ws, st = bufs.get()
        assert ws is not None and ws.numel() == 512 and ws.data_ptr() % 256 == 0
        assert st is not None and st.numel() == 256 and st.data_ptr() % 256 == 0
        # Finalized BreezeBuffers drops its session reference
        assert bufs._session is None and bufs._sizes_fn is None

        with session.capture():
            with pytest.raises(RuntimeError, match="capture"):
                session.get_or_prepare(("late",), lambda: object())

        # _ForwardPickler neutralizes BreezeSession via __del__ instead of pickling it
        payload = forward_metadata.dumps({"s": session})
        restored = forward_metadata.loads(payload)
        assert isinstance(restored["s"], forward_metadata._Unavailable)

        # Freeze must also forbid late Breeze preparation
        session.freeze()
        with pytest.raises(RuntimeError, match="freeze"):
            session.get_or_prepare(("after_freeze",), lambda: object())
        session.close()


@pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")
def test_breeze_functional_pickle_purity_and_weight_views():
    from hyperflare_jetson_recipes.components.breeze_ops import (
        BreezeLinear,
        BreezeMLP,
        BreezeRMSNorm,
        BreezeShortConv,
        BreezeVarlenAttention,
        MLPWeights,
        prepare_nvfp4_linear,
    )
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from ignition.preparation import forward_metadata
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    device = torch.device("cuda", 0)
    torch.manual_seed(0)
    with BreezeSession(device, autotune_effort="off", default_max_rows=64) as session:
        x = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
        w_bf16 = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(x)
        lin = BreezeLinear(x, w_bf16, out, session=session, name="lin").functional(session=session)

        packed = torch.randint(0, 256, (256, 128), dtype=torch.uint8, device=device)
        bscale = torch.ones((256, 16), dtype=torch.float8_e4m3fn, device=device)
        gscale = torch.ones((1,), dtype=torch.float32, device=device)
        nv_weight = prepare_nvfp4_linear(packed, bscale, gscale, max_rows=64, in_place=True)
        # Verify declare_weights + declared_views discovers all stored device tensors of BreezeLinearWeight
        declared = declare_weights({"nv": nv_weight}, components={"nv": "linear"})
        declared_ptrs = {tensor.data_ptr() for _, _, tensor, _, _ in declared_views(declared)}
        for stored_t in nv_weight.linear.stored.tensors():
            assert stored_t.data_ptr() in declared_ptrs

        lin_nv = BreezeLinear(x, nv_weight, out, session=session, name="lin_nv").functional(session=session)
        norm_w = torch.randn((256,), dtype=torch.bfloat16, device=device)
        norm = BreezeRMSNorm(x, norm_w, out, eps=1e-6, session=session, name="norm").functional(session=session)

        mlp_gu = torch.randn((512, 256), dtype=torch.bfloat16, device=device)
        mlp_dn = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
        mlp = BreezeMLP(
            x, MLPWeights(mlp_gu, mlp_dn),
            torch.empty((16, 512), dtype=torch.bfloat16, device=device),
            torch.empty((16, 256), dtype=torch.bfloat16, device=device),
            torch.empty_like(x),
            session=session, name="mlp",
        ).functional(session=session)

        q = torch.randn((16, 4, 72), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, 16], dtype=torch.int32, device=device)
        vattn = BreezeVarlenAttention(q, q, q, cu, torch.empty_like(q), session=session, name="vattn").functional(session=session)

        cw = torch.randn((256, 4), dtype=torch.bfloat16, device=device)
        conv = BreezeShortConv(cw, state_shape=(4, 256, 3), rows=16, session=session).functional(session=session)

        session.tune()

        bundle = (lin, lin_nv, norm, mlp, vattn, conv)
        payload = forward_metadata.dumps(bundle)
        breeze_globals = [
            arg for op, arg, _ in pickletools.genops(payload)
            if isinstance(arg, str) and (arg == "breeze" or arg.startswith("breeze."))
        ]
        assert breeze_globals == [], f"unexpected Breeze globals in forward pickle: {breeze_globals}"
        session.close()


class _CompiledBreezeForward:
    def __init__(self, x, out, lin, norm):
        self.x = x
        self.out = out
        self.lin = lin
        self.norm = norm

    def __call__(self):
        self.out.copy_(self.lin(self.norm(self.x)))


@pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")
def test_breeze_compile_pool_and_fresh_process_forward_cache_hit(tmp_path: Path):
    """Cold CompilePool compile -> fresh-process ForwardCache hit with brand-new Breeze op keys."""
    from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinear, BreezeRMSNorm
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature

    cache_dir = tmp_path / "kernel_cache"
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    x = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    w = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
    nw = torch.randn((256,), dtype=torch.bfloat16, device=device)
    out = torch.zeros_like(x)

    # Save deterministic inputs for fresh-process cache-hit replay
    torch.save({"x": x.cpu(), "w": w.cpu(), "nw": nw.cpu()}, tmp_path / "inputs.pt")

    with BreezeSession(device, checkpoint="cache-test", autotune_effort="off", default_max_rows=64) as session:
        lin = BreezeLinear(x, w, torch.empty_like(x), session=session, name="lin").functional(session=session)
        norm = BreezeRMSNorm(x, nw, torch.empty_like(x), eps=1e-6, session=session, name="norm").functional(session=session)
        session.tune()
        fwd = _CompiledBreezeForward(x, out, lin, norm)
        sig = GraphSignature("decode", 16, 1, ())
        stream = torch.cuda.Stream(device=device)
        graphs, _compiled = capture_forwards(
            {"step": fwd}, {"step": sig}, session=session, device=device,
            stream=stream, pool=torch.cuda.graph_pool_handle(),
            compile_decoder=True, cache_root=cache_dir, retain_graphs=True,
        )
        session.freeze()
        with torch.cuda.stream(stream):
            graphs["step"].replay()
        stream.synchronize()
        expected = out.clone().cpu()
        for g in graphs.values():
            g.reset()
        session.close()

    assert list((cache_dir / "forwards").rglob("*")), "expected ForwardCache artifact on disk"

    # Fresh subprocess with new BreezeSession & new op keys must hit ForwardCache cleanly
    script = f"""
import sys, torch
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from hyperflare_jetson_recipes.components.breeze_ops import BreezeLinear, BreezeRMSNorm
from hyperflare_jetson_recipes.preparation.breeze import BreezeSession
from ignition.preparation.capture import capture_forwards
from ignition.preparation.execution import GraphSignature
from ignition.preparation import aot, compile_pool
from test_breeze_session_and_recipes import _CompiledBreezeForward

def forbid_compile(*args, **kwargs):
    raise AssertionError("expected ForwardCache hit, not a fresh compile")
aot.aot_forward = forbid_compile
compile_pool.CompilePool.submit = forbid_compile

device = torch.device("cuda", 0)
data = torch.load({str(tmp_path / "inputs.pt")!r})
x = data["x"].to(device)
w = data["w"].to(device)
nw = data["nw"].to(device)
out = torch.zeros_like(x)

with BreezeSession(device, checkpoint="cache-test", autotune_effort="off", default_max_rows=64) as session:
    lin = BreezeLinear(x, w, torch.empty_like(x), session=session, name="lin").functional(session=session)
    norm = BreezeRMSNorm(x, nw, torch.empty_like(x), eps=1e-6, session=session, name="norm").functional(session=session)
    session.tune()
    fwd = _CompiledBreezeForward(x, out, lin, norm)
    sig = GraphSignature("decode", 16, 1, ())
    stream = torch.cuda.Stream(device=device)
    graphs, _ = capture_forwards(
        {{"step": fwd}}, {{"step": sig}}, session=session, device=device,
        stream=stream, pool=torch.cuda.graph_pool_handle(),
        compile_decoder=True, cache_root=Path({str(cache_dir)!r}), retain_graphs=True,
    )
    session.freeze()
    with torch.cuda.stream(stream):
        graphs["step"].replay()
    stream.synchronize()
    torch.save(out.cpu(), {str(tmp_path / "fresh_out.pt")!r})
    for g in graphs.values():
        g.reset()
    session.close()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, f"fresh-process cache-hit failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    actual = torch.load(tmp_path / "fresh_out.pt")
    assert torch.equal(expected, actual), f"max diff: {(expected.float() - actual.float()).abs().max()}"


@pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")
def test_speculative_owner_release_examples_pickle_purity():
    from types import SimpleNamespace
    from hyperflare_jetson_recipes.components.breeze_ops import prepare_bf16_linear
    from hyperflare_jetson_recipes.recipes.qwen38.speculative_model import SpeculativePreparation
    from ignition.preparation import forward_metadata

    device = torch.device("cuda", 0)
    breeze_w = prepare_bf16_linear(torch.randn((128, 128), dtype=torch.bfloat16, device=device), max_rows=16)

    owner = object.__new__(SpeculativePreparation)
    owner.scratch = object()
    owner.mtp_scratch = object()
    owner.feedback_hidden = torch.zeros((4, 10240), dtype=torch.bfloat16, device=device)
    owner.prefill_residual = owner.feedback_hidden
    owner.verification_residual = owner.feedback_hidden
    owner.raw_backup = {}
    owner.gdn_records = None
    owner.candidates = torch.zeros((4, 8), dtype=torch.int64, device=device)
    owner.weights = SimpleNamespace(layer0=breeze_w)
    owner.mtp_weights = SimpleNamespace(head=breeze_w)
    owner.rotary = SimpleNamespace()
    owner.table = SimpleNamespace()
    owner.completion = SimpleNamespace()
    owner.frame = torch.zeros((1,), dtype=torch.int32, device=device)
    owner.sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    owner.owners = [SimpleNamespace(w=breeze_w)]
    owner.decoders = [SimpleNamespace(w=breeze_w)]
    owner.mtp_modules = []
    owner.inputs = SimpleNamespace(row_slot_ids=torch.zeros((4,), dtype=torch.int32, device=device))

    owner.release_examples()
    payload = forward_metadata.dumps(owner)
    breeze_globals = [
        arg for _op, arg, _ in pickletools.genops(payload)
        if isinstance(arg, str) and (arg == "breeze" or arg.startswith("breeze."))
    ]
    assert breeze_globals == [], f"SpeculativePreparation leaked Breeze objects into pickle: {breeze_globals}"


@pytest.mark.skipif(not _has_breeze_cuda(), reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA, and Breeze")
def test_breeze_session_exact_max_rows():
    from hyperflare_jetson_recipes.preparation.breeze import BreezeSession

    device = torch.device("cuda", 0)
    with BreezeSession(device, checkpoint="test-exact-rows", autotune_effort="off", default_max_rows=4096) as session:
        seen = []
        make = lambda cap: (seen.append(cap), {"cap": cap})[1]
        cap_of = lambda obj: obj["cap"]
        obj_default = session.get_or_prepare_rows(("k_default",), 6, make, capacity_of=cap_of)
        obj_exact = session.get_or_prepare_rows(("k_exact",), 6, make, capacity_of=cap_of, exact=True)
        obj_exact_reuse = session.get_or_prepare_rows(("k_exact",), 4, make, capacity_of=cap_of, exact=True)
        obj_exact_grow = session.get_or_prepare_rows(("k_exact",), 12, make, capacity_of=cap_of, exact=True)
        # exact=False after exact=True reuses cached owner when existing capacity already covers min_rows.
        obj_mixed_reuse = session.get_or_prepare_rows(("k_exact",), 10, make, capacity_of=cap_of, exact=False)
        obj_mixed_grow = session.get_or_prepare_rows(("k_exact",), 16, make, capacity_of=cap_of, exact=False)
        assert [o["cap"] for o in (obj_default, obj_exact, obj_exact_reuse, obj_exact_grow, obj_mixed_reuse, obj_mixed_grow)] == [
            4096, 6, 6, 12, 12, 4096,
        ]
        assert seen == [4096, 6, 12, 4096]
