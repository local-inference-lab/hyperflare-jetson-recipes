# SPDX-License-Identifier: Apache-2.0

"""Verify Jetson speculation and draft sampling do not import deleted ignition.components.collectives."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_jetson_recipes.components.draft_sampling import (
    PreparedDraftBlockBroadcast,
    PreparedDraftDistribution,
)
from hyperflare_jetson_recipes.components.speculation import PreparedStochasticVerification

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "hyperflare_jetson_recipes"


def test_jetson_package_has_no_deleted_ignition_collectives_imports():
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "ignition.components.collectives":
                violations.append(f"{path.relative_to(PACKAGE_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ignition.components.collectives":
                        violations.append(f"{path.relative_to(PACKAGE_ROOT)}:{node.lineno}")
    assert violations == []


def test_broadcast_helpers_use_hyperflare_recipes_or_raise_clear_runtime_error(monkeypatch):
    # When hyperflare_recipes is absent, raise RuntimeError rather than ModuleNotFoundError on deleted module.
    monkeypatch.setitem(sys.modules, "hyperflare_recipes", None)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components", None)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components.collectives", None)

    verifier = object.__new__(PreparedStochasticVerification)
    verifier.output = SimpleNamespace(a=torch.zeros(1))
    with pytest.raises(RuntimeError, match="hyperflare_recipes.components.collectives.PreparedBroadcast"):
        verifier.prepare_broadcast(runtime=object())

    proposal = object.__new__(PreparedDraftDistribution)
    proposal.logits = torch.zeros((1, 1, 4))
    proposal.sampled = torch.zeros(1, dtype=torch.int64)
    proposal.valid = torch.zeros(1, dtype=torch.bool)
    proposal.proposal = SimpleNamespace(bind_support=lambda *a, **k: None)
    proposal._prepared = False
    with pytest.raises(RuntimeError, match="hyperflare_recipes.components.collectives.PreparedBroadcast"):
        proposal.prepare_broadcast(runtime=object(), session=None, coordinator=None, name="draft")

    with pytest.raises(RuntimeError, match="hyperflare_recipes.components.collectives.PreparedBroadcast"):
        PreparedDraftBlockBroadcast(
            [], torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 1, 4)), torch.zeros((1, 1), dtype=torch.bool),
            torch.zeros(1, dtype=torch.int64),
            runtime=object(), session=None, coordinator=None, name="block",
        )

    # When hyperflare_recipes.components.collectives is available, delegate to its PreparedBroadcast.
    calls = []

    class FakeBroadcast:
        def __init__(self, tensors, **kwargs):
            calls.append((len(tensors), kwargs))

    fake_root = types.ModuleType("hyperflare_recipes")
    fake_components = types.ModuleType("hyperflare_recipes.components")
    fake_collectives = types.ModuleType("hyperflare_recipes.components.collectives")
    fake_collectives.PreparedBroadcast = FakeBroadcast
    fake_components.collectives = fake_collectives
    fake_root.components = fake_components
    monkeypatch.setitem(sys.modules, "hyperflare_recipes", fake_root)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components", fake_components)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components.collectives", fake_collectives)

    verifier.prepare_broadcast(runtime="rt")
    assert calls == [(1, {"runtime": "rt"})]
    assert isinstance(verifier.broadcast, FakeBroadcast)
