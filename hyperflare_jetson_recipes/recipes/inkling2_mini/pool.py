# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident continuation state (local K4V8 KV rings + sconv histories) and global K4V8 KV pages."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage

from hyperflare_jetson_recipes.components.fa2_sm87 import k4v8_layer_bytes

from .config import DEFAULT_PREFILL_CHUNK, Inkling2MiniConfig, PAGE_TOKENS


def page_specs(config: Inkling2MiniConfig, *, dspark: bool = False):
    """Yield global K4V8 KV for all 8 trunk global visits, plus optional K4V8 DSpark draft KV."""
    trunk_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, config.num_kv_heads, config.head_dim)
    yield "global_kv", (config.num_global_visits * trunk_layer_bytes,)
    if dspark:
        if config.draft is None:
            raise ValueError("DSpark page layout requires loaded DraftConfig")
        dc = config.draft
        draft_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, dc.num_kv_heads, dc.head_dim)
        yield "draft_kv", (dc.num_layers * draft_layer_bytes,)


def page_bytes(config: Inkling2MiniConfig, *, dspark: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, dspark=dspark))


def continuation_layout(
    config: Inkling2MiniConfig,
    *,
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    dspark: bool = False,
) -> StateLayout:
    """Per-request continuation state: 40 local K4V8 KV rings, 48x4 sconv histories, global partial page, optional DSpark RNN context."""
    ring_len = config.ring_len(prefill_chunk)
    n_visits = len(config.visits)
    n_local = config.num_local_visits
    kv_width = config.num_kv_heads * config.head_dim
    hist_len = config.sconv_kernel_size - 1
    local_layer_bytes = k4v8_layer_bytes(ring_len, config.num_kv_heads, config.head_dim)

    regions = [
        ("local_kv", (n_local, local_layer_bytes), torch.uint8),
        ("kv_sconv", (n_visits, 2, hist_len, kv_width), torch.bfloat16),
        ("out_sconv", (n_visits, 2, hist_len, config.hidden), torch.bfloat16),
    ]
    if dspark:
        regions.append(("draft_rnn_context", (config.hidden,), torch.bfloat16))
    for name, shape in page_specs(config, dspark=dspark):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    config: Inkling2MiniConfig
    ring_len: int
    visit_to_global: tuple[int, ...]
    visit_to_local: tuple[int, ...]
    dspark: bool = False

    @classmethod
    def for_model(
        cls,
        config: Inkling2MiniConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
        dspark: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        layout = continuation_layout(config, prefill_chunk=prefill_chunk, dspark=dspark)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        regions = {}
        for name, shape in page_specs(config, dspark=dspark):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
                )
            )
        backing.memory_capacity[1] = pages

        v2g, v2l = [], []
        g_idx = l_idx = 0
        for phys, _ in config.visits:
            if config.is_local(phys):
                v2g.append(-1)
                v2l.append(l_idx)
                l_idx += 1
            else:
                v2g.append(g_idx)
                v2l.append(-1)
                g_idx += 1
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            regions,
            config=config,
            ring_len=config.ring_len(prefill_chunk),
            visit_to_global=tuple(v2g),
            visit_to_local=tuple(v2l),
            dspark=dspark,
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def draft_rnn_context(self) -> torch.Tensor:
        return self.region("draft_rnn_context")

    def partial_pages(self):
        return tuple(self.pages.items())

    def draft_pages(self):
        return ()

    def kv_caches(self, visit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return (k_cache, ksf_cache, v_cache, ring_len) for logical visit (ring_len=0 for global paged)."""
        Hkv = self.config.num_kv_heads
        D = self.config.head_dim
        g_idx = self.visit_to_global[visit]
        if g_idx >= 0:
            layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, Hkv, D)
            k_plane = PAGE_TOKENS * Hkv * (D // 2)
            ksf_plane = PAGE_TOKENS * Hkv * (D // 16)
            v = self.pages["global_kv"].view(-1, self.config.num_global_visits, layer_bytes)[:, g_idx]
            k = v[:, :k_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 2))
            ksf = v[:, k_plane : k_plane + ksf_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 16))
            vv = v[:, k_plane + ksf_plane :].unflatten(1, (PAGE_TOKENS, Hkv, D))
            return k, ksf, vv, 0
        l_idx = self.visit_to_local[visit]
        k_plane = self.ring_len * Hkv * (D // 2)
        ksf_plane = self.ring_len * Hkv * (D // 16)
        v = self.region("local_kv")[:, l_idx]
        k = v[:, :k_plane].unflatten(1, (self.ring_len, Hkv, D // 2))
        ksf = v[:, k_plane : k_plane + ksf_plane].unflatten(1, (self.ring_len, Hkv, D // 16))
        vv = v[:, k_plane + ksf_plane :].unflatten(1, (self.ring_len, Hkv, D))
        return k, ksf, vv, self.ring_len

    def kv_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self.region("kv_sconv")
        return buf[:, visit, 0], buf[:, visit, 1]

    def out_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self.region("out_sconv")
        return buf[:, visit, 0], buf[:, visit, 1]

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
