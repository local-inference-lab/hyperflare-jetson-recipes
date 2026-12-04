# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident continuation state and native BF16 paged KV storage for Gemma 4."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage

from .config import ModelConfig, PAGE_TOKENS


def page_specs(config: ModelConfig):
    for index in range(config.first_kv_shared_layer):
        kv_heads = config.layer_kv_heads(index)
        dim = config.layer_head_dim(index)
        size = PAGE_TOKENS * kv_heads * dim * 2  # BF16 = 2 bytes/element
        for field in ("key", "value"):
            yield f"layer{index}.{field}", (size,)


def page_bytes(config: ModelConfig) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig) -> StateLayout:
    regions = [(name, shape, torch.uint8) for name, shape in page_specs(config)]
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]

    @classmethod
    def for_model(
        cls,
        config: ModelConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        layout = continuation_layout(config)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        regions = {}
        for name, shape in page_specs(config):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
                )
            )
        backing.memory_capacity[1] = pages
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions)

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    def partial_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        return tuple((name, tensor) for name, tensor in self.pages.items())

    def draft_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        return ()

    def clear_for_preparation(self) -> None:
        rows = int(self.memory_capacity[0].item())
        pages = int(self.memory_capacity[1].item())
        self.backing[:rows].zero_()
        for tensor in self.pages.values():
            tensor[:pages].zero_()

    def attention(self, layer: int, config: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
        donor = config.kv_source_layer(layer)
        kv_heads = config.layer_kv_heads(layer)
        dim = config.layer_head_dim(layer)
        shape = (-1, PAGE_TOKENS, kv_heads, dim)
        return (
            self.pages[f"layer{donor}.key"].view(torch.bfloat16).view(shape),
            self.pages[f"layer{donor}.value"].view(torch.bfloat16).view(shape),
        )
