# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident GDN histories, optional three-axis rotary offset, and packed K4V8 trunk+draft KV."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage

from hyperflare_jetson_recipes.components.fa2_sm87 import k4v8_layer_bytes
from hyperflare_jetson_recipes.components.runtime_helpers import ROTARY_OFFSET
from .config import Bonsai9BConfig, PAGE_TOKENS


def page_specs(config: Bonsai9BConfig, *, dflash: bool = False):
    """Yield packed K4V8 (INT4-K + UE4M3 scales + FP8-V) KV planes sharing one page table (lag_tokens=0)."""
    attn_layers = sum(1 for kind in config.layers if kind == "full_attention")
    trunk_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, config.num_kv_heads, config.head_dim)
    yield "trunk_kv", (attn_layers * trunk_layer_bytes,)
    if dflash:
        if config.dflash is None:
            raise ValueError("DFlash2 page layout requires loaded DFlash2 config")
        df = config.dflash
        draft_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, df.num_kv_heads, df.head_dim)
        yield "draft_kv", (df.num_layers * draft_layer_bytes,)


def page_bytes(config: Bonsai9BConfig, *, dflash: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, dflash=dflash))


def continuation_layout(
    config: Bonsai9BConfig,
    *,
    dflash: bool = False,
    rotary_offset: bool = False,
) -> StateLayout:
    """Per-request continuation state (GDN conv/recurrent + partial K4V8 KV pages + metadata)."""
    regions = []
    conv_ch = config.gdn_conv_channels
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend((
                (f"layer{index}.convolution", (config.ssm_conv_kernel - 1, conv_ch), torch.bfloat16),
                (f"layer{index}.recurrent", (config.ssm_num_v_heads, config.ssm_head_dim, config.ssm_head_dim), torch.bfloat16),
            ))
    for name, shape in page_specs(config, dflash=dflash):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    if rotary_offset:
        regions.append((ROTARY_OFFSET, (1,), torch.int64))
    return StateLayout.from_specs(regions, rotary_region=ROTARY_OFFSET if rotary_offset else None)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    dflash: bool = False

    @classmethod
    def for_model(
        cls,
        config: Bonsai9BConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        dflash: bool = False,
        rotary_offset: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        layout = continuation_layout(config, dflash=dflash, rotary_offset=rotary_offset)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        regions = {}
        for name, shape in page_specs(config, dflash=dflash):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
                )
            )
        backing.memory_capacity[1] = pages
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions, dflash=dflash)

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    def partial_pages(self):
        # Both trunk_kv and draft_kv share page_tables with lag_tokens=0.
        return tuple(self.pages.items())

    def draft_pages(self):
        return ()

    def recurrent(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.region(f"layer{layer}.convolution"), self.region(f"layer{layer}.recurrent")

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
