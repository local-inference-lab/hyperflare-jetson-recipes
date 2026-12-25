# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Continuation state pool (3D MRoPE tracker and partial KV pages) for PaddleOCR-VL-1.8 on SM87."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.state import StateLayout, StateStorage

from .config import KvDtype, PAGE_TOKENS, TextConfig

MROPE_STATE_REGION = "mrope_state"


def kv_torch_dtype(kv_dtype: KvDtype) -> torch.dtype:
    if kv_dtype == "fp8":
        return torch.float8_e4m3fn
    if kv_dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")


def page_shape(text: TextConfig) -> tuple[int, int, int, int, int]:
    """Per-page KV layout `[num_layers, 2 (K/V), PAGE_TOKENS, num_kv_heads, head_dim]`."""
    return (text.num_hidden_layers, 2, PAGE_TOKENS, text.num_key_value_heads, text.head_dim)


def page_bytes(text: TextConfig, *, kv_dtype: KvDtype = "fp8") -> int:
    return text.kv_bytes_per_token(kv_dtype) * PAGE_TOKENS


def continuation_layout(text: TextConfig, *, kv_dtype: KvDtype = "fp8") -> StateLayout:
    """Per-request continuation state: partial KV page, last_hidden, consumed_tokens, and 4-int64 MRoPE state."""
    pbytes = page_bytes(text, kv_dtype=kv_dtype)
    regions = [
        ("trunk_kv", (pbytes,), torch.uint8),
        ("last_hidden", (text.hidden_size,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        # [0]=pos_next, [1]=img_base, [2]=img_max_dim, [3]=rope_delta (preserved across snapshots/restores)
        (MROPE_STATE_REGION, (4,), torch.int64),
    ]
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    kv_shape: tuple[int, int, int, int, int] = (18, 2, PAGE_TOKENS, 2, 128)
    kv_dtype: KvDtype = "fp8"

    @classmethod
    def for_model(
        cls,
        text: TextConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        kv_dtype: KvDtype = "fp8",
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        layout = continuation_layout(text, kv_dtype=kv_dtype)
        pbytes = page_bytes(text, kv_dtype=kv_dtype)
        shape = page_shape(text)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        kv_tensor = (
            torch.zeros((pages, pbytes), dtype=torch.uint8, device=device)
            if storage is None
            else storage.device_allocate(
                "trunk_kv", (maximum, pbytes), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
            )
        )
        backing.memory_capacity[1] = pages
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            {"trunk_kv": kv_tensor},
            kv_shape=shape,
            kv_dtype=kv_dtype,
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def mrope_state(self) -> torch.Tensor:
        return self.region(MROPE_STATE_REGION)

    def layer_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return typed `[pages, PAGE_TOKENS, num_kv_heads, head_dim]` strided views for `layer_idx`."""
        dtype = kv_torch_dtype(self.kv_dtype)
        kv = self.pages["trunk_kv"].view(dtype).view(-1, *self.kv_shape)
        return kv[:, layer_idx, 0], kv[:, layer_idx, 1]

    def partial_pages(self):
        return tuple(self.pages.items())

    def draft_pages(self):
        return ()

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
