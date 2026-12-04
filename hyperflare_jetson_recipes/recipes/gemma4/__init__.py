# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 E2B and E4B INT4 QAT recipe backed by Breeze and SSD-staged PLE."""

from .recipe import RECIPE

__all__ = ["RECIPE"]
