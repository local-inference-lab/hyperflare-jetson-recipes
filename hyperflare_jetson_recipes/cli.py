# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for Hyperflare Jetson recipes."""

import importlib.util
import os
from pathlib import Path

# Keep cuBLAS/cuBLASLt from reserving 20-40 MiB of workspace slabs on Jetson's 8 GB unified memory.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")

from ignition.cli import main as ignition_main

from .recipes import recipes


def _source_roots() -> tuple[tuple[str, Path], ...]:
    package_root = Path(__file__).resolve().parent
    roots: list[tuple[str, Path]] = [("hyperflare_jetson_recipes", package_root)]
    breeze_spec = importlib.util.find_spec("breeze")
    if breeze_spec is not None and breeze_spec.submodule_search_locations:
        roots.append(("breeze", Path(next(iter(breeze_spec.submodule_search_locations))).resolve()))
    return tuple(roots)


def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=recipes(),
        prog="ignition-jetson",
        source_roots=_source_roots(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
