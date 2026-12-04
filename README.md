# Hyperflare Jetson Recipes

> [!WARNING]
> **Highly experimental.** This repository contains unofficial, experimental
> model recipes and Jetson CUDA kernels for SM87 (NVIDIA Jetson Orin / GA10B)
> and SM110 (NVIDIA Jetson Thor / Breeze) targeting
> [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
> (Flare / Helios). Expect breaking changes, rough edges, limited testing, and
> no stability or support guarantees. Official SM103/SM120/SM121 recipes live in
> [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).

## What is in this repository

- `csrc/ptq1_0_ops.cu` — custom SM87 CUDA kernels for 1.625-bit `PTQ1_0` linear
  and SwiGLU GEMV/dequantization, aligned `Q4_0` MTP projections, fused
  RMSNorm/FWHT/Q8 quantization, fused QK-norm/RoPE/packed-FP8 KV writes, and
  Gated DeltaNet (GDN) recurrent updates.
- `csrc/pq2_q8_ops.cu` — custom SM87 CUDA kernels for 2-bit ternary `PQ2_0`
  (group-128, FWHT-4096) and `Q8_0` (group-32) linear/SwiGLU GEMV (`M = 1..2`),
  coalesced Tensor Core (`M = 3..16`), and BF16 dequantization, plus fused
  FWHT/Q8 quantization, 3D M-RoPE packed-FP8 KV writes, grouped dynamic
  convolutions, and low-rank candidate scoring.
- `hyperflare_jetson_recipes/preparation/breeze.py` — standalone Breeze
  preparation session, AOT cache scoping, and shared 256B-aligned workspace and
  counter buffers for SM110/Jetson Thor.
- `hyperflare_jetson_recipes/components/` — SM87 and SM110/Breeze preparation
  components (FlashInfer FA2 paged and ragged attention wrappers, GDN SM87
  recurrent helpers, `PTQ1_0`/`Q4_0` and `PQ2_0`/`Q8_0` linear wrappers,
  DFlash2 grouped convolution and candidate selector helpers, Breeze linear /
  MoE / GDN / PLE wrappers, and speculative draft/verification helpers).
- `hyperflare_jetson_recipes/recipes/ternary_bonsai/` — experimental recipe for
  `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (hybrid GDN + GQA architecture with
  single-layer `Q4_0` MTP speculation and two-plane packed FP8 E4M3 KV cache).
- `hyperflare_jetson_recipes/recipes/ternary_bonsai_9b/` — experimental
  multimodal recipe for `prism-ml/Ternary-Bonsai-2-9B-gguf` (`PQ2_0` Qwen3.5-9B
  hybrid GDN + GQA trunk, `Q8_0`/`F16` 27-block ViT vision encoder capped at
  `4,096` patches / `1,024` visual tokens, and 6-layer `Q8_0` DFlash2 block
  speculative drafter, default `max_concurrency=1`, `image_concurrency=1`,
  `prefill_chunk=512`, `--mtp-only`, and sparse verification widths
  `(1, 2, 4, 6, 8, 12, 16)`).
- `hyperflare_jetson_recipes/recipes/qwen38/` — experimental multimodal SM110
  recipe for `nvidia/Qwen3.8-Flash-Next-FP4-Local` (hybrid GDN + QSA FP8
  rolling-ring architecture with NVFP4-CSF routed experts, staged PLE, ViT
  vision encoder, and single-layer MTP speculation backed by
  [Breeze](https://github.com/NVIDIA-AI-IOT/breeze)).
- `hyperflare_jetson_recipes/cli.py` — `ignition-jetson` CLI wrapper over
  `ignition.cli.main`.
- `hyperflare_jetson_recipes/gguf_reader.py` — lightweight GGUF checkpoint
  reader.
- `scripts/profile_bonsai.py` — standalone CUDA graph and kernel profiler for
  `Ternary-Bonsai-2.5-27B`.

## Requirements and status

- **Target hardware**: NVIDIA Jetson Orin (`SM87` / `ga10b`) — exercised on
  Jetson AGX Orin 64 GB (preparation and serving) and Jetson Orin Nano Super
  8 GB (serving exported cores) — and NVIDIA Jetson Thor (`SM110` / `gb10b`,
  preparation and serving). Other architectures are untested.
- **Dependencies**:
  - `flare` / `ignition` / `flare-heliopause` built for `aarch64` (`SM87` or
    `SM110`). On JetPack 6 (Python 3.10 / CUDA 12.6 / PyTorch 2.11 / Triton
    3.6), SM87 preparation currently also depends on the experimental
    `jetson/jetpack6-toolchain` compatibility shims.
  - FlashInfer and PyTorch compiled for the target Jetson architecture.
  - [Breeze](https://github.com/NVIDIA-AI-IOT/breeze) (tested at commit
    `51ab00e`, optional on Orin) for `SM110` preparation, alongside a Core
    (`ignition`) build with SM110 platform support.

## Usage

Export a `ga10b` runtime core on a host with sufficient RAM (such as Jetson AGX
Orin 64 GB):

```sh
# Ternary-Bonsai-2.5-27B (PTQ1_0 + Q4_0 MTP)
python -m hyperflare_jetson_recipes.cli export /path/to/ternary-bonsai-2.5-27b \
  --gpus 0 \
  --max-concurrency 1 \
  --prefill-chunk-size 64 \
  --mtp-draft-tokens 4 \
  --mtp-only \
  --speculative-token-capacity 16 \
  --autotune-effort off

# Ternary-Bonsai-2-9B (PQ2_0 + Q8_0 mmproj + Q8_0 DFlash2)
python -m hyperflare_jetson_recipes.cli export /path/to/ternary-bonsai-2-9b \
  --gpus 0 \
  --autotune-effort off
```

Serve an exported core with the native `flare` binary (for example, on Jetson
AGX Orin or Jetson Orin Nano Super 8 GB):

```sh
# Jetson AGX Orin 64 GB (Ternary-Bonsai-2-9B with default DFlash2)
flare run /path/to/ga10b-tp1-CORE --host 127.0.0.1 --port 8000

# Jetson Orin Nano Super 8 GB (Ternary-Bonsai-2-9B after dropping page caches)
flare run /path/to/ga10b-tp1-CORE --host 127.0.0.1 --port 8000 \
  --max-concurrency 1 --memory-limit -256M
```

On 8 GB Jetson Orin Nano Super, memory is extremely tight; see
[docs/jetson-low-memory.md](docs/jetson-low-memory.md) for the full low-memory
OS setup (`~7.16 GiB` `MemAvailable` idle, `nvmap` page pool disabled, single
`zram0`, `swiotlb=2048`, and MAXN Super clocks).

## License

Licensed under the [Apache License 2.0](LICENSE).
