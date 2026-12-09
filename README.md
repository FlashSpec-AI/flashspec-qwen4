# FlashSpec · Qwen4-35B-A3B-FP8

[![Blog](https://img.shields.io/badge/Blog-flashspec.de-2B4ACB?style=flat-square)](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-334155?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
[![GPU](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20%28SM120%29-334155?style=flat-square)](#benchmarks)
[![License](https://img.shields.io/badge/License-Apache--2.0-334155?style=flat-square)](LICENSE)

Speculative decoding for the unmodified [official Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) checkpoint on one RTX PRO 6000 Blackwell (96 GB). No requantization, no pruning, no retraining: 369–594 tok/s for one user and 9,955–12,896 tok/s for 256 users, 2.1–3.8× stock vLLM autoregressive decoding on the same card.

**[Read the blog post](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/)** ([中文](https://flashspec.de/zh/blog/rsi-blackwell-speculative-decoding/)) · **[Watch the 60 fps live demo on flashspec.de →](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/)** · [Download the demo (MP4)](assets/demo.mp4)

![FlashSpec Qwen4-35B-A3B-FP8 Throughput Scaling](assets/throughput_scaling.svg)

## Benchmarks

Output throughput of each profile, against stock vLLM autoregressive decoding (`vLLM AR`, `bf151b7eb`) on the same machine.

| Concurrency | Profile | Mixed (tok/s) | Math (tok/s) | Step time (ms) | vs vLLM AR (Mixed / Math) |
|---:|---|---:|---:|---:|---:|
| `c=1` | `low-latency` (default) | **369** | **594** | **9.06** | **2.3× / 3.8×** |
| `c=16` | `balanced` | **2,082** | **3,347** | **23.70** | — |
| `c=256` | `high-throughput` | **9,955** | **12,896** | **69.22** | **2.1× / 2.7×** |

One RTX PRO 6000 at its 600 W power limit, 1,024 output tokens, `T=1.0`, `top_p=0.95`, `top_k=20`; Mixed is `bench-v2 dev`, Math is `math_word`. For one user the 9.06 ms step is **92.6%** of the card's memory-bandwidth limit; at 256 users the 69.22 ms step is **83.8%** of its compute limit. Limit measurements and GPU validation are in [VALIDATION.md](VALIDATION.md); other concurrency levels and the SGLang / vLLM DFlash2 baselines are in the [blog post](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/#benchmarks).

## Quickstart

Linux x86-64, CUDA 13.0, Python 3.12. The `high-throughput` profile needs at least 32 GiB of host RAM.

```bash
curl -fsSL https://flashspec.de/install.sh | bash -s -- qwen4 --install-only
source ~/flashspec/flashspec-qwen4/.venv/bin/activate
flashspec serve
```

Pick the profile that matches your load:

| Load | Command |
|---|---|
| 1 user (default) | `flashspec serve` |
| ~16 users | `flashspec serve --profile balanced` |
| Full card, 256 users | `flashspec serve --profile high-throughput --concurrency 256` |

From a clone, run `./scripts/setup_g4.sh`, `source .venv/bin/activate` and `flashspec verify-receipts` (a one-time kernel check on your GPU) before `flashspec serve`. Models download automatically, and the server exposes an OpenAI-compatible API at `http://127.0.0.1:8000/v1` with model name `qwen4-35b`.

## Key Optimizations

- **Shorter decode steps.** The linear-attention state is written back two steps late with bit-identical output, and sampling runs on the GPU without a CPU round trip.
- **Side work on its own SMs.** CUDA Green Contexts give state commits and embedding transfers a fixed slice of the GPU, so they overlap the main decode instead of stalling it.
- **Full waves for BF16 layers.** CUTLASS Stream-K kernels split the reduction across SMs, so the dense layers no longer leave the last wave half empty at 256 users.

Every change was found and verified by an automated profile-and-test loop; the [blog post](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/#rsi-loop) tells the full story, including what did not work.

## Sister Project

[FlashSpec-AI/flashspec-qwen-38fn](https://github.com/FlashSpec-AI/flashspec-qwen-38fn): single-GPU speculative decoding for Qwen3.8-Flash-Next on the same RTX PRO 6000 Blackwell.

## Acknowledgments

Thanks to Qwen, NVIDIA, Inco AI, RadixArk, [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer) and [CUTLASS](https://github.com/NVIDIA/cutlass).

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); upstream dependencies and models keep their own licenses. Contact: [contact@flashspec.de](mailto:contact@flashspec.de).
