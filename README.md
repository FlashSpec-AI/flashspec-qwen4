# FlashSpec · Qwen4-35B-A3B-FP8

Fast speculative decoding for the unmodified [official Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) checkpoint on a single RTX PRO 6000 Blackwell (96 GB). No requantization, no pruning, no retraining: 369 to 594 tokens per second for one user, and 9,955 to 12,896 for 256 users.

**[Read the blog post](https://flashspec.de/blog/rsi-blackwell-speculative-decoding/)** ([中文](https://flashspec.de/zh/blog/rsi-blackwell-speculative-decoding/)) · [flashspec.de](https://flashspec.de)

## Results

One RTX PRO 6000 Blackwell at its 600 W power limit, 1,024 output tokens, T=1.0, top_p=0.95, top_k=20.

| Concurrency | Profile | Mixed (tok/s) | Math (tok/s) | Step time (ms) |
|---:|---|---:|---:|---:|
| `c=1` | `low-latency` (default) | **369** | **594** | **9.06** |
| `c=16` | `balanced` | **2,082** | **3,347** | **23.70** |
| `c=256` | `high-throughput` | **9,955** | **12,896** | **69.22** |

For one user, the 9.06 ms step is 92.6% of the card's 8.39 ms memory-bandwidth limit. With 256 users, the 69.22 ms step is 83.8% of its 58.0 ms compute limit. Full metrics, other concurrency levels and how each limit is measured are in [VALIDATION.md](VALIDATION.md) and the blog post.

## Quickstart

Linux x86-64, CUDA 13.0, Python 3.12. The `high-throughput` profile needs at least 32 GiB of host RAM.

```bash
curl -fsSL https://flashspec.de/install.sh | bash -s -- qwen4 --install-only
source ~/flashspec/flashspec-qwen4/.venv/bin/activate
flashspec serve
```

`flashspec serve` starts the single-user `low-latency` profile. Use `--profile balanced` for around 16 users, or `--profile high-throughput --concurrency 256` for full-card serving.

From a clone, run `./scripts/setup_g4.sh`, `source .venv/bin/activate` and `flashspec verify-receipts` (a one-time kernel check on your GPU) before `flashspec serve`. Models download automatically. The server exposes an OpenAI-compatible API at `http://127.0.0.1:8000/v1` with model name `qwen4-35b`.

## Demo

1.0× real-time 60 fps recording on one RTX PRO 6000 (1,024 tokens, earlier build; current release measured 400.6 tok/s on the same prompt/seed).

<video src="assets/demo.mp4" controls muted playsinline width="100%"></video>

[Download video](assets/demo.mp4)

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); upstream dependencies and models keep their own licenses.

Contact: [contact@flashspec.de](mailto:contact@flashspec.de)
