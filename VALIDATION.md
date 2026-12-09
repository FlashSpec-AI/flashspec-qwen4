# Validation

The official serialized FP8 target uses [128,128] weight scales; no UE8M0 requantization or DeepGEMM. The verified configuration uses FP32 GDN checkpoints, probabilistic DFlash2 block verification, FP8 KV cache and 16,384-token maximum context.

## Standalone wheel GPU validation

RTX PRO 6000 Blackwell (188 SM, 96 GB, 600 W cap). Standalone wheel, no external overlay on `PYTHONPATH`: **17/17** locally rebuilt GPU receipts (`passed=True`), zero absolute-path leaks, `N=128` Tier-0 checks at positions `{0,1,7}` against official native FP8, zero KV preemptions and zero OOM. Mixed `dev` and `math_word` closed-loop runs: 1,024 tokens, T=1.0, top_p=0.95, top_k=20, 15 s warm-up, 45 s steady.

| Tier | Command | Tier-0 (`N=128`, `{0,1,7}`) | Mixed `dev` tok/s | `math_word` tok/s | `dev` / `mw` Total tok/s | `dev` / `mw` ITL p50 (ms) | `dev` / `mw` TPOT p50 (ms) | `dev` / `mw` TTFT p95 (ms) | `dev` / `mw` MAL | Preemptions |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `flashspec serve` | PASS | **369.28** | **594.38** | 400.34 / 678.03 | **9.06** / 9.20 | 2.16 / 1.54 | 35.6 / 36.3 | 3.40 / 5.68 | 0 |
| `c=16` | `flashspec serve --profile balanced` | PASS | **2,081.76** | **3,347.33** | 2,250.51 / 3,809.79 | **23.70** / 24.53 | 6.40 / 4.20 | 279.1 / 286.2 | 3.22 / 5.66 | 0 |
| `c=256` | `flashspec serve --profile high-throughput --concurrency 256` | PASS | **9,955.06** | **12,895.52** | 10,737.51 / 14,636.93 | **69.22** / 73.69 | 21.71 / 18.13 | 1,254.4 / 950.2 | 2.80 / 4.04 | 0 |

### Roof denominators

- **`c=1`:** Wheel ITL p50 9.06 ms = **92.60%** of the 8.39 ms uniform-route roof. **97.46%** of the uniform-route roof on GPU-busy time (research-server CUPTI: 8.39 / 8.609 ms; GPU active fraction ~91.2%). Current-wheel SSE (1,024 tokens, T=1.0, seed=42): 8.84 ms chunk ITL p50, 36.54 ms TTFT, 400.59 tok/s on one trajectory. [Demo](assets/demo.mp4): earlier research build, 483.1 tok/s.
- **`c=16`:** Wheel ITL p50 23.70 ms = **76.7%** against the `M=96` steady-state real-route roof (18.18 ms, 157.12 active experts); **67.3%** against the CUPTI-weighted roof of 16.05 ms on the research server (~23.87 ms/step). 100% SLO goodput at TTFT < 2,000 ms and ITL p95 < 50 ms (25.77 ms dev / 31.85 ms math ITL p95).
- **`c=256`:** Calibrated silicon roof 58.0 ms at `M=768`, ~59.6 ms at `M=896` (404.7 TFLOPS BF16, 782.6 TFLOPS FP8). Research-server CUPTI: 96.3% PLE overlap, 97.1% RecoverSSM overlap, 98.75% CUTLASS Stream-K hit rate.

### Profiles

| Profile | Concurrency | Draft K | Backend |
|---|---:|---|---|
| Low latency (default) | 1 | 7 fixed | Humming indexed W8A16 |
| Balanced (`c16`) | 16 | 7 adaptive (or `--fixed-k`) | Humming indexed W8A16 |
| High throughput | 64, 128 | 7 adaptive | Tuned Triton FP8 W8A8 |
| High throughput | 256 | 4 adaptive | Tuned Triton FP8 W8A8 |

Low latency uses a 64-sequence scheduler limit. Balanced uses resident PLE, HC Pad264 (`M >= 64` for certified pairs), 48-SM Green Context commit at >=16 requests, medium-batch BF16/HC Up and 24-sequence scheduler limit (SplitV=1 at the 16-request operating point). High throughput uses `--green-ctx-sms 64` (alternate 80), 16-SM PLE prefetch, CUTLASS 4.8.0 Stream-K, fused MoE epilogue, adaptive verification slope 0.015.

## Previous standalone wheel GPU validation (commit `4f0a319`, 4-tier archive)

The previous standalone wheel (`4f0a319`, 9/9 GPU receipts before the CUTLASS Stream-K, vectorized HC Down / MoE tail, and balanced-profile additions) passed all four concurrency tiers including intermediate `c=64` and `c=128` via `flashspec serve` with `N=128` Tier-0 PASS, zero preemptions, and zero OOM:

| Tier | Command | Tier-0 (`N=128`, `{0,1,7}`) | Mixed `dev` tok/s | `math_word` tok/s | `dev` / `mw` ITL p50 (ms) | `dev` / `mw` TPOT p50 (ms) | `dev` / `mw` TTFT p95 (ms) | `dev` / `mw` MAL | Preemptions |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `flashspec serve --profile low-latency` | PASS | 367.15 | 580.29 | 9.29 / 9.42 | 2.45 / 1.57 | 35.7 / 36.8 | 3.46 / 5.66 | 0 |
| `c=64` | `flashspec serve --profile high-throughput --concurrency 64` | PASS | 5,139.81 | 7,969.19 | 37.48 / 39.31 | 10.92 / 7.06 | 433.5 / 466.6 | 3.16 / 5.46 | 0 |
| `c=128` | `flashspec serve --profile high-throughput --concurrency 128` | PASS | 7,400.52 | 10,923.08 | 51.44 / 57.12 | 15.46 / 10.23 | 592.6 / 672.9 | 3.11 / 5.38 | 0 |
| `c=256` | `flashspec serve --profile high-throughput --concurrency 256` | PASS | 9,833.44 | 12,719.99 | 69.95 / 74.88 | 22.32 / 18.47 | 950.8 / 894.2 | 2.78 / 4.03 | 0 |

## Rebuild on the serving machine

```bash
flashspec verify-receipts --only all
```

Shipped tuning JSONs are candidates, not receipts. The 17 gates rebuild source and device/ABI fingerprints locally: BF16 and balanced BF16/HC Up, vectorized HC Down, fused Humming tail, conv state, CUTLASS Stream-K (312/318 candidates certified against native and existing BF16 paths), GDN W2, HC Pad264, indexed Humming (low latency and balanced), MoE epilogue and route, Green Context commit (high throughput and balanced), PLE (128B/256B rows), shared gate and Stream-K/Lt. Numerical and timing checks are separate; the commit overlap gate uses a draft-compute proxy, not E2E certification. For high throughput, provide `CUTLASS_INCLUDE_DIR` if CUTLASS 4.8.0 headers are not discovered. Use `flashspec verify-receipts --only <profile>` for one profile.

Serve default with `flashspec serve`; other headline profiles: `flashspec serve --profile balanced`, `flashspec serve --profile high-throughput --concurrency 256`.

Smoke checks (one server at a time): `scripts/smoke_test.sh low-latency`, `scripts/smoke_test.sh balanced`, or `scripts/smoke_test.sh high-throughput --concurrency 256` (also 64 or 128). Smoke tests do not replace the Tier-0 and benchmark gates above.

CPU gates: run `pytest -q`, `ruff check .`, and build/install a wheel in a clean Python 3.12 environment. No GPU is needed for these checks.
