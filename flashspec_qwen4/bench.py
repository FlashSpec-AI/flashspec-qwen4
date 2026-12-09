# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
"""Small generated prompts and streaming completion usage; standard library only."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import Request, urlopen

SAMPLES = {
    "dev": "Explain how a hash table handles collisions, with a small example.",
    "math": "A train travels 120 km in 90 minutes. Explain its speed in km/h step by step.",
    "code": "Write a Python binary search function and explain its boundary conditions.",
}


def health(base):
    with urlopen(base.rstrip("/") + "/health", timeout=10) as response:
        return response.status == 200


def complete(base, prompt, max_tokens=256):
    payload = dict(model="qwen4-35b", messages=[dict(role="user", content=prompt)],
                   temperature=1.0, top_p=0.95, top_k=20, max_tokens=max_tokens,
                   stream=True, stream_options=dict(include_usage=True))
    request = Request(base.rstrip("/") + "/v1/chat/completions",
                      data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    tokens = None
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
    if tokens is None:
        raise RuntimeError("server omitted streaming usage; refusing a token estimate")
    return tokens


def run(args):
    if args.concurrency < 1 or args.duration <= 0:
        raise ValueError("concurrency and duration must be positive")
    if not health(args.base_url):
        raise RuntimeError("health check failed")
    start = time.monotonic()
    deadline = start + args.duration

    def worker(_):
        tokens = requests = 0
        while time.monotonic() < deadline:
            tokens += complete(args.base_url, SAMPLES[args.sample])
            requests += 1
        return tokens, requests

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(worker, range(args.concurrency)))
    elapsed = time.monotonic() - start
    print(json.dumps(dict(completion_tokens=sum(r[0] for r in rows), requests=sum(r[1] for r in rows),
                          elapsed_including_drain=elapsed,
                          output_tokens_per_second=sum(r[0] for r in rows)/elapsed,
                          sample=args.sample, concurrency=args.concurrency)))
