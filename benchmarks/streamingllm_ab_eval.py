# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A/B evaluation helper for StreamingLLM.

This script compares two running OpenAI-compatible vLLM endpoints:
- baseline (StreamingLLM disabled)
- streamingllm (StreamingLLM enabled)

It runs:
1) behavior check (long-prefix secret recovery)
2) client-side latency statistics
3) metrics snapshot diff for selected counters
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any
from urllib import error, request


@dataclass
class EndpointResult:
    name: str
    recover_ok: bool
    latencies_s: list[float]
    metrics: dict[str, float]


def _post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str, timeout_s: float) -> str:
    req = request.Request(url, method="GET")
    with request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def _extract_prom_metrics(metrics_text: str, prefixes: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith(prefixes):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        name, value = parts
        try:
            out[name] = float(value)
        except ValueError:
            continue
    return out


def run_recover_test(
    base_url: str,
    model: str,
    prompt_repeats: int,
    timeout_s: float,
) -> bool:
    secret = "STREAMINGLLM_SECRET_2026"
    long_prefix = " ".join(["filler"] * prompt_repeats)
    prompt = (
        f"{long_prefix}\n"
        f"Remember this exact secret: {secret}.\n"
        "Now answer with only the secret string."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 32,
    }
    try:
        data = _post_json(f"{base_url}/v1/chat/completions", payload, timeout_s)
    except error.URLError:
        return False

    choices = data.get("choices", [])
    if not choices:
        return False
    content = choices[0].get("message", {}).get("content", "")
    return secret in content


def run_latency_test(
    base_url: str,
    model: str,
    req_count: int,
    max_tokens: int,
    timeout_s: float,
) -> list[float]:
    latencies: list[float] = []
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Summarize KV cache in one sentence."}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    url = f"{base_url}/v1/chat/completions"

    for _ in range(req_count):
        start = time.perf_counter()
        _post_json(url, payload, timeout_s)
        latencies.append(time.perf_counter() - start)

    return latencies


def snapshot_metrics(base_url: str, timeout_s: float) -> dict[str, float]:
    text = _get_text(f"{base_url}/metrics", timeout_s)
    return _extract_prom_metrics(text, prefixes=("vllm_", "python_gc_"))


def evaluate_endpoint(
    name: str,
    base_url: str,
    model: str,
    prompt_repeats: int,
    req_count: int,
    max_tokens: int,
    timeout_s: float,
) -> EndpointResult:
    metrics_before = snapshot_metrics(base_url, timeout_s)
    recover_ok = run_recover_test(base_url, model, prompt_repeats, timeout_s)
    latencies_s = run_latency_test(base_url, model, req_count, max_tokens, timeout_s)
    metrics_after = snapshot_metrics(base_url, timeout_s)

    deltas: dict[str, float] = {}
    for key, after in metrics_after.items():
        deltas[key] = after - metrics_before.get(key, 0.0)

    return EndpointResult(
        name=name,
        recover_ok=recover_ok,
        latencies_s=latencies_s,
        metrics=deltas,
    )


def summarize_latency(latencies_s: list[float]) -> dict[str, float]:
    if not latencies_s:
        return {"count": 0.0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}

    sorted_vals = sorted(latencies_s)
    p50_idx = int(0.5 * (len(sorted_vals) - 1))
    p95_idx = int(0.95 * (len(sorted_vals) - 1))
    return {
        "count": float(len(sorted_vals)),
        "avg_ms": statistics.fmean(sorted_vals) * 1000.0,
        "p50_ms": sorted_vals[p50_idx] * 1000.0,
        "p95_ms": sorted_vals[p95_idx] * 1000.0,
    }


def print_report(a: EndpointResult, b: EndpointResult) -> None:
    print("== Behavior (secret recover) ==")
    print(f"{a.name}: {'PASS' if a.recover_ok else 'FAIL'}")
    print(f"{b.name}: {'PASS' if b.recover_ok else 'FAIL'}")

    print("\n== Client latency ==")
    for result in (a, b):
        stat = summarize_latency(result.latencies_s)
        print(
            f"{result.name}: count={int(stat['count'])} "
            f"avg={stat['avg_ms']:.2f}ms p50={stat['p50_ms']:.2f}ms "
            f"p95={stat['p95_ms']:.2f}ms"
        )

    print("\n== Metrics delta (B - A, keys in both) ==")
    common_keys = sorted(set(a.metrics).intersection(b.metrics))
    for key in common_keys:
        diff = b.metrics[key] - a.metrics[key]
        if diff != 0:
            print(f"{key}: {diff:+.6f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StreamingLLM A/B evaluator")
    parser.add_argument("--baseline-url", required=True)
    parser.add_argument("--streamingllm-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-repeats", type=int, default=6000)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    baseline = evaluate_endpoint(
        name="baseline",
        base_url=args.baseline_url.rstrip("/"),
        model=args.model,
        prompt_repeats=args.prompt_repeats,
        req_count=args.requests,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    streamingllm = evaluate_endpoint(
        name="streamingllm",
        base_url=args.streamingllm_url.rstrip("/"),
        model=args.model,
        prompt_repeats=args.prompt_repeats,
        req_count=args.requests,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )

    print_report(baseline, streamingllm)


if __name__ == "__main__":
    main()
