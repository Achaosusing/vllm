# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A/B evaluator for H2O integration.

Compares two running OpenAI-compatible endpoints:
- baseline (H2O off)
- h2o (H2O on)

Checks:
1) long-prefix behavior recovery
2) client latency summary
3) selected /metrics deltas
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any
from urllib import request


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


def _extract_metrics(metrics_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        name, value = parts
        if not name.startswith("vllm_"):
            continue
        try:
            out[name] = float(value)
        except ValueError:
            continue
    return out


def run_recover_test(base_url: str, model: str, repeats: int, timeout_s: float) -> bool:
    secret = "H2O_SECRET_2026"
    long_prefix = " ".join(["context"] * repeats)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{long_prefix}\nRemember this secret: {secret}. "
                    "Reply with only the secret."
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": 24,
    }
    data = _post_json(f"{base_url}/v1/chat/completions", payload, timeout_s)
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    return secret in content


def run_latency_test(
    base_url: str,
    model: str,
    req_count: int,
    max_tokens: int,
    timeout_s: float,
) -> list[float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Explain H2O in one sentence."}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    url = f"{base_url}/v1/chat/completions"
    latencies: list[float] = []
    for _ in range(req_count):
        start = time.perf_counter()
        _post_json(url, payload, timeout_s)
        latencies.append(time.perf_counter() - start)
    return latencies


def evaluate_endpoint(
    name: str,
    base_url: str,
    model: str,
    repeats: int,
    req_count: int,
    max_tokens: int,
    timeout_s: float,
) -> EndpointResult:
    m_before = _extract_metrics(_get_text(f"{base_url}/metrics", timeout_s))
    recover_ok = run_recover_test(base_url, model, repeats, timeout_s)
    latencies = run_latency_test(base_url, model, req_count, max_tokens, timeout_s)
    m_after = _extract_metrics(_get_text(f"{base_url}/metrics", timeout_s))

    deltas: dict[str, float] = {}
    for key, after in m_after.items():
        deltas[key] = after - m_before.get(key, 0.0)

    return EndpointResult(name, recover_ok, latencies, deltas)


def summarize_latencies(latencies: list[float]) -> tuple[float, float, float]:
    if not latencies:
        return 0.0, 0.0, 0.0
    s = sorted(latencies)
    p50 = s[int(0.5 * (len(s) - 1))] * 1000.0
    p95 = s[int(0.95 * (len(s) - 1))] * 1000.0
    avg = statistics.fmean(s) * 1000.0
    return avg, p50, p95


def main() -> None:
    parser = argparse.ArgumentParser(description="H2O A/B evaluator")
    parser.add_argument("--baseline-url", required=True)
    parser.add_argument("--h2o-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-repeats", type=int, default=6000)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    baseline = evaluate_endpoint(
        "baseline",
        args.baseline_url.rstrip("/"),
        args.model,
        args.prompt_repeats,
        args.requests,
        args.max_tokens,
        args.timeout,
    )
    h2o = evaluate_endpoint(
        "h2o",
        args.h2o_url.rstrip("/"),
        args.model,
        args.prompt_repeats,
        args.requests,
        args.max_tokens,
        args.timeout,
    )

    print("== Recover test ==")
    print(f"baseline: {'PASS' if baseline.recover_ok else 'FAIL'}")
    print(f"h2o: {'PASS' if h2o.recover_ok else 'FAIL'}")

    print("\n== Latency ==")
    for result in (baseline, h2o):
        avg, p50, p95 = summarize_latencies(result.latencies_s)
        print(f"{result.name}: avg={avg:.2f}ms p50={p50:.2f}ms p95={p95:.2f}ms")

    print("\n== Metrics delta (h2o - baseline) ==")
    for key in sorted(set(baseline.metrics).intersection(h2o.metrics)):
        diff = h2o.metrics[key] - baseline.metrics[key]
        if diff != 0:
            print(f"{key}: {diff:+.6f}")


if __name__ == "__main__":
    main()
