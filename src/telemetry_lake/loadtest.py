"""Concurrent load generator for the telemetry-lake serving endpoint.

Stdlib only.  Uses ThreadPoolExecutor + urllib.request to fire POST requests
at a running model server and collect latency / error statistics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


def percentile(sorted_values: list[float], p: float) -> float:
    """Return the p-th percentile using the nearest-rank method.

    The nearest-rank method selects the value at rank ceil(p/100 * N)
    (1-indexed), clamped to [1, N].  For an empty list a ValueError is raised.
    """
    import math

    if not sorted_values:
        raise ValueError("percentile() requires a non-empty list")
    n = len(sorted_values)
    rank = math.ceil(p / 100.0 * n)
    rank = max(1, min(rank, n))
    return sorted_values[rank - 1]


def _fire_request(url: str, payload: dict, timeout_s: float) -> dict:
    """Execute a single POST request and return a result record."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    status: int | None = None
    error: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            resp.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
    except Exception as exc:
        error = type(exc).__name__
    latency_ms = (time.monotonic() - t0) * 1000.0
    return {"latency_ms": latency_ms, "status": status, "error": error}


def run_load(
    url: str,
    payload: dict,
    total_requests: int,
    workers: int,
    timeout_s: float = 5.0,
) -> dict:
    """Run *total_requests* POST requests against *url* using *workers* threads.

    Returns a summary dict with throughput, latency percentiles, error counts.
    Never raises on individual request failures — they are counted.
    """
    started_at = time.monotonic()
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_fire_request, url, payload, timeout_s)
            for _ in range(total_requests)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    duration_s = time.monotonic() - started_at

    ok_count = sum(1 for r in results if r["error"] is None and r["status"] is not None and 200 <= r["status"] < 300)
    error_count = total_requests - ok_count

    latencies = sorted(r["latency_ms"] for r in results)

    if latencies:
        latency_summary: dict[str, float] = {
            "mean": sum(latencies) / len(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": latencies[-1],
        }
    else:
        latency_summary = {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}

    throughput_rps = total_requests / duration_s if duration_s > 0 else 0.0

    return {
        "total": total_requests,
        "ok": ok_count,
        "errors": error_count,
        "error_rate": error_count / total_requests if total_requests > 0 else 0.0,
        "throughput_rps": throughput_rps,
        "latency_ms": latency_summary,
        "started_at": started_at,
        "duration_s": duration_s,
    }


def write_report(report: dict, path: str) -> None:
    """Write *report* as pretty JSON to *path*."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test the predict endpoint")
    parser.add_argument("--url", required=True, help="Target URL")
    parser.add_argument("--payload-file", required=True, help="JSON file with request payload")
    parser.add_argument("--requests", type=int, default=200, dest="total_requests")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=5.0, dest="timeout_s")
    parser.add_argument("--report", default=None, help="Path to write JSON report")
    args = parser.parse_args()

    with open(args.payload_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    report = run_load(
        url=args.url,
        payload=payload,
        total_requests=args.total_requests,
        workers=args.workers,
        timeout_s=args.timeout_s,
    )

    if args.report:
        write_report(report, args.report)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
