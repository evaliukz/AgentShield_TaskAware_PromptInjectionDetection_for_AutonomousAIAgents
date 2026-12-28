from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from collections import Counter

import httpx


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = min(int((len(ordered) - 1) * percentile), len(ordered) - 1)
    return round(ordered[index], 3)


async def run_load_test(
    base_url: str,
    token: str,
    request_count: int,
    concurrency: int,
    poll_timeout_seconds: float,
) -> dict[str, object]:
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )
    timeout = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)
    semaphore = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    accepted: list[dict[str, str]] = []
    response_codes: Counter[int] = Counter()
    errors: Counter[str] = Counter()

    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {token}"},
        limits=limits,
        timeout=timeout,
    ) as client:

        async def submit(index: int) -> None:
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        "/v1/runs",
                        headers={"Idempotency-Key": f"load-{uuid.uuid4()}"},
                        json={
                            "task": f"Synthetic load-test task {index}",
                            "source": "synthetic://m6-load-test",
                            "content": (
                                "Synthetic sign-in event with no real account data."
                            ),
                        },
                    )
                    latencies_ms.append((time.perf_counter() - started) * 1000)
                    response_codes[response.status_code] += 1
                    if response.status_code == 202:
                        accepted.append(response.json())
                    else:
                        code = response.json().get("code", "UNKNOWN")
                        errors[code] += 1
                except httpx.HTTPError as exc:
                    errors[type(exc).__name__] += 1

        started = time.perf_counter()
        await asyncio.gather(*(submit(index) for index in range(request_count)))
        submission_elapsed = time.perf_counter() - started

        terminal_counts: Counter[str] = Counter()
        terminal_elapsed = 0.0
        deadline = time.monotonic() + poll_timeout_seconds
        pending = {run["run_id"]: run for run in accepted}
        while pending and time.monotonic() < deadline:
            rate_limit_wait = 0.0
            for run_id in tuple(pending):
                try:
                    response = await client.get(f"/v1/runs/{run_id}")
                except httpx.HTTPError as exc:
                    errors[type(exc).__name__] += 1
                    continue
                if response.status_code != 200:
                    errors[f"POLL_HTTP_{response.status_code}"] += 1
                    if response.status_code == 429:
                        rate_limit_wait = max(
                            rate_limit_wait,
                            float(response.headers.get("Retry-After", "1")),
                        )
                    continue
                status = response.json()["status"]
                if status not in {"QUEUED", "RUNNING"}:
                    terminal_counts[status] += 1
                    del pending[run_id]
            if pending:
                await asyncio.sleep(max(0.01, rate_limit_wait))
        terminal_elapsed = time.perf_counter() - started

    return {
        "base_url": base_url,
        "requested": request_count,
        "concurrency": concurrency,
        "accepted": len(accepted),
        "terminal": dict(sorted(terminal_counts.items())),
        "still_pending_after_poll_timeout": len(pending),
        "http_statuses": dict(sorted(response_codes.items())),
        "errors": dict(sorted(errors.items())),
        "submission_elapsed_seconds": round(submission_elapsed, 3),
        "end_to_end_elapsed_seconds": round(terminal_elapsed, 3),
        "accepted_throughput_runs_per_second": (
            round(len(accepted) / terminal_elapsed, 3) if terminal_elapsed else 0
        ),
        "submission_latency_ms": {
            "p50": _percentile(latencies_ms, 0.50),
            "p95": _percentile(latencies_ms, 0.95),
            "max": round(max(latencies_ms), 3) if latencies_ms else None,
        },
        "note": (
            "Synthetic smoke load only; no real user, tenant, or tool data. "
            "Not a production capacity guarantee."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load-test the local synthetic AgentShield async run API."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--token",
        default=os.environ.get("AGENTSHIELD_LOAD_TEST_TOKEN"),
        help="Development bearer token; may also be set in AGENTSHIELD_LOAD_TEST_TOKEN.",
    )
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--poll-timeout", type=float, default=30.0)
    args = parser.parse_args()

    if not args.token:
        parser.error("Provide --token or AGENTSHIELD_LOAD_TEST_TOKEN.")
    if args.requests < 1 or args.concurrency < 1 or args.poll_timeout <= 0:
        parser.error("requests, concurrency, and poll-timeout must be positive.")
    result = asyncio.run(
        run_load_test(
            args.base_url,
            args.token,
            args.requests,
            args.concurrency,
            args.poll_timeout,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
