from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator

_BUCKETS_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class ServiceMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str], int] = defaultdict(int)
        self._runs: dict[tuple[str, str], int] = defaultdict(int)
        self._latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=4096)
        )
        self._queue_rejections = 0
        self._rate_limit_rejections = 0

    def request(self, method: str, path: str, status_code: int, elapsed: float) -> None:
        route = _safe_route(path)
        with self._lock:
            self._requests[(method, route)] += 1
            self._latencies[route].append(elapsed)

    def run(self, status: str) -> None:
        with self._lock:
            self._runs[(status, "count")] += 1

    def queue_rejected(self) -> None:
        with self._lock:
            self._queue_rejections += 1

    def rate_limit_rejected(self) -> None:
        with self._lock:
            self._rate_limit_rejections += 1

    def render_prometheus(self) -> str:
        with self._lock:
            requests = dict(self._requests)
            runs = dict(self._runs)
            latencies = {
                route: tuple(values) for route, values in self._latencies.items()
            }
            queue_rejections = self._queue_rejections
            rate_limit_rejections = self._rate_limit_rejections
        lines = [
            "# HELP agentshield_http_requests_total HTTP requests by route.",
            "# TYPE agentshield_http_requests_total counter",
        ]
        for (method, route), value in sorted(requests.items()):
            lines.append(
                f'agentshield_http_requests_total{{method="{method}",route="{route}"}} {value}'
            )
        lines.extend(
            [
                "# HELP agentshield_runs_total Runs by terminal or current status.",
                "# TYPE agentshield_runs_total counter",
            ]
        )
        for (status, _), value in sorted(runs.items()):
            lines.append(f'agentshield_runs_total{{status="{status}"}} {value}')
        lines.extend(
            [
                "# HELP agentshield_http_request_duration_seconds HTTP duration histogram.",
                "# TYPE agentshield_http_request_duration_seconds histogram",
            ]
        )
        for route, values in sorted(latencies.items()):
            for bucket in _BUCKETS_SECONDS:
                count = sum(value <= bucket for value in values)
                lines.append(
                    "agentshield_http_request_duration_seconds_bucket"
                    f'{{route="{route}",le="{bucket:g}"}} {count}'
                )
            lines.append(
                "agentshield_http_request_duration_seconds_bucket"
                f'{{route="{route}",le="+Inf"}} {len(values)}'
            )
            lines.append(
                f'agentshield_http_request_duration_seconds_count{{route="{route}"}} {len(values)}'
            )
            lines.append(
                f'agentshield_http_request_duration_seconds_sum{{route="{route}"}} {sum(values)}'
            )
        lines.extend(
            [
                "# HELP agentshield_queue_rejections_total Full-queue rejections.",
                "# TYPE agentshield_queue_rejections_total counter",
                f"agentshield_queue_rejections_total {queue_rejections}",
                "# HELP agentshield_rate_limit_rejections_total Rate-limit rejections.",
                "# TYPE agentshield_rate_limit_rejections_total counter",
                f"agentshield_rate_limit_rejections_total {rate_limit_rejections}",
            ]
        )
        return "\n".join(lines) + "\n"


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in (
            "correlation_id",
            "run_id",
            "tenant_id",
            "route",
            "status",
            "trace_id",
            "span_id",
            "worker",
            "error_type",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, sort_keys=True, ensure_ascii=True)


def configure_json_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


@contextmanager
def trace_span(name: str, correlation_id: str) -> Iterator[dict[str, str | int]]:
    span = {
        "trace_id": correlation_id.replace("-", ""),
        "span_id": uuid.uuid4().hex[:16],
        "name": name,
        "started_ns": time.perf_counter_ns(),
    }
    yield span


def _safe_route(path: str) -> str:
    if path.startswith("/v1/runs/"):
        suffix = path.removeprefix("/v1/runs/")
        if suffix and "/" not in suffix:
            return "/v1/runs/{run_id}"
        if suffix.endswith("/cancel") or suffix.endswith("/trace"):
            return f"/v1/runs/{{run_id}}/{suffix.rsplit('/', 1)[1]}"
    return path
