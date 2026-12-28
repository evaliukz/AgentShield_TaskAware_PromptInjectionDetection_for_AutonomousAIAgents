from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator

_BUCKETS_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_TRACE_CONTEXT: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "agentshield_trace_context",
    default=None,
)
_TRACEPARENT_PATTERN = re.compile(
    r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$"
)


class ServiceMetrics:
    """Thread-safe, bounded-cardinality process metrics for the demo service."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self._request_buckets: dict[str, list[int]] = defaultdict(
            lambda: [0] * len(_BUCKETS_SECONDS)
        )
        self._request_counts: dict[str, int] = defaultdict(int)
        self._request_sums: dict[str, float] = defaultdict(float)
        self._runs: dict[str, int] = defaultdict(int)
        self._detector_calls: dict[str, int] = defaultdict(int)
        self._detector_buckets: dict[str, list[int]] = defaultdict(
            lambda: [0] * len(_BUCKETS_SECONDS)
        )
        self._detector_counts: dict[str, int] = defaultdict(int)
        self._detector_sums: dict[str, float] = defaultdict(float)
        self._queue_rejections = 0
        self._rate_limit_rejections = 0

    def request(self, method: str, path: str, status_code: int, elapsed: float) -> None:
        route = safe_route(path)
        with self._lock:
            self._requests[(method, route, status_code)] += 1
            _observe(
                self._request_buckets[route],
                elapsed,
                self._request_counts,
                self._request_sums,
                route,
            )

    def run(self, status: str) -> None:
        with self._lock:
            self._runs[status] += 1

    def detector_call(self, outcome: str, elapsed: float) -> None:
        with self._lock:
            self._detector_calls[outcome] += 1
            _observe(
                self._detector_buckets[outcome],
                elapsed,
                self._detector_counts,
                self._detector_sums,
                outcome,
            )

    def queue_rejected(self) -> None:
        with self._lock:
            self._queue_rejections += 1

    def rate_limit_rejected(self) -> None:
        with self._lock:
            self._rate_limit_rejections += 1

    def render_prometheus(
        self,
        *,
        queue_depth: int = 0,
        worker_count: int = 0,
        circuit_state: str = "CLOSED",
    ) -> str:
        with self._lock:
            requests = dict(self._requests)
            runs = dict(self._runs)
            detector_calls = dict(self._detector_calls)
            request_buckets = {key: tuple(value) for key, value in self._request_buckets.items()}
            request_counts = dict(self._request_counts)
            request_sums = dict(self._request_sums)
            detector_buckets = {key: tuple(value) for key, value in self._detector_buckets.items()}
            detector_counts = dict(self._detector_counts)
            detector_sums = dict(self._detector_sums)
            queue_rejections = self._queue_rejections
            rate_limit_rejections = self._rate_limit_rejections

        lines = [
            "# HELP agentshield_http_requests_total HTTP requests by route and status.",
            "# TYPE agentshield_http_requests_total counter",
        ]
        for (method, route, status), value in sorted(requests.items()):
            lines.append(
                "agentshield_http_requests_total"
                f'{{method="{method}",route="{route}",status="{status}"}} {value}'
            )
        lines.extend(
            [
                "# HELP agentshield_runs_total Runs by terminal status.",
                "# TYPE agentshield_runs_total counter",
            ]
        )
        for status, value in sorted(runs.items()):
            lines.append(f'agentshield_runs_total{{status="{status}"}} {value}')
        lines.extend(
            [
                "# HELP agentshield_detector_calls_total Detector attempts by outcome.",
                "# TYPE agentshield_detector_calls_total counter",
            ]
        )
        for outcome, value in sorted(detector_calls.items()):
            lines.append(
                f'agentshield_detector_calls_total{{outcome="{outcome}"}} {value}'
            )
        _append_histogram(
            lines,
            "agentshield_http_request_duration_seconds",
            "HTTP request duration by normalized route.",
            request_buckets,
            request_counts,
            request_sums,
            "route",
        )
        _append_histogram(
            lines,
            "agentshield_detector_duration_seconds",
            "Detector attempt duration by bounded outcome.",
            detector_buckets,
            detector_counts,
            detector_sums,
            "outcome",
        )
        lines.extend(
            [
                "# HELP agentshield_queue_rejections_total Full-queue rejections.",
                "# TYPE agentshield_queue_rejections_total counter",
                f"agentshield_queue_rejections_total {queue_rejections}",
                "# HELP agentshield_rate_limit_rejections_total Rate-limit rejections.",
                "# TYPE agentshield_rate_limit_rejections_total counter",
                f"agentshield_rate_limit_rejections_total {rate_limit_rejections}",
                "# HELP agentshield_queue_depth Current waiting queue depth.",
                "# TYPE agentshield_queue_depth gauge",
                f"agentshield_queue_depth {queue_depth}",
                "# HELP agentshield_worker_count Configured async worker count.",
                "# TYPE agentshield_worker_count gauge",
                f"agentshield_worker_count {worker_count}",
                "# HELP agentshield_circuit_open Whether the detector circuit is open.",
                "# TYPE agentshield_circuit_open gauge",
                f"agentshield_circuit_open {int(circuit_state == 'OPEN')}",
                "# HELP agentshield_circuit_half_open Whether the circuit awaits a probe.",
                "# TYPE agentshield_circuit_half_open gauge",
                f"agentshield_circuit_half_open {int(circuit_state == 'HALF_OPEN')}",
            ]
        )
        return "\n".join(lines) + "\n"


def _observe(
    buckets: list[int],
    elapsed: float,
    counts: dict[str, int],
    sums: dict[str, float],
    label: str,
) -> None:
    bounded_elapsed = max(elapsed, 0.0)
    for index, boundary in enumerate(_BUCKETS_SECONDS):
        if bounded_elapsed <= boundary:
            buckets[index] += 1
    counts[label] += 1
    sums[label] += bounded_elapsed


def _append_histogram(
    lines: list[str],
    name: str,
    help_text: str,
    buckets: dict[str, tuple[int, ...]],
    counts: dict[str, int],
    sums: dict[str, float],
    label_name: str,
) -> None:
    lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} histogram"])
    for label in sorted(counts):
        values = buckets[label]
        for boundary, count in zip(_BUCKETS_SECONDS, values):
            lines.append(
                f'{name}_bucket{{{label_name}="{label}",le="{boundary:g}"}} {count}'
            )
        lines.append(
            f'{name}_bucket{{{label_name}="{label}",le="+Inf"}} {counts[label]}'
        )
        lines.append(f'{name}_count{{{label_name}="{label}"}} {counts[label]}')
        lines.append(f'{name}_sum{{{label_name}="{label}"}} {sums[label]:.9f}')


class JsonLogFormatter(logging.Formatter):
    """Emit only explicitly approved metadata; request payloads never enter logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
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
            "route",
            "status",
            "trace_id",
            "span_id",
            "parent_span_id",
            "span_name",
            "duration_ms",
            "outcome",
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
def trace_span(
    name: str,
    correlation_id: str,
    *,
    parent_span_id: str | None = None,
) -> Iterator[dict[str, str | int]]:
    parent = _TRACE_CONTEXT.get()
    span = {
        "trace_id": correlation_id.replace("-", ""),
        "span_id": uuid.uuid4().hex[:16],
        "name": name,
        "started_ns": time.perf_counter_ns(),
    }
    if parent_span_id is None and parent and parent["trace_id"] == span["trace_id"]:
        parent_span_id = parent["span_id"]
    token = _TRACE_CONTEXT.set(
        {"trace_id": str(span["trace_id"]), "span_id": str(span["span_id"])}
    )
    outcome = "OK"
    error_type: str | None = None
    try:
        yield span
    except BaseException as exc:
        outcome = "ERROR"
        error_type = type(exc).__name__
        raise
    finally:
        duration_ms = (time.perf_counter_ns() - int(span["started_ns"])) / 1_000_000
        logging.getLogger("agentshield.trace").info(
            "Trace span finished",
            extra={
                "correlation_id": correlation_id,
                "trace_id": span["trace_id"],
                "span_id": span["span_id"],
                "parent_span_id": parent_span_id,
                "span_name": name,
                "duration_ms": round(duration_ms, 3),
                "outcome": outcome,
                "error_type": error_type,
            },
        )
        _TRACE_CONTEXT.reset(token)


def safe_route(path: str) -> str:
    static_routes = {
        "/health/live",
        "/health/ready",
        "/metrics",
        "/openapi.json",
        "/docs",
        "/redoc",
        "/v1/detections",
        "/v1/policy/decisions",
        "/v1/runs",
    }
    if path in static_routes:
        return path
    if path.startswith("/v1/runs/"):
        segments = path.removeprefix("/v1/runs/").split("/")
        if len(segments) == 1 and segments[0]:
            return "/v1/runs/{run_id}"
        if len(segments) == 2 and segments[0] and segments[1] in {"cancel", "trace"}:
            return f"/v1/runs/{{run_id}}/{segments[1]}"
    return "/other"


def parse_traceparent(value: str) -> tuple[str, str] | None:
    """Return valid W3C trace/span IDs; invalid or unsupported versions are ignored."""
    match = _TRACEPARENT_PATTERN.fullmatch(value.strip())
    if match is None:
        return None
    trace_id, parent_span_id, _flags = match.groups()
    if trace_id == "0" * 32 or parent_span_id == "0" * 16:
        return None
    return trace_id, parent_span_id
