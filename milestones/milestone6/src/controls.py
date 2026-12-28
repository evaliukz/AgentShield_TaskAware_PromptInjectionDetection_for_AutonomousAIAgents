from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Callable


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: float) -> None:
        super().__init__("Tenant request rate limit exceeded.")
        self.retry_after_seconds = retry_after_seconds


class TenantRateLimiter:
    """Process-local sliding-window request limiter keyed by authenticated tenant."""

    def __init__(self, requests_per_window: int, window_seconds: float) -> None:
        if (
            isinstance(requests_per_window, bool)
            or requests_per_window < 1
            or not isfinite(window_seconds)
            or window_seconds <= 0
        ):
            raise ValueError("Rate limit and window must be positive.")
        self._limit = requests_per_window
        self._window = window_seconds
        self._requests: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, tenant_id: str) -> None:
        if not tenant_id.strip():
            raise ValueError("Tenant ID must not be empty.")
        with self._lock:
            now = time.monotonic()
            requests = self._requests.setdefault(tenant_id, deque())
            while requests and now - requests[0] >= self._window:
                requests.popleft()
            if len(requests) >= self._limit:
                raise RateLimitExceeded(self._window - (now - requests[0]))
            requests.append(now)


@dataclass(frozen=True)
class CircuitPermit:
    generation: int


class CircuitBreaker:
    """Thread-safe breaker with one recovery probe and stale-result protection."""

    def __init__(
        self,
        failure_threshold: int = 3,
        reset_seconds: float = 15.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(failure_threshold, bool)
            or not isinstance(failure_threshold, int)
            or failure_threshold < 1
            or isinstance(reset_seconds, bool)
            or not isfinite(reset_seconds)
            or reset_seconds <= 0
        ):
            raise ValueError("Circuit threshold and reset duration must be positive.")
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self._generation = 0

    @property
    def state(self) -> str:
        with self._lock:
            self._refresh_open_state()
            return self._state

    def try_acquire(self) -> CircuitPermit | None:
        with self._lock:
            self._refresh_open_state()
            if self._state == "OPEN":
                return None
            if self._state == "HALF_OPEN":
                if self._probe_in_flight:
                    return None
                self._probe_in_flight = True
            return CircuitPermit(self._generation)

    def record_success(self, permit: CircuitPermit) -> None:
        with self._lock:
            if permit.generation != self._generation:
                return
            if self._state == "CLOSED":
                self._consecutive_failures = 0
                return
            if self._state != "HALF_OPEN":
                return
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_at = None
            self._probe_in_flight = False
            self._generation += 1

    def record_failure(self, permit: CircuitPermit) -> None:
        with self._lock:
            if permit.generation != self._generation:
                return
            if self._state == "HALF_OPEN":
                self._open()
                return
            if self._state != "CLOSED":
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._open()

    def _refresh_open_state(self) -> None:
        if (
            self._state == "OPEN"
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self.reset_seconds
        ):
            self._state = "HALF_OPEN"
            self._probe_in_flight = False
            self._generation += 1

    def _open(self) -> None:
        self._state = "OPEN"
        self._opened_at = self._clock()
        self._probe_in_flight = False
        self._generation += 1
