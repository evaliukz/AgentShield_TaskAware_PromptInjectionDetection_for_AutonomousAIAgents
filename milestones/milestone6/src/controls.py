from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass
from math import isfinite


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


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    reset_seconds: float = 15.0
    consecutive_failures: int = 0
    opened_at: float | None = None

    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.monotonic() - self.opened_at >= self.reset_seconds:
            self.opened_at = None
            self.consecutive_failures = 0
            return False
        return True

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = time.monotonic()
