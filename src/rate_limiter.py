import time
from collections import defaultdict, deque
from threading import Lock
from typing import Protocol


class RateLimiterBackend(Protocol):
    """Interface for a per-key rate limiter, so a distributed backend (e.g. Redis-backed,
    for a multi-process deployment) could be added later without changing callers."""

    def allow(self, key: str) -> bool: ...


class RateLimiter:
    """A per-key sliding-window rate limiter, kept in memory (single-process).

    This is the default and only backend required for local/single-process use - it
    needs no Redis or other external service. A `RateLimiterBackend` implementation
    could swap in a shared/distributed limiter for a multi-process deployment, but
    that is intentionally out of scope for the default local setup.
    """

    def __init__(self, max_requests: int, window_seconds: float):
        self._max_requests = max_requests
        self._window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self._window:
                hits.popleft()
            if len(hits) >= self._max_requests:
                return False
            hits.append(now)
            return True
