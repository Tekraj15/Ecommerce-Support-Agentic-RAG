"""
Per-identity rate limiting (sliding one-minute window), in process.

Fine for one agent replica. With several replicas, move the counters to Redis (already in the
compose stack) so the limit is shared.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    def __init__(self, limit_per_minute: int, window_s: float = 60.0, clock=time.monotonic):
        self.limit = limit_per_minute
        self.window = window_s
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """(allowed, seconds until the next request would be allowed). limit <= 0 disables limiting."""
        if self.limit <= 0:
            return True, 0.0
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, round(self.window - (now - hits[0]), 1)
            hits.append(now)
            if len(self._hits) > 50_000:  # forget idle identities
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    del self._hits[k]
            return True, 0.0
