"""A small rolling-window latency tracker exposed via /stats.

Gives the service a basic 'monitor inference in production' signal without
pulling in a metrics stack.
"""
import threading
from collections import deque
from statistics import mean


class LatencyTracker:
    def __init__(self, maxlen: int = 1000) -> None:
        self._samples: deque[float] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, ms: float) -> None:
        with self._lock:
            self._samples.append(ms)

    def stats(self) -> dict:
        with self._lock:
            data = sorted(self._samples)
        n = len(data)
        if n == 0:
            return {"count": 0}

        def pct(p: float) -> float:
            idx = min(n - 1, int(round((p / 100) * (n - 1))))
            return round(data[idx], 2)

        return {
            "count": n,
            "avg_ms": round(mean(data), 2),
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "p99_ms": pct(99),
        }


tracker = LatencyTracker()
