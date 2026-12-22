"""Timestamped event log. Every stage writes here so latency can be measured end to end."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any


def now_ms() -> float:
    """Monotonic clock in milliseconds. Never mix with wall-clock time."""
    return time.perf_counter_ns() / 1e6


class Telemetry:
    def __init__(self, path: str | None = None, echo: bool = False):
        self.path = path
        self.echo = echo
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._fh = None
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._fh = open(path, "a", buffering=1)

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        rec = {"t": round(now_ms(), 3), "event": event, **fields}
        with self._lock:
            self.events.append(rec)
            if self._fh:
                self._fh.write(json.dumps(rec, default=str) + "\n")
        if self.echo:
            extra = " ".join(f"{k}={v}" for k, v in fields.items() if k not in ("frame",))
            print(f"[{rec['t']:>12.1f}] {event} {extra}", flush=True)
        return rec

    def first(self, event: str, **match: Any) -> dict[str, Any] | None:
        for e in self.events:
            if e["event"] == event and all(e.get(k) == v for k, v in match.items()):
                return e
        return None

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
