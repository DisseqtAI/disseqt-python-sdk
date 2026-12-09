"""A virtual clock for latency gates. The fake client advances it by each scripted
``FakeReply.latency_s``, so a step's duration is the scripted value and not the scheduler's."""

import threading


class VirtualClock:
    """Callable like ``time.monotonic_ns``: returns integer nanoseconds. Advanced only by
    ``advance``; nothing else moves it, so gates on it are deterministic."""

    def __init__(self, start_ns: int = 0):
        self._ns = int(start_ns)
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return self._ns

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("a virtual clock only moves forward")
        with self._lock:
            self._ns += round(seconds * 1e9)
