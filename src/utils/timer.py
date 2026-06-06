from __future__ import annotations

import time


class Timer:
    def __init__(self) -> None:
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def stop_ms(self) -> float:
        if self._t0 is None:
            return 0.0
        elapsed = (time.perf_counter() - self._t0) * 1000.0
        self._t0 = None
        return elapsed
