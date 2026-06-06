from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EpisodeMetrics:
    mode: str
    winner: str | None
    search_steps: int
    ml_steps: int
    time_ms: float
    overlap: int
