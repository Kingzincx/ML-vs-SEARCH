from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EpisodeResult:
    winner: str | None
    search_steps: int
    ml_steps: int
    search_treasures: int
    ml_treasures: int
    search_flag_found: bool
    ml_flag_found: bool
