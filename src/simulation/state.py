from __future__ import annotations

from dataclasses import dataclass

from .enums import CellType, Mode


@dataclass
class AgentState:
    neighbors: dict[str, CellType]
    has_shield: bool
    bomb_ratio: float
    explored_ratio: float
    position: tuple[int, int]
    step: int
    max_steps: int
    mode: Mode
