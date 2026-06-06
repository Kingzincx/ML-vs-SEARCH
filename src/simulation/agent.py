from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .state import AgentState


@dataclass
class Agent(ABC):
    id: int
    group_id: str
    kind: str
    x: int = 0
    y: int = 0
    alive: bool = True
    shield: int = 0
    history: list[tuple[int, int]] = field(default_factory=list)
    disabled_bombs: set[tuple[int, int]] = field(default_factory=set)
    frontier_target: tuple[int, int] | None = None

    def has_shield(self) -> bool:
        return self.shield > 0

    def gain_shield(self) -> None:
        self.shield = 1

    def consume_shield(self) -> None:
        self.shield = 0

    def record_position(self) -> None:
        self.history.append((self.x, self.y))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "group": self.group_id,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "alive": self.alive,
            "shield": self.shield,
        }

    @abstractmethod
    def choose_action(
        self,
        state: AgentState,
        valid_actions: list[str],
        knowledge: Any,
    ) -> str:
        raise NotImplementedError
