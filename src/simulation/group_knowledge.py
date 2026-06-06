from __future__ import annotations

import numpy as np

from .enums import CellType


class GroupKnowledge:
    def __init__(self, size: int) -> None:
        self.size = size
        self.visited = np.zeros((size, size), dtype=bool)
        self.known = np.full((size, size), CellType.UNKNOWN.value, dtype="<U1")
        self.known_bombs: set[tuple[int, int]] = set()
        self.collected_treasures = 0

    def mark_visited(self, x: int, y: int) -> None:
        self.visited[x, y] = True

    def update_cell(self, x: int, y: int, kind: CellType) -> None:
        self.known[x, y] = kind.value
        if kind == CellType.BOMB:
            self.known_bombs.add((x, y))

    def already_visited(self, x: int, y: int) -> bool:
        return bool(self.visited[x, y])

    def known_cell(self, x: int, y: int) -> CellType:
        return CellType(self.known[x, y])

    def explored_ratio(self) -> float:
        total = self.size * self.size
        explored = int(self.visited.sum())
        return explored / total if total > 0 else 0.0

    def neighbors(self, x: int, y: int) -> dict[str, CellType]:
        directions = {
            "UP": (-1, 0),
            "DOWN": (1, 0),
            "LEFT": (0, -1),
            "RIGHT": (0, 1),
        }
        result: dict[str, CellType] = {}
        for name, (dx, dy) in directions.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                result[name] = self.known_cell(nx, ny)
            else:
                result[name] = CellType.BOMB
        return result
