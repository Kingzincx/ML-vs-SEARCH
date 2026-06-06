from __future__ import annotations

from dataclasses import dataclass
import copy
import random
from typing import Optional

import numpy as np

from .enums import CellType, Mode


@dataclass
class EnvironmentConfig:
    size: int = 10
    bomb_ratio: float = 0.50
    n_treasures: int = 10
    seed: int = 42


class Environment:
    def __init__(self, cfg: EnvironmentConfig, mode: Mode) -> None:
        self.cfg = cfg
        self.mode = mode
        self.size = cfg.size
        self._grid = np.full((self.size, self.size), CellType.FREE.value, dtype="<U1")
        self._flag_position: Optional[tuple[int, int]] = None
        self.total_treasures = 0
        self.remaining_treasures = 0
        self._rng = random.Random(cfg.seed)
        self._generate()

    def _generate(self) -> None:
        total = self.size * self.size
        max_positions = total - 1
        bomb_count = min(int(total * self.cfg.bomb_ratio), max_positions)

        positions = [
            (x, y)
            for x in range(self.size)
            for y in range(self.size)
            if (x, y) != (0, 0)
        ]
        self._rng.shuffle(positions)

        for x, y in positions[:bomb_count]:
            self._grid[x, y] = CellType.BOMB.value

        free_cells = [pos for pos in positions[bomb_count:]]
        self._rng.shuffle(free_cells)
        treasure_count = min(self.cfg.n_treasures, len(free_cells))
        for x, y in free_cells[:treasure_count]:
            self._grid[x, y] = CellType.TREASURE.value

        self.total_treasures = treasure_count
        self.remaining_treasures = treasure_count

        if self.mode == Mode.C:
            free_candidates = [
                (x, y)
                for x in range(self.size)
                for y in range(self.size)
                if (x, y) != (0, 0) and self._grid[x, y] == CellType.FREE.value
            ]
            if free_candidates:
                self._flag_position = self._rng.choice(free_candidates)
            else:
                candidates = [
                    (x, y)
                    for x in range(self.size)
                    for y in range(self.size)
                    if (x, y) != (0, 0) and self._grid[x, y] != CellType.BOMB.value
                ]
                if candidates:
                    self._flag_position = self._rng.choice(candidates)
                    if self._grid[self._flag_position] == CellType.TREASURE.value:
                        self._grid[self._flag_position] = CellType.FREE.value
                        self.total_treasures = max(0, self.total_treasures - 1)
                        self.remaining_treasures = max(0, self.remaining_treasures - 1)

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def cell_at(self, x: int, y: int) -> CellType:
        if self._flag_position is not None and (x, y) == self._flag_position:
            return CellType.FLAG
        return CellType(self._grid[x, y])

    def flag_position(self) -> Optional[tuple[int, int]]:
        return self._flag_position

    def copy(self) -> "Environment":
        clone = Environment(self.cfg, self.mode)
        clone._grid = self._grid.copy()
        clone._flag_position = copy.deepcopy(self._flag_position)
        clone.total_treasures = self.total_treasures
        clone.remaining_treasures = self.remaining_treasures
        return clone

    def enter_cell(self, x: int, y: int, has_shield: bool) -> tuple[CellType, bool, bool]:
        kind = self.cell_at(x, y)
        died = False
        bomb_disabled = False

        if kind == CellType.TREASURE:
            self._grid[x, y] = CellType.FREE.value
            self.remaining_treasures = max(0, self.remaining_treasures - 1)
        elif kind == CellType.BOMB:
            if has_shield:
                bomb_disabled = True
            else:
                died = True

        return kind, died, bomb_disabled
