from __future__ import annotations

import math
import random

from src.simulation.actions import MOVES
from src.simulation.enums import CellType


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def choose_action_towards_target(
    position: tuple[int, int],
    valid_actions: list[str],
    target: tuple[int, int],
    knowledge,
) -> str:
    best_action = None
    best_distance = math.inf

    for action in valid_actions:
        dx, dy = MOVES[action]
        nx, ny = position[0] + dx, position[1] + dy
        kind = knowledge.known_cell(nx, ny)
        if kind == CellType.BOMB:
            continue
        distance = manhattan((nx, ny), target)
        if distance < best_distance:
            best_distance = distance
            best_action = action

    if best_action is not None:
        return best_action

    return random.choice(valid_actions)
