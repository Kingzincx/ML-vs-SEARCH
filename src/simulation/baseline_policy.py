from __future__ import annotations

import random

from .enums import CellType


def choose_baseline_action(
    neighbors: dict[str, CellType],
    valid_actions: list[str],
    has_shield: bool = False,
) -> str:
    for action in valid_actions:
        if neighbors.get(action) == CellType.TREASURE:
            return action

    for action in valid_actions:
        if neighbors.get(action) == CellType.FLAG:
            return action

    safe_actions = [
        action for action in valid_actions
        if neighbors.get(action) in (CellType.FREE, CellType.DISABLED)
    ]
    if safe_actions:
        return random.choice(safe_actions)

    if has_shield:
        possible_actions = [
            action for action in valid_actions
            if neighbors.get(action) != CellType.BOMB
        ]
        if possible_actions:
            return random.choice(possible_actions)

    unknown_actions = [
        action for action in valid_actions
        if neighbors.get(action) == CellType.UNKNOWN
    ]
    if unknown_actions:
        return random.choice(unknown_actions)

    non_bomb_actions = [action for action in valid_actions if neighbors.get(action) != CellType.BOMB]
    if non_bomb_actions:
        return random.choice(non_bomb_actions)

    return random.choice(valid_actions)
