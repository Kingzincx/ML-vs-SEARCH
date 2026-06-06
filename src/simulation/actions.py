from __future__ import annotations

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

MOVES = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


def apply_action(x: int, y: int, action: str) -> tuple[int, int]:
    dx, dy = MOVES.get(action, (0, 0))
    return x + dx, y + dy

