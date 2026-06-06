from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulation.enums import CellType


CELL_TO_INDEX = {
    "?": 0,
    "L": 1,
    "B": 2,
    "T": 3,
    "F": 4,
    "D": 5,
}

ACTION_TO_INDEX = {
    "UP": 0,
    "DOWN": 1,
    "LEFT": 2,
    "RIGHT": 3,
}

INDEX_TO_ACTION = {value: key for key, value in ACTION_TO_INDEX.items()}


def encode_cell(kind: CellType) -> int:
    return CELL_TO_INDEX[kind.value]


@dataclass
class StateContext:
    neighbor_up: CellType
    neighbor_down: CellType
    neighbor_left: CellType
    neighbor_right: CellType
    has_shield: int
    bomb_ratio: float
    explored_ratio: float
    position_x: float
    position_y: float


def feature_vector(ctx: StateContext) -> np.ndarray:
    return np.array(
        [
            encode_cell(ctx.neighbor_up),
            encode_cell(ctx.neighbor_down),
            encode_cell(ctx.neighbor_left),
            encode_cell(ctx.neighbor_right),
            float(ctx.has_shield),
            float(ctx.bomb_ratio),
            float(ctx.explored_ratio),
            float(ctx.position_x),
            float(ctx.position_y),
        ],
        dtype=float,
    )


def build_context(
    neighbors: dict[str, CellType],
    has_shield: bool,
    bomb_ratio: float,
    explored_ratio: float,
    position: tuple[int, int],
    map_size: int,
) -> StateContext:
    return StateContext(
        neighbor_up=neighbors.get("UP", CellType.UNKNOWN),
        neighbor_down=neighbors.get("DOWN", CellType.UNKNOWN),
        neighbor_left=neighbors.get("LEFT", CellType.UNKNOWN),
        neighbor_right=neighbors.get("RIGHT", CellType.UNKNOWN),
        has_shield=int(has_shield),
        bomb_ratio=float(bomb_ratio),
        explored_ratio=float(explored_ratio),
        position_x=position[0] / max(1, map_size - 1),
        position_y=position[1] / max(1, map_size - 1),
    )
