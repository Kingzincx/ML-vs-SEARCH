from __future__ import annotations

from dataclasses import dataclass
import math

from .actions import MOVES


@dataclass
class ExplorationZone:
    x_min: int
    x_max: int
    y_min: int
    y_max: int

    def contains(self, x: int, y: int) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def center(self) -> tuple[float, float]:
        return (
            (self.x_min + self.x_max) / 2,
            (self.y_min + self.y_max) / 2,
        )


class ExplorationCoordinator:
    def __init__(self, map_size: int = 10) -> None:
        self.size = map_size
        self.zones: dict[int, ExplorationZone] = {}

    def assign_zone(self, agent_id: int, agent_count: int) -> ExplorationZone:
        if agent_count <= 1:
            zone = ExplorationZone(0, self.size - 1, 0, self.size - 1)
        elif agent_count <= 3:
            width = self.size // agent_count
            y_min = agent_id * width
            y_max = (agent_id + 1) * width - 1 if agent_id < agent_count - 1 else self.size - 1
            zone = ExplorationZone(0, self.size - 1, y_min, y_max)
        else:
            row_count = int(math.ceil(math.sqrt(agent_count)))
            column_count = int(math.ceil(agent_count / row_count))

            row_index = agent_id // column_count
            column_index = agent_id % column_count

            height = self.size // row_count
            width = self.size // column_count

            x_min = row_index * height
            x_max = (row_index + 1) * height - 1 if row_index < row_count - 1 else self.size - 1
            y_min = column_index * width
            y_max = (column_index + 1) * width - 1 if column_index < column_count - 1 else self.size - 1

            zone = ExplorationZone(x_min, x_max, y_min, y_max)

        self.zones[agent_id] = zone
        return zone

    def prioritize_actions(
        self,
        agent_id: int,
        x: int,
        y: int,
        actions: list[str],
    ) -> list[str]:
        if agent_id not in self.zones or not actions:
            return actions

        zone = self.zones[agent_id]
        center_x, center_y = zone.center()

        def priority(action: str) -> float:
            dx, dy = MOVES.get(action, (0, 0))
            nx, ny = x + dx, y + dy

            current_distance = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            next_distance = math.sqrt((nx - center_x) ** 2 + (ny - center_y) ** 2)

            return next_distance - current_distance

        return sorted(actions, key=priority)

    def get_zone(self, agent_id: int) -> ExplorationZone | None:
        return self.zones.get(agent_id)
