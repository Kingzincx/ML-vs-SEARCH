from __future__ import annotations

import heapq

from src.simulation.actions import MOVES
from src.simulation.agent import Agent
from src.simulation.baseline_policy import choose_baseline_action
from src.simulation.enums import CellType, Mode
from .utils import choose_action_towards_target, manhattan


class AStarAgent(Agent):
    def __init__(self, id: int, group_id: str) -> None:
        super().__init__(id=id, group_id=group_id, kind="ASTAR")
        self.frontier: list[tuple[float, tuple[int, int]]] = []
        self.local_visited: set[tuple[int, int]] = set()

    def _choose_target(self, knowledge, mode: Mode) -> tuple[int, int]:
        size = knowledge.size
        unknown_candidates: list[tuple[int, int]] = []
        treasure_candidates: list[tuple[int, int]] = []
        flag_candidates: list[tuple[int, int]] = []

        for x in range(size):
            for y in range(size):
                kind = knowledge.known_cell(x, y)
                if kind == CellType.UNKNOWN:
                    unknown_candidates.append((x, y))
                elif kind == CellType.TREASURE:
                    treasure_candidates.append((x, y))
                elif kind == CellType.FLAG:
                    flag_candidates.append((x, y))

        if mode == Mode.C:
            if flag_candidates:
                return flag_candidates[0]
            if unknown_candidates:
                return max(unknown_candidates, key=lambda pos: pos[0] + pos[1])
            return (size - 1, size - 1)

        if treasure_candidates:
            return min(treasure_candidates, key=lambda pos: pos[0] + pos[1])
        if unknown_candidates:
            return max(unknown_candidates, key=lambda pos: pos[0] + pos[1])
        return (size - 1, size - 1)

    def choose_action(self, state, valid_actions, knowledge) -> str:
        target = self._choose_target(knowledge, state.mode)

        for action in valid_actions:
            dx, dy = MOVES[action]
            nx, ny = state.position[0] + dx, state.position[1] + dy
            if (nx, ny) in self.local_visited:
                continue
            g_cost = 1
            h_cost = manhattan((nx, ny), target)
            score = g_cost + h_cost
            kind = knowledge.known_cell(nx, ny)
            if kind == CellType.UNKNOWN:
                score += 0.5
            elif kind == CellType.BOMB:
                score += 100
            heapq.heappush(self.frontier, (score, (nx, ny)))
            self.local_visited.add((nx, ny))

        while self.frontier:
            _, candidate = heapq.heappop(self.frontier)
            if knowledge.already_visited(candidate[0], candidate[1]):
                continue
            return choose_action_towards_target(state.position, valid_actions, candidate, knowledge)

        return choose_baseline_action(state.neighbors, valid_actions, state.has_shield)
