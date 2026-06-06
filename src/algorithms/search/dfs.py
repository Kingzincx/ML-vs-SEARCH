from __future__ import annotations

from src.simulation.actions import MOVES
from src.simulation.agent import Agent
from src.simulation.baseline_policy import choose_baseline_action
from .utils import choose_action_towards_target


class DFSAgent(Agent):
    def __init__(self, id: int, group_id: str) -> None:
        super().__init__(id=id, group_id=group_id, kind="DFS")
        self.stack: list[tuple[int, int]] = []
        self.local_visited: set[tuple[int, int]] = set()

    def choose_action(self, state, valid_actions, knowledge) -> str:
        for action in valid_actions:
            dx, dy = MOVES[action]
            nx, ny = state.position[0] + dx, state.position[1] + dy
            if (nx, ny) not in self.local_visited and not knowledge.already_visited(nx, ny):
                self.stack.append((nx, ny))
                self.local_visited.add((nx, ny))

        while self.stack:
            target = self.stack.pop()
            if knowledge.already_visited(target[0], target[1]):
                continue
            return choose_action_towards_target(state.position, valid_actions, target, knowledge)

        return choose_baseline_action(state.neighbors, valid_actions, state.has_shield)
