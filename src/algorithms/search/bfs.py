from __future__ import annotations

from collections import deque

from src.simulation.actions import MOVES
from src.simulation.agent import Agent
from src.simulation.baseline_policy import choose_baseline_action
from .utils import choose_action_towards_target


class BFSAgent(Agent):
    def __init__(self, id: int, group_id: str) -> None:
        super().__init__(id=id, group_id=group_id, kind="BFS")
        self.queue: deque[tuple[int, int]] = deque()
        self.local_visited: set[tuple[int, int]] = set()

    def choose_action(self, state, valid_actions, knowledge) -> str:
        for action in valid_actions:
            dx, dy = MOVES[action]
            nx, ny = state.position[0] + dx, state.position[1] + dy
            if (nx, ny) not in self.local_visited and not knowledge.already_visited(nx, ny):
                self.queue.append((nx, ny))
                self.local_visited.add((nx, ny))

        while self.queue:
            target = self.queue[0]
            if knowledge.already_visited(target[0], target[1]):
                self.queue.popleft()
                continue
            return choose_action_towards_target(state.position, valid_actions, target, knowledge)

        return choose_baseline_action(state.neighbors, valid_actions, state.has_shield)
