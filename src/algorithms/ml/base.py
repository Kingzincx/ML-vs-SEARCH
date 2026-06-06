from __future__ import annotations

import random

from src.simulation.actions import MOVES
from src.simulation.agent import Agent
from src.simulation.baseline_policy import choose_baseline_action
from src.simulation.enums import CellType
from src.ml.features import build_context


class MLAgent(Agent):
    def __init__(
        self,
        id: int,
        group_id: str,
        kind: str,
        model_manager=None,
        model_id: int | None = None,
    ) -> None:
        super().__init__(id=id, group_id=group_id, kind=kind)
        self.model_manager = model_manager
        self.model_id = model_id if model_id is not None else id

    def choose_action(self, state, valid_actions, knowledge) -> str:
        model_action = None
        if self.model_manager is not None and self.model_manager.has_model(self.model_id):
            context = build_context(
                neighbors=state.neighbors,
                has_shield=state.has_shield,
                bomb_ratio=state.bomb_ratio,
                explored_ratio=state.explored_ratio,
                position=state.position,
                map_size=knowledge.size,
            )
            model_action = self.model_manager.predict_action(self.model_id, context, valid_actions)

        if self.frontier_target is not None:
            safe_actions = [
                action for action in valid_actions
                if state.neighbors.get(action) != CellType.BOMB
            ]
            candidates = safe_actions if safe_actions else valid_actions
            best_distance = None
            best_actions: list[str] = []
            for action in candidates:
                dx, dy = MOVES[action]
                nx, ny = state.position[0] + dx, state.position[1] + dy
                distance = abs(nx - self.frontier_target[0]) + abs(ny - self.frontier_target[1])
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_actions = [action]
                elif distance == best_distance:
                    best_actions.append(action)

            if best_actions:
                if model_action in best_actions:
                    return model_action
                return random.choice(best_actions)

        if model_action is not None:
            return model_action

        return choose_baseline_action(state.neighbors, valid_actions, state.has_shield)
