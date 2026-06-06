from __future__ import annotations

import unittest

from src.algorithms.search.utils import choose_action_towards_target
from src.simulation.baseline_policy import choose_baseline_action
from src.simulation.enums import CellType
from src.simulation.group_knowledge import GroupKnowledge


class TestPolicies(unittest.TestCase):
    def test_baseline_prefers_visible_treasure(self) -> None:
        action = choose_baseline_action(
            neighbors={
                "UP": CellType.BOMB,
                "DOWN": CellType.UNKNOWN,
                "LEFT": CellType.FREE,
                "RIGHT": CellType.TREASURE,
            },
            valid_actions=["UP", "DOWN", "LEFT", "RIGHT"],
        )

        self.assertEqual(action, "RIGHT")

    def test_target_policy_avoids_known_bomb_when_possible(self) -> None:
        knowledge = GroupKnowledge(size=3)
        knowledge.update_cell(0, 1, CellType.BOMB)
        knowledge.update_cell(1, 0, CellType.FREE)

        action = choose_action_towards_target(
            position=(0, 0),
            valid_actions=["RIGHT", "DOWN"],
            target=(2, 0),
            knowledge=knowledge,
        )

        self.assertEqual(action, "DOWN")
