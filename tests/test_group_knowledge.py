from __future__ import annotations

import unittest

from src.simulation.enums import CellType
from src.simulation.group_knowledge import GroupKnowledge


class TestGroupKnowledge(unittest.TestCase):
    def test_updates_known_cells_and_explored_ratio(self) -> None:
        knowledge = GroupKnowledge(size=4)

        knowledge.mark_visited(0, 0)
        knowledge.update_cell(0, 0, CellType.FREE)

        self.assertTrue(knowledge.already_visited(0, 0))
        self.assertEqual(knowledge.known_cell(0, 0), CellType.FREE)
        self.assertEqual(knowledge.explored_ratio(), 1 / 16)

    def test_neighbors_treat_out_of_bounds_as_bombs(self) -> None:
        knowledge = GroupKnowledge(size=3)
        knowledge.update_cell(0, 1, CellType.TREASURE)
        knowledge.update_cell(1, 0, CellType.FREE)

        neighbors = knowledge.neighbors(0, 0)

        self.assertEqual(neighbors["UP"], CellType.BOMB)
        self.assertEqual(neighbors["LEFT"], CellType.BOMB)
        self.assertEqual(neighbors["RIGHT"], CellType.TREASURE)
        self.assertEqual(neighbors["DOWN"], CellType.FREE)

    def test_tracks_known_bombs(self) -> None:
        knowledge = GroupKnowledge(size=3)

        knowledge.update_cell(2, 2, CellType.BOMB)

        self.assertIn((2, 2), knowledge.known_bombs)
        self.assertEqual(knowledge.known_cell(2, 2), CellType.BOMB)
