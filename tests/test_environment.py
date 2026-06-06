from __future__ import annotations

import unittest

from src.simulation.environment import Environment, EnvironmentConfig
from src.simulation.enums import CellType, Mode


class TestEnvironment(unittest.TestCase):
    def test_origin_is_free(self) -> None:
        cfg = EnvironmentConfig(size=10, bomb_ratio=0.6, n_treasures=5, seed=123)
        environment = Environment(cfg, Mode.A)
        self.assertEqual(environment.cell_at(0, 0), CellType.FREE)

    def test_environment_copy(self) -> None:
        cfg = EnvironmentConfig(size=10, bomb_ratio=0.6, n_treasures=5, seed=123)
        environment = Environment(cfg, Mode.C)
        clone = environment.copy()
        self.assertEqual(environment.cell_at(0, 0), clone.cell_at(0, 0))

    def test_mode_c_places_flag_outside_origin(self) -> None:
        cfg = EnvironmentConfig(size=6, bomb_ratio=0.1, n_treasures=2, seed=99)
        environment = Environment(cfg, Mode.C)
        flag_position = environment.flag_position()

        self.assertIsNotNone(flag_position)
        self.assertNotEqual(flag_position, (0, 0))
        self.assertEqual(environment.cell_at(*flag_position), CellType.FLAG)

    def test_enter_treasure_removes_it_from_environment(self) -> None:
        cfg = EnvironmentConfig(size=6, bomb_ratio=0.0, n_treasures=2, seed=12)
        environment = Environment(cfg, Mode.A)
        treasure = self._first_cell(environment, CellType.TREASURE)

        kind, died, bomb_disabled = environment.enter_cell(*treasure, has_shield=False)

        self.assertEqual(kind, CellType.TREASURE)
        self.assertFalse(died)
        self.assertFalse(bomb_disabled)
        self.assertEqual(environment.cell_at(*treasure), CellType.FREE)

    def test_bomb_kills_without_shield_and_is_disabled_with_shield(self) -> None:
        cfg = EnvironmentConfig(size=6, bomb_ratio=0.5, n_treasures=0, seed=7)
        environment = Environment(cfg, Mode.A)
        bomb = self._first_cell(environment, CellType.BOMB)

        kind, died, bomb_disabled = environment.enter_cell(*bomb, has_shield=False)
        self.assertEqual(kind, CellType.BOMB)
        self.assertTrue(died)
        self.assertFalse(bomb_disabled)

        kind, died, bomb_disabled = environment.enter_cell(*bomb, has_shield=True)
        self.assertEqual(kind, CellType.BOMB)
        self.assertFalse(died)
        self.assertTrue(bomb_disabled)

    def _first_cell(self, environment: Environment, cell_type: CellType) -> tuple[int, int]:
        for x in range(environment.size):
            for y in range(environment.size):
                if environment.cell_at(x, y) == cell_type:
                    return (x, y)
        self.fail(f"No {cell_type.value} cell was generated")


if __name__ == "__main__":
    unittest.main()
