from __future__ import annotations

import unittest

from src.simulation.enums import Mode
from src.simulation.simulation_controller import SEARCH_GROUP, SimulationConfig, SimulationController


class TestController(unittest.TestCase):
    def test_basic_snapshot(self) -> None:
        cfg = SimulationConfig(
            mode=Mode.A,
            n_search_agents=2,
            n_ml_agents=2,
            bomb_ratio=0.6,
            n_treasures=5,
            seed=42,
            max_steps=5,
        )
        controller = SimulationController(cfg)
        snapshot = controller.snapshot()
        self.assertIn("groups", snapshot)
        self.assertIn(SEARCH_GROUP, snapshot["groups"])
        self.assertIn("ML", snapshot["groups"])

    def test_step_increments_counter(self) -> None:
        cfg = SimulationConfig(
            mode=Mode.A,
            n_search_agents=1,
            n_ml_agents=1,
            bomb_ratio=0.5,
            n_treasures=3,
            seed=7,
            max_steps=3,
        )
        controller = SimulationController(cfg)
        initial_step = controller.search_steps
        controller.step()
        self.assertEqual(controller.search_steps, initial_step + 1)

    def test_controller_finishes_when_max_steps_is_reached(self) -> None:
        cfg = SimulationConfig(
            mode=Mode.A,
            n_search_agents=1,
            n_ml_agents=1,
            bomb_ratio=0.0,
            n_treasures=1,
            seed=3,
            max_steps=1,
        )
        controller = SimulationController(cfg)

        snapshot = controller.step()

        self.assertTrue(snapshot["done"])
        self.assertTrue(snapshot["groups"][SEARCH_GROUP]["done"])
        self.assertTrue(snapshot["groups"]["ML"]["done"])

    def test_snapshot_uses_english_keys(self) -> None:
        cfg = SimulationConfig(
            mode=Mode.C,
            n_search_agents=1,
            n_ml_agents=1,
            bomb_ratio=0.2,
            n_treasures=2,
            seed=5,
            max_steps=2,
        )
        controller = SimulationController(cfg)
        snapshot = controller.snapshot()

        group = snapshot["groups"][SEARCH_GROUP]
        self.assertIn("treasures_collected", group)
        self.assertIn("total_treasures", group)
        self.assertIn("flag_found", group)
        self.assertIn("agents", group)


if __name__ == "__main__":
    unittest.main()
