from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.ml.features import ACTION_TO_INDEX, build_context, feature_vector
from src.simulation.enums import Mode
from src.simulation.simulation_controller import ML_GROUP, SimulationConfig, SimulationController


@dataclass
class DatasetConfig:
    episode_count: int = 50
    mode: Mode = Mode.A
    n_ml_agents: int = 6
    bomb_ratio: float = 0.60
    n_treasures: int = 10
    max_steps: int = 400
    base_seed: int = 1000
    successful_only: bool = True


class DatasetGenerator:
    def __init__(self, cfg: DatasetConfig | None = None) -> None:
        self.cfg = cfg or DatasetConfig()

    def generate(self) -> tuple[np.ndarray, np.ndarray]:
        X_rows: list[np.ndarray] = []
        y_rows: list[int] = []

        for episode in range(self.cfg.episode_count):
            seed = self.cfg.base_seed + episode
            sim_cfg = SimulationConfig(
                mode=self.cfg.mode,
                n_search_agents=0,
                n_ml_agents=self.cfg.n_ml_agents,
                bomb_ratio=self.cfg.bomb_ratio,
                n_treasures=self.cfg.n_treasures,
                seed=seed,
                max_steps=self.cfg.max_steps,
            )
            controller = SimulationController(sim_cfg)

            episode_X: list[np.ndarray] = []
            episode_y: list[int] = []

            def collect_sample(agent, state, action):
                if agent.group_id != ML_GROUP:
                    return
                context = build_context(
                    neighbors=state.neighbors,
                    has_shield=state.has_shield,
                    bomb_ratio=state.bomb_ratio,
                    explored_ratio=state.explored_ratio,
                    position=state.position,
                    map_size=controller.environment_ml.size,
                )
                episode_X.append(feature_vector(context))
                episode_y.append(ACTION_TO_INDEX[action])

            while not controller.done:
                controller.step(on_decision=collect_sample)

            if self.cfg.successful_only and controller.winner not in {ML_GROUP, "DRAW"}:
                continue

            X_rows.extend(episode_X)
            y_rows.extend(episode_y)

        if not X_rows:
            return np.empty((0, 9), dtype=float), np.empty((0,), dtype=int)

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)
        return X, y
