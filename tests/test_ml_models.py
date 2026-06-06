from __future__ import annotations

import unittest

import numpy as np

from src.ml.features import ACTION_TO_INDEX, build_context, feature_vector
from src.ml.model_manager import ModelManager
from src.ml.models import create_model
from src.ml.training import train_simple_model
from src.simulation.enums import CellType


class TestMLModels(unittest.TestCase):
    def test_feature_vector_has_expected_shape(self) -> None:
        context = build_context(
            neighbors={
                "UP": CellType.BOMB,
                "DOWN": CellType.FREE,
                "LEFT": CellType.UNKNOWN,
                "RIGHT": CellType.TREASURE,
            },
            has_shield=True,
            bomb_ratio=0.6,
            explored_ratio=0.2,
            position=(3, 4),
            map_size=10,
        )

        vector = feature_vector(context)

        self.assertEqual(vector.shape, (9,))
        self.assertEqual(ACTION_TO_INDEX["RIGHT"], 3)

    def test_create_model_accepts_project_model_types(self) -> None:
        self.assertEqual(create_model("KNN").__class__.__name__, "KNeighborsClassifier")
        self.assertEqual(create_model("NB").__class__.__name__, "GaussianNB")
        self.assertEqual(create_model("TREE").__class__.__name__, "DecisionTreeClassifier")

    def test_training_returns_accuracy_and_model(self) -> None:
        X, y = self._training_data()

        result = train_simple_model("TREE", X, y, random_state=11)

        self.assertIsNotNone(result.model)
        self.assertGreaterEqual(result.test_accuracy, 0.0)
        self.assertLessEqual(result.test_accuracy, 1.0)

    def test_model_manager_trains_one_model_per_agent(self) -> None:
        X, y = self._training_data()
        manager = ModelManager()

        manager.train_for_agents(
            agent_count=3,
            X=X,
            y=y,
            kinds_per_agent=["KNN", "NB", "TREE"],
            use_bootstrap=False,
        )

        summary = manager.summary()
        self.assertEqual(summary["model_count"], 3)
        self.assertTrue(manager.has_model(0))
        self.assertTrue(manager.has_model(1))
        self.assertTrue(manager.has_model(2))

    def _training_data(self) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        labels = []
        for index in range(80):
            rows.append(
                [
                    index % 6,
                    (index + 1) % 6,
                    (index + 2) % 6,
                    (index + 3) % 6,
                    index % 2,
                    0.6,
                    (index % 10) / 10,
                    (index % 10) / 9,
                    ((index // 10) % 10) / 9,
                ]
            )
            labels.append(index % 4)
        return np.array(rows, dtype=float), np.array(labels, dtype=int)
