from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from src.ml.features import INDEX_TO_ACTION, StateContext, feature_vector
from src.ml.models import normalize_model_type
from src.ml.training import train_simple_model


@dataclass
class AgentModel:
    model: Any
    kind: str
    agent_id: int
    scaler: StandardScaler | None
    accuracy: float


class ModelManager:
    def __init__(self) -> None:
        self.models: dict[int, AgentModel] = {}

    def _agent_kinds(
        self,
        agent_count: int,
        algorithms: tuple[str, ...],
        kinds_per_agent: list[str] | None,
    ) -> list[str]:
        if kinds_per_agent is not None:
            return [normalize_model_type(kind) for kind in kinds_per_agent[:agent_count]]

        kinds: list[str] = []
        if not algorithms:
            return kinds
        for index in range(agent_count):
            kinds.append(normalize_model_type(algorithms[index % len(algorithms)]))
        return kinds

    def train_for_agents(
        self,
        agent_count: int | None = None,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        algorithms: tuple[str, ...] = ("KNN", "TREE", "NB"),
        use_bootstrap: bool = True,
        kinds_per_agent: list[str] | None = None,
    ) -> None:
        if X is None or y is None or X.shape[0] == 0:
            return
        if agent_count is None:
            agent_count = len(kinds_per_agent) if kinds_per_agent is not None else 0

        self.models.clear()
        kinds = self._agent_kinds(agent_count, algorithms, kinds_per_agent)

        for agent_id, model_type in enumerate(kinds):
            if use_bootstrap:
                seed = 42 + agent_id
                X_train_source, y_train_source = resample(
                    X,
                    y,
                    replace=True,
                    n_samples=len(X),
                    random_state=seed,
                )
            else:
                X_train_source, y_train_source = X, y
                seed = 42

            result = train_simple_model(
                model_type=model_type,
                X=X_train_source,
                y=y_train_source,
                random_state=seed,
            )

            self.models[agent_id] = AgentModel(
                model=result.model,
                kind=model_type,
                agent_id=agent_id,
                scaler=result.scaler,
                accuracy=result.test_accuracy,
            )

    def predict_action(
        self,
        agent_id: int,
        ctx: StateContext,
        valid_actions: list[str] | None = None,
    ) -> str | None:
        if agent_id not in self.models:
            return None

        agent_model = self.models[agent_id]
        features = feature_vector(ctx).reshape(1, -1)

        if agent_model.scaler is not None:
            features = agent_model.scaler.transform(features)

        if valid_actions:
            try:
                probabilities = agent_model.model.predict_proba(features)[0]
            except Exception:
                probabilities = None

            if probabilities is not None:
                best_action = None
                best_probability = -1.0
                for class_label, probability in zip(agent_model.model.classes_, probabilities):
                    action = INDEX_TO_ACTION.get(int(class_label))
                    if action in valid_actions and probability > best_probability:
                        best_probability = float(probability)
                        best_action = action
                if best_action is not None:
                    return best_action

        predicted = agent_model.model.predict(features)
        action = INDEX_TO_ACTION.get(int(predicted[0]))
        if valid_actions and action not in valid_actions:
            return None
        return action

    def has_model(self, agent_id: int) -> bool:
        return agent_id in self.models

    def get_info(self, agent_id: int) -> dict | None:
        if agent_id not in self.models:
            return None

        model = self.models[agent_id]
        return {
            "kind": model.kind,
            "accuracy": model.accuracy,
            "has_scaler": model.scaler is not None,
        }

    def summary(self) -> dict[str, Any]:
        accuracy_by_kind: dict[str, list[float]] = {}
        for model in self.models.values():
            accuracy_by_kind.setdefault(model.kind, []).append(model.accuracy)

        return {
            "model_count": len(self.models),
            "mean_accuracy_by_kind": {
                kind: float(np.mean(accuracies))
                for kind, accuracies in accuracy_by_kind.items()
            },
        }
