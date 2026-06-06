from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .models import create_model, normalize_model_type
from .preprocessing import Preprocessor


@dataclass
class TrainingResult:
    model: Any
    test_accuracy: float
    scaler: StandardScaler | None = None


def train_simple_model(
    model_type: str,
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> TrainingResult:
    preprocessor = Preprocessor()
    preprocessor.validate(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
    )

    normalized_type = normalize_model_type(model_type)
    model = create_model(normalized_type)
    apply_scaler = normalized_type == "KNN" and preprocessor.cfg.use_scaler_for_knn
    if apply_scaler:
        preprocessor.fit_scaler(X_train)
        X_train = preprocessor.transform(X_train, True)
        X_test = preprocessor.transform(X_test, True)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return TrainingResult(
        model=model,
        test_accuracy=float(accuracy),
        scaler=preprocessor.scaler,
    )
