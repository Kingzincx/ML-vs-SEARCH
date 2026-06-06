from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class PreprocessingConfig:
    use_scaler_for_knn: bool = True


class Preprocessor:
    def __init__(self, cfg: PreprocessingConfig | None = None) -> None:
        self.cfg = cfg or PreprocessingConfig()
        self.scaler: StandardScaler | None = None

    def validate(self, X: np.ndarray, y: np.ndarray | None = None) -> None:
        if np.isnan(X).any():
            X[:] = np.nan_to_num(X, nan=0.0)
        if y is not None and np.isnan(y).any():
            y[:] = np.nan_to_num(y, nan=0.0)

    def fit_scaler(self, X: np.ndarray) -> None:
        self.scaler = StandardScaler()
        self.scaler.fit(X)

    def transform(self, X: np.ndarray, apply_scaler: bool) -> np.ndarray:
        if apply_scaler and self.scaler is not None:
            return self.scaler.transform(X)
        return X
