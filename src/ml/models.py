from __future__ import annotations

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def normalize_model_type(model_type: str) -> str:
    normalized = model_type.upper()
    if normalized in {"ARVORE", "DECISION_TREE", "DECISIONTREE"}:
        return "TREE"
    if normalized in {"NAIVE", "NAIVEBAYES", "GAUSSIAN"}:
        return "NB"
    return normalized


def create_model(model_type: str):
    normalized_type = normalize_model_type(model_type)
    if normalized_type == "KNN":
        return KNeighborsClassifier(n_neighbors=5, weights="distance")
    if normalized_type == "TREE":
        return DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        )
    if normalized_type == "NB":
        return GaussianNB()
    raise ValueError(f"Unknown model type: {model_type}")
