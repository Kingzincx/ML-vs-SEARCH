from __future__ import annotations

from .base import MLAgent


class NaiveBayesAgent(MLAgent):
    def __init__(self, id: int, group_id: str, model_manager=None, model_id: int | None = None) -> None:
        super().__init__(
            id=id,
            group_id=group_id,
            kind="NB",
            model_manager=model_manager,
            model_id=model_id,
        )
