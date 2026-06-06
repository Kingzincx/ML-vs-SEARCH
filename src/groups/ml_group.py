from __future__ import annotations

from src.simulation.group_knowledge import GroupKnowledge


class MLGroup:
    def __init__(
        self,
        knowledge: GroupKnowledge,
        agents: list,
        model_manager=None,
    ) -> None:
        self.id = "ML"
        self.knowledge = knowledge
        self.agents = agents
        self.model_manager = model_manager

    def alive_agents(self) -> list:
        return [a for a in self.agents if a.alive]
