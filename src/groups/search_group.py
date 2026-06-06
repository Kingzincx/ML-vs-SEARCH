from __future__ import annotations

from src.simulation.group_knowledge import GroupKnowledge


class SearchGroup:
    def __init__(self, knowledge: GroupKnowledge, agents: list) -> None:
        self.id = "SEARCH"
        self.knowledge = knowledge
        self.agents = agents

    def alive_agents(self) -> list:
        return [a for a in self.agents if a.alive]
