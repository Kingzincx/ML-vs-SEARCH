from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .actions import ACTIONS, MOVES, apply_action
from .environment import Environment, EnvironmentConfig
from .enums import CellType, Mode
from .group_knowledge import GroupKnowledge
from .state import AgentState
from src.algorithms.ml import DecisionTreeAgent, KNNAgent, NaiveBayesAgent
from src.algorithms.search import AStarAgent, BFSAgent, DFSAgent
from src.groups.ml_group import MLGroup
from src.groups.search_group import SearchGroup
from src.ml.frontier import assign_frontiers, cluster_frontiers, find_frontiers
from src.utils.seed import set_seed


SEARCH_GROUP = "SEARCH"
ML_GROUP = "ML"


@dataclass
class SimulationConfig:
    mode: Mode
    n_search_agents: int
    n_ml_agents: int
    bomb_ratio: float
    n_treasures: int
    seed: int
    max_steps: int = 400
    search_algorithms: tuple[str, ...] = ("BFS", "DFS", "ASTAR")
    ml_algorithms: tuple[str, ...] = ("KNN", "NB", "TREE")
    search_distribution: dict[str, int] | None = None
    ml_distribution: dict[str, int] | None = None


class SimulationController:
    def __init__(self, cfg: SimulationConfig, model_manager=None) -> None:
        self.cfg = cfg
        set_seed(cfg.seed)

        env_cfg = EnvironmentConfig(
            size=10,
            bomb_ratio=cfg.bomb_ratio,
            n_treasures=cfg.n_treasures,
            seed=cfg.seed,
        )
        base = Environment(env_cfg, cfg.mode)
        self.environment_search = base.copy()
        self.environment_ml = base.copy()

        self.search_group = SearchGroup(
            knowledge=GroupKnowledge(env_cfg.size),
            agents=self._create_search_agents(),
        )
        self.ml_group = MLGroup(
            knowledge=GroupKnowledge(env_cfg.size),
            agents=self._create_ml_agents(model_manager),
            model_manager=model_manager,
        )

        self.search_steps = 0
        self.ml_steps = 0
        self.search_done = False
        self.ml_done = False
        self.done = False
        self.winner: str | None = None

        self._search_treasures = 0
        self._ml_treasures = 0
        self._search_flag_found = False
        self._ml_flag_found = False
        self._search_revisited = 0
        self._ml_revisited = 0
        self._search_visited: set[tuple[int, int]] = set()
        self._ml_visited: set[tuple[int, int]] = set()

        self._initialize_knowledge()

    def _agent_kinds(
        self,
        total: int,
        algorithms: tuple[str, ...],
        distribution: dict[str, int] | None,
    ) -> list[str]:
        kinds: list[str] = []
        if distribution:
            for kind, count in distribution.items():
                kinds.extend([self._normalize_algorithm(kind)] * max(0, int(count)))
        if not algorithms:
            return kinds[:total]
        while len(kinds) < total:
            kinds.append(self._normalize_algorithm(algorithms[len(kinds) % len(algorithms)]))
        return kinds[:total]

    @staticmethod
    def _normalize_algorithm(kind: str) -> str:
        normalized = kind.upper()
        if normalized in {"ARVORE", "DECISION_TREE", "DECISIONTREE"}:
            return "TREE"
        if normalized in {"NAIVE", "NAIVEBAYES", "GAUSSIAN"}:
            return "NB"
        return normalized

    def _create_search_agents(self) -> list:
        kinds = self._agent_kinds(
            self.cfg.n_search_agents,
            self.cfg.search_algorithms,
            self.cfg.search_distribution,
        )
        agents = []
        for idx, kind in enumerate(kinds):
            if kind == "BFS":
                agents.append(BFSAgent(id=idx, group_id=SEARCH_GROUP))
            elif kind == "DFS":
                agents.append(DFSAgent(id=idx, group_id=SEARCH_GROUP))
            else:
                agents.append(AStarAgent(id=idx, group_id=SEARCH_GROUP))
        return agents

    def _create_ml_agents(self, model_manager) -> list:
        kinds = self._agent_kinds(
            self.cfg.n_ml_agents,
            self.cfg.ml_algorithms,
            self.cfg.ml_distribution,
        )
        agents = []
        id_base = self.cfg.n_search_agents
        for idx, kind in enumerate(kinds):
            agent_id = id_base + idx
            if kind == "KNN":
                agents.append(KNNAgent(id=agent_id, group_id=ML_GROUP, model_manager=model_manager, model_id=idx))
            elif kind == "NB":
                agents.append(NaiveBayesAgent(id=agent_id, group_id=ML_GROUP, model_manager=model_manager, model_id=idx))
            else:
                agents.append(DecisionTreeAgent(id=agent_id, group_id=ML_GROUP, model_manager=model_manager, model_id=idx))
        return agents

    def _initialize_knowledge(self) -> None:
        for group in (self.search_group, self.ml_group):
            group.knowledge.mark_visited(0, 0)
            group.knowledge.update_cell(0, 0, CellType.FREE)
        self._search_visited.add((0, 0))
        self._ml_visited.add((0, 0))

    def _valid_actions(self, agent, knowledge: GroupKnowledge, environment: Environment) -> list[str]:
        valid_actions: list[str] = []
        unvisited_actions: list[str] = []

        for action in ACTIONS:
            dx, dy = MOVES[action]
            nx, ny = agent.x + dx, agent.y + dy
            if not environment.in_bounds(nx, ny):
                continue
            valid_actions.append(action)
            if not knowledge.already_visited(nx, ny):
                unvisited_actions.append(action)

        return unvisited_actions if unvisited_actions else valid_actions

    @staticmethod
    def _alive_count(agents: list) -> int:
        return sum(1 for agent in agents if agent.alive)

    def _agent_state(self, agent, group, environment: Environment) -> AgentState:
        return AgentState(
            neighbors=group.knowledge.neighbors(agent.x, agent.y),
            has_shield=agent.has_shield(),
            bomb_ratio=self.cfg.bomb_ratio,
            explored_ratio=group.knowledge.explored_ratio(),
            position=(agent.x, agent.y),
            step=self.search_steps if group.id == SEARCH_GROUP else self.ml_steps,
            max_steps=self.cfg.max_steps,
            mode=self.cfg.mode,
        )

    def _process_group(
        self,
        group,
        environment: Environment,
        on_decision: Callable | None = None,
    ) -> None:
        if group.id == SEARCH_GROUP and self.search_done:
            return
        if group.id == ML_GROUP and self.ml_done:
            return

        if self._alive_count(group.agents) == 0:
            if group.id == SEARCH_GROUP:
                self.search_done = True
            else:
                self.ml_done = True
            return

        for agent in group.agents:
            if not agent.alive:
                continue

            valid_actions = self._valid_actions(agent, group.knowledge, environment)
            if not valid_actions:
                continue

            state = self._agent_state(agent, group, environment)
            action = agent.choose_action(state, valid_actions, group.knowledge)
            if on_decision is not None:
                on_decision(agent, state, action)

            nx, ny = apply_action(agent.x, agent.y, action)
            agent.x, agent.y = nx, ny
            agent.record_position()

            current_position = (agent.x, agent.y)
            if current_position in agent.disabled_bombs:
                kind = CellType.BOMB
                died = False
                bomb_disabled = False
            else:
                kind, died, bomb_disabled = environment.enter_cell(
                    agent.x,
                    agent.y,
                    agent.has_shield(),
                )
                if kind == CellType.BOMB and bomb_disabled:
                    agent.disabled_bombs.add(current_position)

            already_visited = group.knowledge.already_visited(agent.x, agent.y)
            group.knowledge.mark_visited(agent.x, agent.y)

            if kind == CellType.TREASURE:
                group.knowledge.collected_treasures += 1

            known_kind = CellType.FREE if kind == CellType.TREASURE else kind
            if current_position in agent.disabled_bombs:
                known_kind = CellType.BOMB
            group.knowledge.update_cell(agent.x, agent.y, known_kind)

            if kind == CellType.TREASURE:
                agent.gain_shield()
                if group.id == SEARCH_GROUP:
                    self._search_treasures += 1
                else:
                    self._ml_treasures += 1
            if bomb_disabled:
                agent.consume_shield()
            if died:
                agent.alive = False

            if self.cfg.mode == Mode.C and kind == CellType.FLAG:
                if group.id == SEARCH_GROUP:
                    self._search_flag_found = True
                else:
                    self._ml_flag_found = True
                break

            if already_visited:
                if group.id == SEARCH_GROUP:
                    self._search_revisited += 1
                else:
                    self._ml_revisited += 1

            if group.id == SEARCH_GROUP:
                self._search_visited.add((agent.x, agent.y))
            else:
                self._ml_visited.add((agent.x, agent.y))

        if group.id == SEARCH_GROUP:
            self.search_steps += 1
        else:
            self.ml_steps += 1

        self._evaluate_group_done(group.id)

    def step(self, on_decision: Callable | None = None) -> dict:
        if self.done:
            return self.snapshot()

        self._update_ml_frontiers()
        self._process_group(self.search_group, self.environment_search, on_decision)
        self._process_group(self.ml_group, self.environment_ml, on_decision)
        self._evaluate_done()
        return self.snapshot()

    def _update_ml_frontiers(self) -> None:
        agents = [agent for agent in self.ml_group.agents if agent.alive]
        if not agents:
            return

        frontiers = find_frontiers(self.ml_group.knowledge)
        if not frontiers:
            for agent in agents:
                agent.frontier_target = None
            return

        clusters = cluster_frontiers(frontiers, self.ml_group.knowledge.size)
        assignments = assign_frontiers(agents, clusters)
        for agent in agents:
            agent.frontier_target = assignments.get(agent.id)

    def _evaluate_group_done(self, group_id: str) -> None:
        if group_id == SEARCH_GROUP:
            steps = self.search_steps
            flag_found = self._search_flag_found
            agents = self.search_group.agents
        else:
            steps = self.ml_steps
            flag_found = self._ml_flag_found
            agents = self.ml_group.agents

        if self.cfg.mode == Mode.C and flag_found:
            if group_id == SEARCH_GROUP:
                self.search_done = True
            else:
                self.ml_done = True
            return

        if steps >= self.cfg.max_steps:
            if group_id == SEARCH_GROUP:
                self.search_done = True
            else:
                self.ml_done = True
            return

        if self._alive_count(agents) == 0:
            if group_id == SEARCH_GROUP:
                self.search_done = True
            else:
                self.ml_done = True

    def _evaluate_done(self) -> None:
        if self.search_done and self.ml_done:
            self._finish()

    def _finish(self) -> None:
        self.done = True
        self.winner = self._choose_winner()

    def _choose_winner(self) -> str | None:
        if self.cfg.mode == Mode.C:
            if self._search_flag_found and self._ml_flag_found:
                return "DRAW"
            if self._search_flag_found:
                return SEARCH_GROUP
            if self._ml_flag_found:
                return ML_GROUP
            return None

        search_threshold = self.environment_search.total_treasures / 2
        ml_threshold = self.environment_ml.total_treasures / 2
        if self._search_treasures > search_threshold:
            if self._ml_treasures > ml_threshold:
                return "DRAW"
            return SEARCH_GROUP
        if self._ml_treasures > ml_threshold:
            return ML_GROUP
        if self._search_treasures == self._ml_treasures:
            return "DRAW"
        return SEARCH_GROUP if self._search_treasures > self._ml_treasures else ML_GROUP

    def snapshot(self) -> dict:
        return {
            "mode": self.cfg.mode.value,
            "done": self.done,
            "winner": self.winner,
            "groups": {
                SEARCH_GROUP: {
                    "steps": self.search_steps,
                    "done": self.search_done,
                    "treasures_collected": self._search_treasures,
                    "total_treasures": self.environment_search.total_treasures,
                    "flag_found": self._search_flag_found,
                    "revisited": self._search_revisited,
                    "agents": [agent.to_dict() for agent in self.search_group.agents],
                },
                ML_GROUP: {
                    "steps": self.ml_steps,
                    "done": self.ml_done,
                    "treasures_collected": self._ml_treasures,
                    "total_treasures": self.environment_ml.total_treasures,
                    "flag_found": self._ml_flag_found,
                    "revisited": self._ml_revisited,
                    "agents": [agent.to_dict() for agent in self.ml_group.agents],
                },
            },
        }

    def group_knowledge(self, group_id: str) -> GroupKnowledge:
        if group_id.upper() == SEARCH_GROUP:
            return self.search_group.knowledge
        return self.ml_group.knowledge

    def overlap_visited(self) -> int:
        return len(self._search_visited & self._ml_visited)
