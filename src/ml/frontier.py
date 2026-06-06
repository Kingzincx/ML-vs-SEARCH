from __future__ import annotations

from dataclasses import dataclass

from src.simulation.enums import CellType


FRONTIER_NEIGHBORS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


@dataclass
class FrontierCluster:
    id: int
    cells: list[tuple[int, int]]
    center: tuple[float, float]

    def nearest_cell(self, position: tuple[int, int]) -> tuple[int, int]:
        return min(self.cells, key=lambda cell: abs(cell[0] - position[0]) + abs(cell[1] - position[1]))


def _is_frontier(x: int, y: int, knowledge) -> bool:
    if knowledge.known_cell(x, y) != CellType.UNKNOWN:
        return False

    for dx, dy in FRONTIER_NEIGHBORS.values():
        nx, ny = x + dx, y + dy
        if 0 <= nx < knowledge.size and 0 <= ny < knowledge.size:
            neighbor = knowledge.known_cell(nx, ny)
            if neighbor in (CellType.FREE, CellType.TREASURE, CellType.DISABLED, CellType.FLAG):
                return True
    return False


def find_frontiers(knowledge) -> list[tuple[int, int]]:
    frontiers: list[tuple[int, int]] = []
    for x in range(knowledge.size):
        for y in range(knowledge.size):
            if _is_frontier(x, y, knowledge):
                frontiers.append((x, y))
    return frontiers


def cluster_frontiers(frontiers: list[tuple[int, int]], size: int) -> list[FrontierCluster]:
    remaining = set(frontiers)
    clusters: list[FrontierCluster] = []
    cluster_id = 0

    while remaining:
        start = remaining.pop()
        stack = [start]
        cells = [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in FRONTIER_NEIGHBORS.values():
                nx, ny = x + dx, y + dy
                if 0 <= nx < size and 0 <= ny < size and (nx, ny) in remaining:
                    remaining.remove((nx, ny))
                    stack.append((nx, ny))
                    cells.append((nx, ny))

        cx = sum(cell[0] for cell in cells) / len(cells)
        cy = sum(cell[1] for cell in cells) / len(cells)
        clusters.append(FrontierCluster(id=cluster_id, cells=cells, center=(cx, cy)))
        cluster_id += 1

    return clusters


def assign_frontiers(agents: list, clusters: list[FrontierCluster]) -> dict[int, tuple[int, int] | None]:
    if not clusters:
        return {agent.id: None for agent in agents}

    cell_to_cluster: dict[tuple[int, int], int] = {}
    for cluster in clusters:
        for cell in cluster.cells:
            cell_to_cluster[cell] = cluster.id

    assignments: dict[int, tuple[int, int] | None] = {}
    used_clusters: set[int] = set()

    for agent in agents:
        target = agent.frontier_target
        if target is not None and target in cell_to_cluster:
            cluster_id = cell_to_cluster[target]
            if cluster_id not in used_clusters:
                assignments[agent.id] = target
                used_clusters.add(cluster_id)

    pending_agents = [agent for agent in agents if agent.id not in assignments]
    available_clusters = [cluster for cluster in clusters if cluster.id not in used_clusters]

    if available_clusters:
        pairs: list[tuple[float, int, int]] = []
        for agent in pending_agents:
            for cluster in available_clusters:
                distance = abs(agent.x - cluster.center[0]) + abs(agent.y - cluster.center[1])
                pairs.append((distance, agent.id, cluster.id))
        pairs.sort(key=lambda pair: pair[0])

        used_agents: set[int] = set()
        for _, agent_id, cluster_id in pairs:
            if agent_id in used_agents or cluster_id in used_clusters:
                continue
            agent = next(agent for agent in pending_agents if agent.id == agent_id)
            cluster = next(cluster for cluster in available_clusters if cluster.id == cluster_id)
            assignments[agent_id] = cluster.nearest_cell((agent.x, agent.y))
            used_agents.add(agent_id)
            used_clusters.add(cluster_id)

    for agent in pending_agents:
        if agent.id in assignments:
            continue
        cluster = min(
            clusters,
            key=lambda candidate: abs(agent.x - candidate.center[0]) + abs(agent.y - candidate.center[1]),
        )
        assignments[agent.id] = cluster.nearest_cell((agent.x, agent.y))

    return assignments
