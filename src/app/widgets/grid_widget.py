from __future__ import annotations

from collections import defaultdict

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QAbstractItemView, QTableWidget, QTableWidgetItem


class GridWidget(QTableWidget):
    def __init__(self, size: int = 10) -> None:
        super().__init__(size, size)
        self._size = size
        self._configure()

    def _configure(self) -> None:
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.horizontalHeader().setVisible(False)
        self.verticalHeader().setVisible(False)
        cell_size = 38
        for index in range(self._size):
            self.setRowHeight(index, cell_size)
            self.setColumnWidth(index, cell_size)
        self.setFixedSize(cell_size * self._size + 2, cell_size * self._size + 2)
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        self.setFont(font)

    def update_grid(self, knowledge, agents: list[dict]) -> None:
        agents_by_position: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for agent in agents:
            agents_by_position[(agent["x"], agent["y"])].append(agent)

        for x in range(self._size):
            for y in range(self._size):
                item = self.item(x, y)
                if item is None:
                    item = QTableWidgetItem()
                    self.setItem(x, y, item)

                value = knowledge[x, y]
                color = self._cell_color(value)
                text = value

                cell_agents = agents_by_position.get((x, y), [])
                if cell_agents:
                    if len(cell_agents) == 1:
                        agent = cell_agents[0]
                        text = f"A{agent['id']}"
                        color = self._agent_color(agent.get("kind", ""), agent["alive"], agent["shield"])
                    else:
                        alive_agents = [agent for agent in cell_agents if agent["alive"]]
                        if alive_agents:
                            text = f"{len(alive_agents)}ag"
                            color = self._agent_color(alive_agents[0].get("kind", ""), True, 0)
                        else:
                            text = f"{len(cell_agents)}+"
                            color = self._agent_color("", False, 0)

                item.setText(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(color)

                tooltip_lines = [f"Cell: {value}"]
                for agent in cell_agents:
                    state = "alive" if agent["alive"] else "dead"
                    shield = " (shield)" if agent["shield"] else ""
                    kind = agent.get("kind", agent.get("group", "?"))
                    tooltip_lines.append(f"A{agent['id']} [{kind}] - {state}{shield}")
                item.setToolTip("\n".join(tooltip_lines))

    def _cell_color(self, value: str) -> QColor:
        colors = {
            "?": QColor("#d8d8d8"),
            "L": QColor("#ffffff"),
            "B": QColor("#e07a7a"),
            "T": QColor("#f2d388"),
            "F": QColor("#8ab6d6"),
            "D": QColor("#b0e298"),
        }
        return colors.get(value, QColor("#ffffff"))

    def _agent_color(self, kind: str, alive: bool, shield: int) -> QColor:
        palette = {
            "BFS": QColor("#2563eb"),
            "DFS": QColor("#7c3aed"),
            "ASTAR": QColor("#0ea5e9"),
            "KNN": QColor("#16a34a"),
            "TREE": QColor("#a16207"),
            "NB": QColor("#dc2626"),
        }
        if not alive:
            return QColor("#9aa0a6")
        color = palette.get(kind, QColor("#6b7280"))
        return color.lighter(140) if shield else color
