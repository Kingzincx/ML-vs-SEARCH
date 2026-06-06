from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class ChartWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.fig = Figure(figsize=(5, 3))
        self.canvas = FigureCanvas(self.fig)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def clear(self) -> None:
        self.fig.clear()
        self.canvas.draw_idle()

    def time_histogram(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        if not df.empty and "time_ms" in df.columns:
            ax.hist(df["time_ms"].dropna(), bins=20, color="#1f6f8b", edgecolor="#e0e0e0")
        ax.set_title(title)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Frequency")
        self.canvas.draw_idle()

    def success_curve(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        if not df.empty and "group_success" in df.columns and "agent_count" in df.columns:
            data = df.groupby("agent_count")["group_success"].mean()
            ax.plot(data.index, data.values, marker="o", color="#1f6f8b")
            ax.set_xlabel("Agent count")
        ax.set_title(title)
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1)
        self.canvas.draw_idle()

    def compare_groups(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        if not df.empty and "group" in df.columns and "group_success" in df.columns:
            data = df.groupby("group")["group_success"].mean()
            colors = ["#2563eb", "#16a34a"]
            bars = ax.bar(
                data.index,
                data.values,
                color=colors[: len(data)],
                edgecolor="#333333",
            )
            for bar, value in zip(bars, data.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{value:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        ax.set_title(title)
        ax.set_xlabel("Group")
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1.1)
        self.canvas.draw_idle()

    def min_max_times(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        if not df.empty and "time_ms" in df.columns and "mode" in df.columns:
            modes = df["mode"].unique()
            x_positions = list(range(len(modes)))
            minimums = []
            maximums = []
            means = []

            for mode in modes:
                mode_df = df[df["mode"] == mode]
                minimums.append(mode_df["time_ms"].min())
                maximums.append(mode_df["time_ms"].max())
                means.append(mode_df["time_ms"].mean())

            width = 0.25
            ax.bar([x - width for x in x_positions], minimums, width, label="Min", color="#2ca02c")
            ax.bar(x_positions, means, width, label="Mean", color="#1f6f8b")
            ax.bar([x + width for x in x_positions], maximums, width, label="Max", color="#d62728")

            ax.set_xticks(x_positions)
            ax.set_xticklabels([f"Mode {mode}" for mode in modes])
            ax.legend()

        ax.set_title(title)
        ax.set_xlabel("Mode")
        ax.set_ylabel("Time (ms)")
        self.canvas.draw_idle()

    def bomb_success_curve(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        if not df.empty and "bomb_ratio" in df.columns and "group_success" in df.columns:
            for group, group_df in df.groupby("group"):
                data = group_df.groupby("bomb_ratio")["group_success"].mean()
                ax.plot(data.index * 100, data.values, marker="o", label=group)
            ax.legend()

        ax.set_title(title)
        ax.set_xlabel("Bombs (%)")
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1)
        self.canvas.draw_idle()

    def agent_success_curve(self, df, title: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        if not df.empty and "agent_count" in df.columns and "group_success" in df.columns:
            for group, group_df in df.groupby("group"):
                data = group_df.groupby("agent_count")["group_success"].mean()
                ax.plot(data.index, data.values, marker="s", linewidth=2, label=group)
                ax.fill_between(data.index, 0, data.values, alpha=0.1)
            ax.legend()

        ax.set_title(title)
        ax.set_xlabel("Number of agents")
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1)
        self.canvas.draw_idle()
