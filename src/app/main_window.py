from __future__ import annotations

import time

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.app.widgets.chart_widget import ChartWidget
from src.app.widgets.grid_widget import GridWidget
from src.app.workers.benchmark_worker import BenchmarkWorker
from src.experiments.runner import BenchmarkConfig
from src.pipeline import Pipeline, PipelineConfig
from src.simulation.enums import Mode
from src.simulation.simulation_controller import SEARCH_GROUP, SimulationConfig, SimulationController
from src.utils.logger import format_log


class PipelineWorker(QObject):
    progress = Signal(str)
    finished = Signal(object)

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def execute(self) -> None:
        pipeline = Pipeline(self.cfg)
        manager = pipeline.run(progress_callback=lambda message: self.progress.emit(message))
        self.finished.emit(manager)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Multi-Agent Search vs ML")
        self.setMinimumSize(1200, 760)

        self.controller: SimulationController | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        self._benchmark_thread: QThread | None = None
        self._benchmark_worker: BenchmarkWorker | None = None
        self._df_results = None

        self._pipeline_thread: QThread | None = None
        self._pipeline_worker: PipelineWorker | None = None
        self._model_manager = None
        self._pending_mode: Mode | None = None
        self._pending_benchmark = False

        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        config_layout = QGridLayout()
        config_layout.setSpacing(10)

        self.bfs_spin = QSpinBox()
        self.bfs_spin.setRange(0, 10)
        self.bfs_spin.setValue(1)
        self.dfs_spin = QSpinBox()
        self.dfs_spin.setRange(0, 10)
        self.dfs_spin.setValue(1)
        self.astar_spin = QSpinBox()
        self.astar_spin.setRange(0, 10)
        self.astar_spin.setValue(1)

        self.knn_spin = QSpinBox()
        self.knn_spin.setRange(0, 10)
        self.knn_spin.setValue(1)
        self.nb_spin = QSpinBox()
        self.nb_spin.setRange(0, 10)
        self.nb_spin.setValue(1)
        self.tree_spin = QSpinBox()
        self.tree_spin.setRange(0, 10)
        self.tree_spin.setValue(1)

        self.search_total_label = QLabel("Total SEARCH: 3")
        self.ml_total_label = QLabel("Total ML: 3")

        for spin in (
            self.bfs_spin,
            self.dfs_spin,
            self.astar_spin,
            self.knn_spin,
            self.nb_spin,
            self.tree_spin,
        ):
            spin.valueChanged.connect(self._update_totals)

        self.bomb_spin = QDoubleSpinBox()
        self.bomb_spin.setRange(0.50, 0.80)
        self.bomb_spin.setSingleStep(0.05)
        self.bomb_spin.setDecimals(2)
        self.bomb_spin.setValue(0.60)
        self.bomb_spin.setMinimumWidth(80)

        self.treasure_spin = QSpinBox()
        self.treasure_spin.setRange(1, 30)
        self.treasure_spin.setValue(10)
        self.treasure_spin.setMinimumWidth(80)

        self.step_spin = QSpinBox()
        self.step_spin.setRange(50, 2000)
        self.step_spin.setValue(400)
        self.step_spin.setMinimumWidth(80)

        self.repetition_spin = QSpinBox()
        self.repetition_spin.setRange(1, 200)
        self.repetition_spin.setValue(30)
        self.repetition_spin.setMinimumWidth(80)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        self.seed_spin.setMinimumWidth(80)

        self.random_seed_check = QCheckBox("Random seed")
        self.random_seed_check.setChecked(False)
        self.random_seed_check.stateChanged.connect(self._toggle_random_seed)

        self.train_ml_check = QCheckBox("Train ML")
        self.train_ml_check.setChecked(False)
        self.train_ml_check.setToolTip("Train and use scikit-learn models for ML agent decisions")

        self.start_a_button = QPushButton("Start A")
        self.start_c_button = QPushButton("Start C")
        self.stop_button = QPushButton("Stop")
        self.benchmark_button = QPushButton("Run Benchmark")
        self.benchmark_30_check = QCheckBox("Benchmark 30x")

        self.start_a_button.clicked.connect(lambda: self._start(Mode.A))
        self.start_c_button.clicked.connect(lambda: self._start(Mode.C))
        self.stop_button.clicked.connect(self._stop)
        self.benchmark_button.clicked.connect(self._run_benchmark)

        config_layout.addWidget(QLabel("BFS:"), 0, 0)
        config_layout.addWidget(self.bfs_spin, 0, 1)
        config_layout.addWidget(QLabel("DFS:"), 0, 2)
        config_layout.addWidget(self.dfs_spin, 0, 3)
        config_layout.addWidget(QLabel("A*:"), 0, 4)
        config_layout.addWidget(self.astar_spin, 0, 5)
        config_layout.addWidget(self.search_total_label, 0, 6)

        config_layout.addWidget(QLabel("KNN:"), 1, 0)
        config_layout.addWidget(self.knn_spin, 1, 1)
        config_layout.addWidget(QLabel("NB:"), 1, 2)
        config_layout.addWidget(self.nb_spin, 1, 3)
        config_layout.addWidget(QLabel("Tree:"), 1, 4)
        config_layout.addWidget(self.tree_spin, 1, 5)
        config_layout.addWidget(self.ml_total_label, 1, 6)

        config_layout.addWidget(QLabel("Bombs (%):"), 2, 0)
        config_layout.addWidget(self.bomb_spin, 2, 1)
        config_layout.addWidget(QLabel("Treasures:"), 2, 2)
        config_layout.addWidget(self.treasure_spin, 2, 3)
        config_layout.addWidget(QLabel("Max steps:"), 2, 4)
        config_layout.addWidget(self.step_spin, 2, 5)

        config_layout.addWidget(QLabel("Seed:"), 3, 0)
        config_layout.addWidget(self.seed_spin, 3, 1)
        config_layout.addWidget(self.random_seed_check, 3, 2)
        config_layout.addWidget(self.train_ml_check, 3, 3)
        config_layout.addWidget(self.benchmark_30_check, 3, 4)
        config_layout.addWidget(QLabel("Repetitions:"), 3, 5)
        config_layout.addWidget(self.repetition_spin, 3, 6)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_a_button)
        button_layout.addWidget(self.start_c_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.benchmark_button)

        main_layout.addLayout(config_layout)
        main_layout.addLayout(button_layout)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self.search_grid = GridWidget(10)
        self.ml_grid = GridWidget(10)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumWidth(300)

        self.mode_label = QLabel("Mode: -")
        self.steps_label = QLabel("Steps SEARCH/ML: 0 / 0")
        self.winner_label = QLabel("Winner: -")

        self.search_treasures_label = QLabel("SEARCH treasures: 0/0")
        self.search_alive_label = QLabel("SEARCH alive: 0/0")
        self.search_revisited_label = QLabel("SEARCH revisited: 0")

        self.ml_treasures_label = QLabel("ML treasures: 0/0")
        self.ml_alive_label = QLabel("ML alive: 0/0")
        self.ml_revisited_label = QLabel("ML revisited: 0")

        self.overlap_label = QLabel("Overlap: 0")
        self.state_label = QLabel("State: Stopped")

        status_column = QVBoxLayout()
        status_column.addWidget(QLabel("<b>Simulation State</b>"))
        status_column.addWidget(self.mode_label)
        status_column.addWidget(self.steps_label)
        status_column.addWidget(self.winner_label)
        status_column.addWidget(self.state_label)
        status_column.addSpacing(10)
        status_column.addWidget(QLabel("<b>SEARCH</b>"))
        status_column.addWidget(self.search_treasures_label)
        status_column.addWidget(self.search_alive_label)
        status_column.addWidget(self.search_revisited_label)
        status_column.addSpacing(10)
        status_column.addWidget(QLabel("<b>ML</b>"))
        status_column.addWidget(self.ml_treasures_label)
        status_column.addWidget(self.ml_alive_label)
        status_column.addWidget(self.ml_revisited_label)
        status_column.addSpacing(10)
        status_column.addWidget(self.overlap_label)
        status_column.addSpacing(15)

        status_column.addWidget(QLabel("<b>Legend</b>"))
        status_column.addWidget(QLabel("? = Unknown"))
        status_column.addWidget(QLabel("L = Free"))
        status_column.addWidget(QLabel("B = Bomb"))
        status_column.addWidget(QLabel("T = Treasure"))
        status_column.addWidget(QLabel("D = Disabled"))
        status_column.addWidget(QLabel("F = Flag"))
        status_column.addStretch(1)

        right_column = QVBoxLayout()
        right_column.addLayout(status_column)
        right_column.addWidget(QLabel("<b>Logs</b>"))
        right_column.addWidget(self.log_text)

        grid_layout = QHBoxLayout()
        search_grid_box = QVBoxLayout()
        search_grid_box.addWidget(QLabel("<b>SEARCH Group</b>"))
        search_grid_box.addWidget(self.search_grid)
        ml_grid_box = QVBoxLayout()
        ml_grid_box.addWidget(QLabel("<b>ML Group</b>"))
        ml_grid_box.addWidget(self.ml_grid)
        grid_layout.addLayout(search_grid_box)
        grid_layout.addLayout(ml_grid_box)

        simulation_layout = QHBoxLayout()
        simulation_layout.addLayout(grid_layout, stretch=0)
        simulation_layout.addLayout(right_column, stretch=1)

        simulation_tab = QWidget()
        simulation_tab.setLayout(simulation_layout)
        self.tabs.addTab(simulation_tab, "Simulation")

        self.chart_widget = ChartWidget()
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        results_tab = QWidget()
        results_layout = QVBoxLayout(results_tab)
        results_layout.addWidget(self.chart_widget)
        results_layout.addWidget(QLabel("<b>Benchmark Summary</b>"))
        results_layout.addWidget(self.result_text)
        self.tabs.addTab(results_tab, "Results")

        self._update_totals()

    def _log(self, message: str) -> None:
        self.log_text.append(format_log(message))

    def _toggle_random_seed(self, state: int) -> None:
        randomized = state != 0
        self.seed_spin.setEnabled(not randomized)
        if randomized:
            new_seed = int(time.time() * 1000) % 100000
            self.seed_spin.setValue(new_seed)

    def _update_totals(self) -> None:
        total_search = self.bfs_spin.value() + self.dfs_spin.value() + self.astar_spin.value()
        total_ml = self.knn_spin.value() + self.nb_spin.value() + self.tree_spin.value()
        self.search_total_label.setText(f"Total SEARCH: {total_search}")
        self.ml_total_label.setText(f"Total ML: {total_ml}")

    def _read_distributions(self) -> tuple[dict[str, int], dict[str, int]]:
        search_distribution = {
            "BFS": self.bfs_spin.value(),
            "DFS": self.dfs_spin.value(),
            "ASTAR": self.astar_spin.value(),
        }
        ml_distribution = {
            "KNN": self.knn_spin.value(),
            "NB": self.nb_spin.value(),
            "TREE": self.tree_spin.value(),
        }
        return search_distribution, ml_distribution

    def _start(self, mode: Mode) -> None:
        self._stop()

        if self.benchmark_30_check.isChecked():
            self.repetition_spin.setValue(30)
            if self.train_ml_check.isChecked():
                self._pending_mode = mode
                self._pending_benchmark = True
                self._start_ml_pipeline()
                return
            self._run_benchmark(forced_mode=mode)
            return

        if self.train_ml_check.isChecked():
            self._pending_mode = mode
            self._start_ml_pipeline()
            return

        self._start_direct_simulation(mode)

    def _start_direct_simulation(self, mode: Mode, model_manager=None) -> None:
        if self.random_seed_check.isChecked():
            seed = int(time.time() * 1000) % 100000
            self.seed_spin.setValue(seed)
        else:
            seed = self.seed_spin.value()

        search_distribution, ml_distribution = self._read_distributions()
        total_search = sum(search_distribution.values())
        total_ml = sum(ml_distribution.values())
        if total_search == 0 or total_ml == 0:
            self._log("Set at least one agent in each group.")
            return

        cfg = SimulationConfig(
            mode=mode,
            n_search_agents=total_search,
            n_ml_agents=total_ml,
            bomb_ratio=self.bomb_spin.value(),
            n_treasures=self.treasure_spin.value(),
            seed=seed,
            max_steps=self.step_spin.value(),
            search_distribution=search_distribution,
            ml_distribution=ml_distribution,
        )
        self.controller = SimulationController(cfg, model_manager=model_manager)

        ml_status = " (with trained ML)" if model_manager else ""
        self._log(f"Simulation started in mode {mode.value}{ml_status} (seed={seed}).")
        self.timer.start(200)
        self._update_ui(self.controller.snapshot())

    def _start_ml_pipeline(self) -> None:
        if self._pipeline_thread is not None:
            return

        _, ml_distribution = self._read_distributions()
        total_ml = sum(ml_distribution.values())
        if total_ml == 0:
            self._log("Set at least one ML agent before training.")
            return

        self._log("Starting ML pipeline...")
        self.start_a_button.setEnabled(False)
        self.start_c_button.setEnabled(False)

        cfg = PipelineConfig(
            training_episodes=30,
            mode=self._pending_mode or Mode.A,
            n_ml_agents=total_ml,
            bomb_ratio=self.bomb_spin.value(),
            n_treasures=self.treasure_spin.value(),
            max_steps=self.step_spin.value(),
            use_bootstrap=True,
            ml_distribution=ml_distribution,
        )

        self._pipeline_thread = QThread(self)
        self._pipeline_worker = PipelineWorker(cfg)
        self._pipeline_worker.moveToThread(self._pipeline_thread)
        self._pipeline_thread.started.connect(self._pipeline_worker.execute)
        self._pipeline_worker.progress.connect(self._log)
        self._pipeline_worker.finished.connect(self._pipeline_finished)
        self._pipeline_worker.finished.connect(self._pipeline_thread.quit)
        self._pipeline_worker.finished.connect(self._pipeline_worker.deleteLater)
        self._pipeline_thread.finished.connect(self._pipeline_thread.deleteLater)
        self._pipeline_thread.finished.connect(self._clear_pipeline_thread)

        self._pipeline_thread.start()

    def _pipeline_finished(self, manager) -> None:
        self._model_manager = manager
        self.start_a_button.setEnabled(True)
        self.start_c_button.setEnabled(True)

        if self._pending_mode is not None:
            mode = self._pending_mode
            self._pending_mode = None
            if self._pending_benchmark:
                self._pending_benchmark = False
                self._run_benchmark(forced_mode=mode)
            else:
                self._start_direct_simulation(mode, manager)

    def _clear_pipeline_thread(self) -> None:
        self._pipeline_thread = None
        self._pipeline_worker = None

    def _stop(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self._log("Simulation stopped.")
        self.controller = None
        self.state_label.setText("State: Stopped")

    def _tick(self) -> None:
        if self.controller is None:
            return
        snapshot = self.controller.step()
        self._update_ui(snapshot)
        if snapshot["done"]:
            self.timer.stop()
            winner = snapshot.get("winner") or "-"
            self._log(f"Simulation finished. Winner: {winner}.")

    def _update_ui(self, snapshot: dict) -> None:
        if self.controller is None:
            return

        self.mode_label.setText(f"Mode: {snapshot['mode']}")
        search = snapshot["groups"][SEARCH_GROUP]
        ml = snapshot["groups"]["ML"]
        self.steps_label.setText(f"Steps SEARCH/ML: {search['steps']} / {ml['steps']}")
        winner = snapshot.get("winner") or "-"
        self.winner_label.setText(f"Winner: {winner}")

        self.search_treasures_label.setText(
            f"SEARCH treasures: {search['treasures_collected']}/{search['total_treasures']}"
        )
        self.ml_treasures_label.setText(
            f"ML treasures: {ml['treasures_collected']}/{ml['total_treasures']}"
        )

        search_alive = sum(1 for agent in search["agents"] if agent["alive"])
        ml_alive = sum(1 for agent in ml["agents"] if agent["alive"])
        self.search_alive_label.setText(f"SEARCH alive: {search_alive}/{len(search['agents'])}")
        self.ml_alive_label.setText(f"ML alive: {ml_alive}/{len(ml['agents'])}")

        self.search_revisited_label.setText(f"SEARCH revisited: {search['revisited']}")
        self.ml_revisited_label.setText(f"ML revisited: {ml['revisited']}")

        self.overlap_label.setText(f"Overlap: {self.controller.overlap_visited()}")
        state = "Finished" if snapshot["done"] else "Running..."
        self.state_label.setText(f"State: {state}")

        search_knowledge = self.controller.group_knowledge(SEARCH_GROUP).known
        ml_knowledge = self.controller.group_knowledge("ML").known
        self.search_grid.update_grid(search_knowledge, search["agents"])
        self.ml_grid.update_grid(ml_knowledge, ml["agents"])

    def _run_benchmark(self, forced_mode: Mode | None = None) -> None:
        if self._benchmark_thread is not None:
            return

        mode = forced_mode or (self.controller.cfg.mode if self.controller is not None else Mode.A)
        search_distribution, ml_distribution = self._read_distributions()

        total_search = sum(search_distribution.values())
        total_ml = sum(ml_distribution.values())
        if total_search == 0:
            self._log("Set at least one SEARCH agent before running a benchmark.")
            return
        if total_ml == 0:
            self._log("Set at least one ML agent before running a benchmark.")
            return

        base_seed = self.seed_spin.value()
        if self.random_seed_check.isChecked():
            base_seed = int(time.time() * 1000) % 100000
            self.seed_spin.setValue(base_seed)

        cfg = BenchmarkConfig(
            mode=mode,
            repetitions=self.repetition_spin.value(),
            base_seed=base_seed,
            n_search_agents=total_search,
            n_ml_agents=total_ml,
            bomb_ratio=self.bomb_spin.value(),
            n_treasures=self.treasure_spin.value(),
            max_steps=self.step_spin.value(),
            search_distribution=search_distribution,
            ml_distribution=ml_distribution,
        )

        self._benchmark_thread = QThread(self)
        self._benchmark_worker = BenchmarkWorker(cfg, model_manager=self._model_manager)
        self._benchmark_worker.moveToThread(self._benchmark_thread)
        self._benchmark_thread.started.connect(self._benchmark_worker.execute)
        self._benchmark_worker.progress.connect(self._log)
        self._benchmark_worker.finished.connect(self._benchmark_ready)
        self._benchmark_worker.finished.connect(self._benchmark_thread.quit)
        self._benchmark_worker.finished.connect(self._benchmark_worker.deleteLater)
        self._benchmark_thread.finished.connect(self._benchmark_thread.deleteLater)
        self._benchmark_thread.finished.connect(self._clear_benchmark_thread)

        self.benchmark_button.setEnabled(False)
        self.start_a_button.setEnabled(False)
        self.start_c_button.setEnabled(False)
        self._benchmark_thread.start()

    def _benchmark_ready(self, payload) -> None:
        df, df_agents, report, path = payload
        self._df_results = df
        if not df.empty and "group_success" in df.columns:
            self.chart_widget.compare_groups(df, "Success Rate by Group")
            rate = df["group_success"].mean() * 100.0
            self._log(f"Mean success rate: {rate:.1f}%")
        self.result_text.setPlainText(report)
        self._log(f"Report saved to {path}.")
        self.tabs.setCurrentIndex(1)
        self.benchmark_button.setEnabled(True)
        self.start_a_button.setEnabled(True)
        self.start_c_button.setEnabled(True)

    def _clear_benchmark_thread(self) -> None:
        self._benchmark_thread = None
        self._benchmark_worker = None
