from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from src.experiments.runner import BenchmarkConfig, run_benchmark, save_report


class BenchmarkWorker(QObject):
    progress = Signal(str)
    finished = Signal(object)

    def __init__(self, cfg: BenchmarkConfig, model_manager=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_manager = model_manager

    def execute(self) -> None:
        self.progress.emit("Starting benchmark...")
        df, df_agents, report = run_benchmark(self.cfg, model_manager=self.model_manager)
        path = save_report(report)
        self.progress.emit(f"Benchmark completed. Report saved to {path}.")
        self.finished.emit((df, df_agents, report, path))
