from __future__ import annotations

from dataclasses import dataclass

from src.ml.dataset_generator import DatasetConfig, DatasetGenerator
from src.ml.model_manager import ModelManager
from src.ml.models import normalize_model_type
from src.simulation.enums import Mode


@dataclass
class PipelineConfig:
    training_episodes: int = 50
    mode: Mode = Mode.A
    n_ml_agents: int = 6
    bomb_ratio: float = 0.60
    n_treasures: int = 10
    max_steps: int = 400
    base_seed: int = 1000
    successful_only: bool = True
    use_bootstrap: bool = True
    ml_algorithms: tuple[str, ...] = ("KNN", "NB", "TREE")
    ml_distribution: dict[str, int] | None = None


class Pipeline:
    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self.cfg = cfg or PipelineConfig()
        self.model_manager: ModelManager | None = None
        self._trained = False

    def _agent_kinds(self) -> list[str]:
        kinds: list[str] = []
        if self.cfg.ml_distribution:
            for kind, count in self.cfg.ml_distribution.items():
                kinds.extend([normalize_model_type(kind)] * max(0, int(count)))
        while len(kinds) < self.cfg.n_ml_agents:
            kinds.append(normalize_model_type(self.cfg.ml_algorithms[len(kinds) % len(self.cfg.ml_algorithms)]))
        return kinds[: self.cfg.n_ml_agents]

    def run(self, progress_callback: callable | None = None) -> ModelManager:
        def log(message: str) -> None:
            if progress_callback:
                progress_callback(message)

        log("Generating training dataset...")
        dataset_cfg = DatasetConfig(
            episode_count=self.cfg.training_episodes,
            mode=self.cfg.mode,
            n_ml_agents=self.cfg.n_ml_agents,
            bomb_ratio=self.cfg.bomb_ratio,
            n_treasures=self.cfg.n_treasures,
            max_steps=self.cfg.max_steps,
            base_seed=self.cfg.base_seed,
            successful_only=self.cfg.successful_only,
        )
        generator = DatasetGenerator(dataset_cfg)
        X, y = generator.generate()

        self.model_manager = ModelManager()
        if X.shape[0] == 0:
            log("Warning: no training data was generated. ML agents will use the baseline fallback.")
            self._trained = False
            return self.model_manager

        log(f"Generated dataset: {X.shape[0]} samples")
        kinds = self._agent_kinds()
        self.model_manager.train_for_agents(
            agent_count=len(kinds),
            X=X,
            y=y,
            use_bootstrap=self.cfg.use_bootstrap,
            kinds_per_agent=kinds,
        )

        summary = self.model_manager.summary()
        log(f"Trained models: {summary['model_count']}")
        for kind, accuracy in summary["mean_accuracy_by_kind"].items():
            log(f"  {kind}: mean accuracy = {accuracy:.2%}")

        self._trained = True
        return self.model_manager

    @property
    def trained(self) -> bool:
        return self._trained
