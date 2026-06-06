from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.experiments.metrics import EpisodeMetrics
from src.simulation.enums import Mode
from src.simulation.simulation_controller import SEARCH_GROUP, SimulationConfig, SimulationController
from src.utils.timer import Timer


@dataclass
class ExperimentConfig:
    mode: Mode
    seeds: list[int]
    agent_counts: list[int]
    bomb_ratios: list[float]
    n_treasures: int = 10
    max_steps: int = 400
    search_distribution: dict[str, int] | None = None
    ml_distribution: dict[str, int] | None = None


@dataclass
class BenchmarkConfig:
    mode: Mode
    repetitions: int
    base_seed: int
    n_search_agents: int
    n_ml_agents: int
    bomb_ratio: float
    n_treasures: int = 10
    max_steps: int = 400
    search_distribution: dict[str, int] | None = None
    ml_distribution: dict[str, int] | None = None


def _group_success(mode: Mode, group: dict) -> int:
    if mode == Mode.C:
        return int(bool(group.get("flag_found")))
    return int(group.get("treasures_collected", 0) > (group.get("total_treasures", 0) / 2))


def run_experiments(cfg: ExperimentConfig, model_manager=None) -> pd.DataFrame:
    rows: list[dict] = []

    for seed in cfg.seeds:
        for agent_count in cfg.agent_counts:
            for bomb_ratio in cfg.bomb_ratios:
                sim_cfg = SimulationConfig(
                    mode=cfg.mode,
                    n_search_agents=agent_count,
                    n_ml_agents=agent_count,
                    bomb_ratio=bomb_ratio,
                    n_treasures=cfg.n_treasures,
                    seed=seed,
                    max_steps=cfg.max_steps,
                    search_distribution=cfg.search_distribution,
                    ml_distribution=cfg.ml_distribution,
                )
                controller = SimulationController(sim_cfg, model_manager=model_manager)
                timer = Timer()
                timer.start()
                while not controller.done:
                    controller.step()
                time_ms = timer.stop_ms()

                snapshot = controller.snapshot()
                metrics = EpisodeMetrics(
                    mode=snapshot["mode"],
                    winner=snapshot["winner"],
                    search_steps=snapshot["groups"][SEARCH_GROUP]["steps"],
                    ml_steps=snapshot["groups"]["ML"]["steps"],
                    time_ms=time_ms,
                    overlap=controller.overlap_visited(),
                )

                for group_id, info in snapshot["groups"].items():
                    agents = info.get("agents", [])
                    survivors = sum(1 for agent in agents if agent.get("alive"))
                    success = _group_success(cfg.mode, info)

                    rows.append(
                        {
                            "seed": seed,
                            "agent_count": agent_count,
                            "bomb_ratio": bomb_ratio,
                            "group": group_id,
                            "group_agents": len(agents),
                            "group_survivors": survivors,
                            "group_survival_rate": survivors / max(1, len(agents)),
                            "group_success": success,
                            "group_treasures": info.get("treasures_collected"),
                            "group_total_treasures": info.get("total_treasures"),
                            "group_revisited": info.get("revisited"),
                            **metrics.__dict__,
                        }
                    )

    return pd.DataFrame(rows)


def run_benchmark(cfg: BenchmarkConfig, model_manager=None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    group_rows: list[dict] = []
    agent_rows: list[dict] = []

    for index in range(cfg.repetitions):
        seed = cfg.base_seed + index
        sim_cfg = SimulationConfig(
            mode=cfg.mode,
            n_search_agents=cfg.n_search_agents,
            n_ml_agents=cfg.n_ml_agents,
            bomb_ratio=cfg.bomb_ratio,
            n_treasures=cfg.n_treasures,
            seed=seed,
            max_steps=cfg.max_steps,
            search_distribution=cfg.search_distribution,
            ml_distribution=cfg.ml_distribution,
        )
        controller = SimulationController(sim_cfg, model_manager=model_manager)
        timer = Timer()
        timer.start()
        while not controller.done:
            controller.step()
        time_ms = timer.stop_ms()

        snapshot = controller.snapshot()
        for group_id, info in snapshot["groups"].items():
            agents = info.get("agents", [])
            survivors = sum(1 for agent in agents if agent.get("alive"))
            success = _group_success(cfg.mode, info)
            group_rows.append(
                {
                    "seed": seed,
                    "group": group_id,
                    "group_steps": info.get("steps", 0),
                    "group_success": success,
                    "group_treasures": info.get("treasures_collected"),
                    "group_total_treasures": info.get("total_treasures"),
                    "group_revisited": info.get("revisited"),
                    "group_survivors": survivors,
                    "group_agents": len(agents),
                    "group_survival_rate": survivors / max(1, len(agents)),
                    "time_ms": time_ms,
                    "overlap": controller.overlap_visited(),
                    "mode": snapshot["mode"],
                    "winner": snapshot["winner"],
                }
            )

            for agent in agents:
                agent_rows.append(
                    {
                        "seed": seed,
                        "group": group_id,
                        "algorithm": agent.get("kind"),
                        "agent_id": agent.get("id"),
                        "alive": int(bool(agent.get("alive"))),
                    }
                )

    df_groups = pd.DataFrame(group_rows)
    df_agents = pd.DataFrame(agent_rows)
    report = generate_benchmark_report(df_groups, df_agents, cfg)
    return df_groups, df_agents, report


def _choose_most_efficient_group(group_stats: dict[str, dict]) -> tuple[str, str]:
    search = group_stats.get(SEARCH_GROUP)
    ml = group_stats.get("ML")
    if not search or not ml:
        return "UNDEFINED", "Not enough data to compare the groups."

    if search["success"] != ml["success"]:
        best = SEARCH_GROUP if search["success"] > ml["success"] else "ML"
        return best, "higher success rate"

    if search["steps"] != ml["steps"]:
        best = SEARCH_GROUP if search["steps"] < ml["steps"] else "ML"
        return best, "fewer average steps"

    if search["revisited"] != ml["revisited"]:
        best = SEARCH_GROUP if search["revisited"] < ml["revisited"] else "ML"
        return best, "fewer revisited cells"

    if search["survival"] != ml["survival"]:
        best = SEARCH_GROUP if search["survival"] > ml["survival"] else "ML"
        return best, "higher survival rate"

    return "DRAW", "equivalent metrics"


def generate_benchmark_report(df: pd.DataFrame, df_agents: pd.DataFrame, cfg: BenchmarkConfig) -> str:
    lines: list[str] = []
    lines.append("BENCHMARK REPORT")
    lines.append("===================================")
    lines.append("")
    lines.append(f"Mode: {cfg.mode.value}")
    lines.append(f"Repetitions: {cfg.repetitions}")
    lines.append(f"Base seed: {cfg.base_seed}")
    lines.append(f"Bomb ratio: {cfg.bomb_ratio:.2f}")
    lines.append(f"Treasures: {cfg.n_treasures}")
    lines.append(f"Max steps: {cfg.max_steps}")
    lines.append("")

    group_stats: dict[str, dict] = {}
    if not df.empty:
        grouped = df.groupby("group").agg(
            success=("group_success", "mean"),
            steps=("group_steps", "mean"),
            revisited=("group_revisited", "mean"),
            treasures=("group_treasures", "mean"),
            treasures_total=("group_total_treasures", "mean"),
            survival=("group_survival_rate", "mean"),
            time=("time_ms", "mean"),
            overlap=("overlap", "mean"),
        )
        for group_id, row in grouped.iterrows():
            group_stats[group_id] = {
                "success": float(row["success"]),
                "steps": float(row["steps"]),
                "revisited": float(row["revisited"]),
                "treasures": float(row["treasures"]),
                "treasures_total": float(row["treasures_total"]),
                "survival": float(row["survival"]),
                "time": float(row["time"]),
                "overlap": float(row["overlap"]),
            }

    lines.append("GROUP SUMMARY")
    lines.append("-----------------")
    for group_id, stats in group_stats.items():
        success_rate = stats["success"] * 100.0
        survival_rate = stats["survival"] * 100.0
        lines.append(
            f"{group_id}: success={success_rate:.1f}% | steps={stats['steps']:.1f} | "
            f"revisited={stats['revisited']:.1f} | treasures={stats['treasures']:.1f}/{stats['treasures_total']:.1f} | "
            f"survival={survival_rate:.1f}% | time={stats['time']:.1f}ms | overlap={stats['overlap']:.1f}"
        )
    lines.append("")

    best, reason = _choose_most_efficient_group(group_stats)
    lines.append("EFFICIENCY COMPARISON")
    lines.append("-------------------------")
    lines.append(f"Most efficient group: {best}")
    lines.append(f"Main reason: {reason}")
    lines.append("")

    lines.append("ALGORITHM COMPARISON")
    lines.append("-------------------------")
    if not df_agents.empty:
        algorithm_stats = df_agents.groupby("algorithm").agg(
            total=("alive", "size"),
            survivors=("alive", "sum"),
            rate=("alive", "mean"),
        ).sort_values("rate", ascending=False)
        for algorithm, row in algorithm_stats.iterrows():
            lines.append(
                f"{algorithm}: survivors={int(row['survivors'])}/{int(row['total'])} | rate={row['rate']*100:.1f}%"
            )
    else:
        lines.append("No algorithm-level data.")

    lines.append("")
    lines.append("AGENT COMPARISON")
    lines.append("----------------------")
    if not df_agents.empty and "agent_id" in df_agents.columns:
        agent_stats = df_agents.groupby(["group", "agent_id", "algorithm"]).agg(
            total=("alive", "size"),
            survivors=("alive", "sum"),
            rate=("alive", "mean"),
        ).sort_values("rate", ascending=False)
        for (group, agent_id, algorithm), row in agent_stats.iterrows():
            lines.append(
                f"{group} A{int(agent_id)} ({algorithm}): "
                f"survivors={int(row['survivors'])}/{int(row['total'])} | rate={row['rate']*100:.1f}%"
            )
    else:
        lines.append("No agent-level data.")

    return "\n".join(lines)


def save_report(text: str, folder: str = "results") -> str:
    from pathlib import Path
    import re

    output_dir = Path(folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in output_dir.glob("report*.txt"):
        match = re.search(r"report(\d+)", path.stem)
        if match:
            existing.append(int(match.group(1)))
    next_id = max(existing) + 1 if existing else 1
    path = output_dir / f"report{next_id:02d}.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Experiment runner")
    parser.add_argument("--mode", default="A", choices=["A", "C"])
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agent_counts", type=str, default="2,4,6,8,10")
    parser.add_argument("--bomb_ratio", type=str, default="0.50,0.60,0.70,0.80")
    parser.add_argument("--n_treasures", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=400)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    seeds = [args.seed + index for index in range(args.repetitions)]
    config = ExperimentConfig(
        mode=Mode(args.mode),
        seeds=seeds,
        agent_counts=_parse_int_list(args.agent_counts),
        bomb_ratios=_parse_float_list(args.bomb_ratio),
        n_treasures=args.n_treasures,
        max_steps=args.max_steps,
    )
    data = run_experiments(config)
    print(data.head())

    if args.save:
        folder = Path("results")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "experiments.csv"
        data.to_csv(path, index=False)
        print(f"Results saved to {path}")
