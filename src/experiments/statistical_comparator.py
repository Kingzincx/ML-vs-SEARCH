from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ComparisonResult:
    t_statistic: float
    p_value: float
    significant: bool
    best_group: str
    mean_difference: float


class StatisticalComparator:
    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def paired_t_test(self, search_results: list[float], ml_results: list[float]) -> ComparisonResult:
        if len(search_results) < 30 or len(ml_results) < 30:
            raise ValueError("At least 30 samples are required")

        t_statistic, p_value = stats.ttest_rel(search_results, ml_results)
        significant = p_value < self.alpha
        difference = float(np.mean(search_results) - np.mean(ml_results))
        best = "SEARCH" if difference > 0 else "ML"

        return ComparisonResult(
            t_statistic=float(t_statistic),
            p_value=float(p_value),
            significant=significant,
            best_group=best,
            mean_difference=difference,
        )

    def five_by_two_cv_test(self, search_results: list[float], ml_results: list[float]) -> dict:
        if len(search_results) != len(ml_results):
            raise ValueError("The result lists must have the same size")
        if len(search_results) < 10:
            raise ValueError("10 samples are required for a 5x2 test")

        differences = np.array(search_results) - np.array(ml_results)
        mean = np.mean(differences)
        variance = np.var(differences, ddof=1)
        t_statistic = mean / np.sqrt(variance / len(differences)) if variance > 0 else 0.0
        p_value = 2 * stats.t.sf(abs(t_statistic), df=5)

        return {
            "t_statistic": float(t_statistic),
            "p_value": float(p_value),
            "significant": p_value < self.alpha,
        }

    def generate_report(self, result: ComparisonResult) -> str:
        significance = "YES" if result.significant else "NO"
        conclusion = (
            "The difference is statistically significant."
            if result.significant
            else "The difference is not statistically significant."
        )
        return (
            "STATISTICAL COMPARISON REPORT\n"
            "================================\n\n"
            "Paired Student t-test:\n"
            f"- t-statistic: {result.t_statistic:.4f}\n"
            f"- p-value: {result.p_value:.6f}\n"
            f"- Significant (alpha=0.05): {significance}\n\n"
            "Conclusion:\n"
            f"- Best performing group: {result.best_group}\n"
            f"- Mean difference: {result.mean_difference:.4f}\n\n"
            f"{conclusion}"
        )
