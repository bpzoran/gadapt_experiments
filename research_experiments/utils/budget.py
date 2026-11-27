"""
Helpers for the evaluation-budget modes (budget_mode = "evaluations_per_variable" / "fixed_evaluations").

In these modes every strategy gets the same budget B of cost-function evaluations and there is no
stagnation rule and no generation cap. The runners report, per run, the number of evaluations used,
the wall-clock time and the best-so-far cost trace with the cumulative evaluation count at each trace
point (RunRecord). Convergence curves are aggregated on a common grid of evaluation checkpoints.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

# number of evaluation checkpoints of the common grid the runs are aggregated on
GRID_POINTS = 200
# the early-convergence window (plots) and the "first n generations" metrics use this share of the budget
EARLY_WINDOW_SHARE = 0.25


@dataclass
class RunRecord:
    """What a strategy runner reports for one run, besides the cost trace."""
    time_seconds: float
    # evaluations made by the algorithm; None when they are not counted (the "generations" mode)
    evaluations: Optional[int] = None
    generations: Optional[int] = None
    # cumulative number of evaluations at each point of the best-so-far cost trace (budget modes only)
    eval_trace: Optional[list[int]] = None
    # CMA-ES: number of restarts
    restarts: Optional[int] = None
    # number of processes that executed the runs of the strategy (the run time depends on it, see utils/parallel.py)
    workers: int = 1


class CountingFunction:
    """Wraps a callable and counts the calls. Only the calls made by the algorithm may go through it."""

    def __init__(self, function: Callable):
        self.function = function
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.function(*args, **kwargs)


def seed_run(seed: Optional[int], run_index: int) -> None:
    """Run `run_index` of every strategy uses seed + run_index (global `random` and `numpy.random`)."""
    if seed is None:
        return
    random.seed(seed + run_index)
    np.random.seed(seed + run_index)


def cost_at_evaluations(costs: Sequence[float], evaluations: Sequence[int], target: float) -> float:
    """Best-so-far cost at or before `target` evaluations (step function, no interpolation).
    Before the first trace point the first value is used."""
    idx = int(np.searchsorted(np.asarray(evaluations), target, side="right")) - 1
    return float(costs[max(idx, 0)])


def common_grid(first_points: Sequence[int], budget: int, n_points: int = GRID_POINTS) -> np.ndarray:
    """
    Evaluation checkpoints shared by all runs and strategies: `n_points` evenly spaced values from the
    end of the first generation to the budget. The start is the largest first trace point of any run, so
    that every run has a best-so-far value at every checkpoint.
    """
    start = min(int(max(first_points)) if len(first_points) else 1, budget)
    grid = np.unique(np.round(np.linspace(start, budget, n_points)).astype(np.int64))
    return grid


def resample_to_grid(costs: Sequence[float], evaluations: Sequence[int], grid: np.ndarray) -> np.ndarray:
    """Best-so-far cost of one run at each checkpoint: the value at or before it (step function)."""
    evaluations = np.asarray(evaluations)
    idx = np.searchsorted(evaluations, grid, side="right") - 1
    idx = np.clip(idx, 0, len(costs) - 1)
    return np.asarray(costs, dtype=float)[idx]


def runs_still_running(final_evaluations: Sequence[int], grid: np.ndarray) -> np.ndarray:
    """Number of runs that have not ended yet at each checkpoint (a run ended after its last evaluation)."""
    finals = np.asarray(final_evaluations)
    return np.array([int(np.sum(finals >= g)) for g in grid], dtype=int)


def format_budget(budget: int) -> str:
    return f"{budget:,}"


def budget_rule(budget_mode: str, evaluations_per_variable: Optional[int]) -> str:
    """The rule the budget comes from, e.g. "(10,000 x D)" in the evaluations_per_variable mode, else ""."""
    if budget_mode == "evaluations_per_variable" and evaluations_per_variable:
        return f"({evaluations_per_variable:,} x D)"
    return ""


def budget_panel_title(function_name: str, number_of_variables: int, budget: int,
                       budget_mode: str, evaluations_per_variable: Optional[int]) -> str:
    """e.g. "Rastrigin, 20 variables, budget = 200,000 evaluations (10,000 x D)"."""
    name = function_name.strip()
    if name.lower().endswith(" function"):
        name = name[:-len(" function")]
    title = f"{name}, {number_of_variables} variables, budget = {format_budget(budget)} evaluations"
    rule = budget_rule(budget_mode, evaluations_per_variable)
    return f"{title} {rule}" if rule else title


# ---- aggregation of the runs on the common grid of evaluation checkpoints ----

# a run's trace: (best-so-far cost at each trace point, cumulative evaluations at each trace point)
Trace = tuple[Sequence[float], Sequence[int]]


def grid_for_traces(traces_by_strategy: dict[str, list[Trace]], budget: int, n_points: int = GRID_POINTS) -> np.ndarray:
    """The common grid of evaluation checkpoints of all runs of all strategies of one experiment."""
    first_points = [evals[0] for traces in traces_by_strategy.values() for _, evals in traces if len(evals)]
    return common_grid(first_points, budget, n_points)


def resample_runs(traces: list[Trace], grid: np.ndarray) -> list[list[float]]:
    """Every run of a strategy as its best-so-far cost at each checkpoint of the grid."""
    return [resample_to_grid(costs, evals, grid).tolist() for costs, evals in traces]


def aggregate_on_grid(aggregate: dict, grid: np.ndarray, traces: list[Trace]) -> dict:
    """
    Turns the output of aggregate_convergence / aggregate_gap_convergence of runs resampled on `grid` into curves
    over the number of evaluations: "gen" holds the checkpoints (evaluations) and "n_at_gen" the number of
    runs that are still running at each checkpoint (a run that used up less than the budget has ended).
    """
    out = dict(aggregate)
    if len(out["gen"]) == len(grid):
        out["gen"] = np.asarray(grid)
        out["n_at_gen"] = runs_still_running([evals[-1] for _, evals in traces], grid)
    return out
