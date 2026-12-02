import logging
import math
import time
from contextlib import closing
from typing import Callable, Optional, Tuple

import numpy as np
from cmaes import CMA

from research_experiments.settings.cmaes_configs import load_cmaes_config
from research_experiments.settings.config_selection import DEFAULT_CONFIGS, is_auto
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.utils.exp_logging import log_message_info
from research_experiments.utils.budget import EARLY_WINDOW_SHARE, RunRecord, cost_at_evaluations
from research_experiments.utils.experiment_utils import number_of_generations_for_performance_check
from research_experiments.utils.parallel import effective_workers, run_in_parallel

logger = logging.getLogger(__name__)

# An improvement of the best cost smaller than this does not count (the same as in SciPy Differential Evolution)
MIN_DELTA = 1e-12


def _random_mean(rng: np.random.Generator, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    """A uniformly random point within the bounds: the initial mean of a run or of a restart."""
    return rng.uniform(lows, highs)


def _cma_seed(rng: np.random.Generator, seeded: bool) -> Optional[int]:
    """Seed of a cmaes.CMA instance, derived from the run's generator; None (as before) when the runs are not seeded."""
    return int(rng.integers(0, 2 ** 31 - 1)) if seeded else None


def _run_cmaes_with_budget(
    cost_function: Callable,
    lows: np.ndarray,
    highs: np.ndarray,
    cma_bounds: np.ndarray,
    sigma: float,
    initial_population_size: int,
    budget: int,
    rng: np.random.Generator,
    seeded: bool,
) -> Tuple[float, list[float], list[int], int, int]:
    """
    One CMA-ES run that ends when exactly `budget` evaluations have been made.

    The cost function is called inside the ask() loop and the run stops as soon as the counter reaches the budget; a
    partially evaluated last generation is not passed to tell(), but its evaluations count and may improve the best cost.
    CMA-ES does not stop on optimizer.should_stop(): it restarts (IPOP: the population size is doubled, the mean is a new
    uniformly random point) and goes on until the budget is used up. The best cost is kept across restarts.

    Returns (best cost, best-so-far cost after each generation, cumulative evaluations after each generation,
    evaluations made, number of restarts).
    """
    evaluations = 0
    best = math.inf
    best_trace: list[float] = []
    eval_trace: list[int] = []
    restarts = 0
    population_size = initial_population_size
    while evaluations < budget:
        optimizer = CMA(mean=_random_mean(rng, lows, highs), sigma=sigma, bounds=cma_bounds,
                        population_size=population_size, seed=_cma_seed(rng, seeded))
        while evaluations < budget:
            solutions = []
            for _ in range(optimizer.population_size):
                if evaluations >= budget:
                    break
                x = optimizer.ask()
                value = float(cost_function(x))
                evaluations += 1
                solutions.append((x, value))
                best = min(best, value)
            if len(solutions) < optimizer.population_size:
                # the budget is used up in the middle of a generation: it is not passed to tell()
                if not eval_trace or eval_trace[-1] != evaluations:
                    best_trace.append(best)
                    eval_trace.append(evaluations)
                break
            optimizer.tell(solutions)
            best_trace.append(best)
            eval_trace.append(evaluations)
            if optimizer.should_stop():
                break
        if evaluations < budget:
            restarts += 1
            population_size *= 2
    return best, best_trace, eval_trace, evaluations, restarts


def execute_cmaes_experiment(
    cost_function: Callable,
    bounds: list[tuple[float, float]],
    optimization_name: str = "",
    result_list=None,
    run_records: Optional[list] = None,
    budget: Optional[int] = None,
    config_name: Optional[str] = None,
) -> Tuple[list[list[float]], float, float, float]:
    """
    Execute a CMA-ES optimization experiment on continuous variables.

    It uses CMA-ES (cmaes.CMA) with the lower and upper bounds of the variables. The population size and sigma are
    those of the CMA-ES configuration (--cmaes_config), or else the common settings. Without a budget, a run stops
    when the best cost has not improved for `saturation_criteria` generations, or after `number_of_generations`
    generations, which is the same stopping rule as for the other strategies. With a budget, a run makes exactly
    `budget` evaluations, restarting (IPOP) whenever CMA-ES converges; see _run_cmaes_with_budget.

    The initial mean of every run (and of every restart) is a uniformly random point within the bounds, seeded
    when `seed` is set. The centre of the bounds is the global optimum of Sphere, Rastrigin, Ackley and Griewank,
    so it is used only with the setting cmaes_center_start.

    Args:
        cost_function: The objective function to minimize
        bounds: List of (min, max) tuples for each dimension
        optimization_name: Name of the optimization for logging
        result_list: List to append result messages to
        run_records: If given, a RunRecord (time, evaluations, evaluation trace, restarts) is appended for every run
        budget: Budget of cost-function evaluations, or None for the stagnation rule + generation cap
        config_name: The CMA-ES configuration to use, already chosen for this function (see config_selection); None = the
            setting --cmaes_config as it is ("auto" counts as none)

    Returns:
        Tuple of (min_cost_per_generations_per_run, final_min_cost, mean_fitness_per_generation, final_average_generations_completed)
    """
    if result_list is None:
        result_list = []

    log_message_info(f"Start optimization with CMA-ES, {optimization_name}:")
    app_settings = ExperimentGASettings()

    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    cma_bounds = np.stack([lows, highs], axis=1)
    center = (lows + highs) / 2.0
    # the population size and the sigma: the CMA-ES configuration, if there is one, otherwise the common settings
    config_name = config_name if config_name is not None else DEFAULT_CONFIGS["cmaes"] if is_auto(app_settings.cmaes_config) else app_settings.cmaes_config
    cmaes_parameters = load_cmaes_config(config_name)
    if cmaes_parameters is None:
        population_size, sigma_fraction = app_settings.population_size, app_settings.cmaes_sigma_fraction
    else:
        population_size, sigma_fraction = cmaes_parameters["population_size"], cmaes_parameters["sigma_fraction"]
        log_message_info(f"CMA-ES configuration '{config_name}': population_size = {population_size}, "
                         f"sigma_fraction = {sigma_fraction}")
    sigma = sigma_fraction * float(np.mean(highs - lows))
    seeded = app_settings.seed is not None

    best_fitness_list = []
    fitness_per_generation = []
    generations_completed = []
    min_cost_per_generations_per_run = []
    final_min_cost = math.nan
    restarts_per_run: list[int] = []
    def run_one(i: int) -> dict:
        """One run. It may be executed by a worker process, so it returns plain data and logs nothing."""
        rng = np.random.default_rng(app_settings.seed + i if seeded else None)
        start_time = time.perf_counter()
        if budget is not None:
            best, best_per_generation, eval_trace, evaluations, restarts = _run_cmaes_with_budget(
                cost_function, lows, highs, cma_bounds, sigma, population_size, budget, rng, seeded)
            elapsed = time.perf_counter() - start_time
            if evaluations != budget:
                raise RuntimeError(f"CMA-ES - {optimization_name}, i = {i}: {evaluations} evaluations, the budget is {budget}")
            return dict(elapsed=elapsed, best=best, best_per_generation=best_per_generation, eval_trace=eval_trace,
                        evaluations=evaluations, restarts=restarts)

        mean = center.copy() if app_settings.cmaes_center_start else _random_mean(rng, lows, highs)
        optimizer = CMA(mean=mean, sigma=sigma, bounds=cma_bounds,
                        population_size=population_size, seed=_cma_seed(rng, seeded))
        best = math.inf
        generations_without_improvement = 0
        best_per_generation = []  # the best cost found so far, after each generation
        for _ in range(app_settings.number_of_generations):
            solutions = []
            generation_best = math.inf
            for _ in range(optimizer.population_size):
                x = optimizer.ask()
                value = float(cost_function(x))
                solutions.append((x, value))
                generation_best = min(generation_best, value)
            optimizer.tell(solutions)
            if generation_best < best - MIN_DELTA:
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
            best = min(best, generation_best)
            best_per_generation.append(best)
            if generations_without_improvement >= app_settings.saturation_criteria or optimizer.should_stop():
                break
        elapsed = time.perf_counter() - start_time
        return dict(elapsed=elapsed, best=best, best_per_generation=best_per_generation, eval_trace=None,
                    evaluations=None, restarts=None)

    workers = effective_workers(app_settings.workers, app_settings.num_runs)
    with closing(run_in_parallel(run_one, app_settings.num_runs, app_settings.workers, f"CMA-ES - {optimization_name}",
                                 seeded=seeded)) as runs:
        for i, run in enumerate(runs):
            best, best_per_generation, eval_trace = run["best"], run["best_per_generation"], run["eval_trace"]
            if budget is not None:
                restarts_per_run.append(run["restarts"])
            if run_records is not None:
                if budget is not None:
                    run_records.append(RunRecord(time_seconds=run["elapsed"], evaluations=run["evaluations"],
                                                 generations=len(best_per_generation), eval_trace=eval_trace,
                                                 restarts=run["restarts"], workers=workers))
                else:
                    run_records.append(RunRecord(time_seconds=run["elapsed"], generations=len(best_per_generation), workers=workers))

            best_fitness_list.append(best)
            generations_completed.append(len(best_per_generation))

            # Get fitness value at the performance checkpoint
            if budget is not None:
                # the metrics use the first 25% of the budget, not of the generations
                fitness_per_generation.append(cost_at_evaluations(best_per_generation, eval_trace, EARLY_WINDOW_SHARE * budget))
            else:
                num_of_generations = number_of_generations_for_performance_check(
                    len(best_per_generation), app_settings.percentage_of_generations_for_performance
                )
                if num_of_generations > len(best_per_generation):
                    logger.warning(
                        f"num_of_generations ({num_of_generations}) was > len(best_per_generation) ({len(best_per_generation)})! - {optimization_name}, i = {i}"
                    )
                    num_of_generations = len(best_per_generation)
                fitness_per_generation.append(best_per_generation[num_of_generations - 1])

            if (i != 0) and (i % app_settings.logging_step == 0):
                log_message_info(f"CMA-ES - {optimization_name} - Optimization number {i}.")
                log_message_info(f"CMA-ES - {optimization_name} - Average best fitness: {round(np.mean(best_fitness_list), 10):.10f}")
                log_message_info(f"CMA-ES - {optimization_name} - Average generations completed: {round(np.mean(generations_completed), 10):.10f}")

            min_cost_per_generations_per_run.append(best_per_generation)
            final_min_cost = round(np.mean(best_fitness_list), 10)

    # Prepare final results
    cmaes_avg_fitness = f"CMA-ES - {optimization_name} - Final average best fitness: {final_min_cost:.10f}"
    final_average_generations = round(np.mean(generations_completed), 10)
    cmaes_avg_generations = f"CMA-ES - {optimization_name} - Final average generations completed: {final_average_generations:.10f}"
    mean_fitness_per_generation = round(np.mean(fitness_per_generation), 10)
    if budget is not None:
        cmaes_avg_fitness_after_n_generations = f"CMA-ES - {optimization_name} - Final average fitness after {EARLY_WINDOW_SHARE * 100:g}% of the budget: {mean_fitness_per_generation:.10f}"
    else:
        cmaes_avg_fitness_after_n_generations = f"CMA-ES - {optimization_name} - Final average fitness after {app_settings.percentage_of_generations_for_performance} generations: {mean_fitness_per_generation:.10f}"

    log_message_info(cmaes_avg_fitness)
    log_message_info(cmaes_avg_generations)
    result_list.append(f"***********CMA-ES - {optimization_name.upper()}***********")
    result_list.append(cmaes_avg_fitness)
    result_list.append(cmaes_avg_generations)
    if budget is not None:
        cmaes_restarts = f"CMA-ES - {optimization_name} - Average number of restarts: {np.mean(restarts_per_run):.3f} (maximum {max(restarts_per_run)})"
        log_message_info(cmaes_restarts)
        result_list.append(cmaes_restarts)
    result_list.append(cmaes_avg_fitness_after_n_generations)

    return (
        min_cost_per_generations_per_run,
        final_min_cost,
        mean_fitness_per_generation,
        final_average_generations,
    )
