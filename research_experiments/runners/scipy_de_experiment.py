import logging
import math
import time
from contextlib import closing
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.optimize import differential_evolution

from research_experiments.utils.exp_logging import log_message_info
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.settings.config_selection import DEFAULT_CONFIGS, is_auto
from research_experiments.settings.scipy_de_configs import load_scipy_de_config
from research_experiments.utils.budget import EARLY_WINDOW_SHARE, RunRecord, cost_at_evaluations
from research_experiments.utils.experiment_utils import number_of_generations_for_performance_check
from research_experiments.utils.parallel import effective_workers, run_in_parallel

logger = logging.getLogger(__name__)


class FitnessTracker:
    """Wraps a cost function to record every evaluation's fitness value."""

    def __init__(self, cost_function: Callable):
        self.cost_function = cost_function
        self.all_values: list[float] = []

    def __call__(self, x):
        value = float(self.cost_function(x))
        self.all_values.append(value)
        return value


class NoImprovementStopper:
    """Stop DE after `patience` iterations without improvement in best cost."""

    def __init__(self, cost_function: Callable, patience: int, min_delta: float = 1e-12, number_of_generations: int = -1):
        self.cost_function = cost_function
        self.patience = patience
        self.min_delta = min_delta
        self.best_fitness = math.inf
        self.wait = 0
        self.gen = 0
        self.fitness_values: list[float] = []
        self.num_of_generations = number_of_generations

    def __call__(self, xk, convergence=None) -> bool:
        current_fitness = float(self.cost_function(xk))
        self.fitness_values.append(current_fitness)

        if current_fitness < (self.best_fitness - self.min_delta):
            self.best_fitness = current_fitness
            self.wait = 0
        else:
            self.wait += 1
        self.gen += 1

        return self.wait >= self.patience or self.gen >= self.num_of_generations


class BestSoFarRecorder:
    """
    Budget mode callback: records the best cost after each generation from `intermediate_result.fun`, which SciPy
    already holds, so that - unlike NoImprovementStopper - it makes no evaluations of its own. It never stops DE.
    """

    def __init__(self):
        self.best_values: list[float] = []

    def __call__(self, intermediate_result) -> bool:
        self.best_values.append(float(intermediate_result.fun))
        return False


def execute_scipy_de_experiment(
    cost_function: Callable,
    bounds: list[tuple[float, float]],
    optimization_name: str = "",
    result_list=None,
    run_records: Optional[list] = None,
    budget: Optional[int] = None,
    config_name: Optional[str] = None,
) -> Tuple[list[list[float]], float, float, int]:
    """
    Execute a SciPy Differential Evolution optimization experiment.

    Args:
        cost_function: The objective function to minimize
        bounds: List of (min, max) tuples for each dimension
        optimization_name: Name of the optimization for logging
        result_list: List to append result messages to
        run_records: If given, a RunRecord (time, evaluations, evaluation trace) is appended for every run
        config_name: The SciPy DE configuration to use, already chosen for this function (see config_selection); None = the
            setting --scipy_de_config as it is ("auto" counts as none)
        budget: Budget of cost-function evaluations, or None for the stagnation rule + generation cap.
            With a budget there is no early stop (tol = 0, atol < 0 so SciPy's convergence test never holds, no
            NoImprovementStopper), and DE runs
            maxiter = budget // P - 1 generations, so that (maxiter + 1) x P <= budget evaluations are made,
            P being the population size.

    Returns:
        Tuple of (min_cost_per_generations_per_run, final_min_cost, mean_fitness_per_generation, final_average_generations_completed)
    """
    if result_list is None:
        result_list = []

    log_message_info(f"Start optimization with SciPy DE, {optimization_name}:")
    app_settings = ExperimentGASettings()

    best_fitness_list = []
    fitness_per_generation = []
    iterations_completed = []
    min_cost_per_generations_per_run = []
    final_min_cost = math.nan
    # the population, strategy, mutation and recombination: the SciPy DE configuration, if there is one, otherwise the common settings
    config_name = config_name if config_name is not None else DEFAULT_CONFIGS["scipy_de"] if is_auto(app_settings.scipy_de_config) else app_settings.scipy_de_config
    de_config = load_scipy_de_config(config_name)
    if de_config is None:
        popsize_multiplier = max(1, app_settings.population_size // len(bounds))
        de_strategy, de_mutation, de_recombination = app_settings.scipy_de_strategy, (0.5, 1), 0.7
    else:
        popsize_multiplier = de_config["popsize"]
        de_strategy = de_config["strategy"]
        de_mutation = (de_config["mutation_low"], de_config["mutation_high"])
        de_recombination = de_config["recombination"]
        log_message_info(f"SciPy DE configuration '{config_name}': popsize = {popsize_multiplier} x {len(bounds)} variables, "
                         f"strategy = {de_strategy}, mutation = {de_mutation}, recombination = {de_recombination}")
    actual_pop_size = popsize_multiplier * len(bounds)
    if budget is not None:
        # SciPy's population is popsize x number of variables, with at least 5 members
        actual_pop_size = max(5, actual_pop_size)
        budget_maxiter = budget // actual_pop_size - 1
        if budget_maxiter < 1:
            raise ValueError(f"The evaluation budget {budget} is too small for SciPy DE with a population of {actual_pop_size}")

    def run_one(i: int) -> dict:
        """One run. It may be executed by a worker process, so it returns plain data and logs nothing."""
        tracker = FitnessTracker(cost_function)
        if budget is not None:
            stopper = BestSoFarRecorder()
            # tol = 0 and a negative atol: SciPy stops when std(population energies) <= atol + tol * |mean|. With atol = 0
            # that still happens when the whole population has exactly the same cost (e.g. all at the optimum, 0.0), which
            # is an early stop; with atol < 0 the condition can never hold, so a run ends only at maxiter.
            de_options = dict(maxiter=budget_maxiter, tol=0, atol=-1.0)
        else:
            stopper = NoImprovementStopper(
                cost_function=tracker,
                patience=app_settings.saturation_criteria,
                number_of_generations=app_settings.number_of_generations,
            )
            de_options = dict(maxiter=10000, tol=1e-7)
        if app_settings.seed is not None:
            de_options["rng"] = app_settings.seed + i

        # Run differential evolution
        start_time = time.perf_counter()
        result = differential_evolution(
            tracker,
            bounds,
            strategy=de_strategy,
            popsize=popsize_multiplier,
            mutation=de_mutation,
            recombination=de_recombination,
            polish=False,
            disp=False,
            callback=stopper,
            **de_options,
        )
        elapsed = time.perf_counter() - start_time

        # The callback is only invoked after each generation (not for the
        # initial population), so stopper.fitness_values misses generation 0.
        # Recover it from the tracker: the best value among the first
        # actual_pop_size evaluations is the initial population's best.
        initial_best = min(tracker.all_values[:actual_pop_size]) if len(tracker.all_values) >= actual_pop_size else result.fun
        eval_trace = None
        if budget is not None:
            fitness_values = [initial_best] + stopper.best_values
            # generation g has used (g + 1) x P evaluations; the count is verified against SciPy's and the tracker's
            eval_trace = [(g + 1) * actual_pop_size for g in range(len(fitness_values))]
            evaluations = len(tracker.all_values)
            if evaluations != result.nfev or evaluations != eval_trace[-1]:
                raise RuntimeError(
                    f"SciPy DE - {optimization_name}, i = {i}: {evaluations} counted evaluations, nfev = {result.nfev}, "
                    f"{eval_trace[-1]} expected from {len(fitness_values)} generations")
            if evaluations > budget:
                raise RuntimeError(f"SciPy DE - {optimization_name}, i = {i}: {evaluations} evaluations exceed the budget {budget}")
        else:
            fitness_values = [initial_best] + stopper.fitness_values
        return dict(elapsed=elapsed, fitness_values=[float(v) for v in fitness_values], eval_trace=eval_trace,
                    evaluations=len(tracker.all_values), best_fitness=float(result.fun), iterations=int(result.nit))

    workers = effective_workers(app_settings.workers, app_settings.num_runs)
    with closing(run_in_parallel(run_one, app_settings.num_runs, app_settings.workers, f"SciPy DE - {optimization_name}",
                                 seeded=app_settings.seed is not None)) as runs:
        for i, run in enumerate(runs):
            fitness_values = run["fitness_values"]
            eval_trace = run["eval_trace"]
            if run_records is not None:
                run_records.append(RunRecord(
                    time_seconds=run["elapsed"],
                    evaluations=run["evaluations"] if budget is not None else None,
                    generations=run["iterations"],
                    eval_trace=eval_trace if budget is not None else None,
                    workers=workers))

            # Record results from this run
            best_fitness = run["best_fitness"]
            best_fitness_list.append(best_fitness)
            iterations_completed.append(run["iterations"])

            # Get fitness value at the performance checkpoint
            num_of_generations = number_of_generations_for_performance_check(
                run["iterations"], app_settings.percentage_of_generations_for_performance
            )

            if budget is not None:
                # the metrics use the first 25% of the budget, not of the generations
                fitness_per_generation.append(cost_at_evaluations(fitness_values, eval_trace, EARLY_WINDOW_SHARE * budget))
            elif len(fitness_values) == 0:
                logger.warning(
                    f"No fitness values recorded! SciPy DE - {optimization_name}, i = {i}"
                )
                fitness_per_generation.append(best_fitness)
            else:
                if num_of_generations > len(fitness_values):
                    num_of_generations_old = num_of_generations
                    num_of_generations = len(fitness_values)
                    logger.warning(
                        f"num_of_generations ({num_of_generations_old}) was > len(fitness_values) ({len(fitness_values)})! - {optimization_name}, i = {i}"
                    )
                fitness_per_generation.append(float(fitness_values[num_of_generations - 1]))

            if (i != 0) and (i % app_settings.logging_step == 0):
                log_message_info(
                    f"SciPy DE - {optimization_name} - Optimization number {i}."
                )
                log_message_info(
                    f"SciPy DE - {optimization_name} - Average best fitness: {round(np.mean(best_fitness_list), 10):.10f}"
                )
                log_message_info(
                    f"SciPy DE - {optimization_name} - Average iterations completed: {round(np.mean(iterations_completed), 10):.10f}"
                )

            min_cost_per_generations_per_run.append(fitness_values)
            final_min_cost = round(np.mean(best_fitness_list), 10)

    # Prepare final results
    scipy_de_avg_fitness = f"SciPy DE - {optimization_name} - Final average best fitness: {final_min_cost:.10f}"
    final_average_iterations = round(np.mean(iterations_completed), 10)
    scipy_de_avg_iterations = f"SciPy DE - {optimization_name} - Final average iterations completed: {final_average_iterations:.10f}"
    mean_fitness_per_generation = round(np.mean(fitness_per_generation), 10)
    if budget is not None:
        scipy_de_avg_fitness_after_n_generations = f"SciPy DE - {optimization_name} - Final average fitness after {EARLY_WINDOW_SHARE * 100:g}% of the budget: {mean_fitness_per_generation:.10f}"
    else:
        scipy_de_avg_fitness_after_n_generations = f"SciPy DE - {optimization_name} - Final average fitness after {app_settings.percentage_of_generations_for_performance} iterations: {mean_fitness_per_generation:.10f}"

    log_message_info(scipy_de_avg_fitness)
    log_message_info(scipy_de_avg_iterations)
    result_list.append(f"***********SCIPY_DE - {optimization_name.upper()}***********")
    result_list.append(scipy_de_avg_fitness)
    result_list.append(scipy_de_avg_iterations)
    result_list.append(scipy_de_avg_fitness_after_n_generations)

    return (
        min_cost_per_generations_per_run,
        final_min_cost,
        mean_fitness_per_generation,
        final_average_iterations,
    )

