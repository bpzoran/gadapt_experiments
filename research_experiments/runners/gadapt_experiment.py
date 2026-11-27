import logging
import math
import time
from contextlib import closing
from typing import Optional, Tuple

import numpy as np
from gadapt.utils import ga_utils

from research_experiments.utils.exp_logging import log_message_info
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.utils.budget import EARLY_WINDOW_SHARE, RunRecord, cost_at_evaluations, seed_run
from research_experiments.utils.experiment_utils import number_of_generations_for_performance_check
from research_experiments.utils.parallel import effective_workers, run_in_parallel
logger = logging.getLogger(__name__)

def execute_gadapt_experiment(ga,
                              optimization_name: str = "",
                              result_list=None,
                              run_records: Optional[list] = None,
                              budget: Optional[int] = None) -> Tuple[list[list[float]], float, float, int]:
    """
    Execute the GAdapt runs. `ga` is constructed by the caller: with the stagnation rule and the generation cap
    when `budget` is None, with exit_check="evaluations" and max_evaluations=budget otherwise (see experiment.py).

    If `run_records` is given, a RunRecord (time, evaluations, evaluation trace) is appended for every run.
    In the budget mode the cost trace of a run is its best-so-far cost, with the cumulative number of
    evaluations at every point, as counted by GAdapt itself (results.number_of_evaluations).
    """
    if result_list is None:
        result_list = []
    log_message_info(f"Start optimization with GAdapt, {optimization_name}:")
    app_settings = ExperimentGASettings()
    cost_values = []
    iteration_numbers = []
    fitness_per_generation = []
    is_succ = True
    min_cost_per_generations_per_run = []

    def run_one(i: int) -> Optional[dict]:
        """One run. It may be executed by a worker process, so it returns plain data (None if GAdapt failed) and logs nothing."""
        seed_run(app_settings.seed, i)
        start_time = time.perf_counter()
        results = ga.execute()
        elapsed = time.perf_counter() - start_time
        if not results.success:
            return None
        run = dict(elapsed=elapsed,
                   min_cost_per_generation=[float(c) for c in results.min_cost_per_generation],
                   min_cost=float(results.min_cost),
                   number_of_iterations=int(results.number_of_iterations))
        if budget is not None:
            run["evaluations_per_generation"] = [int(e) for e in results.number_of_evaluations_per_generation]
            run["number_of_evaluations"] = int(results.number_of_evaluations)
        return run

    workers = effective_workers(app_settings.workers, app_settings.num_runs)
    with closing(run_in_parallel(run_one, app_settings.num_runs, app_settings.workers, f"GAdapt - {optimization_name}",
                                 seeded=app_settings.seed is not None)) as runs:
        for i, run in enumerate(runs):
            if run is None:
                is_succ = False
                break
            min_cost_per_generation = run["min_cost_per_generation"]
            record = RunRecord(time_seconds=run["elapsed"], generations=run["number_of_iterations"], workers=workers)
            if budget is not None:
                evaluations = run["evaluations_per_generation"]
                if len(evaluations) != len(min_cost_per_generation):
                    raise RuntimeError(
                        f"GAdapt - {optimization_name}, i = {i}: {len(min_cost_per_generation)} cost values but "
                        f"{len(evaluations)} evaluation counts per generation")
                if run["number_of_evaluations"] > budget:
                    raise RuntimeError(
                        f"GAdapt - {optimization_name}, i = {i}: {run['number_of_evaluations']} evaluations exceed the budget {budget}")
                # the best cost found so far (the minimum cost of a generation can rise when elitism is off)
                min_cost_per_generation = [float(c) for c in np.minimum.accumulate(np.asarray(min_cost_per_generation, dtype=float))]
                record.evaluations = run["number_of_evaluations"]
                record.eval_trace = evaluations
            if run_records is not None:
                run_records.append(record)
            min_cost_per_generations_per_run.append(min_cost_per_generation)
            cost_values.append(run["min_cost"])
            iteration_numbers.append(float(run["number_of_iterations"]))
            num_of_generations = number_of_generations_for_performance_check(run["number_of_iterations"], app_settings.percentage_of_generations_for_performance)
            if len(run["min_cost_per_generation"]) == 0:
                logger.warning(f"No minimum cost per generation! GAdapt - {optimization_name}, i = {i}")
                continue
            if budget is not None:
                # the metrics use the first 25% of the budget, not of the generations
                fitness_per_generation.append(cost_at_evaluations(min_cost_per_generation, record.eval_trace, EARLY_WINDOW_SHARE * budget))
            else:
                if num_of_generations > len(run["min_cost_per_generation"]):
                    num_of_generations_old = num_of_generations
                    num_of_generations = len(run["min_cost_per_generation"])
                    logger.warning(
                        f"num_of_generations ({num_of_generations_old}) was > len(results.min_cost_per_generation) ({len(run['min_cost_per_generation'])})! - {optimization_name}, i = {i}")
                fitness_per_generation.append(float(run["min_cost_per_generation"][num_of_generations - 1]))
            if (i != 0) and (i % app_settings.logging_step == 0):
                final_min_cost = ga_utils.average(cost_values)
                avg_num_of_it = ga_utils.average(iteration_numbers)
                log_message_info(f"GAdapt - {optimization_name} - Optimization number {i}.")
                log_message_info(f"GAdapt - {optimization_name} - Average best fitness: {round(final_min_cost, 10):.10f}")
                log_message_info(f"GAdapt - {optimization_name} - Average generations completed: {round(avg_num_of_it, 10):.10f}")
    final_average_generations_completed = math.nan
    final_min_cost = math.nan
    mean_fitness_per_generation = math.nan
    if is_succ:
        final_min_cost = ga_utils.average(cost_values)
        avg_num_of_it = ga_utils.average(iteration_numbers)

        gadapt_avg_fitness = f"GAdapt - {optimization_name} - Final average best fitness: {round(final_min_cost, 10):.10f}"
        final_average_generations_completed = round(avg_num_of_it, 10)
        gadapt_avg_generation_number = f"GAdapt - {optimization_name} - Final average generations completed: {final_average_generations_completed:.10f}"
        mean_fitness_per_generation = round(np.mean(fitness_per_generation), 10)
        if budget is not None:
            gadapt_avg_fitness_after_n_generations = f"GAdapt - {optimization_name} - Final average fitness after {EARLY_WINDOW_SHARE * 100:g}% of the budget: {mean_fitness_per_generation:.10f}"
        else:
            gadapt_avg_fitness_after_n_generations = f"GAdapt - {optimization_name} - Final average fitness after {app_settings.percentage_of_generations_for_performance} generations: {mean_fitness_per_generation:.10f}"

        log_message_info(gadapt_avg_fitness)
        log_message_info(gadapt_avg_generation_number)
        result_list.append(f"***********GADAPT - {optimization_name.upper()}***********")
        result_list.append(gadapt_avg_fitness)
        result_list.append(gadapt_avg_generation_number)
        result_list.append(gadapt_avg_fitness_after_n_generations)
    return min_cost_per_generations_per_run, final_min_cost, mean_fitness_per_generation, final_average_generations_completed
