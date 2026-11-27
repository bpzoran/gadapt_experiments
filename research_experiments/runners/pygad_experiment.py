import logging
import math
import time
from contextlib import closing
from typing import Optional, Tuple

import numpy as np

from research_experiments.utils.exp_logging import log_message_info
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.utils.budget import EARLY_WINDOW_SHARE, RunRecord, cost_at_evaluations, seed_run
from research_experiments.utils.experiment_utils import number_of_generations_for_performance_check
from research_experiments.utils.parallel import effective_workers, run_in_parallel

logger = logging.getLogger(__name__)

def find_fitness_for_first_generation(func, population: np.ndarray) -> float:
    fitness = 0.0
    costs = []
    for individual in population:
        costs.append(func(None, individual, None))
    return max(costs)


def _install_budget_hooks(ga_instance, budget: int, optimization_name: str):
    """
    Budget mode: count the fitness-function calls and stop PyGAD before the next generation would exceed the budget.

    - fitness_func is wrapped in a counter, so only the evaluations PyGAD makes itself are counted. Nothing here calls
      the cost function: the best fitness comes from ga_instance.best_solutions_fitness (not from
      ga_instance.best_solution(), which may re-evaluate the population, nor from find_fitness_for_first_generation).
    - How many fitness calls a generation needs was measured with this configuration (keep_elitism = half of the
      population, blend crossover): with random mutation sol_per_pop - keep_elitism (PyGAD reuses the fitness of the
      elite), with adaptive mutation twice that, because the fitness of the offspring is evaluated before the mutation
      (to choose the mutation probability) and again after it. The number is constant, but it is not assumed:
      on_generation stops the run when a further generation, as expensive as the most expensive one so far, would
      exceed the budget. The run then ends less than one generation short of the budget, and the number of evaluations
      that was actually used is reported.

    Returns the counter and the list of cumulative evaluation counts (after the initial population, then after
    every generation).
    """
    calls = [0]
    original_fitness_func = ga_instance.fitness_func

    def counted_fitness_func(ga_inst, solution, solution_idx):
        calls[0] += 1
        return original_fitness_func(ga_inst, solution, solution_idx)

    ga_instance.fitness_func = counted_fitness_func
    eval_trace: list[int] = []
    most_expensive_generation = [0]

    def on_fitness(ga_inst, population_fitness):
        # called at the start of every generation with the fitness of the previous one; the first call is the initial population
        if not eval_trace:
            eval_trace.append(calls[0])

    def on_generation(ga_inst):
        most_expensive_generation[0] = max(most_expensive_generation[0], calls[0] - eval_trace[-1])
        eval_trace.append(calls[0])
        if calls[0] + most_expensive_generation[0] > budget:
            return "stop"
        return None

    ga_instance.on_fitness = on_fitness
    ga_instance.on_generation = on_generation
    return calls, eval_trace


# Define fitness function
def execute_pygad_experiment(pygad_creator,
                             optimization_name: str = "",
                             result_list=None,
                             number_of_generations: int = -1,
                             run_records: Optional[list] = None,
                             budget: Optional[int] = None) -> Tuple[list[list[float]], float, float, int]:
    """
    Execute the PyGAD runs. `pygad_creator` builds a PyGAD instance; with a `budget` it must build it without
    the stagnation criterion and with a number of generations that does not limit the run (see experiment.py),
    and the run stops from the on_generation callback (see _install_budget_hooks).

    If `run_records` is given, a RunRecord (time, evaluations, evaluation trace) is appended for every run.
    """
    log_message_info(f"Start optimization with PyGAD, {optimization_name}:")
    app_settings = ExperimentGASettings()
    best_fitness_list = []
    fitness_per_generation = []
    generations_completed = []
    min_cost_per_generations_per_run = []
    final_min_cost = math.nan

    def run_one(i: int) -> dict:
        """One run. It may be executed by a worker process, so it returns plain data and logs nothing."""
        # Create genetic algorithm optimizer
        seed_run(app_settings.seed, i)  # the initial population is random
        ga_instance = pygad_creator()
        fitness_values = []
        if budget is not None:
            calls, eval_trace = _install_budget_hooks(ga_instance, budget, optimization_name)
        else:
            calls, eval_trace = None, None
            fitness_values.append(find_fitness_for_first_generation(ga_instance.fitness_func, ga_instance.initial_population))
            def callback_generation(ga_inst):
                fitness_values.append(ga_instance.best_solution()[1])
                if 0 < number_of_generations - 1 <= ga_instance.generations_completed:
                    return "stop"
                return None

            ga_instance.on_generation = callback_generation
        # Run the genetic algorithm
        start_time = time.perf_counter()
        ga_instance.run()
        elapsed = time.perf_counter() - start_time

        if budget is not None:
            if not eval_trace:
                eval_trace.append(calls[0])
            if calls[0] > budget:
                raise RuntimeError(f"PyGAD - {optimization_name}, i = {i}: {calls[0]} evaluations exceed the budget {budget}")
            # best_solutions_fitness: the best fitness of the initial population, then of every generation. A run stopped
            # from on_generation has the last value twice: PyGAD appends it again after the loop.
            best_fitness = [float(v) for v in ga_instance.best_solutions_fitness]
            if len(best_fitness) == len(eval_trace) + 1 and best_fitness[-1] == best_fitness[-2]:
                best_fitness = best_fitness[:-1]
            if len(best_fitness) != len(eval_trace):
                raise RuntimeError(
                    f"PyGAD - {optimization_name}, i = {i}: {len(best_fitness)} best fitness values "
                    f"but {len(eval_trace)} evaluation counts")
            # best so far; the fitness is the negated cost
            fitness_values = [float(v) for v in np.maximum.accumulate(np.asarray(best_fitness, dtype=float))]
        return dict(elapsed=elapsed, generations_completed=int(ga_instance.generations_completed), fitness_values=fitness_values,
                    eval_trace=list(eval_trace) if budget is not None else None,
                    evaluations=int(calls[0]) if budget is not None else None,
                    best_solutions_fitness=[float(v) for v in ga_instance.best_solutions_fitness])

    workers = effective_workers(app_settings.workers, app_settings.num_runs)
    with closing(run_in_parallel(run_one, app_settings.num_runs, app_settings.workers, f"PyGAD - {optimization_name}",
                                 seeded=app_settings.seed is not None)) as runs:
        for i, run in enumerate(runs):
            fitness_values, eval_trace = run["fitness_values"], run["eval_trace"]
            best_solutions_fitness = run["best_solutions_fitness"]
            generations_completed_in_run = run["generations_completed"]
            if run_records is not None:
                if budget is not None:
                    run_records.append(RunRecord(time_seconds=run["elapsed"], evaluations=run["evaluations"],
                                                 generations=generations_completed_in_run + 1, eval_trace=eval_trace, workers=workers))
                else:
                    run_records.append(RunRecord(time_seconds=run["elapsed"], generations=generations_completed_in_run + 1, workers=workers))

            # Get the best solution
            best_fitness_list.append(fitness_values[-1])
            generations_completed.append(generations_completed_in_run + 1)
            num_of_generations = number_of_generations_for_performance_check(generations_completed_in_run + 1, app_settings.percentage_of_generations_for_performance)


            if budget is not None:
                # the metrics use the first 25% of the budget, not of the generations
                fitness_per_generation.append(cost_at_evaluations([-fv for fv in fitness_values], eval_trace, EARLY_WINDOW_SHARE * budget))
            else:
                if len(best_solutions_fitness) == 0:
                    logger.warning(f"No minimum cost per generation! PyGAD - {optimization_name}, i = {i}")
                    continue
                if num_of_generations > len(best_solutions_fitness):
                    num_of_generations_old = num_of_generations
                    num_of_generations = len(best_solutions_fitness)
                    logger.warning(
                        f"num_of_generations ({num_of_generations_old}) was > len(results.min_cost_per_generation) ({len(best_solutions_fitness)})! - {optimization_name}, i = {i}")
                fitness_per_generation.append(-best_solutions_fitness[num_of_generations - 1])
            if (i != 0) and (i % app_settings.logging_step == 0):
                log_message_info(f"PyGAD - {optimization_name} - Optimization number {i}.")
                log_message_info(f"PyGAD - {optimization_name} - Average best fitness: {round(-np.mean(best_fitness_list), 10):.10f}")
                log_message_info(
                    f"PyGAD - {optimization_name} - Average generations completed: {round(np.mean(generations_completed), 10):.10f}")
            min_cost_per_generations_per_run.append([-fv for fv in fitness_values])
            final_min_cost = round(-np.mean(best_fitness_list), 10)
    pygad_avg_fitness = f"PyGAD - {optimization_name} - Final average best fitness: {final_min_cost:.10f}"
    final_average_generations_completed = round(np.mean(generations_completed), 10)
    pygad_avg_generation_number = f"PyGAD - {optimization_name} - Final average generations completed: {final_average_generations_completed:.10f}"
    mean_fitness_per_generation = round(np.mean(fitness_per_generation), 10)
    if budget is not None:
        pygad_avg_fitness_after_n_generations = f"PyGAD - {optimization_name} - Final average fitness after {EARLY_WINDOW_SHARE * 100:g}% of the budget: {mean_fitness_per_generation:.10f}"
    else:
        pygad_avg_fitness_after_n_generations = f"PyGAD - {optimization_name} - Final average fitness after {app_settings.percentage_of_generations_for_performance} generations: {mean_fitness_per_generation:.10f}"

    log_message_info(pygad_avg_fitness)
    log_message_info(pygad_avg_generation_number)
    result_list.append(f"***********PYGAD - {optimization_name.upper()}***********")
    result_list.append(pygad_avg_fitness)
    result_list.append(pygad_avg_generation_number)
    result_list.append(pygad_avg_fitness_after_n_generations)

    return min_cost_per_generations_per_run, final_min_cost, mean_fitness_per_generation, final_average_generations_completed
