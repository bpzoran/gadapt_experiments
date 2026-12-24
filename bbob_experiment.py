"""
GAdapt, CMA-ES and SciPy Differential Evolution (DE) on the BBOB (COCO) functions with 20 variables, separable or non-separable
(--group), each with its separable_functions_20d or non_separable_functions_20d configuration of this project.

    pip install -r requirements.txt
    python bbob_experiment.py                       # f1-f5, 20 variables, instances 1-15, 2,000 evaluations per variable
    python bbob_experiment.py --group non_separable # f6-f24
    python bbob_experiment.py --algorithms GAdapt --instances 1-3 --evaluations_per_variable 200     # a quick check

The separable functions of BBOB are f1 Sphere, f2 Ellipsoidal, f3 Rastrigin, f4 Bueche-Rastrigin and f5 Linear Slope; f6-f24 are the
non-separable ones. The search domain is [-5, 5] in every variable. Every algorithm makes one run per problem (function and instance) and gets the same budget of evaluations.
GAdapt and DE run without restarts; CMA-ES restarts with a doubled population (IPOP) when it converges, as in the other experiments of
this project (its configuration was tuned that way).

Every run is logged by the COCO observer "bbob", so the results can be post-processed with cocopp (pip install cocopp):
    python -m cocopp <output>/exdata/GAdapt <output>/exdata/CMA-ES <output>/exdata/DE
runs.csv, summary.csv and comparison.csv (GAdapt against the others) are written to the same output folder.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import multiprocessing
import os
import random
import time

import cocoex
import numpy as np
from gadapt.ga import GA
from scipy.optimize import differential_evolution
from scipy.stats import wilcoxon

from research_experiments.runners.cmaes_experiment import _run_cmaes_with_budget
from research_experiments.settings.cmaes_configs import load_cmaes_config
from research_experiments.settings.gadapt_configs import load_gadapt_config
from research_experiments.settings.scipy_de_configs import load_scipy_de_config

# --group: the BBOB functions, and the name of the configuration of every algorithm
GROUPS = {"separable": (tuple(range(1, 6)), "separable_functions_20d"),
          "non_separable": (tuple(range(6, 25)), "non_separable_functions_20d")}
DIMENSION = 20
# the targets (gap to the optimum) of the summary; 1e-8 is the final target of BBOB
TARGETS = (1e1, 1e-1, 1e-3, 1e-5, 1e-8)
ALGORITHMS = ("GAdapt", "CMA-ES", "DE")


def parse_instances(text: str) -> list[int]:
    """"1-15" or "1,3,5"."""
    instances = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        instances.extend(range(int(first), int(last or first) + 1))
    return instances


class Recorder:
    """The cost function of one problem: counts the evaluations and records when every target was first reached."""

    def __init__(self, problem):
        self.problem = problem
        # the optimal value of the problem; cocoex has no public accessor. Used only to report gaps, no algorithm sees it
        self.optimum = problem._best_value
        self.evaluations = 0
        self.best = float("inf")
        self.reached = {}  # target -> the number of evaluations that first reached it

    def __call__(self, x) -> float:
        value = float(self.problem(np.asarray(x, dtype=float)))
        self.evaluations += 1
        if value < self.best:
            self.best = value
            for target in TARGETS:
                if target not in self.reached and value - self.optimum <= target:
                    self.reached[target] = self.evaluations
        return value


def run_gadapt(cost: Recorder, lows, highs, parameters: dict, budget: int, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # GA.execute() deep-copies the GA; a function is copied by reference, the recorder with its COCO problem cannot be copied
    ga = GA(cost_function=lambda x: cost(x), exit_check="evaluations", max_evaluations=budget, timeout=10 ** 7, **parameters)
    for low, high in zip(lows, highs):
        ga.add(float(low), float(high))
    results = ga.execute()
    if not results.success:
        raise RuntimeError(f"GAdapt failed on {cost.problem.id}: {results.messages}")


def run_cmaes(cost: Recorder, lows, highs, parameters: dict, budget: int, seed: int) -> None:
    sigma = parameters["sigma_fraction"] * float(np.mean(highs - lows))
    _run_cmaes_with_budget(cost, lows, highs, np.stack([lows, highs], axis=1), sigma, parameters["population_size"], budget,
                           np.random.default_rng(seed), seeded=True)


def run_de(cost: Recorder, lows, highs, parameters: dict, budget: int, seed: int) -> None:
    population = max(5, parameters["popsize"] * len(lows))
    # tol = 0 and atol < 0: SciPy never stops early, so the run ends at maxiter, as in scipy_de_experiment.py
    differential_evolution(cost, list(zip(lows, highs)), strategy=parameters["strategy"], popsize=parameters["popsize"],
                           mutation=(parameters["mutation_low"], parameters["mutation_high"]),
                           recombination=parameters["recombination"], maxiter=budget // population - 1, tol=0, atol=-1.0,
                           polish=False, rng=seed)


RUNNERS = {"GAdapt": run_gadapt, "CMA-ES": run_cmaes, "DE": run_de}


def load_parameters(algorithm: str, arguments) -> dict:
    if algorithm == "GAdapt":
        return load_gadapt_config(arguments.gadapt_config)
    loader, name = {"CMA-ES": (load_cmaes_config, arguments.cmaes_config),
                    "DE": (load_scipy_de_config, arguments.scipy_de_config)}[algorithm]
    parameters = loader(name)
    if parameters is None:
        raise ValueError(f"{algorithm} needs a configuration, not '{name}'")
    return parameters


def run_function(task: tuple) -> list[dict]:
    """All instances of one function by one algorithm, with its own COCO observer (one process writes one result folder)."""
    algorithm, function, arguments, output = task
    parameters = load_parameters(algorithm, arguments)
    budget = arguments.evaluations_per_variable * DIMENSION
    instances = parse_instances(arguments.instances)
    suite = cocoex.Suite("bbob", "instances: " + ",".join(map(str, instances)),
                         f"dimensions: {DIMENSION} function_indices: {function}")
    # the observer writes to ./exdata/
    os.chdir(output)
    observer = cocoex.Observer("bbob", f"result_folder: {algorithm}/f{function} algorithm_name: {algorithm}")
    runs = []
    for problem in suite:
        problem.observe_with(observer)
        seed = arguments.seed + 1000 * function + problem.id_instance
        cost = Recorder(problem)
        start = time.perf_counter()
        RUNNERS[algorithm](cost, problem.lower_bounds, problem.upper_bounds, parameters, budget, seed)
        seconds = time.perf_counter() - start
        run = dict(algorithm=algorithm, function=problem.id_function, instance=problem.id_instance,
                   dimension=problem.dimension, seed=seed, evaluations=cost.evaluations,
                   gap=max(cost.best - cost.optimum, 0.0), seconds=seconds, reached=cost.reached)
        if run["evaluations"] > budget:
            raise RuntimeError(f"{algorithm} on {problem.id}: {run['evaluations']} evaluations exceed the budget {budget}")
        print(f"{algorithm} f{function} instance {run['instance']}: gap {run['gap']:.2e}, "
              f"{run['evaluations']} evaluations, {seconds:.1f} s", flush=True)
        runs.append(run)
    return runs


def summarize(runs: list[dict]) -> list[dict]:
    """Per function and algorithm: the gaps, and for every target the successful runs and the expected running time (ERT)."""
    rows = []
    for function in sorted({r["function"] for r in runs}):
        for algorithm in ALGORITHMS:
            selected = [r for r in runs if r["function"] == function and r["algorithm"] == algorithm]
            if not selected:
                continue
            gaps = [r["gap"] for r in selected]
            row = dict(function=f"f{function}", algorithm=algorithm, runs=len(selected),
                       median_gap=float(np.median(gaps)), best_gap=min(gaps), worst_gap=max(gaps))
            for target in TARGETS:
                successes = sum(target in r["reached"] for r in selected)
                spent = sum(r["reached"].get(target, r["evaluations"]) for r in selected)
                row[f"successes_{target:g}"] = successes
                row[f"ert_{target:g}"] = round(spent / successes) if successes else ""
            rows.append(row)
    return rows


def p_value(first: list[float], second: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank test of paired values; 1 when no pair differs."""
    return 1.0 if first == second else float(wilcoxon(first, second).pvalue)


def holm(p_values: list[float]) -> list[float]:
    """Holm's correction for several tests."""
    adjusted, previous = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def compare(runs: list[dict], budget: int) -> list[dict]:
    """
    GAdapt against every other algorithm, per function, paired by instance: the final gap (gaps below 1e-8 count as equal, they are
    all solved) and the evaluations needed to reach 1e-8 (a run that does not reach it counts as more than the budget).
    """
    by_key = {(r["algorithm"], r["function"], r["instance"]): r for r in runs}
    rows = []
    for function in sorted({r["function"] for r in runs}):
        instances = sorted({r["instance"] for r in runs if r["function"] == function})
        for other in ALGORITHMS[1:]:
            if ("GAdapt", function, instances[0]) not in by_key or (other, function, instances[0]) not in by_key:
                continue
            row = dict(function=f"f{function}", versus=other)
            for metric, value in (("gap", lambda r: max(r["gap"], min(TARGETS))),
                                  ("evaluations", lambda r: r["reached"].get(min(TARGETS), budget + 1))):
                ours = [value(by_key["GAdapt", function, i]) for i in instances]
                theirs = [value(by_key[other, function, i]) for i in instances]
                row[f"gadapt_better_{metric}"] = sum(a < b for a, b in zip(ours, theirs))
                row[f"gadapt_worse_{metric}"] = sum(a > b for a, b in zip(ours, theirs))
                row[f"p_{metric}"] = p_value(ours, theirs)
            rows.append(row)
    for metric in ("gap", "evaluations"):
        for row, adjusted in zip(rows, holm([r[f"p_{metric}"] for r in rows])):
            row[f"p_holm_{metric}"] = adjusted
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gadapt_config", help="configuration name or .py file (default: that of the group)")
    parser.add_argument("--cmaes_config", help="configuration name or .py file (default: that of the group)")
    parser.add_argument("--scipy_de_config", help="configuration name or .py file (default: that of the group)")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=ALGORITHMS)
    parser.add_argument("--instances", default="1-15", help='e.g. "1-15" (default) or "1,2,3"')
    parser.add_argument("--group", default="separable", choices=list(GROUPS))
    parser.add_argument("--functions", type=int, nargs="+", choices=range(1, 25), help="default: those of the group")
    parser.add_argument("--evaluations_per_variable", type=int, default=2000, help="the budget is this x 20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0, help="processes, 0 = one per CPU")
    parser.add_argument("--base_output_dir", default="results")
    arguments = parser.parse_args()
    functions, config = GROUPS[arguments.group]
    arguments.functions = arguments.functions or list(functions)
    for name in ("gadapt_config", "cmaes_config", "scipy_de_config"):
        setattr(arguments, name, getattr(arguments, name) or config)

    for algorithm in arguments.algorithms:
        load_parameters(algorithm, arguments)  # fail early on a wrong name
    timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    output = os.path.abspath(os.path.join(arguments.base_output_dir, f"bbob_{DIMENSION}d_{arguments.group}_{timestamp}"))
    os.makedirs(output)
    # the settings of the run, so that runs with different configurations can be told apart
    with open(os.path.join(output, "settings.json"), "w") as file:
        json.dump(vars(arguments), file, indent=2)

    tasks = [(algorithm, function, arguments, output) for function in arguments.functions for algorithm in arguments.algorithms]
    workers = arguments.workers or min(len(tasks), os.cpu_count() or 1)
    with multiprocessing.Pool(workers) as pool:
        runs = [run for of_task in pool.map(run_function, tasks, chunksize=1) for run in of_task]

    write_csv(os.path.join(output, "runs.csv"),
              [{**{k: v for k, v in r.items() if k != "reached"},
                **{f"evaluations_to_{t:g}": r["reached"].get(t, "") for t in TARGETS}} for r in runs])
    summary = summarize(runs)
    write_csv(os.path.join(output, "summary.csv"), summary)
    budget = arguments.evaluations_per_variable * DIMENSION
    comparison = compare(runs, budget)
    if comparison:
        write_csv(os.path.join(output, "comparison.csv"), comparison)

    print(f"\nBBOB {arguments.group}, {DIMENSION} variables, budget {budget:,} evaluations")
    print(f"{'function':<10}{'algorithm':<10}{'median gap':>12}{'worst gap':>12}{'solved 1e-8':>13}{'ERT 1e-8':>10}")
    for row in summary:
        print(f"{row['function']:<10}{row['algorithm']:<10}{row['median_gap']:>12.2e}{row['worst_gap']:>12.2e}"
              f"{str(row['successes_1e-08']) + '/' + str(row['runs']):>13}{str(row['ert_1e-08']):>10}")
    if comparison:
        print("\nGAdapt against the others: instances better/worse, Holm-corrected Wilcoxon p")
        for row in comparison:
            print(f"{row['function']} vs {row['versus']:<8} final gap {row['gadapt_better_gap']:>2}/{row['gadapt_worse_gap']:<2} "
                  f"p={row['p_holm_gap']:.3g}   evaluations to 1e-8 {row['gadapt_better_evaluations']:>2}/"
                  f"{row['gadapt_worse_evaluations']:<2} p={row['p_holm_evaluations']:.3g}")
    print(f"\nResults: {output}")


if __name__ == "__main__":
    main()
