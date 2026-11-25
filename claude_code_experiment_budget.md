# Task: evaluation-budget termination in gadapt_experiments

## Context
The experiments currently stop every strategy with a stagnation rule (`saturation_criteria` generations without improvement)
plus a generation cap (`number_of_generations`). Reviewers asked for a comparison under a **common budget of cost-function
evaluations, without an early-stop rule**, and for wall-clock times. GAdapt now supports this natively
(`exit_check="evaluations"`, `max_evaluations=B`, `results.number_of_evaluations`,
`results.number_of_evaluations_per_generation`); see the GAdapt repository for details.

Do not commit, push, or change the default behaviour: with the new options unset, the experiments must behave exactly as now.

## 1. Settings (`research_experiments/settings/experiment_ga_settings.py` and `runners/experiment_runner.py`)
Add, with property + setter + validation, `backup_settings`/`restore_settings` entries, `__repr__`, and a CLI argument for each:
- `budget_mode: str = "generations"` with allowed values:
  - `"generations"` - current behaviour (stagnation rule + generation cap). Default.
  - `"evaluations_per_variable"` - budget B = `evaluations_per_variable` x number of variables.
  - `"fixed_evaluations"` - budget B = `max_evaluations`, the same for every dimensionality.
- `evaluations_per_variable: int = 10000`
- `max_evaluations: int = 20000`
- `seed: int | None = None` - if set, run `i` of every strategy uses seed `seed + i` (call `random.seed` and `numpy.random.seed`
  before GAdapt/PyGAD runs; pass `seed`/`rng` to SciPy DE and CMA-ES). Unset = current unseeded behaviour.

Add a helper `get_evaluation_budget(number_of_variables) -> int | None` on the settings (None in `"generations"` mode) and use it
everywhere below; do not recompute the budget in the runners.

In budget modes there is **no stagnation rule and no generation cap** for any strategy; the run ends only when the budget is used up.

## 2. Strategy runners
In budget modes every runner must (a) stop on the evaluation count, (b) never exceed the budget, (c) count **only evaluations made
by the algorithm** (bookkeeping calls, e.g. re-evaluating a best solution for logging, must not call the cost function), and
(d) return, per run, the number of evaluations used, the wall-clock time (`time.perf_counter()` around the optimisation only),
and the best-so-far cost trace together with the cumulative evaluation count at each trace point.

- **GAdapt** (`gadapt_experiment.py`, GA construction in `experiment.py`): use `exit_check="evaluations"`, `max_evaluations=B`,
  remove `max_attempt_no`/`number_of_generations` limits in budget mode, and set a large `timeout` (e.g. 10**7 s;
  the GAdapt default of 600 s would silently cut long 30/50-variable runs). Read the evaluation counts from
  `results.number_of_evaluations` and `results.number_of_evaluations_per_generation`.
  Bump `gadapt` in `requirements.txt` to the release that contains `max_evaluations`.
- **SciPy DE** (`scipy_de_experiment.py`): `tol=0`, `atol=0`, `polish=False`, no `NoImprovementStopper`.
  The current stopper calls the cost function once per generation; in budget mode use the `intermediate_result`
  callback (`callback(intermediate_result)` with `intermediate_result.fun`) instead, so no extra evaluations are made.
  With population P = `popsize_multiplier x n`, set `maxiter = B // P - 1`, so the evaluations are `(maxiter + 1) x P <= B`;
  verify the actual count with a counting wrapper (`result.nfev` must equal the wrapper's count).
- **CMA-ES** (`cmaes_experiment.py`):
  - Evaluate inside `ask()` loops and stop as soon as the counter reaches B (a partially evaluated last generation is simply not
    passed to `tell`), so the budget is exact.
  - Do not stop on `optimizer.should_stop()` in budget mode. Instead **restart** (IPOP: double the population size, new random mean)
    and continue until the budget is used up, keeping the best-so-far cost across restarts. Log the number of restarts.
  - **Initial mean:** it is currently the centre of the bounds, which is the global optimum of Sphere, Rastrigin, Ackley and Griewank.
    Use a uniformly random mean within the bounds for every run and every restart (seeded when `seed` is set), in all modes.
    Keep the old centre start only behind a setting `cmaes_center_start: bool = False` if you think it is needed.
- **PyGAD** (`pygad_experiment.py`, instance construction in `experiment.py`):
  - Wrap `fitness_func` in a counter. `find_fitness_for_first_generation` re-evaluates the initial population and
    `ga_instance.best_solution()` in the callback may re-evaluate the population; neither may call the cost function in budget mode.
    Use `ga_instance.last_generation_fitness` / `ga_instance.best_solutions_fitness` instead.
  - First measure how many fitness calls PyGAD makes per generation with the current configuration (expected
    `sol_per_pop - keep_elitism` = 32 if elite fitness values are reused). Then stop with `num_generations` derived from B so the
    budget is not exceeded, and verify the count with the wrapper. If PyGAD's count per generation is not constant, stop from
    `on_generation` when the next generation would exceed B, and report the actual count.

## 3. Outputs
- The experiment name and all output file names must say which budget was used, so budget runs never overwrite
  stagnation runs: e.g. `"(20 variables, budget = 200000 evaluations)"` instead of `"saturation = 20"` in budget modes.
- CSV summaries: add `Budget mode`, `Evaluation budget`, `Average number of evaluations`, and `Average time (s)` per strategy.
- Run-level export (`utils/export_run_level_data.py`): add `evaluations` and `time_seconds` columns per run.
- Convergence data and plots in budget modes: put **evaluations** on the x-axis. Aggregate the runs on a common grid of
  evaluation checkpoints (e.g. 200 evenly spaced points from the first generation to B), using the best-so-far cost at or before
  each checkpoint (step function, no interpolation). Keep the generation axis in `"generations"` mode.
- **Show the budget in every plot** (`utils/plot_fitness_per_generation.py`, `utils/plot_from_csv.py`, and any combined
  multi-dimensionality figure):
  - Panel title: function, number of variables and the budget, e.g. `"Rastrigin, 20 variables, budget = 200,000 evaluations"`;
    in `"evaluations_per_variable"` mode also the rule, e.g. `"(10,000 x D)"`.
  - x-axis label `"Function evaluations"`, x-axis limits `[0, B]`, and a vertical line at B labelled `"budget"`.
  - The vertical dashed lines that now mark each strategy's average stopping generation are meaningless when every run uses the
    whole budget; replace them in budget modes with the budget line above (draw a strategy's own line only if its average
    number of evaluations is below B, e.g. SciPy DE or PyGAD stopping at a generation boundary).
  - The grey early-convergence window becomes the first 25% of the budget.
  - The figure file name must contain the budget (see the naming rule above), so budget plots never overwrite stagnation plots.
  - In `"generations"` mode the plots stay exactly as they are now.
- Metrics that use a "first 25% of generations" window (REC, fitness after N generations) must use the first 25% of the
  **budget** in budget modes.

## 4. Verification (no test suite; run from a scratch directory)
1. **Unchanged default:** run one use case (e.g. `--usecase 6 --variable_numbers 2 --num_runs 5 --seed 1`) before and after
   the change in `"generations"` mode with a fixed seed; the per-run results must match.
2. **Exact budgets:** for `--budget_mode fixed_evaluations --max_evaluations 2000` and
   `--budget_mode evaluations_per_variable --evaluations_per_variable 100 --variable_numbers 2 7 20`, run each strategy for
   3 runs with an external counting wrapper around the cost function and print, per strategy and run, the budget, the wrapper's
   count and the reported count. GAdapt and CMA-ES must equal the budget exactly; SciPy DE and PyGAD must be <= the budget and
   within one generation of it. Report these numbers.
3. Check that budget-mode output files have the new names and columns, and open the generated plots: evaluations on the
   x-axis from 0 to B, the budget in the title, the budget line, the early-convergence window at 25% of B. Check one
   `"generations"`-mode plot to confirm it is unchanged.
4. Run one 50-variable use case with a small budget to make sure nothing assumes at most 20 variables.

Report the verification output. Do not commit or push.
