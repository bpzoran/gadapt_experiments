# Genetic Algorithm Optimization Experiments

This repository contains the experiments that evaluate **diversity-guided mutation**, implemented in the [GAdapt](https://github.com/bpzoran/gadapt) library, against other optimizers. Each use case (a benchmark function) is optimized by five configurations: GAdapt's diversity-guided mutation, PyGAD with random mutation, PyGAD with adaptive mutation, SciPy's Differential Evolution, and CMA-ES (the `cmaes` library). Every configuration is run many times independently, under the same stopping rule, for functions of several dimensionalities. The aim is not to compare the software efficiency of the libraries, but to compare diversity-based self-adaptive mutation with traditional genetic algorithm configurations and with a robust continuous optimizer, in terms of accuracy, convergence speed and reliability across independent runs.

The experiment is fully parametrized from the command line (or by editing the variables in the `run` / `run.ps1` launcher scripts), so the values of the parameters, such as the population size, the stopping rule, the number of runs or the mutation shares, are chosen by the researcher.

## Quick Start

### macOS / Linux

```bash
# 1. Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the experiment (quick demo — 10 runs)
source run

# 3. Run with paper-replication settings (1000 runs, ~4 hours)
source run --num_runs 1000

# 4. Run specific use cases only
source run --usecase 4 5
```

### Windows (PowerShell)

```powershell
# 1. Install dependencies
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the experiment (quick demo — 10 runs)
.\run.ps1

# 3. Run with paper-replication settings (1000 runs, ~4 hours)
.\run.ps1 --num_runs 1000

# 4. Run specific use cases only
.\run.ps1 --usecase 4 5
```

If PowerShell blocks the script with an execution-policy error, run it without
changing any machine settings:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

## Experiment Design

### Compared Strategies

The configurations share the same core setup: the population size, the share of kept candidate solutions, the variable bounds, the crossover type and the termination limits are aligned across the libraries, even though their configuration syntax differs. Most of these are command-line parameters, see [Command-Line Arguments](#command-line-arguments). That includes the strategy-specific details: the PyGAD parent selection and mutation probabilities, and the Differential Evolution strategy. Their code is in `research_experiments/runners/experiment.py`. Two custom operators are provided for PyGAD (`research_experiments/plugins/pygad/`): the blend crossover, because PyGAD does not include one, and the roulette wheel selection, which works like the one in GAdapt. PyGAD's built-in roulette wheel (`rws`) takes probabilities proportional to the fitness values, and PyGAD maximizes the negated cost, so for the cost functions of this experiment it would favor the worst solutions instead of the best ones. The custom selection uses the ranks of the solutions, like GAdapt does, so it does not depend on the sign or the scale of the cost.

| | GAdapt (diversity mutation) | PyGAD (random mutation) | PyGAD (adaptive mutation) | SciPy (Differential Evolution) | CMA-ES |
|---|---|---|---|---|---|
| **Mutation** | Diversity-guided | Random | Adaptive | Differential evolution mutation with a dithered scale factor | Sampling from an adapted multivariate normal distribution (no mutation operator) |
| **Mutation rate** | Dynamic, regulated by the population diversity in every generation | Fixed probability | Probability adapted to the quality of the candidate solutions | Dynamic (dithering) | Adapted step size and covariance matrix |
| **Parent selection** | Roulette wheel | Roulette wheel | Roulette wheel | Differential evolution strategy | The best half of the sampled candidate solutions update the distribution |
| **Crossover** | Blend | Blend | Blend | Differential evolution recombination | None (recombination of the weighted best samples into the new mean) |
| **Replacement** | A kept share of the population, the rest is replaced by offspring | same | same | One-to-one greedy replacement | A new population is sampled from the updated distribution in every generation |
| **Stopping** | Stagnation-based, the same rule for all five | same | same | same | same |

**CMA-ES** uses `cmaes.CMA` with the bounds of the variables. The initial mean is the center of the range, and the initial standard deviation is `--cmaes_sigma_fraction` (default 0.3) of the range. The population size is the one of the other strategies, `--population_size`, and the stopping rule is the common one (it also stops if CMA-ES itself reports numerical convergence). There are no restarts.

**Diversity-guided mutation in GAdapt** regulates mutation in five stages: the number and the selection of candidate solutions to mutate, the number and the selection of decision variables to mutate, and the alteration of the decision variable values. It is driven by three diversity measures (cost diversity, parent diversity and variable columnar diversity), which are described in the GAdapt documentation. At the choice points GAdapt picks one of the configured methods at random, and a share of plain random choices is retained on purpose, so the search can still escape local optima when the population has converged. Optionally (`--normal_distribution_mutation_min_std_dev_decay_generations`, off by default), the lower bound of the size of the value changes shrinks while the best cost stagnates, which makes the mutation finer exactly when the progress stalls.

### Benchmark Functions

The functions are standard test functions from the optimization literature. They cover separable and non-separable problems, unimodal and multimodal landscapes, and different dimensionalities. The definitions are in `research_experiments/functions/`, and the search ranges in the use case modules.

| # | Function | Motivation |
|---|----------|------------|
| 4 | Sphere | The simplest convex, unimodal, separable function. Checks baseline convergence and the correctness of the implementation |
| 5 | Rosenbrock | Non-convex, with a narrow curved valley. Unimodal, but the valley slows convergence, so it tests fine-tuning near the optimum |
| 6 | Rastrigin | Highly multimodal, with many regularly distributed local minima. Tests avoiding premature convergence and maintaining diversity |
| 7 | Ackley | A nearly flat outer region and a central basin with many local minima. Evaluates global exploration |
| 8 | Griewank | Many widespread local minima with a regular structure. Challenges the balance between exploration and exploitation over a wide search space |
| 11 | Styblinski-Tang | Strongly multimodal, with many local minima and negative optima. Tests maintaining exploration in higher dimensions |
| 13 | Schwefel 1.2 | Unimodal and strongly non-separable: every variable interacts with all the variables before it, and the problem is ill-conditioned. Tests following correlated variables, without multimodality |
| 14 | Expanded Schaffer F6 | Multimodal and non-separable: neighbouring variables are coupled in a rugged landscape of ring-shaped local minima. Tests global search when the problem cannot be split into one-variable problems |
| 15 | High-Conditioned Elliptic | Unimodal and separable, but ill-conditioned (the scale of the axes grows from 1 to 10^6). The separable counterpart of Schwefel 1.2: it separates badly scaled axes from interacting variables |
| 16 | Levy | Multimodal and separable, with irregular local minima; its optimum (all variables 1) is not at the centre of the search box |
| 9 | Beale | Continuous, unimodal, with steep peripheral peaks and a broad flat basin around the global minimum (two variables) |
| 10 | Himmelblau | Multimodal with four global minima. Tests whether an algorithm consistently converges to any of them (two variables) |
| 12 | Booth | A simple convex function with a single global minimum. A baseline to verify correct convergence in low dimensions (two variables) |

These thirteen functions are the use cases 4–16. The six scalable ones (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang) and the four added later (the non-separable Schwefel 1.2 and Expanded Schaffer F6, and the separable High-Conditioned Elliptic and Levy) can have any number of variables, set with `--variable_numbers`, which tests how the strategies scale with the dimensionality. Use cases 1–3 are three additional trigonometric functions, which are not part of the experiment and are disabled by default (`ENABLED = False` in their modules).

Standardized suites such as CEC and BBOB are not used. Their protocols do not match the question asked here: reliability, i.e. whether an optimizer occasionally fails badly, and not only how well it performs on a typical run. Such failures can be rare, so each configuration should be run many times, and the budget is governed by a stagnation-based stopping rule and not by a fixed number of function evaluations. The classical functions are used because their landscapes are well understood, which makes it possible to trace the behavior of a strategy to specific landscape features. They are unrotated, and several of them have the optimum at the origin.

### Experiment Protocol

- **Independent runs.** Every use case, for every number of variables, is executed in `--num_runs` independent runs of each configuration, to account for the stochastic nature of the algorithms.
- **Stopping rule.** A run stops when the best cost has not improved for `--saturation_criteria` generations, or when `--number_of_generations` generations are reached. The same rule applies to all five configurations. It reflects operational use, where the optimizer runs repeatedly, the number of generations cannot be fixed in advance, and each run must decide by itself when to stop. The comparison is specific to the chosen stagnation window, which is why it is a parameter (`--saturation_criterias` accepts several values) and can be varied. Budgets are expressed in generations and not in function evaluations, and the configurations do not necessarily evaluate the same number of candidate solutions per generation.
- **Same conditions.** The same population size, bounds and termination limits are used for all configurations, so that the effect of the mutation strategy is isolated.

### Metrics

For each use case, the following are recorded and aggregated over the runs (the column names are those in `final_results_*.csv`):

| Metric | Definition | Better |
|--------|------------|--------|
| **Average fitness** (`avg_min_fitness`) | Mean of the final minimum fitness over the runs | Lower |
| **Average generations** (`avg_generations`) | Mean number of generations until the stopping rule is met | Lower |
| **Relative Early Convergence, REC** (`relative_early_convergence`) | The share of the total improvement achieved in the early phase of the search. The early phase is not fixed: it is a fraction (`--percentage_of_generations_for_performance`) of the generations of the fastest-converging configuration | Lower |
| **Area Under the Convergence Curve, AUCC** (`area_under_convergence_curve`) | The integral of the best-so-far fitness over the generations: low-cost regions reached early and kept for longer give a smaller area | Lower |
| **Standard deviation, SD** (`sd_min_fitness`) | Standard deviation of the final minimum fitness across the runs: the stability of the optimization | Lower |

The diversity mutation is also compared with each baseline through relative measures (`output/rel_improvements_*.csv`):

- **AFI %** (Adjusted Fitness Improvement): the improvement in average fitness, scaled by the fitness range between the first generation and the baseline's final result. It is not a plain percentage difference, which becomes unstable when both values are small. It is 0 (shown as "equal" in the plots) when the two average minima differ by at most `1e-12 × max(1, |baseline|, |diversity|)`, that is, only by floating-point rounding.
- **Generations Δ%**, **REC Δ%** and **AUCC Δ%**: the relative reduction of the average number of generations, of REC and of AUCC. Positive values mean faster or more efficient convergence than the baseline.
- **SD SPC %** (Standard Deviation Symmetric Percent Change): the relative reduction of the variability of the final fitness. A symmetric formulation avoids instability when a denominator is close to zero. Positive values mean more stable optimization than the baseline.

### Statistical Testing

Per-run minimum fitness values of the diversity mutation are compared with each baseline using a paired Wilcoxon signed-rank test (runs matched by index), separately for every function and number of variables. A non-parametric paired test is used because per-run minima are not normally distributed. An omnibus Friedman test over the whole suite (functions as blocks, strategies as treatments) then checks whether the strategies differ at all, followed by a Holm-corrected pairwise post-hoc. All p-values are Holm-Bonferroni adjusted for multiple comparisons, and the effect size is the matched-pairs rank-biserial correlation. Where the means and the ranks answer different questions, both are reported: the mean-based measures (AFI and the other Δ-metrics) reflect reliability, including rare failures, while the rank-based test reflects accuracy on a typical run. See [Statistical Significance](#statistical-significance) for the generated outputs.

## Project Structure

```
GeneticAlgorithmExperiments/
├── run                              # Master bash script (macOS/Linux entry point)
├── run.ps1                          # Master PowerShell script (Windows entry point)
├── research_experiment.py           # Python entry point (called by both scripts)
├── requirements.txt
├── README.md
├── research_experiments/            # Core experiment package
│   ├── __init__.py
│   ├── use_case_01_separated_trig_arithmetic_function.py
│   ├── use_case_02_highly_coupled_trigonometric_function.py
│   ├── use_case_03_moderately_coupled_trigonometric_function.py
│   ├── use_case_04_sphere_function.py
│   ├── use_case_05_rosenbrock_function.py
│   ├── use_case_06_rastrigin_function.py
│   ├── use_case_07_ackley_function.py
│   ├── use_case_08_griewank_function.py
│   ├── use_case_09_beale_function.py
│   ├── use_case_10_himmelblau_function.py
│   ├── use_case_11_styblinski_tang_function.py
│   ├── use_case_12_booth_function.py
│   ├── use_case_13_schwefel_1_2_function.py
│   ├── use_case_14_expanded_schaffer_f6_function.py
│   ├── use_case_15_high_conditioned_elliptic_function.py
│   ├── use_case_16_levy_function.py
│   ├── functions/                   # Benchmark objective functions
│   ├── plugins/                     # PyGAD plugins (blend crossover, roulette wheel selection)
│   ├── runners/                     # Experiment runners & CLI argument parsing
│   │   ├── experiment.py
│   │   ├── experiment_runner.py
│   │   ├── gadapt_experiment.py
│   │   ├── pygad_experiment.py
│   │   ├── scipy_de_experiment.py
│   │   └── cmaes_experiment.py
│   ├── settings/                    # Singleton experiment settings
│   │   ├── experiment_ga_settings.py
│   │   ├── gadapt_configs/          # --gadapt_config: parameters of GAdapt with diversity mutation
│   │   │   ├── all_functions.py
│   │   │   ├── separable_functions.py
│   │   │   ├── separable_functions_20d.py
│   │   │   ├── non_separable_functions.py
│   │   │   ├── non_separable_functions_20d.py
│   │   │   ├── rotated_functions.py
│   │   │   └── rotated_functions_20d.py
│   │   ├── cmaes_configs/           # --cmaes_config: population size and sigma of CMA-ES
│   │   │   ├── separable_functions.py
│   │   │   ├── separable_functions_20d.py
│   │   │   ├── non_separable_functions_20d.py
│   │   │   └── rotated_functions_20d.py
│   │   ├── scipy_de_configs/        # --scipy_de_config: population, strategy, mutation and recombination of SciPy DE
│   │   │   ├── all_functions.py
│   │   │   ├── separable_functions.py
│   │   │   ├── separable_functions_20d.py
│   │   │   ├── non_separable_functions.py
│   │   │   ├── rotated_functions.py
│   │   │   └── rotated_functions_20d.py
│   │   ├── pygad_config_loader.py   # loading and checking of the PyGAD configurations
│   │   ├── pygad_random_configs/    # --pygad_random_config: population, elite, selection, crossover and mutation probability of PyGAD (random mutation)
│   │   │   ├── separable_functions.py
│   │   │   ├── separable_functions_20d.py
│   │   │   ├── non_separable_functions.py
│   │   │   ├── non_separable_functions_20d.py
│   │   │   ├── rotated_functions.py
│   │   │   └── rotated_functions_20d.py
│   │   └── pygad_adaptive_configs/  # --pygad_adaptive_config: the same for PyGAD with adaptive mutation
│   │       ├── separable_functions.py
│   │       ├── separable_functions_20d.py
│   │       ├── non_separable_functions.py
│   │       ├── non_separable_functions_20d.py
│   │       ├── rotated_functions.py
│   │       └── rotated_functions_20d.py
│   └── utils/                       # Logging, CSV, plotting utilities, the run description (run_description.py)
│       ├── exp_logging.py
│       ├── csv_writter.py
│       ├── parallel.py              # --workers: parallel execution of the runs
│       ├── blas_threads.py
│       ├── analyze_ga_results_from_csv.py
│       ├── data_aggregation.py
│       ├── plot_fitness_per_generation.py
│       ├── plot_from_csv.py
│       ├── experiment_utils.py
│       ├── export_run_level_data.py
│       └── significance.py
└── results/                         # Default output directory (logs, csv, plots)
```

## Running the Experiments

### Using the launcher script (Recommended)

The launcher script is the primary entry point. It sets default configuration values
and forwards all arguments to `research_experiment.py`. Use `run` on macOS/Linux
and `run.ps1` on Windows — both scripts carry identical defaults and accept
exactly the same arguments.

```bash
# macOS / Linux
source run
```

```powershell
# Windows
.\run.ps1
```

#### Default Configuration (in `run` / `run.ps1`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_RUNS` | `10` | Number of runs (set to `1000` for paper replication) |
| `POP_SIZE` | `64` | Population size |
| `BASE_OUTPUT_DIR` | `results` | Base output directory for logs, CSVs, and plots |
| `DIMENSIONS` | `(2 7 20)` | Dimensionalities to test |
| `SATURATION_CRITERIAS` | `(20)` | Saturation criteria values |
| `KEEP_ELITISM_PERCENTAGE` | `50` | Percentage of the best candidate solutions kept in the population (also the share used as mating parents) |
| `PERCENTAGE_OF_MUTATION_CANDIDATE_SOLUTIONS` | `60` | Percentage of mutation candidate solutions |
| `PERCENTAGE_OF_MUTATION_DECISION_VARIABLES` | `60` | Percentage of mutation decision variables |
| `PERCENTAGE_OF_GENERATIONS_FOR_PERFORMANCE` | `0.25` | Length of the early phase of the search used by the REC metric (a fraction of the generations) |
| `NUMBER_OF_GENERATIONS` | `600` | Number of generations |
| `SCIPY_DE_ENABLED` | `true` | Enable SciPy Differential Evolution |
| `CMAES_ENABLED` | `true` | Enable CMA-ES |
| `PYGAD_ADAPTIVE_MUTATION_ENABLED` | `true` | Enable PyGAD adaptive mutation |
| `PYGAD_RANDOM_MUTATION_ENABLED` | `true` | Enable PyGAD random mutation |
| `GADAPT_DIVERSITY_MUTATION_ENABLED` | `true` | Enable GAdapt diversity mutation |
| `GADAPT_RANDOM_MUTATION_ENABLED` | `false` | Enable GAdapt random mutation |
| `PYGAD_PARENT_SELECTION` | `"roulette_wheel"` | Parent selection of the PyGAD strategies |
| `PYGAD_RANDOM_MUTATION_PROBABILITY` | `0.1` | Mutation probability of PyGAD random mutation |
| `PYGAD_ADAPTIVE_MUTATION_PROBABILITIES` | `(0.6 0.1)` | Mutation probabilities of PyGAD adaptive mutation: for low-quality and for high-quality solutions |
| `NORMAL_DISTRIBUTION_MUTATION_MIN_STD_DEV_DECAY_GENERATIONS` | `""` | GAdapt: empty means off (`--normal_distribution_mutation_min_std_dev_decay_generations` is not passed). A number of generations, e.g. `2.5`, enables the decay |
| `SCIPY_DE_STRATEGY` | `"best1exp"` | Strategy of SciPy Differential Evolution |
| `CMAES_SIGMA_FRACTION` | `0.3` | CMA-ES: initial standard deviation, as a fraction of the range of the variables |

The defaults of the launcher scripts configure the experiment described in [Experiment Design](#experiment-design), with the number of runs set low for a quick demo. You can override any setting by editing the variables at the top of the script, or by
passing arguments on the command line. Command-line arguments are appended after the
script's own defaults, so they always take precedence:

```bash
# macOS / Linux
source run --num_runs 1000 --population_size 128
```

```powershell
# Windows
.\run.ps1 --num_runs 1000 --population_size 128
```

### Using Python Directly

```bash
python -u research_experiment.py --num_runs 100 --population_size 64
```

## Command-Line Arguments

All arguments below can be passed to `run`, to `run.ps1`, or directly to
`research_experiment.py`.

The defaults listed below are those of `research_experiment.py` (see `ExperimentGASettings`). The launcher scripts pass
their own values for some of them, see [Default Configuration](#default-configuration-in-run--runps1): `--num_runs`,
`--saturation_criterias` and `--base_output_dir`.

### Integers

| Argument | Default | Description |
|----------|---------|-------------|
| `--population_size` | `64` | Population size |
| `--num_runs` | `1000` | Number of experiment runs |
| `--logging_step` | `50` | Logging step interval |
| `--saturation_criteria` | `20` | Saturation criteria |
| `--number_of_generations` | `600` | Number of generations per run |

### Floats

| Argument | Default | Description |
|----------|---------|-------------|
| `--percentage_of_mutation_candidate_solutions` | `60` | Percentage of candidate solutions to mutate |
| `--percentage_of_mutation_decision_variables` | `60` | Percentage of decision variables to mutate |
| `--normal_distribution_mutation_min_std_dev_decay_generations` | None | GAdapt (both strategies): by default the lower bound of the standard deviation of the normal distribution mutation is constant. A number of generations enables the decay: the lower bound is divided by 10 for every such number of consecutive generations without an improvement of the minimal cost, so the mutation makes finer adjustments while the progress stalls |
| `--cmaes_sigma_fraction` | `0.3` | CMA-ES: the initial standard deviation, as a fraction of the range of the variables |
| `--pygad_random_mutation_probability` | `0.1` | Mutation probability of PyGAD random mutation (0-1) |
| `--keep_elitism_percentage` | `50.0` | Elitism percentage |
| `--pygad_adaptive_mutation_probabilities` | `0.6 0.1` | Mutation probabilities of PyGAD adaptive mutation (0-1), two values: for low-quality and for high-quality solutions |
| `--percentage_of_generations_for_performance` | `0.25` | Generations fraction for performance check |
| `--evaluations_per_variable` | `10000` | Budget per decision variable in the `evaluations_per_variable` mode |
| `--max_evaluations` | `20000` | Budget in the `fixed_evaluations` mode (the same for every number of variables) |
| `--seed` | not set | If set, run `i` of every strategy uses seed `seed + i` (`random`, `numpy.random`, SciPy DE `rng`, CMA-ES). Unset: unseeded runs |
| `--workers` | `1` | Number of worker processes that execute the runs of a strategy in parallel; `1` runs them one after another, `0` uses one process per CPU (see [Parallel runs](#parallel-runs)) |

> **Removed option.** `--mutation_ratio` no longer exists: the mutation probabilities of the PyGAD strategies are set directly with `--pygad_random_mutation_probability` and `--pygad_adaptive_mutation_probabilities`. Passing it prints a warning.
>
> **Renamed options.** Since GAdapt 0.5.0 uses the terms *candidate solution* and *decision variable* (formerly *chromosome* and *gene*),
> `--percentage_of_mutation_chromosomes` is now `--percentage_of_mutation_candidate_solutions` and
> `--percentage_of_mutation_genes` is now `--percentage_of_mutation_decision_variables`. The previous names are still accepted,
> so commands from earlier versions keep working. The PyGAD arguments (`num_genes`, `mutation_percent_genes`, ...) keep PyGAD's own terminology.

### Evaluation-budget modes

With `--budget_mode evaluations_per_variable` or `fixed_evaluations` all strategies get the same budget B of cost-function
evaluations, with **no stagnation rule and no generation cap**; a run ends only when the budget is used up. Only the
evaluations the algorithm itself makes are counted. Experiment and output file names say the budget
(`... (20 variables, budget = 200000 evaluations)`), so budget runs never overwrite stagnation runs.

| Strategy | How the budget is used |
|----------|------------------------|
| GAdapt | `exit_check="evaluations"`, `max_evaluations=B`, no `max_attempt_no` / `number_of_generations`, large `timeout` (needs gadapt >= 0.5.6); exactly B |
| CMA-ES | evaluations counted inside the `ask()` loop, exactly B; restarts (IPOP, population doubled, new random mean) whenever CMA-ES converges |
| SciPy DE | `maxiter = B // P - 1`, `tol=0`, `atol<0` (so SciPy's population-collapse test never stops a run), no extra evaluations in the callback; `(maxiter+1) x P <= B` |
| PyGAD | the fitness function is counted; the run stops when the next generation would exceed B, so it is less than one generation short of B (a generation costs `sol_per_pop - keep_elitism` evaluations with random mutation and twice that with adaptive mutation, which evaluates the offspring before mutating them) |

Outputs in these modes: `final_results_*.csv` has `Budget mode`, `Evaluation budget`, `Average number of evaluations` and
`Average time (s)` (the last two also in the `generations` mode, where the evaluations are empty); `runs_*.csv` has the cumulative
`evaluations` of every point of a run; `run_stats_*.csv` has evaluations, wall-clock time (optimisation only), generations and CMA-ES restarts per run;
`per_run_min_fitness.csv` has `evaluations` and `time_seconds`. Plots have function evaluations on the x-axis from 0 to B, the budget in the
title, and the early-convergence window of the REC / "fitness after n" metrics is the first 25% of the budget.
Runs are aggregated on 200 evaluation checkpoints (best cost at or before each one). `saturation_generations` is 0 in these modes.
The CMA-ES start is a uniformly random point in **all** modes (`--cmaes_center_start true` restores the centre of the bounds).

```bash
python research_experiment.py --budget_mode fixed_evaluations --max_evaluations 20000 --seed 1
python research_experiment.py --budget_mode evaluations_per_variable --evaluations_per_variable 10000 --variable_numbers 2 7 20
```

### Parallel runs

The runs of a strategy (1000 by default) are independent, so `--workers N` executes them on `N` worker processes instead of one after
another (`--workers 0`: one process per CPU). The default is `1`, the previous behaviour.

```bash
python research_experiment.py --budget_mode evaluations_per_variable --evaluations_per_variable 200 --workers 8
```

- **Results.** With `--seed`, run `i` uses seed `seed + i` whichever process executes it, so the results (costs, evaluations, curves) are
  the same for any number of workers. Without `--seed` the runs are unseeded, as before, and every worker is seeded from the operating
  system. The strategies are still run one after another; only the runs of one strategy are distributed. The confidence bands of the
  plots are bootstrapped with an unseeded generator, so they vary between executions with or without workers.
- **Run times.** The wall-clock time of a run (`time_seconds`) is measured while the other workers are busy, so it is a little longer than
  in a serial run (in a CMA-ES test with 50 variables: 7% with 4 workers, 17% with 8). The number of workers is saved with every run (`workers` column of
  `run_stats_*.csv`). Compare the times of strategies only within one experiment, or with the same number of workers; use `--workers 1`
  for a clean timing study. Use at most as many workers as the machine has physical cores; the speed-up is roughly the number of cores
  used (32 CMA-ES runs with 50 variables: 103 s serially, 30 s with 4 workers, 18 s with 8).
- **BLAS threads.** With `--workers` other than 1, `research_experiment.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` to `1` (unless they are already set), so that the processes do not oversubscribe the cores.
- **Platforms.** On macOS and Linux the workers are forked. Windows cannot fork, so there the workers are started with `spawn`: every
  worker is a new Python process that imports the libraries (a few seconds), and the run is sent to it with `cloudpickle` (a dependency
  of PyGAD, also listed in `requirements.txt`). The results are the same as with forked workers: with `--seed` they do not depend on the
  platform or the number of workers. The start-up cost is paid once per strategy and use case, so `--workers` pays off for experiments
  with runs of at least several seconds (for example 50 variables with 800 evaluations per variable), and not for a quick test with a few
  cheap runs. At most 61 workers can be used on Windows. If `cloudpickle` is missing, or a run cannot be sent to the workers, the
  runs are executed one after another and this is logged.

### Shifted and rotated functions

`--function_transform none|shifted|rotated|shifted_rotated` (default `none`, i.e. the original functions) optimises
`f_T(x) = f(R (x - o) + x_base*)` for Sphere, Rastrigin, Ackley, Griewank, Rosenbrock, Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy, where `o` is the shifted
optimum (random, in the central 60% of the bounds), `R` a random rotation (determinant +1) and `x_base*` the optimum of the original
function, so the optimum value `f*` is unchanged. `shifted` uses `R = I`; `rotated` uses `o = x_base*` (the optimum stays where it
was). Beale, Booth, Himmelblau and the trigonometric use cases are not transformed (this is logged and they run as they are).
The instance (`o`, `R`) is fixed per function and number of variables, stored in
`research_experiments/functions/transforms/<function>_<n>.npz` (published for 2, 7, 20, 30 and 50 variables; other numbers are generated
on first use, `python -m research_experiments.functions.transformed` regenerates the published files), and is the same for every strategy
and run. The transform is part of the experiment and file names (`Shifted Rotated Rastrigin Function (20 Variables, ...)`), and a
`Function transform` column is added to the summary CSVs (`function_transform` in `run_stats_*.csv` and `per_run_min_fitness.csv`).
Note that the Sphere is rotation-invariant, so `rotated` Sphere is the same function as the original one.

### GAdapt configurations

The parameters of GAdapt with diversity mutation are not set in the code but in a configuration file, which the run files (`run`,
`run.ps1`: `GADAPT_CONFIG`) or the command line (`--gadapt_config`) choose. A configuration also names the functions it is meant
for (`USE_CASES`). If the run file (`USE_CASES`) or the command line (`--usecase`) names functions, those run instead, so any
configuration can be combined with any functions.

**Automatic choice per function (`auto`, the default of all five algorithms).** The settings `--gadapt_config`, `--cmaes_config` and
`--scipy_de_config`, `--pygad_random_config` and `--pygad_adaptive_config` default to `auto`: every function gets its own configuration. A **separable** function - Sphere, Rastrigin,
Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16) - runs with the `separable_functions` configuration of the
algorithm, if the algorithm has one (all five have one). A **non-separable** function - Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14) - runs with the `non_separable_functions` configuration, if the algorithm has
one: GAdapt, SciPy DE and the two PyGAD strategies have one (the tuning of CMA-ES for these functions found nothing better than the common
settings, see below). Every other function that is not rotated runs with the usual configuration of the algorithm: `all_functions` for GAdapt, the common settings (`none`)
for CMA-ES, SciPy DE and PyGAD. A rotated function (`--function_transform
rotated` or `shifted_rotated`) is not separable any more, so it does not get the separable or non-separable configuration (those were tuned for
shifted functions): it gets the `rotated_functions` configuration of the algorithm (GAdapt, SciPy DE and both PyGAD strategies have one; CMA-ES
has none and uses the common settings). The rotated configuration of SciPy DE was optimized for the first six scalable functions only (use
cases 4 5 6 7 8 11) and is applied to High-Conditioned Elliptic, Levy, Schwefel 1.2 and Expanded Schaffer F6 too. A configuration named
explicitly (`--gadapt_config rotated_functions`, a path, `none`) is used for all the functions. A function with n variables gets the variant of the configuration
for its number of variables, the module `<name>_<n>d` (`separable_functions_20d` with 20 variables, `separable_functions_50d` with 50, ...),
where the algorithm has it, and the module without a number of variables (`separable_functions`, `non_separable_functions`, ...)
where it does not; both with `auto` and when the configuration is named (`--gadapt_config separable_functions`). To add a variant, add
the module `<name>_<n>d.py` to the configuration package of the algorithm. Name a variant (`separable_functions_20d`) or give a path to
fix the configuration for every number of variables.
All five algorithms have `separable_functions_20d`, `non_separable_functions_20d` and `rotated_functions_20d`. With
`auto` CMA-ES gets its `_20d` configurations although it has no `non_separable_functions` or `rotated_functions` (see
[Configurations for 20 variables](#configurations-for-20-variables)). The configuration chosen is logged
for each function and algorithm. The separable configurations of CMA-ES and SciPy DE were optimized for Sphere, Rastrigin and Styblinski-Tang
only (see below); they are applied to High-Conditioned Elliptic and Levy too, which were added later.

| Configuration | Optimized for (its `USE_CASES`) | Validated for |
|---------------|---------------|---------------|
| `all_functions` (default) | the ten scalable functions together: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 4 5 6 7 8 11 13 14 15 16) | shifted functions, 50 variables, 800 evaluations per variable: mean log10 gap -0.58 (defaults) -> -4.58 (the previous configuration: -4.17); better on 9 of 10 functions by the mean log10 gap, worse on Schwefel 1.2; needs gadapt >= 0.5.7 (`saturation_to_reset`) |
| `separable_functions` | the separable functions: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16) | shifted functions, 50 variables, 800 evaluations per variable: mean log10 gap -1.11 (defaults) -> -7.38 (the previous configuration: -6.26, mostly worse on Rastrigin); better than the defaults on all 5 functions |
| `non_separable_functions` | the non-separable functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14) | shifted functions, 50 variables, 800 evaluations per variable, 30 runs per function: mean log10 gap +0.49 (defaults) -> -2.40 (the previous configuration, the parameters of `all_functions`: -1.81); better on Rosenbrock and Schwefel 1.2, worse on Expanded Schaffer F6; needs gadapt >= 0.6.2 (`adaptive_step`) |
| `rotated_functions` | the shifted and rotated functions, the ten scalable ones (use cases 4 5 6 7 8 11 13 14 15 16) | shifted and rotated functions (`--function_transform shifted_rotated`), 50 variables, 800 evaluations per variable, 30 runs per function: mean log10 gap +1.76 (defaults) -> -0.47 (the previous configuration: +0.29). It is PyGAD's tuned rotated configuration written as GAdapt options, with BLX crossover and `parent_pool="evaluated"` (parents chosen among all the evaluated candidate solutions, as PyGAD does); better on 3 functions (Ackley, Schwefel 1.2, Levy), worse on 4 (Griewank, Styblinski-Tang, Expanded Schaffer F6, High-Conditioned Elliptic); needs gadapt >= 0.6.1 (`parent_pool`) |

(`non_separable_functions` mutates the variables by GAdapt's `adaptive_step` with a small random share, `adaptive_step_random_probability` 0.06.
The share only works together with the other values: with them unchanged, the default share of 0.25 was far worse. The details are in the file.)

Which functions run, in order of priority: `--usecase` on the command line, `USE_CASES` in the run file (both override), the
`USE_CASES` of the configuration, all the use cases (when none of them names any). The configuration's functions apply only when GAdapt
with diversity mutation is enabled. The chosen use cases are logged at the start. Note that with the default configuration only the
scalable, non-separable and added functions (4 5 6 7 8 11 13 14 15 16) run; to include Beale, Himmelblau and Booth as well, name the use cases in the run
file or on the command line.

```bash
# in run / run.ps1:  GADAPT_CONFIG="separable_functions"   (USE_CASES stays empty: the functions of the usual configuration run)
./run --gadapt_config separable_functions --function_transform shifted \
      --budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50
```

A configuration is a Python module in `research_experiments/settings/gadapt_configs/` that defines `GADAPT_PARAMETERS`, a dict with the
ten required parameters (`population_size`, `keep_elitism_percentage`, `percentage_of_mutation_candidate_solutions`,
`percentage_of_mutation_decision_variables`, `population_mutation`, `candidate_solution_mutation`, `decision_variable_mutation`,
`crossover_probability`, `immigration_number`, `crossover`), optionally `parent_selection`, `ensure_unique_individuals` and
`mutation_focus_generations`, and optionally the options found by the larger search space of the hyperparameter optimization:
`number_of_crossover_parents`, `parent_diversity_mutation_candidate_solution_sampling`, `must_mutate_for_same_parents`,
`variable_columnar_diversity_mutation_decision_variable_sampling`, `normal_distribution_mutation_min_std_dev`,
`normal_distribution_mutation_max_std_dev`, `normal_distribution_mutation_min_std_dev_decay_generations`,
`mutation_focus_exploration_probability`, `crossover_min_probability`, `crossover_max_probability`, `saturation_to_reset`, and, for gadapt >= 0.6,
`population_mutation_rate`, `population_mutation_selection`, `candidate_solution_mutation_rate`, `candidate_solution_mutation_selection`,
`crossover_probability_method`, `crossover_blx_alpha`, `parent_pool` and, for gadapt >= 0.6.2, `adaptive_step_random_probability`, for gadapt >= 0.6.7, `adaptive_step_min_success_rate`, for gadapt >= 0.6.10, `learned_coordinates_probability`, and for gadapt >= 0.6.13, `directional_diversity_probability` (a configuration sets either `population_mutation` / `candidate_solution_mutation` or
their `*_rate` / `*_selection` successors, not both; `rotated_functions` uses the new ones) (they are GAdapt's own argument
names; an option that a configuration leaves out keeps GAdapt's default). The four configurations of the project set all of them. A
configuration also defines `USE_CASES`, the list of use cases it is meant for. A missing or unknown parameter is an error. The
docstring of each file says how its parameters were found and what they were validated for. When a configuration sets
`normal_distribution_mutation_min_std_dev_decay_generations`, it replaces the common setting of that name. Your own configuration is a `.py` file of the same form, chosen by its path
(`--gadapt_config my_config.py`).

The configuration replaces the common `--population_size`, `--keep_elitism_percentage` and `--percentage_of_mutation_*` settings for
GAdapt with diversity mutation only; PyGAD, SciPy DE and CMA-ES keep using the common settings (or their own configurations) (so GAdapt's population is not the same
as theirs). The configuration in use is logged at the start of every GAdapt diversity-mutation experiment. The parameters were optimized for
the shifted functions with 50 variables and 800 evaluations per variable; for other settings they are untested. `separable_functions` is
meant for separable functions only (rotated functions are not separable). The configurations were found with population sizes of 6 to 22
(the common one is 64) and by changing only a few of the decision variables per candidate solution; do not expect them to carry over to
other budgets or numbers of variables.

### GAdapt for 50 variables and 2,000 evaluations per variable

For the non-separable functions (not rotated), GAdapt has `non_separable_functions_50d`, tuned for 50 variables and 2,000 evaluations per
variable (100,000 evaluations) with gadapt 0.6.13. `auto` chooses it for every non-separable function with 50 variables, **whatever the
budget**, so it also replaces `non_separable_functions` in 50-variable runs with 800 evaluations per variable, for which it was not
validated. To keep the other file there, name it by path (`--gadapt_config research_experiments/settings/gadapt_configs/non_separable_functions.py`).

Mean log10 area gap on fresh seeds (lower is better): -0.72 with GAdapt's defaults -> **-6.61** (10 runs per function). Against
`non_separable_functions` on other seeds (20 runs per function): -3.29 -> **-6.31**, 70 against 27 runs solved of 100. The gain comes
from the learned coordinates, which are not a diversity rule: without them the configuration scores -2.96, while without the directional
diversity it scores -6.22, and with every diversity rule off -6.62: at 50 variables the diversity rules do not help. The docstring of
the file gives the details.

For the shifted and rotated functions, GAdapt has `rotated_functions_50d`, tuned for the same size and budget with gadapt 0.6.13; `auto`
chooses it in the same way, in place of `rotated_functions`. Mean log10 area gap on fresh seeds: 0.87 with GAdapt's defaults -> **-2.78**
(10 runs per function). Against `rotated_functions` on other seeds: -2.29 -> -2.84, but it is better in only 53 of 100 pairs and solves 33
runs against 34, so this is not a reliable gain: it is much better on Levy and much worse on Rosenbrock. The directional diversity helps
here: without it the configuration scores -1.86, and as the only diversity rule it scores -2.78.

### Configurations for 20 variables

The configurations above were tuned for 50 variables and 800 evaluations per variable. For 20 variables every algorithm has its own
`<name>_20d` configuration, which `auto` chooses when a function runs with 20 variables (any number of variables works the same way:
`<name>_<n>d` where it exists, otherwise `<name>`). The separable and the non-separable functions (not rotated) and the rotated functions
have one. All of them were tuned for 2,000 evaluations per variable (40,000 evaluations), replacing the earlier ones tuned for 10,000, see
[GAdapt](#gadapt-with-2000-evaluations-per-variable), [CMA-ES](#cma-es-with-2000-evaluations-per-variable),
[SciPy DE](#scipy-de-with-2000-evaluations-per-variable) and [PyGAD](#pygad-with-2000-evaluations-per-variable) with 2,000 evaluations
per variable. The groups: `separable_functions_20d` for Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy, shifted
(use cases 4 6 11 15 16); `non_separable_functions_20d` for Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, shifted
(use cases 5 7 8 13 14); `rotated_functions_20d` for all ten scalable functions, shifted and rotated (use cases 4 5 6 7 8 11 13 14 15 16).
To run a group with them:

```bash
./run --usecase 4 6 11 15 16 --variable_numbers 20 --function_transform shifted \
      --budget_mode evaluations_per_variable --evaluations_per_variable 2000 \
      --pygad_random_mutation_enabled true --pygad_adaptive_mutation_enabled true
```

(`--usecase 5 7 8 13 14` for the non-separable group; `--usecase 4 5 6 7 8 11 13 14 15 16 --function_transform shifted_rotated` for the
rotated one.)

#### GAdapt with 2,000 evaluations per variable

GAdapt's three `_20d` configurations were tuned for 20 variables and 2,000 evaluations per variable, only among configurations that use
at least one diversity mutation rule. The score was the area score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where
A (0 to 1) is the normalized area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2]), so of two runs
that both solve a function the faster one scores lower; a run that does not reach 1e-8 keeps its final gap (the numbers are thus not
comparable with the fixed-target scores of the earlier tuning for 10,000 evaluations per variable). Validated on fresh seeds with 10 runs per function (mean log10 gap: GAdapt
with a population of 64 and its default operators / the 50-variable configuration / the previous `_20d` configuration -> the new one). The
non-separable and the rotated one come from a later search with gadapt 0.6.13 (200 trials each, from the beginning) that always used the
directional diversity (`directional_diversity_probability`: a mutated candidate solution is created around the better kept candidate
solutions, spread as the kept ones are); every other rule was optional. The separable one uses no option newer than 0.6.7. It comes from a
third, longer search with gadapt 0.6.7 (400 trials) that only allowed configurations with three diversity rules (the decision variables
mutated by cost or columnar diversity, the candidate solutions to mutate chosen by parent diversity, their number set by cost or columnar
diversity) and no `adaptive_step`. The directional diversity was not tried on the separable functions: it hurts the multimodal ones. The
previous `_20d` configuration in each row is the one the new one replaced:

| Functions | `_20d` configuration | Diversity rules | Mean log10 gap |
|-----------|----------------------|-----------------|------|
| separable | population 14, elite 28 %, 2 parents by tournament, blending with probability 0.72, 64 % of the candidate solutions and about 1 % of their variables mutated | number of mutated candidate solutions by cost diversity, their choice by parent diversity, their variables by cost diversity (each also at random) | -4.49 / -8.88 / -8.99 -> **-9.01** (weak evidence: faster on 4 of 5 functions by 0.02-0.04, slower on High-Conditioned Elliptic; every run solved; 5 of 5 functions better than the default) |
| non-separable | population 165, about half kept, 30 roulette-wheel parents, blending crossover with probability 0.59; a mutated candidate solution is created by the directional diversity with probability 0.94; needs gadapt >= 0.6.13 | directional diversity; for the other mutated candidate solutions, their variables chosen and mutated by columnar diversity or at random; number of mutated candidate solutions by cost or columnar diversity, their choice by parent diversity | -1.18 / not validated again / -4.87 -> **-6.74** (much better on Rosenbrock and Griewank, worse on Expanded Schaffer F6, which neither solves) |
| rotated | population 142, about three quarters kept, 106 roulette-wheel parents, blending crossover; directional diversity with probability 0.95, of the rest 86 % by learned coordinates; 1 immigrant; needs gadapt >= 0.6.13 | directional diversity; number of mutated candidate solutions by cost or columnar diversity (or at random), their choice by parent diversity, crossover probability by cost diversity | -0.03 / not validated again / -3.66 -> **-5.72** (all 10 functions better than the default, p = 0.002; mostly High-Conditioned Elliptic, Rosenbrock and Schwefel 1.2; Rastrigin and Expanded Schaffer F6 solved by neither). Not tested on the published shifts and rotations |

`adaptive_step` (a one-fifth-success step size) and the learned coordinates are not diversity rules; the directional diversity is one. The docstring of each file gives the details. To run GAdapt with
them:

```bash
./run --usecase 4 6 11 15 16 --variable_numbers 20 --function_transform shifted \
      --budget_mode evaluations_per_variable --evaluations_per_variable 2000
```

#### CMA-ES with 2,000 evaluations per variable

CMA-ES's three `_20d` configurations were tuned the same way (2,000 evaluations per variable, area score; only `population_size` and
`sigma_fraction`). Validated on fresh seeds with 10 runs per function (mean log10 gap: the common settings, population 64 and sigma 0.3 /
the defaults of the cmaes package, population 12 / the previous `_20d` configuration, tuned for 10,000 evaluations per variable -> the new
one):

| Functions | `_20d` configuration | Mean log10 gap |
|-----------|----------------------|------|
| separable | population 22, sigma 0.3585 | -6.62 / -6.30 / **-6.91** -> -6.75 (no evidence of a gain: Sphere, High-Conditioned Elliptic and Levy are solved with any setting, Rastrigin with none, and the means differ by a few Styblinski-Tang runs) |
| non-separable | population 8, sigma 0.4478 | -6.88 / -7.16 / -7.18 -> **-7.19** (4 of 5 functions solved with any setting; a small population gets there sooner) |
| rotated | population 18, sigma 0.4300 | -6.86 / -6.90 / -6.95 -> **-6.96** (8 of 10 functions solved with any setting; weak evidence) |

CMA-ES is hardly sensitive to these two settings at this budget: the defaults of the cmaes package are nearly as good everywhere.

#### SciPy DE with 2,000 evaluations per variable

SciPy DE's three `_20d` configurations were tuned the same way (2,000 evaluations per variable, area score; `popsize`, the strategy, the
mutation range and the recombination). Non-separable has one now: with 10,000 evaluations per variable the search found nothing better
than `non_separable_functions`. Validated on fresh seeds with 10 runs per function (mean log10 gap: the baseline of the search, `best1exp`,
mutation (0.5, 1), recombination 0.7, `popsize` 1 / the 50-variable configuration / the previous `_20d` configuration, tuned for 10,000
evaluations per variable -> the new one):

| Functions | `_20d` configuration | Mean log10 gap |
|-----------|----------------------|------|
| separable | `popsize` 1, `rand1exp`, mutation (0.1547, 0.5256), recombination 0.1173 | -7.71 / -5.55 / **-8.82** -> -8.81 (as good as the previous one: both solve every function) |
| non-separable | `popsize` 2, `currenttobest1bin`, mutation (0.3378, 1.063), recombination 0.752 | -5.40 / -4.86 / none -> **-5.87** (weak evidence: solves Rosenbrock and Schwefel 1.2, which `non_separable_functions` does not, but is worse on Ackley and Griewank) |
| rotated | `popsize` 1, `currenttobest1bin`, mutation (0.2173, 1.284), recombination 0.3228 | -1.22 / -2.64 / +0.43 -> **-2.71** (the previous one, with `popsize` 6, is far too slow at this budget; the 50-variable configuration is as good) |

#### PyGAD with 2,000 evaluations per variable

PyGAD's `_20d` configurations, for random and for adaptive mutation, were tuned the same way (2,000 evaluations per variable, area score;
the population, the elite, the mating pool, the parent selection, the crossover type and its parameters, and the mutation probabilities).
Every one of the 20 best trials of each search chose the blending crossover and the roulette wheel selection of the experiments.
Validated on fresh seeds with 10 runs per function (mean log10 gap: the common settings, population 64, 50 % kept and mating, alpha 0.5,
mutation probability 0.1 or (0.6, 0.1) / the 50-variable configuration / the previous `_20d` configuration, tuned for 10,000 evaluations
per variable -> the new one):

| Functions | Mutation | `_20d` configuration | Mean log10 gap |
|-----------|----------|----------------------|------|
| separable | random | population 18, elite 74 %, parents 42 %, blend alpha 0.99, mutation probability 0.012 | -1.01 / -6.73 / -8.03 -> **-8.67** (the gain is Rastrigin, solved in nearly every run) |
| separable | adaptive | population 21, elite 77 %, parents 62 %, blend alpha 1.0, mutation probabilities (0.042, 0.0055) | +0.15 / -6.26 / -6.82 -> **-7.67** (the gain is Rastrigin, median gap 2e-6 against 3) |
| non-separable | random | population 73, elite 48 %, parents 53 %, blend alpha 0.59, mutation probability 0.0021 | -0.19 / -3.10 / -3.39 -> **-3.57** (weak evidence: mainly Schwefel 1.2, solved by neither) |
| non-separable | adaptive | population 46, elite 67 %, parents 59 %, blend alpha 0.70, mutation probabilities (0.063, 0.0032) | +0.39 / **-3.10** / -2.72 -> -3.06 (weak evidence: as good as the 50-variable configuration, worse on Griewank, better on Schwefel 1.2 and Expanded Schaffer F6) |
| rotated | random | population 181, elite 64 %, parents 97 %, blend alpha 0.51, mutation probability 0.0022 | +0.48 / -1.68 / **-2.37** -> -2.36 (no evidence of a gain: better on Styblinski-Tang, worse on Schwefel 1.2) |
| rotated | adaptive | population 81, elite 57 %, parents 80 %, blend alpha 0.55, mutation probabilities (0.12, 0.0022) | +1.02 / **-1.81** / -0.22 -> -1.80 (the previous one, population 230, is far too slow at this budget; weak evidence against the 50-variable configuration) |

Every tuned configuration was better than the common settings on every function (Wilcoxon p = 0.0625 with 5 functions, 0.002 with 10).

### Configurations for 2 variables

For 2 variables every algorithm has `<name>_2d` configurations, which `auto` chooses when a function runs with 2 variables. They were
tuned for 2,000 evaluations per variable (4,000 evaluations), the same way as the 20-variable ones (area score, 8 runs per function and
trial on separable and non-separable functions, 4 on rotated ones; the top 3 trials validated on fresh seeds with 10 runs per function),
starting from the validated 20-variable configurations and from what `auto` chose for 2 variables before. GAdapt was tuned only among
configurations that use at least one diversity mutation rule and do not use `adaptive_step`. PyGAD could use the experiments' blend
crossover. Mean log10 gap: the baseline of each search / what `auto` chose for 2 variables before / the 20-variable configuration -> the
new one. With 2 variables most configurations solve every function in most runs, so the differences are mostly in how fast, plus the few
runs that stop in a local minimum of Rastrigin. The docstring of each file gives the details.

#### Separable functions (`separable_functions_2d`)

| Algorithm | `_2d` configuration | Mean log10 gap |
|-----------|---------------------|----------------|
| GAdapt | population 22, elite 16 %, 2 parents by tournament, blending with probability 0.97, 64 % of the candidate solutions mutated; number of mutated candidate solutions by cost diversity, their choice by parent diversity, their variables by columnar and cost diversity (each also at random) | -8.82 / -9.17 / -9.26 -> **-9.36** (faster on 4 of 5 functions, a little slower on Rastrigin) |
| CMA-ES | population 10, sigma 0.29 | -8.83 / -7.54 / -8.58 -> **-8.92** (no evidence against the cmaes defaults, population 12 and sigma 0.3, which scored -9.09: the difference is a few Rastrigin runs) |
| SciPy DE | popsize 3, currenttobest1bin, mutation 0.28-1.34, recombination 0.29 | -2.48 / -1.85 / -1.62 -> **-9.20** (the configurations with popsize 1 leave DE too small a population with 2 variables; SciPy's defaults -8.95) |
| PyGAD random | population 30, elite 53 %, 55 % mating by roulette wheel, blend alpha 0.72, mutation probability 0.042 | -8.73 / -8.66 / -8.49 -> **-9.00** (better on all 5 functions, mostly Rastrigin) |
| PyGAD adaptive | population 24, elite 74 %, 80 % mating by roulette wheel, blend alpha 0.90, mutation probabilities 0.19 / 0.0036 | -8.31 / -8.26 / -8.07 -> **-8.48** (weak evidence: small margins, mostly Rastrigin) |

#### Non-separable functions (`non_separable_functions_2d`)

Rosenbrock, Griewank and Expanded Schaffer F6 are not solved in most runs by most configurations with 4,000 evaluations, so the means of
those three, which count how many runs get closer, decide most of the differences.

| Algorithm | `_2d` configuration | Mean log10 gap |
|-----------|---------------------|----------------|
| GAdapt | population 101, elite 72 %, 87 parents by tournament, BLX-alpha 1.29 with probability 0.67, 15 % of the candidate solutions mutated; number of mutated candidate solutions by cost and columnar diversity, their choice by parent diversity, the number and the choice of their variables by columnar diversity (or at random), the variables by columnar and cost diversity (or at random) | -5.39 / -5.15 / -4.92 -> **-6.03** (better than the baseline on all 5 functions; the gain is real on Rosenbrock, uncertain on Griewank) |
| CMA-ES | population 12, sigma 0.44 | -6.21 (the common settings, which auto chose before) / -6.53 -> **-6.86** (weak evidence: the gain is Griewank, which no configuration solves) |
| SciPy DE | popsize 5, currenttobest1bin, mutation 0.48-1.24, recombination 0.40 | -1.34 / -4.85 / -3.89 -> **-8.27** (solves four functions in most runs; SciPy's defaults -7.59) |
| PyGAD random | population 71, elite 38 %, 70 % mating by roulette wheel, blend alpha 0.57, mutation probability 0.014 | -5.80 / -5.64 / -5.74 -> **-5.86** (no evidence: every configuration scores -5.6 to -5.9) |
| PyGAD adaptive | population 30, elite 66 %, 63 % mating by roulette wheel, blend alpha 1.0, mutation probabilities 0.026 / 0.004 | -4.54 / -5.17 / -4.95 -> **-5.31** (weak evidence: better on 3 of 5 functions) |

#### Rotated functions (`rotated_functions_2d`)

All ten functions, shifted and rotated. The rotated High-Conditioned Elliptic is solved only by SciPy DE and CMA-ES; Griewank is
solved in most runs only by DE, and Expanded Schaffer F6 by none (DE gets closest).

| Algorithm | `_2d` configuration | Mean log10 gap |
|-----------|---------------------|----------------|
| GAdapt | population 112, elite 58 %, 22 parents by tournament, blending with probability 0.80, 17 % of the candidate solutions and 89 % of their variables mutated, saturation reset after 2 generations; their choice by parent diversity (or at random), their variables by cost diversity | -5.84 / -5.77 / -5.45 -> **-6.36** (better than what auto chose before on 9 of 10 functions; Rosenbrock now solved in most runs) |
| CMA-ES | population 8, sigma 0.48 | -7.43 (the common settings, which auto chose before) / -7.64 -> **-7.91** (small margins; the cmaes defaults -7.73, the difference mostly Griewank) |
| SciPy DE | popsize 12, rand1exp, mutation 0.48-0.63, recombination 0.95 | -1.53 / -4.03 / -7.50 -> **-8.52** (solves nine functions in most runs; SciPy's defaults -7.62) |
| PyGAD random | population 137, elite 68 %, 72 % mating by roulette wheel, blend alpha 0.072, mutation probability 0.018 | -5.76 / -5.94 / -5.53 -> **-6.29** (weak evidence: mostly Rastrigin and Griewank) |
| PyGAD adaptive | population 48, elite 42 %, 75 % mating by roulette wheel, blend alpha 0.42, mutation probabilities 0.16 / 0.003 | -5.27 / -4.86 / -5.22 -> **-5.76** (better than the baseline on 9 of 10 functions, mostly Rastrigin and Ackley) |

To run the group with them:

```bash
./run --usecase 4 6 11 15 16 --variable_numbers 2 --function_transform shifted \
      --budget_mode evaluations_per_variable --evaluations_per_variable 2000 \
      --pygad_random_mutation_enabled true --pygad_adaptive_mutation_enabled true
```

(`--usecase 5 7 8 13 14` for the non-separable group; `--usecase 4 5 6 7 8 11 13 14 15 16 --function_transform shifted_rotated` for the
rotated one.)

### CMA-ES configurations

Without a configuration (`--cmaes_config none`) CMA-ES uses the common `--population_size` (64) and `--cmaes_sigma_fraction` (0.3); with the default `auto` it does so for every function except the separable ones and, with 20 variables, the non-separable and the rotated ones. `--cmaes_config` (run files: `CMAES_CONFIG`)
replaces these two settings for CMA-ES only with the values of a configuration. Unlike a GAdapt configuration it does not name the functions
to run; `USE_CASES` / `--usecase` do.

| Configuration | `population_size` | `sigma_fraction` | Optimized for | Validated for |
|---------------|------|------|---------------|---------------|
| `none` | `--population_size` | `--cmaes_sigma_fraction` | - | - |
| `separable_functions` | 143 | 0.1369 | Sphere, Rastrigin, Styblinski-Tang (use cases 4 6 11; 15 and 16 were added later) | shifted functions, 50 variables, 800 evaluations per variable. Weak evidence: the mean log10 gap fell from -1.69 to -2.69 on fresh seeds, but the gain comes from Styblinski-Tang only |

The same search for all six scalable functions, shifted or shifted and rotated, found nothing better than the common settings, so there is
no configuration for them. The same holds for the non-separable functions (Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6, shifted,
50 variables): the common settings already reach the 1e-8 floor of the gap on four of the five (only Expanded Schaffer F6 stays at about 20), no tuned
configuration was better, and `separable_functions` is much worse on them (mean log10 gap -3.9 against -6.1). Your own configuration is a `.py` file that defines `CMAES_PARAMETERS = dict(population_size=..., sigma_fraction=...)`
(`--cmaes_config my_config.py`); a missing or unknown parameter is an error. The configuration in use is logged when CMA-ES starts.

### SciPy DE configurations

Without a configuration (`--scipy_de_config none`) SciPy DE uses the common `--population_size` (64, so a population of 64 // variables times the variables), `--scipy_de_strategy`
(`best1exp`), the mutation factor dithered between 0.5 and 1, and recombination 0.7. `--scipy_de_config` (run files: `SCIPY_DE_CONFIG`) replaces
all of them for SciPy DE only with the values of a configuration: `popsize` (the population is `popsize` x the number of variables), `strategy`,
`mutation_low`, `mutation_high` and `recombination`. Like a CMA-ES configuration, it does not name the functions to run; `USE_CASES` / `--usecase` do.

| Configuration | `popsize` | `strategy` | mutation | `recombination` | Optimized for | Fresh-seed mean log10 gap: default -> tuned |
|---------------|------|------|------|------|---------------|------|
| `none` | `--population_size` // variables | `--scipy_de_strategy` | (0.5, 1) | 0.7 | - | - |
| `all_functions` | 1 | `randtobest1bin` | (0.1212, 1.004) | 0.1713 | Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, shifted (use cases 4 5 6 7 8 11) | -1.84 -> -4.88 (Rastrigin gets worse) |
| `separable_functions` | 1 | `randtobest1bin` | (0.1015, 0.5807) | 0.05617 | Sphere, Rastrigin, Styblinski-Tang, shifted (use cases 4 6 11) | -1.50 -> -4.96 |
| `non_separable_functions` | 1 | `currenttobest1bin` | (0.4245, 0.8107) | 0.3945 | Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6, shifted (use cases 5 7 8 13 14) | -0.28 -> -2.54 (`all_functions` on the same runs: -2.35; Expanded Schaffer F6 gets worse) |
| `rotated_functions` | 1 | `currenttobest1bin` | (0.5418, 0.6829) | 0.4557 | the six scalable functions, shifted and rotated (use cases 4 5 6 7 8 11) | +0.29 -> -3.46 |

All were found for 50 variables and 800 evaluations per variable (use cases 13-16 were added later), and validated on fresh seeds with 20 runs
per function. With three to six functions the Wilcoxon test is weak (p between 0.03 and 0.25), but nearly every function improved. The search
stopped at `popsize` 1, the lowest value it was allowed. Use `separable_functions` only for separable functions, and `rotated_functions` for
rotated ones: they differ mainly in the recombination probability (0.056 against 0.46). Your own configuration is a `.py` file that defines
`SCIPY_DE_PARAMETERS = dict(popsize=..., strategy=..., mutation_low=..., mutation_high=..., recombination=...)`
(`--scipy_de_config my_config.py`); a missing or unknown parameter is an error. The configuration in use is logged when SciPy DE starts.

```bash
./run --scipy_de_config rotated_functions --function_transform shifted_rotated \
      --budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50
```

```bash
./run --cmaes_config separable_functions --usecase 4 6 11 --function_transform shifted \
      --budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50
```

### PyGAD configurations

Without a configuration (`--pygad_random_config none`, `--pygad_adaptive_config none`) PyGAD uses the common settings: `--population_size` (64),
`--keep_elitism_percentage` (50 %, which is also the number of parents), `--pygad_parent_selection`, the blending crossover (alpha 0.5), and
`--pygad_random_mutation_probability` (0.1) or `--pygad_adaptive_mutation_probabilities` (0.6 0.1). A configuration replaces all of them for
that PyGAD strategy only (random and adaptive mutation have separate configurations, because they were tuned separately): `population_size`,
`keep_elitism_percentage` (the elite that is kept unchanged), `parents_percentage` (the mating pool, a separate value here), `parent_selection`,
`crossover_type` (`blend` or a PyGAD one), `blend_alpha`, and the mutation probability (`mutation_probability`, or
`mutation_probability_low_quality` and `mutation_probability_high_quality` for adaptive mutation). The mutation operator is not changed: a mutated
gene is still replaced by a uniform random value within its bounds, only the probability was tuned. The configuration in use is logged when
the strategy starts.

| Configuration | Optimized for | Mutation | Fresh-seed mean log10 gap: common settings -> tuned |
|---------------|---------------|----------|------|
| `separable_functions` | Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic, Levy, shifted (use cases 4 6 11 15 16) | random | +2.62 -> -6.10 (population 60, elite 63 %, parents 47 %, mutation probability 0.0027) |
| | | adaptive | +2.88 -> -2.41 (population 61, elite 75 %, parents 35 %, probabilities 0.052 / 0.0025) |
| `non_separable_functions` | Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6, shifted (use cases 5 7 8 13 14) | random | +1.67 -> -2.26 (population 58, elite 71 %, parents 40 %, mutation probability 0.0030) |
| | | adaptive | +1.77 -> -0.74 (population 62, elite 65 %, parents 39 %, probabilities 0.030 / 0.0020) |
| `rotated_functions` | the ten scalable functions, shifted and rotated | random | +2.41 -> -0.53 (population 80, elite 67 %, parents 56 %, mutation probability 0.0021) |
| | | adaptive | +2.55 -> +0.74 (population 98, elite 58 %, parents 55 %, probabilities 0.24 / 0.0025) |

All were found with 250 trials for 50 variables and 800 evaluations per variable, and validated on fresh seeds with 20 runs per function (the best
of the top 3; the Wilcoxon p is the smallest the number of functions allows, 0.0625 for five functions, 0.002 for ten, where every function improved).
The tuned PyGAD is far better than PyGAD with the common settings, but the gain is mostly a much lower mutation probability: the common 0.1 replaces
five of the fifty genes of every offspring by random values. With the tuned settings, tuned GAdapt is better than PyGAD with random mutation on
the non-separable functions (-2.4 against -2.0 on the same seeds, 30 runs per function: better on four functions, no significant difference on
Griewank); on the separable ones tuned GAdapt is better (-7.4 against -6.1, mostly on Rastrigin). PyGAD with adaptive
mutation is worse than both. Expanded Schaffer F6, Rastrigin and (rotated) Schwefel 1.2 and High-Conditioned Elliptic stay far from the optimum.
With `auto`, rotated functions get `rotated_functions`. Your own configuration is a `.py` file that defines `PYGAD_PARAMETERS = dict(...)` with the parameters above
(`--pygad_random_config my_config.py`); a missing or unknown parameter is an error.

```bash
./run --pygad_random_config rotated_functions --pygad_adaptive_config rotated_functions --function_transform shifted_rotated \
      --budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50
```

### Booleans

Accepts `true`/`false`, `yes`/`no`, `1`/`0`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--plot_fitness` | `true` | Plot fitness curves |
| `--gadapt_random_mutation_enabled` | `false` | Enable GAdapt random mutation |
| `--pygad_random_mutation_enabled` | `true` | Enable PyGAD random mutation |
| `--gadapt_diversity_mutation_enabled` | `true` | Enable GAdapt diversity mutation |
| `--pygad_adaptive_mutation_enabled` | `true` | Enable PyGAD adaptive mutation |
| `--scipy_de_enabled` | `true` | Enable SciPy Differential Evolution |
| `--cmaes_enabled` | `true` | Enable CMA-ES |
| `--cmaes_center_start` | `false` | CMA-ES starts at the centre of the bounds (the former behaviour; it is the global optimum of Sphere, Rastrigin, Ackley and Griewank) instead of at a uniformly random point |
| `--log_to_file` | `true` | Write logs to file |

### Strings

| Argument | Default | Description |
|----------|---------|-------------|
| `--pygad_parent_selection` | `"roulette_wheel"` | Parent selection of the PyGAD strategies: `roulette_wheel` (the custom selection, as in GAdapt), or a PyGAD type: `sss`, `rws`, `sus`, `rank`, `random`, `tournament` |
| `--scipy_de_strategy` | `"best1exp"` | Strategy of SciPy Differential Evolution, any strategy of `scipy.optimize.differential_evolution` |
| `--gadapt_config` | `"auto"` | Configuration of GAdapt with diversity mutation: `auto` (`separable_functions` for the separable functions that are not rotated, `non_separable_functions` for Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, `rotated_functions` for the rotated functions, `all_functions` for the others), `all_functions`, `separable_functions`, `non_separable_functions`, `rotated_functions` or the path of a `.py` file (see [GAdapt configurations](#gadapt-configurations)) |
| `--cmaes_config` | `"auto"` | Configuration of CMA-ES: `auto` (`separable_functions` for the separable functions that are not rotated, `none` for the others), `none` (the common `--population_size` and `--cmaes_sigma_fraction`), `separable_functions` or the path of a `.py` file (see [CMA-ES configurations](#cma-es-configurations)) |
| `--scipy_de_config` | `"auto"` | Configuration of SciPy DE: `auto` (`separable_functions` for the separable functions and `non_separable_functions` for Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, when they are not rotated; `rotated_functions` for the rotated functions; `none` for the others), `none` (the common `--population_size` and `--scipy_de_strategy`, mutation (0.5, 1), recombination 0.7), `all_functions`, `separable_functions`, `non_separable_functions`, `rotated_functions` or the path of a `.py` file (see [SciPy DE configurations](#scipy-de-configurations)) |
| `--pygad_random_config` | `"auto"` | Configuration of PyGAD with random mutation: `auto` (`separable_functions` for the separable functions and `non_separable_functions` for Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, when they are not rotated; `rotated_functions` for the rotated functions; `none` for the others), `none` (the common settings), `separable_functions`, `non_separable_functions`, `rotated_functions` or the path of a `.py` file (see [PyGAD configurations](#pygad-configurations)) |
| `--pygad_adaptive_config` | `"auto"` | The same for PyGAD with adaptive mutation |
| `--budget_mode` | `"generations"` | Termination of every strategy: `generations` (stagnation rule `saturation_criteria` + generation cap `number_of_generations`), `evaluations_per_variable` (budget B = `evaluations_per_variable` x number of variables) or `fixed_evaluations` (B = `max_evaluations`). See *Evaluation-budget modes* below |
| `--plot_stat` | `"mean"` | Statistic to plot |
| `--plot_band` | `"ci"` | Plot band type |
| `--csv_path` | None | Custom CSV output path |
| `--results_path` | None | Custom results output path |
| `--plot_path` | None | Custom plot output path |
| `--base_output_dir` | None | Base output directory for all output files (the current directory if not set) |

### Lists

| Argument | Default | Description |
|----------|---------|-------------|
| `--variable_numbers` | `2 7 20` | Dimensionalities to test (space-separated) |
| `--saturation_criterias` | `15` | Saturation criteria values (space-separated) |
| `--usecase` | all enabled | Use cases to run (space-separated, e.g. `4 5`). Use cases 1–3 are disabled by default |

### Available Use Cases

Use cases 4–16 are the thirteen benchmark functions of the experiment, see [Benchmark Functions](#benchmark-functions). Use cases 1–3 are disabled by default (`ENABLED = False` in their modules), so they are skipped even if selected with `--usecase`.

| # | Function | # | Function |
|---|----------|---|----------|
| 1 | Separated Trig Arithmetic | 7 | Ackley |
| 2 | Highly Coupled Trigonometric | 8 | Griewank |
| 3 | Moderately Coupled Trigonometric | 9 | Beale |
| 4 | Sphere | 10 | Himmelblau |
| 5 | Rosenbrock | 11 | Styblinski-Tang |
| 6 | Rastrigin | 12 | Booth |
| 13 | Schwefel 1.2 | 14 | Expanded Schaffer F6 |
| 15 | High-Conditioned Elliptic | 16 | Levy |

## Examples

### macOS / Linux

```bash
# Quick demo (10 runs, all enabled use cases)
source run

# Paper replication (1000 runs, ~4 hours)
source run --num_runs 1000

# Run only Sphere and Rosenbrock
source run --usecase 4 5

# Custom population size and PyGAD parent selection
source run --population_size 128 --pygad_parent_selection tournament

# Disable SciPy DE, run only GA-based optimizers
source run --scipy_de_enabled false

# Custom output directory
source run --base_output_dir /path/to/output
```

### Windows (PowerShell)

```powershell
# Quick demo (10 runs, all enabled use cases)
.\run.ps1

# Paper replication (1000 runs, ~4 hours)
.\run.ps1 --num_runs 1000

# Run only Sphere and Rosenbrock
.\run.ps1 --usecase 4 5

# Custom population size and PyGAD parent selection
.\run.ps1 --population_size 128 --pygad_parent_selection tournament

# Disable SciPy DE, run only GA-based optimizers
.\run.ps1 --scipy_de_enabled false

# Custom output directory
.\run.ps1 --base_output_dir C:\path\to\output
```

## Output

All output of a single run session is written into one timestamped session folder
under `base_output_dir` (default: `results/`), so each run is fully self-contained:

```
results/
└── <timestamp>/             # One run session
    ├── experiment_description.txt   # What was run: command, functions, start/end time, all parameters
    ├── output/              # Reports and aggregated results
    │   ├── GA_strategy_comparison_report.docx
    │   ├── rel_improvements_*.csv
    │   ├── significance_wilcoxon_per_function_dim.csv
    │   ├── significance_friedman_omnibus.csv
    │   ├── significance_friedman_posthoc.csv
    │   ├── per_run_min_fitness.csv          # tidy per-run minima (archival)
    │   ├── per_run_summary_by_comparison.csv
    │   ├── significance_wilcoxon_export.csv         # reviewer-facing column names
    │   ├── significance_friedman_posthoc_export.csv
    │   ├── charts_standard/
    │   └── charts_custom/
    ├── csv/                 # Per-run CSVs, aggregated data, merged results
    ├── log/                 # Timestamped log file
    └── plot/                # Convergence and fitness plots
```

`experiment_description.txt` describes the execution: the command that started it, the functions (use cases) it ran, the start and end
time with the duration, the status (`completed`, `failed` with the error, or `interrupted`), which algorithms were enabled, the configuration
that `auto` chose for each function and algorithm, **every** parameter with its value and whether it was given on the command line or is a
default, and the versions of Python and the libraries and the git commit of the code. It is written when the execution starts (end time: "not
finished yet") and updated when it ends, so a failed or interrupted execution still has it.

### Convergence plots

Each experiment gets a convergence plot (`<experiment>.png`, 300 dpi). All plots share the same image size, axes size and x-axis
range (`0..number_of_generations`), so they can be compared directly; extra text such
as the "Avg gen" labels is placed outside the axes box instead of resizing it.

The convergence plots do not print the number of runs; the
summary charts in `output/charts_standard` and `output/charts_custom` show "Runs per function and strategy: N" under the title.

- **Curves** show the mean best-so-far fitness over **all** runs at each generation.
  A run that stops early keeps its final value for the rest of the range, so the end of
  each curve equals the average minimum fitness in `final_results_*.csv`. (Averaging only
  the runs still running would let early-stopping runs drop out and make a strategy's
  tail look better than it is.)
- **Y axis** is the gap to the optimum, `f − f*`, on a log scale, clipped at a floor of
  `1e-16` so runs that reach the optimum exactly can be drawn. `f*` is known for the
  benchmark functions (0, or −39.16616570377142 × *d* for Styblinski–Tang). For functions
  without a known optimum the gap is measured from the best value found in any run and
  the axis is labelled "Gap to best found".
- **Dashed vertical lines** mark each strategy's average number of generations,
  labelled with the same `avg_generations` value reported in `final_results_*.csv`.
- **AFI box** in the corner gives the Adjusted Fitness Improvement of the diversity
  mutation against each baseline.

To regenerate the plots of a finished session from its CSV files, without re-running
the experiments (needs the `runs_*.csv`, `final_results_*.csv` and `aggregated_data_*.csv`
files in the session's `csv/` folder):

```bash
python -m research_experiments.utils.plot_from_csv --csv-dir results/<timestamp>/csv
```

Plots are written to `results/<timestamp>/plot_regenerated/` (change with `--outdir`;
`--x-max`, `--floor` and `--formats` are also available). In addition to the
per-experiment plots, it writes one combined image per function that was run with
several numbers of variables (e.g. `Ackley Function (2, 7, 20 Variables, Saturation = 20).png`),
with the fewest variables on top and the most at the bottom. Any numbers of variables can be used
(`--variable_numbers 3 11 50`, for example): the Word report and the charts cover every number that was run,
and more than six numbers of variables of one function are split over several combined images.

### Statistical Significance

The generated report `output/GA_strategy_comparison_report.docx` gives AFI, AUCC Δ% and SD Δ%
of Diversity mutation against each baseline in separate tables for the separable and the non-separable
functions, and in summary tables for all the standard functions together, each per number of variables
and for all numbers of variables. Rotated functions are not separable any more, so they appear only in
the summary tables; when only rotated functions were run, the report has only the summary tables.
It also includes a **Statistical Significance Testing** section covering:

- **Wilcoxon signed-rank test per function and dimensionality** — paired per-run
  comparison of Diversity mutation against each baseline, matched by run index, run
  separately for every number of variables the function was tested at. This shows
  whether an advantage holds as the search space grows instead of being averaged
  away across dimensionalities.
- **Friedman test across the suite** — functions as blocks, strategies as treatments,
  with a Holm-Bonferroni-corrected pairwise post-hoc.

All reported p-values are Holm-Bonferroni adjusted for multiple comparisons
(α = 0.05), and effect sizes are given as the matched-pairs rank-biserial
correlation. The same results are also written as standalone CSVs in `output/`.

### Per-run data export

The same analysis step also writes machine-readable per-run data, so every statistic
in the report can be recomputed without re-running the experiment:

- **`per_run_min_fitness.csv`** — one row per (function, dimension, saturation,
  strategy, run) with the run's minimum fitness and stop generation. This is the raw
  material behind every significance statistic, produced by the same loader the tests
  use, so it is traceable by construction rather than by transcription.
- **`per_run_summary_by_comparison.csv`** — per (function × dimension × baseline):
  median and mean minimum fitness for each strategy, the Diversity-vs-baseline win
  rate, tie count, and tail counts above a fixed threshold.
- **`significance_wilcoxon_export.csv`** / **`significance_friedman_posthoc_export.csv`**
  — the significance tables with reviewer-facing column names
  (`function, variables, baseline, N, W, p_raw, p_holm, r, significant`).

When reproducing the statistics from `per_run_min_fitness.csv`, read it with
`pd.read_csv(path, float_precision="round_trip")`. Pandas' default parser is off by
up to one ULP, which is numerically irrelevant but flips exact ties on functions where
two strategies reach the same optimum, and therefore perturbs the Wilcoxon *W*.

These exports run automatically as part of every experiment. To regenerate them for a
session that has already finished — without repeating the run:

```bash
python -m research_experiments.utils.export_run_level_data --session results/<timestamp>
```

## Requirements

- Python 3.12 or higher
- pygad==3.5.0
- python-docx==1.2.0
- pandas==2.3.3
- numpy==1.26.4
- scipy==1.17.1
- cmaes==0.13.1
- gadapt==0.5.2
- matplotlib==3.11.2

Supported platforms: macOS, Linux (via `run`) and Windows (via `run.ps1`).
The Windows launcher requires Windows PowerShell 5.1 or PowerShell 7+, both of which
ship with or are readily available on modern Windows.

Install all dependencies:

```bash
pip install -r requirements.txt
```

## License

This project is licensed under the MIT License. See the LICENSE file for more details.

