"""
CMA-ES optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 2 VARIABLES: the ten scalable functions (use cases 4 5
6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable (4,000 evaluations).
`--cmaes_config auto` chooses it when a rotated function runs with 2 variables (see config_selection); CMA-ES has no rotated_functions
configuration, so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-all-2d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 4 runs per
function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the
configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x
A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 85, the best of the three configurations validated (-7.67 to -7.91).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -7.91 for this configuration, -7.64 for the 20-variable
configuration rotated_functions_20d (trial 52), -7.72 for the defaults of the cmaes package as chosen at 20 variables (population 12, sigma
0.3; at 2 variables the package would choose 6), -7.55 for the configuration tuned for 50 variables and -7.43 for the common settings
(population 64, sigma 0.3); better than the baseline on 8 of the 10 functions (Wilcoxon p = 9.8e-03). Mean log10 gap per function:

    function                     baseline     20-var       library      50-var       this
    Sphere                       -9.10        -9.30        -9.41        -9.14        -9.49
    Rastrigin                    -8.65        -8.76        -8.52        -7.87        -8.64
    Styblinski-Tang              -8.86        -9.15        -9.27        -8.94        -9.37
    High-Conditioned Elliptic    -8.58        -8.85        -8.95        -8.67        -8.99
    Levy                         -9.11        -9.31        -9.42        -9.12        -9.49
    Rosenbrock                   -9.14        -9.33        -9.47        -9.17        -9.50
    Ackley                       -7.94        -8.24        -9.08        -8.42        -9.19
    Griewank                     -2.14        -2.69        -2.24        -3.47        -3.29   (median gap 7e-03: not solved in most runs)
    Schwefel 1.2                 -8.86        -9.07        -9.19        -8.91        -9.28
    Expanded Schaffer F6         -1.94        -1.72        -1.71        -1.77        -1.84   (median gap 2e-02: not solved in most runs)

CMA-ES has no rotated_functions configuration, so for 2 variables auto chose the common settings before: the baseline here. Better than it
on 8 of the 10 functions (Wilcoxon p = 0.0098), but by small margins: every configuration compared here solves eight functions in most runs
and none Griewank or Expanded Schaffer F6 (median gaps 7e-3 and 2e-2), and this one is a little faster on the eight. Against the defaults
of the cmaes package (-7.73) the difference (0.18) is mostly Griewank, where a few more runs get close; that can be luck.

A small population of 8 (the IPOP restarts double it) and a wide initial step of 0.48 of the range.

Not validated for other numbers of variables, other budgets. The population differs from the common one (--population_size, 64), so CMA-ES
does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=8,
    sigma_fraction=0.4848,
)
