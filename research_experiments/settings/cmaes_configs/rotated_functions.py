"""
CMA-ES optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable functions (use cases 4
5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable (40,000 evaluations).
`--cmaes_config auto` chooses it when a rotated function runs with 20 variables (see config_selection); CMA-ES has no rotated_functions
configuration, so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 4 runs per
function and trial, started from the best configurations of the earlier search with 10,000 evaluations per variable. The score was the
AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap.
This is trial 52, the best of the three configurations validated (-6.73 to -6.96).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.96 for this configuration, -6.86 for the common
settings (population 64, sigma 0.3), -6.90 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3), -6.91 for
the configuration tuned for 50 variables (population 44, sigma 0.39) and -6.95 for the configuration it replaced (population 20, sigma
0.29, tuned for 10,000 evaluations per variable); better than the common settings on 7 of the 10 functions (Wilcoxon p = 0.32). Mean log10
gap per function:

    function                      common settings     this configuration
    Sphere                        -8.94               -9.34
    Rastrigin                     +0.44               +0.83    (about 7: not solved)
    Styblinski-Tang               -8.47               -7.74
    High-Conditioned Elliptic     -8.36               -8.50
    Levy                          -8.84               -9.26
    Rosenbrock                    -8.74               -9.05
    Ackley                        -8.75               -9.15
    Griewank                      -8.88               -9.28
    Schwefel 1.2                  -8.69               -9.00
    Expanded Schaffer F6          +0.70               +0.85    (about 7: not solved)

WEAK EVIDENCE. Every setting solves eight of the ten functions, and a smaller population (18) gets there a little faster; the common
settings, with their large population, are better on Rastrigin and Expanded Schaffer F6 (neither solved) and on Styblinski-Tang, where a
run either finds the global minimum or stops in a local one. The configuration it replaced and the defaults of the cmaes package are as
good.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=18,
    sigma_fraction=0.4300,
)
