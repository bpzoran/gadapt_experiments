"""
CMA-ES optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded
Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations). `--cmaes_config auto`
chooses it when a non-separable function runs with 20 variables (see config_selection); CMA-ES has no non_separable_functions
configuration, so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-nonseparable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per
function and trial, started from the best configurations of the earlier search with 10,000 evaluations per variable. The score was the
AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap.
This is trial 31, the best of the three configurations validated (-7.16 to -7.19).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -7.19 for this configuration, -6.88 for the common
settings (population 64, sigma 0.3), -7.16 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3), -6.94 for
the configuration tuned for 50 variables (population 45, sigma 0.41) and -7.18 for the configuration it replaced (population 8, sigma
0.40, tuned for 10,000 evaluations per variable); better than the common settings on 4 of the 5 functions (Wilcoxon p = 0.125). Mean
log10 gap per function:

    function                      common settings     this configuration
    Rosenbrock                    -8.76               -9.17
    Ackley                        -8.76               -9.29
    Griewank                      -8.88               -9.32
    Schwefel 1.2                  -8.69               -9.07
    Expanded Schaffer F6          +0.71               +0.89    (about 7: not solved)

Every setting solves the first four functions, so the gain is speed: a small population (8) gets to 1e-8 sooner. The configuration it
replaced, also with a population of 8, and the defaults of the cmaes package are as good; only the step size differs.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=8,
    sigma_fraction=0.4478,
)
