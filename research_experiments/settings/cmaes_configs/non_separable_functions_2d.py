"""
CMA-ES optimized for the NON-SEPARABLE benchmark functions with 2 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded
Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations). `--cmaes_config auto`
chooses it when a non-separable function runs with 2 variables (see config_selection); CMA-ES has no non_separable_functions configuration,
so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-nonseparable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per
function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the
configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x
A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 66, the best of the three configurations validated (-6.27 to -6.86).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.86 for this configuration, -6.53 for the 20-variable
configuration non_separable_functions_20d (trial 31), -6.39 for the defaults of the cmaes package as chosen at 20 variables (population 12,
sigma 0.3; at 2 variables the package would choose 6), -6.12 for the configuration tuned for 50 variables and -6.21 for the common settings
(population 64, sigma 0.3); better than the baseline on 4 of the 5 functions (Wilcoxon p = 0.12). Mean log10 gap per function:

    function                baseline     20-var       library      50-var       this
    Rosenbrock              -9.08        -9.51        -9.40        -9.17        -9.43
    Ackley                  -8.36        -9.07        -8.85        -8.02        -8.83
    Griewank                -2.72        -2.66        -2.46        -2.75        -4.91   (median gap 1e-03: not solved in most runs)
    Schwefel 1.2            -8.85        -9.26        -9.20        -8.91        -9.20
    Expanded Schaffer F6    -2.04        -2.16        -2.06        -1.76        -1.96   (median gap 2e-02: not solved in most runs)

CMA-ES has no non_separable_functions configuration, so for 2 variables auto chose the common settings before: the baseline here. WEAK
EVIDENCE. Rosenbrock, Ackley and Schwefel 1.2 are solved in most runs by every configuration, and Griewank and Expanded Schaffer F6 by none
(median gaps 1e-3 to 2e-2). The whole gain is Griewank (mean log10 -4.91 against -2.0 to -2.8 for the others), where more runs of this
configuration get close; with 10 runs that can be luck: the other two validated configurations (-6.27, -6.37) are no better than the
defaults of the cmaes package.

A population of 12 (the IPOP restarts double it) and a wide initial step of 0.44 of the range.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=12,
    sigma_fraction=0.4405,
)
