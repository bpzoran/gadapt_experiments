"""
CMA-ES optimized for the SEPARABLE benchmark functions with 2 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and
Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations). `--cmaes_config auto` chooses
it instead of separable_functions when a separable function runs with 2 variables (see config_selection); with other numbers of variables
auto keeps separable_functions.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-separable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 20 random start
trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per
function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the
configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x
A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 56, the best of the three configurations validated (-8.83 to -8.92).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.92 for this configuration, -8.58 for the 20-variable
configuration separable_functions_20d (trial 49), -9.09 for the defaults of the cmaes package as chosen at 20 variables (population 12,
sigma 0.3; at 2 variables the package would choose 6), -7.54 for what auto chose for 2 variables before (separable_functions, tuned for 50
variables: population 143) and -8.83 for the common settings (population 64, sigma 0.3); better than the baseline on 4 of the 5 functions
(Wilcoxon p = 0.62). The median gap of this configuration is below 1e-8 on every function. Mean log10 gap per function:

    function                     baseline     20-var       library      auto 2-var   this
    Sphere                       -9.10        -9.27        -9.41        -8.78        -9.44
    Rastrigin                    -8.62        -6.52        -8.55        -7.05        -7.71
    Styblinski-Tang              -8.79        -9.07        -9.12        -4.88        -9.03
    High-Conditioned Elliptic    -8.57        -8.79        -8.94        -8.26        -8.96
    Levy                         -9.10        -9.24        -9.42        -8.71        -9.46

NO EVIDENCE of a gain over the defaults of the cmaes package: this configuration (population 10, sigma 0.29) is nearly the same as those
defaults (population 12, sigma 0.3), and the defaults score better (-9.09). The difference is Rastrigin, where a run either finds the
global minimum or stops in a local one, so with 10 runs the mean counts one or two runs; on the other four functions the two are within
0.1. The gain over what auto chose before (separable_functions, population 143) is clear: with a population that large CMA-ES has few
generations in 4,000 evaluations, and it stops in a local minimum of Styblinski-Tang in some runs (mean log10 -4.88).

A small population of 10 (the IPOP restarts double it) and an initial step of 0.29 of the range.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=10,
    sigma_fraction=0.2886,
)
