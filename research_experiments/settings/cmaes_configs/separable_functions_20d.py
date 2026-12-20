"""
CMA-ES optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and
Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations). `--cmaes_config auto` chooses
it instead of separable_functions when a separable function runs with 20 variables (see config_selection); with other numbers of variables
auto keeps separable_functions.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-separable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per
function and trial, started from the best configurations of the earlier search with 10,000 evaluations per variable. The score was the
AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap.
This is trial 49, the best of the three configurations validated (-6.31 to -6.75).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.75 for this configuration, -6.62 for the common
settings (population 64, sigma 0.3), -6.30 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3), -6.45 for
separable_functions (tuned for 50 variables) and -6.91 for the configuration it replaced (population 24, sigma 0.14, tuned for 10,000
evaluations per variable). Mean log10 gap per function:

    function                      common settings     replaced (10,000/variable)     this configuration
    Sphere                        -8.94               -9.26                          -9.30
    Rastrigin                     +0.64               +0.82                          +0.72    (about 5: not solved)
    Styblinski-Tang               -7.59               -8.48                          -7.57
    High-Conditioned Elliptic     -8.36               -8.49                          -8.50
    Levy                          -8.84               -9.11                          -9.09

NO EVIDENCE of a gain. CMA-ES solves Sphere, High-Conditioned Elliptic and Levy with any of these settings, and a smaller population only
gets there a little faster; it does not solve Rastrigin. The differences of the means come from Styblinski-Tang, where a run either finds
the global minimum or stops in a local one, so with 10 runs the mean counts a few runs: the configuration it replaced is ahead there, and
so in the mean, without being better on the other functions. Better than the common settings on 3 of the 5 functions (Wilcoxon p = 0.31).

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=22,
    sigma_fraction=0.3585,
)
