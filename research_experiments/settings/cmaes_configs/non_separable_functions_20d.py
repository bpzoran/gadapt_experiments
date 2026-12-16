"""
CMA-ES optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded
Schaffer F6 (use cases 5 7 8 13 14), shifted, with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations).
`--cmaes_config auto` chooses it when a non-separable function runs with 20 variables (see config_selection); CMA-ES has no
non_separable_functions configuration, so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-nonseparable-20d-shifted-target of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per
function and trial. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of
1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 27, the best of
the three configurations validated (-7.54 to -7.58).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -7.58 for this configuration, -7.26 for the
common settings (population 64, sigma 0.3), -7.56 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3) and
-7.33 for the configuration tuned for 50 variables and 800 evaluations per variable (population 45, sigma 0.41); better than the common
settings on 4 of the 5 functions (Wilcoxon p = 0.125):

    function                      common settings     cmaes defaults     this configuration
    Rosenbrock                    -9.21               -9.59              -9.63
    Ackley                        -9.13               -9.60              -9.61
    Griewank                      -9.30               -9.62              -9.73
    Schwefel 1.2                  -9.21               -9.58              -9.61
    Expanded Schaffer F6          +0.55               +0.60              +0.68   (median gap 3.4 -> 4.8: not solved by any)

Every run reached 1e-8 on the first four functions; this configuration gets there about 2.5 times faster than the common settings. What
matters is the SMALL population (all three validated configurations had 8 to 11): the defaults of the cmaes package, population 12, do
just as well, so this file mainly replaces the common population of 64. On Expanded Schaffer F6 the small population is a little worse,
but no setting solves it.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=8,
    sigma_fraction=0.3997,
)
