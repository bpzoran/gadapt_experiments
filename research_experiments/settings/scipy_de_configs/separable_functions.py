"""
SciPy Differential Evolution optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (40,000
evaluations). `--scipy_de_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-separable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 30 random
start trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 8 runs per function and trial,
started from the best configurations of the earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that
reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so
far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 3, the best
of the three configurations validated (-8.40 to -8.81).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.81 for this configuration, -8.82 for the
configuration it replaced (rand1exp, mutation (0.133, 0.529), recombination 0.33, tuned for 10,000 evaluations per variable), -7.71 for
the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1: a population of 20), -5.55 for the configuration
tuned for 50 variables and -1.38 for the defaults of SciPy (best1bin, popsize 15); better than the baseline on 4 of the 5 functions
(Wilcoxon p = 0.125; on the fifth they are equal to two decimals). Mean log10 gap per function:

    function                      baseline     replaced (10,000/variable)     this configuration
    Sphere                        -8.96        -8.98                          -8.96
    Rastrigin                     -4.25        -8.67                          -8.68
    Styblinski-Tang               -7.84        -8.87                          -8.86
    High-Conditioned Elliptic     -8.61        -8.63                          -8.61
    Levy                          -8.89        -8.96                          -8.94

It is as good as the configuration it replaced: both solve every function, and the gain over the baseline is on Rastrigin and
Styblinski-Tang, which the baseline does not always solve. What matters is a low recombination (0.12 here, 0.33 in the replaced
configuration), which suits separable functions, with rand1exp (the exponential crossover changes a run of consecutive variables) and a
small mutation factor. The search stopped at popsize = 1, the lowest value allowed (a population of 20 at 20 variables).

Not validated for other numbers of variables, other budgets or rotated functions; popsize is a multiplier of the number of variables. The
population differs from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="rand1exp",
    mutation_low=0.1547,
    mutation_high=0.5256,
    recombination=0.1173,
)
