"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the NON-
SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13
14), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_adaptive_config auto` chooses it instead of
non_separable_functions when a non-separable function that is not rotated runs with 20 variables (see config_selection); with other numbers
of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-nonseparable-20d-2000-shifted-blend-area of
gadapt_hyperparameter_optimization, 30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection,
the crossover type and its parameters, and the two mutation probabilities were tuned), with 8 runs per function and trial, started from the
best configurations of the earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of
1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to
[1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 132, the best of the three
configurations validated (-2.39 to -3.06). All of the 20 best trials used the blending crossover and the roulette wheel selection of the
experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -3.06 for this configuration, -2.72 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -3.10 for non_separable_functions (tuned for 50 variables and 800 evaluations per
variable) and +0.39 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probabilities 0.6 and 0.1); better than the common settings on all 5 functions (Wilcoxon p = 0.0625, the smallest
possible with 5 functions). Mean log10 gap per function:

    function                      common       50-variable replaced    this configuration
    Rosenbrock                    -0.10        -2.09       -1.33       -2.05   (about 0.009: not solved)
    Ackley                        -1.15        -8.47       -8.46       -8.46
    Griewank                      -0.86        -7.23       -5.21       -6.58   (solved in most runs)
    Schwefel 1.2                  +3.22        +2.13       +1.56       +1.84   (about 65: not solved)
    Expanded Schaffer F6          +0.83        +0.18       -0.16       -0.05   (about 0.92: not solved)

WEAK EVIDENCE: better than the replaced configuration, but only as good as non_separable_functions in the mean (-3.06 against -3.10).
Against non_separable_functions it is better on Schwefel 1.2 and Expanded Schaffer F6 (neither is solved) and worse on Griewank (solved in
most runs by both, by this one in fewer); Rosenbrock (about 0.01) is not solved by any, Ackley by all.

Compared with the replaced configuration, the population is larger (46 against 31), the elite smaller (67 % against 76 %), the mating pool
the same (59 %), the blending narrower (alpha 0.70 against 0.84) and the mutation probabilities 0.063 for the offspring worse than the
average and 0.0032 for the others (against 0.030 and 0.0032).

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=46,
    keep_elitism_percentage=66.78,
    parents_percentage=59.18,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.7019,
    mutation_probability_low_quality=0.06285,
    mutation_probability_high_quality=0.003175,
)
