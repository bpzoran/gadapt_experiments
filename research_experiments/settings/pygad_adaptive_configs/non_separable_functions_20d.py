"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8
13 14), shifted, with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations). `--pygad_adaptive_config auto`
chooses it instead of non_separable_functions when a non-separable function runs with 20 variables (see config_selection); with other
numbers of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-nonseparable-20d-shifted-target of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and
the two mutation probabilities were tuned), started from non_separable_functions, with 8 runs per function and trial. The score was the
FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not
keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 139, the best of the three configurations
validated (-4.42 to -4.77).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -4.77 for this configuration, -4.22 for
non_separable_functions (tuned for 50 variables and 800 evaluations per variable) and -0.73 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probabilities (0.6, 0.1)); better than the common
settings on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean log10 gap per function:

    function                      common settings     non_separable_functions     this configuration
    Rosenbrock                    -1.21               -2.13                       -1.68   (about 0.03: not solved)
    Ackley                        -2.49               -8.81                       -8.81
    Griewank                      -2.53               -7.55                       -5.40
    Schwefel 1.2                  +2.50               -2.14                       -7.40
    Expanded Schaffer F6          +0.10               -0.45                       -0.55   (about 0.2: not solved)

MIXED against non_separable_functions: the gain is Schwefel 1.2, which non_separable_functions does not solve at 20 variables (median gap
8.7e-3) and this configuration does (median 2.2e-8). It is worse on Rosenbrock and on Griewank (where a run either reaches 1e-8 or stops in
a local minimum near 0.01, so with 10 runs it depends on a few runs).

Compared with non_separable_functions, the population is half as large (31 against 62), the elite larger (76 % against 65 %), the mating
pool larger (59 % against 39 %) and the blending wider (alpha 0.84 against 0.58); the two mutation probabilities are close to the earlier
ones. The mutation operator itself (replacement by a uniform random value) is the one of the experiments; only its probabilities were tuned.

Not validated for other numbers of variables, other budgets or rotated functions. The population (31) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=31,
    keep_elitism_percentage=75.73,
    parents_percentage=58.95,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.8447,
    mutation_probability_low_quality=0.03036,
    mutation_probability_high_quality=0.003204,
)
