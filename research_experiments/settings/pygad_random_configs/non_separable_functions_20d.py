"""
PyGAD with random mutation, optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with the CEC standard budget of 10,000 evaluations per variable
(200,000 evaluations). `--pygad_random_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20
variables (see config_selection); with other numbers of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-nonseparable-20d-shifted-target of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and
the mutation probability were tuned), started from non_separable_functions, with 8 runs per function and trial. The score was the
FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not
keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 158, the best of the three configurations
validated (-5.24 to -5.51).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -5.51 for this configuration, -4.92 for
non_separable_functions (tuned for 50 variables and 800 evaluations per variable) and -1.09 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability 0.1); better than the common settings
on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean log10 gap per function:

    function                      common settings     non_separable_functions     this configuration
    Rosenbrock                    -1.68               -2.02                       -2.31   (about 0.01: not solved)
    Ackley                        -2.51               -9.13                       -8.90
    Griewank                      -3.04               -5.61                       -7.71
    Schwefel 1.2                  +2.01               -7.28                       -8.05
    Expanded Schaffer F6          -0.25               -0.54                       -0.57   (about 0.2: not solved)

Against non_separable_functions most of the gain is on Griewank, where a run either reaches 1e-8 or stops in a local minimum near 0.01, so
with 10 runs it depends on a few runs. On Schwefel 1.2 it gets closer (median gap 8.9e-9 against 4.9e-8); Ackley is solved a little slower.

Compared with non_separable_functions, the population is larger (94 against 58), the mating pool larger (61 % against 40 %) and the
mutation probability twice as high (0.0061 against 0.0030); the elite (75 %) and the blending (alpha 0.65) are close to the earlier ones.
The mutation operator itself (replacement by a uniform random value) is the one of the experiments; only its probability was tuned.

Not validated for other numbers of variables, other budgets or rotated functions. The population (94) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=94,
    keep_elitism_percentage=74.6,
    parents_percentage=60.51,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.6469,
    mutation_probability=0.006087,
)
