"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the NON-SEPARABLE
benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted,
with a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_random_config auto` chooses it instead of
non_separable_functions when a non-separable function that is not rotated runs with 20 variables (see config_selection); with other numbers
of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-nonseparable-20d-2000-shifted-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the mutation probability were tuned), with 8 runs per function and trial, started from the best configurations of the
earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8
x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 167, the best of the three configurations validated (-2.99 to
-3.57). All of the 20 best trials used the blending crossover and the roulette wheel selection of the experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -3.57 for this configuration, -3.39 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -3.10 for non_separable_functions (tuned for 50 variables and 800 evaluations per
variable) and -0.19 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probability 0.1); better than the common settings on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with
5 functions). Mean log10 gap per function:

    function                      common       50-variable replaced    this configuration
    Rosenbrock                    -0.64        -2.01       -1.90       -2.11   (about 0.014: not solved)
    Ackley                        -1.70        -8.79       -8.56       -8.65
    Griewank                      -2.03        -5.40       -7.38       -7.45   (solved in most runs)
    Schwefel 1.2                  +2.79        +0.86       +0.94       +0.42   (about 2.6: not solved)
    Expanded Schaffer F6          +0.64        -0.17       -0.06       -0.07   (about 0.74: not solved)

WEAK EVIDENCE of a gain over the replaced configuration: the difference is mainly Schwefel 1.2, which neither solves (this one stops at
about 3, the replaced one at about 10); on the other four functions the two are about equal. Ackley is solved in (nearly) every run,
Griewank in most; Rosenbrock (about 0.01) and Expanded Schaffer F6 are not solved.

Compared with the replaced configuration, the population is smaller (73 against 94), the elite (48 % against 75 %) and the mating pool (53 %
against 61 %) too, the blending a little narrower (alpha 0.59 against 0.65) and the mutation probability lower (0.0021 against 0.0061, about
one gene in 23 offspring at 20 variables).

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=73,
    keep_elitism_percentage=48.23,
    parents_percentage=52.81,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5929,
    mutation_probability=0.002141,
)
