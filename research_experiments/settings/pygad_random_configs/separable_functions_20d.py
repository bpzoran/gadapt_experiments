"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the SEPARABLE benchmark
functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with
a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_random_config auto` chooses it instead of separable_functions when
a separable function runs with 20 variables (see config_selection); with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-separable-20d-2000-shifted-blend-area of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its parameters,
and the mutation probability were tuned), with 8 runs per function and trial, started from the best configurations of the earlier search
with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0
to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run
that does not reach 1e-8 keeps its final gap. This is trial 35, the best of the three configurations validated (-7.90 to -8.67). All of the
20 best trials used the blending crossover and the roulette wheel selection of the experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.67 for this configuration, -8.02 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -6.73 for separable_functions (tuned for 50 variables and 800 evaluations per
variable) and -1.01 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probability 0.1); better than the common settings on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with
5 functions). Mean log10 gap per function:

    function                      common       50-variable replaced    this configuration
    Sphere                        -3.17        -8.96       -8.99       -8.91
    Rastrigin                     +1.09        +0.57       -4.89       -8.32
    Styblinski-Tang               -2.20        -8.24       -8.79       -8.75
    High-Conditioned Elliptic     +2.31        -8.25       -8.62       -8.52
    Levy                          -3.10        -8.76       -8.83       -8.86

The gain over the replaced configuration is on Rastrigin, which this one solves in nearly every run (mean log10 -8.32) and the replaced one
in at least half of them (median below 1e-8, mean log10 -4.89); on the other four functions both solve (nearly) every run, the replaced one
a little sooner.

Compared with the replaced configuration, the population is smaller (18 against 33), the blending wider (alpha 0.99, nearly the end of the
range, against 0.78) and the mutation probability higher (0.012 against 0.0076, about one gene in four offspring at 20 variables); the elite
(74 %) and the mating pool (42 %) are about the same.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=18,
    keep_elitism_percentage=73.81,
    parents_percentage=41.92,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.9915,
    mutation_probability=0.01214,
)
