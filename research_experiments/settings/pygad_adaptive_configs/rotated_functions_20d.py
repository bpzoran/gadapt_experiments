"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable functions (use cases 4 5 6 7 8 11 13 14 15 16,
--function_transform shifted_rotated), with a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_adaptive_config auto`
chooses it instead of rotated_functions when a rotated function runs with 20 variables (see config_selection); with other numbers of
variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-all-20d-2000-shifted-rotated-blend-area of
gadapt_hyperparameter_optimization, 30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection,
the crossover type and its parameters, and the two mutation probabilities were tuned), with 4 runs per function and trial, started from the
best configurations of the earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of
1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to
[1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 148, the best of the three
configurations validated (-1.34 to -1.80). All of the 20 best trials used the blending crossover and the roulette wheel selection of the
experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -1.80 for this configuration, -0.22 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -1.81 for rotated_functions (tuned for 50 variables and 800 evaluations per
variable) and +1.02 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probabilities 0.6 and 0.1); better than the common settings on all 10 functions (Wilcoxon p = 0.00195). Mean log10 gap
per function:

    function                      common       50-variable replaced    this configuration
    Sphere                        -1.94        -8.57       -4.92       -8.59
    Rastrigin                     +2.06        +1.65       +2.04       +1.66   (about 51: not solved)
    Styblinski-Tang               +1.48        -3.47       -0.91       -0.45   (about 28: not solved)
    High-Conditioned Elliptic     +6.94        +6.47       +6.92       +6.64   (about 4e+06: not solved)
    Levy                          -0.52        -2.79       -2.76       -2.90   (about 0.002: not solved)
    Rosenbrock                    -0.23        -1.69       -0.92       -1.94   (about 0.018: not solved)
    Ackley                        -0.78        -8.05       -2.47       -8.37
    Griewank                      -0.76        -5.01       -2.71       -7.14   (median gap 9.5e-08)
    Schwefel 1.2                  +3.05        +2.50       +2.67       +2.18   (about 1.6e+02: not solved)
    Expanded Schaffer F6          +0.92        +0.88       +0.90       +0.89   (about 7.9: not solved)

The replaced configuration (population 230) is far too slow with 2,000 evaluations per variable. WEAK EVIDENCE against rotated_functions,
which is as good in the mean (-1.81): this one is better on Griewank, Ackley and Schwefel 1.2, that one on Styblinski-Tang. Sphere and
Ackley are solved in (nearly) every run, Griewank in fewer than half (median gap 1e-7).

Compared with the replaced configuration, the population is much smaller (81 against 230), the elite larger (57 % against 27 %), the mating
pool larger (80 % against 54 %), the blending about the same (alpha 0.55 against 0.49) and the mutation probabilities 0.12 for the offspring
worse than the average and 0.0022 for the others (against 0.26 and 0.0050).

Not validated for other numbers of variables or other budgets. The population differs from the common one (--population_size, 64), so PyGAD
does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=81,
    keep_elitism_percentage=56.85,
    parents_percentage=80.47,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5488,
    mutation_probability_low_quality=0.1226,
    mutation_probability_high_quality=0.002212,
)
