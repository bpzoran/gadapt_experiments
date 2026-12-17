"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable functions (use cases 4 5 6 7 8 11 13 14 15 16,
--function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations).
`--pygad_adaptive_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-all-20d-shifted-rotated-target of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and
the two mutation probabilities were tuned), started from rotated_functions, with 4 runs per function and trial. The score was the
FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not
keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 138, the best of the three configurations
validated (-2.76 to -2.99).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -2.99 for this configuration, -2.60 for
rotated_functions (tuned for 50 variables and 800 evaluations per variable) and +0.19 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probabilities (0.6, 0.1)); better than the common
settings on 9 of the 10 functions (Wilcoxon p = 0.006). Mean log10 gap per function:

    function                      common settings     rotated_functions     this configuration
    Sphere                        -4.31               -8.96                 -8.54
    Rastrigin                     +1.39               +1.23                 +1.63    (about 80: not solved)
    Styblinski-Tang               +1.47               -3.71                 -4.60    (median gap 7.1 -> 3.8e-9)
    High-Conditioned Elliptic     +6.50               +6.10                 +5.81    (about 6e5: not solved)
    Levy                          -1.24               -4.84                 -6.95
    Rosenbrock                    -1.35               -2.09                 -2.00    (about 0.01: not solved)
    Ackley                        -1.99               -8.70                 -8.28
    Griewank                      -1.99               -6.82                 -8.23
    Schwefel 1.2                  +2.50               +0.98                 +0.34    (about 2: not solved)
    Expanded Schaffer F6          +0.90               +0.81                 +0.88    (about 8: not solved)

A SMALL GAIN against rotated_functions (0.39 in the mean): better on Styblinski-Tang, Levy and Griewank, where a run either reaches 1e-8
or stops in a local minimum, so with 10 runs it depends on a few runs; Sphere and Ackley are solved a little slower and Rastrigin is
worse.

Compared with rotated_functions, the population is much larger (230 against 98) with a much smaller elite (27 % against 58 %); the mating
pool (54 %), the blending (alpha 0.49) and the two mutation probabilities (0.26 and 0.0050 against 0.24 and 0.0025) are close to the
earlier ones. The mutation operator itself (replacement by a uniform random value) is the one of the experiments; only its probabilities
were tuned.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population (230) differs from the
common one (--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=230,
    keep_elitism_percentage=26.84,
    parents_percentage=53.8,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.486,
    mutation_probability_low_quality=0.2625,
    mutation_probability_high_quality=0.004979,
)
