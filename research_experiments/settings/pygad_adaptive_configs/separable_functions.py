"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15
16), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_adaptive_config auto` chooses it instead of
separable_functions when a separable function runs with 20 variables (see config_selection); with other numbers of variables auto keeps
separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-separable-20d-2000-shifted-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the two mutation probabilities were tuned), with 8 runs per function and trial, started from the best configurations of the
earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8
x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 172, the best of the three configurations validated (-7.24 to
-7.67). All of the 20 best trials used the blending crossover and the roulette wheel selection of the experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -7.67 for this configuration, -6.82 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -6.26 for separable_functions (tuned for 50 variables and 800 evaluations per
variable) and +0.15 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probabilities 0.6 and 0.1); better than the common settings on all 5 functions (Wilcoxon p = 0.0625, the smallest
possible with 5 functions). Mean log10 gap per function:

    function                      common       50-variable replaced    this configuration
    Sphere                        -1.94        -8.25       -8.71       -8.66
    Rastrigin                     +1.53        +0.55       +0.10       -4.33   (median gap 1.8e-06)
    Styblinski-Tang               -0.44        -8.36       -8.49       -8.49
    High-Conditioned Elliptic     +3.16        -6.81       -8.36       -8.32
    Levy                          -1.54        -8.44       -8.62       -8.55

The gain over the replaced configuration is on Rastrigin, where this one comes much closer to the optimum (median gap 2e-6, against 3 for
the replaced one); the other four functions are solved in (nearly) every run by both.

Compared with the replaced configuration, the population is smaller (21 against 39), the elite smaller (77 % against 90 %), the mating pool
about the same (62 %), the blending as wide as it can be (alpha 1.0 against 0.79) and the mutation probabilities 0.042 for the offspring
worse than the average and 0.0055 for the others (against 0.069 and 0.0022).

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=21,
    keep_elitism_percentage=76.66,
    parents_percentage=61.78,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.9989,
    mutation_probability_low_quality=0.04184,
    mutation_probability_high_quality=0.0055,
)
