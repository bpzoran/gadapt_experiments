"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
SEPARABLE benchmark functions with 2 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15
16), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_adaptive_config auto` chooses it instead of
separable_functions when a separable function runs with 2 variables (see config_selection); with other numbers of variables auto keeps
separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-separable-2d-2000-shifted-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the two mutation probabilities were tuned), with 8 runs per function and trial, started from the best configurations
validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables before. The score was
the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get there the faster one
scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 167, the best of the three configurations validated (-7.98
to -8.48).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.48 for this configuration, -8.07 for the 20-variable
configuration separable_functions_20d (trial 172), -8.26 for what auto chose for 2 variables before (separable_functions) and -8.31 for the
common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probabilities 0.6 and 0.1); better than the baseline on 4 of the 5 functions (Wilcoxon p = 0.62). The median gap of this configuration is
below 1e-8 on every function. Mean log10 gap per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -8.71        -9.09        -8.80        -9.00
    Rastrigin                    -7.98        -5.12        -6.73        -6.97
    Styblinski-Tang              -8.50        -8.42        -8.63        -8.75
    High-Conditioned Elliptic    -7.71        -8.60        -8.34        -8.61
    Levy                         -8.65        -9.12        -8.78        -9.08

WEAK EVIDENCE. Better than what auto chose before (separable_functions, tuned for 50 variables) on all 5 functions, but by 0.1 to 0.3, and
mostly through Rastrigin, which every configuration here loses in some runs (means from -5.1 to -7.0, though the medians are below 1e-8).
The search was noisy: the best trial of the search (trial 3) validated at -7.98, below the baseline.

A population of 24, of which 74 % are kept; 80 % of it mating, chosen by the roulette wheel; blending crossover with alpha 0.90; a mutation
probability of 0.19 per gene for the offspring worse than the average and 0.0036 for the others.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=24,
    keep_elitism_percentage=73.68,
    parents_percentage=79.51,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.9041,
    mutation_probability_low_quality=0.1907,
    mutation_probability_high_quality=0.00358,
)
