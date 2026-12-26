"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the SEPARABLE benchmark
functions with 2 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with
a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_random_config auto` chooses it instead of separable_functions when
a separable function runs with 2 variables (see config_selection); with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-separable-2d-2000-shifted-blend-area of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its parameters,
and the mutation probability were tuned), with 8 runs per function and trial, started from the best configurations validated with 20
variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables before. The score was the AREA score: a
run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best
gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get there the faster one scores lower; a run
that does not reach 1e-8 keeps its final gap. This is trial 179, the best of the three configurations validated (-8.48 to -9.00).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -9.00 for this configuration, -8.49 for the 20-variable
configuration separable_functions_20d (trial 35), -8.66 for what auto chose for 2 variables before (separable_functions) and -8.73 for the
common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probability 0.1); better than the baseline on all 5 functions (Wilcoxon p = 0.062). The median gap of this configuration is below 1e-8 on
every function. Mean log10 gap per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -8.95        -9.35        -9.05        -9.20
    Rastrigin                    -8.50        -6.33        -7.76        -8.79
    Styblinski-Tang              -8.78        -9.19        -8.86        -9.02
    High-Conditioned Elliptic    -8.50        -8.19        -8.60        -8.79
    Levy                         -8.93        -9.39        -9.01        -9.19

Better than what auto chose before (separable_functions, tuned for 50 variables) on all 5 functions. The gain is mostly on Rastrigin: this
configuration finds the global minimum in nearly every run (mean log10 -8.79), the 50-variable one (-7.76) and the 20-variable one (-6.33)
stop in a local minimum in some runs; on the other functions all of them solve most runs (median below 1e-8), this one a little sooner than
the 50-variable one and a little later than the 20-variable one. The other two validated configurations (-8.48, -8.90) lose some Rastrigin
runs too, so the margin on Rastrigin is partly luck of the search.

A population of 30, of which 53 % are kept; 55 % of it mating, chosen by the roulette wheel; blending crossover with alpha 0.72; a mutation
probability of 0.042 per gene.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=30,
    keep_elitism_percentage=53.11,
    parents_percentage=55.47,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.7215,
    mutation_probability=0.04211,
)
