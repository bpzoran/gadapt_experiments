"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
NON- SEPARABLE benchmark functions with 2 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8
13 14), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_adaptive_config auto` chooses it instead of
non_separable_functions when a non-separable function that is not rotated runs with 2 variables (see config_selection); with other numbers
of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-nonseparable-2d-2000-shifted-blend-area of
gadapt_hyperparameter_optimization, 30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection,
the crossover type and its parameters, and the two mutation probabilities were tuned), with 8 runs per function and trial, started from the
best configurations validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables
before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its
convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get
there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 56, the best of the three
configurations validated (-5.04 to -5.31).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -5.31 for this configuration, -4.94 for the 20-variable
configuration non_separable_functions_20d (trial 132), -5.17 for what auto chose for 2 variables before (non_separable_functions) and -4.54
for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probabilities 0.6 and 0.1); better than the baseline on 4 of the 5 functions (Wilcoxon p = 0.19). Mean log10 gap per function:

    function                baseline     20-var       auto 2-var   this
    Rosenbrock              -4.63        -4.42        -4.77        -5.55   (median gap 3e-05: not solved in most runs)
    Ackley                  -6.33        -8.50        -8.12        -8.62
    Griewank                -2.48        -1.82        -2.55        -1.98   (median gap 1e-02: not solved in most runs)
    Schwefel 1.2            -7.47        -7.27        -8.46        -8.60
    Expanded Schaffer F6    -1.78        -2.70        -1.94        -1.81   (median gap 2e-02: not solved in most runs)

WEAK EVIDENCE. Better than what auto chose before (non_separable_functions, -5.17) on 3 of the 5 functions (Rosenbrock, Ackley, Schwefel
1.2) and worse on Griewank and Expanded Schaffer F6; Rosenbrock, Griewank and Expanded Schaffer F6 are not solved in most runs by any of
them (median gaps 1e-5 to 2e-2). The other two validated configurations (-5.04) are below what auto chose before.

A population of 30, of which 66 % are kept; 63 % of it mating, chosen by the roulette wheel; blending crossover with alpha 1.0 (the end of
the range); a mutation probability of 0.026 per gene for the offspring worse than the average and 0.004 for the others.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=30,
    keep_elitism_percentage=65.83,
    parents_percentage=62.79,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.995,
    mutation_probability_low_quality=0.02594,
    mutation_probability_high_quality=0.003976,
)
