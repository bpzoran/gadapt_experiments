"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the NON-SEPARABLE
benchmark functions with 2 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted,
with a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_random_config auto` chooses it instead of
non_separable_functions when a non-separable function that is not rotated runs with 2 variables (see config_selection); with other numbers
of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-nonseparable-2d-2000-shifted-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the mutation probability were tuned), with 8 runs per function and trial, started from the best configurations validated
with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables before. The score was the AREA
score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of
the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get there the faster one scores lower;
a run that does not reach 1e-8 keeps its final gap. This is trial 144, the best of the three configurations validated (-5.75 to -5.86).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -5.86 for this configuration, -5.74 for the 20-variable
configuration non_separable_functions_20d (trial 167), -5.64 for what auto chose for 2 variables before (non_separable_functions) and -5.80
for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probability 0.1); better than the baseline on 2 of the 5 functions (Wilcoxon p = 1). Mean log10 gap per function:

    function                baseline     20-var       auto 2-var   this
    Rosenbrock              -6.13        -4.84        -5.70        -5.46   (median gap 4e-06: not solved in most runs)
    Ackley                  -8.59        -8.57        -8.74        -8.54
    Griewank                -4.37        -4.00        -3.27        -4.90   (median gap 1e-03: not solved in most runs)
    Schwefel 1.2            -7.38        -8.63        -8.56        -8.61
    Expanded Schaffer F6    -2.53        -2.64        -1.92        -1.78   (median gap 2e-02: not solved in most runs)

NO EVIDENCE of a gain. Every configuration compared here, the baseline included, scores between -5.6 and -5.9: all of them solve Ackley and
Schwefel 1.2 in most runs and none Rosenbrock, Griewank or Expanded Schaffer F6 (median gaps from 1e-6 to 2e-2), and which one is ahead on
those three changes from configuration to configuration. Better than the baseline on only 2 of the 5 functions. It replaces what auto chose
before (non_separable_functions, -5.64) only because its mean is a little better.

A population of 71, of which 38 % are kept; 70 % of it mating, chosen by the roulette wheel; blending crossover with alpha 0.57; a mutation
probability of 0.014 per gene.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=71,
    keep_elitism_percentage=37.69,
    parents_percentage=69.94,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.5666,
    mutation_probability=0.01355,
)
