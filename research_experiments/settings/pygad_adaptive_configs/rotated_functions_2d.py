"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
benchmark functions when they are SHIFTED AND ROTATED, with 2 VARIABLES: the ten scalable functions (use cases 4 5 6 7 8 11 13 14 15 16,
--function_transform shifted_rotated), with a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_adaptive_config auto`
chooses it instead of rotated_functions when a rotated function runs with 2 variables (see config_selection); with other numbers of
variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-all-2d-2000-shifted-rotated-blend-area of
gadapt_hyperparameter_optimization, 30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection,
the crossover type and its parameters, and the two mutation probabilities were tuned), with 4 runs per function and trial, started from the
best configurations validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables
before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its
convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get
there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 158, the best of the three
configurations validated (-5.30 to -5.76).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -5.76 for this configuration, -5.22 for the 20-variable
configuration rotated_functions_20d (trial 148), -4.86 for what auto chose for 2 variables before (rotated_functions) and -5.27 for the
common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probabilities 0.6 and 0.1); better than the baseline on 9 of the 10 functions (Wilcoxon p = 0.027). Mean log10 gap per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -8.71        -8.66        -8.60        -8.80
    Rastrigin                    -5.07        -4.10        -2.90        -5.95
    Styblinski-Tang              -8.51        -8.48        -8.43        -8.64
    High-Conditioned Elliptic    +2.47        +2.54        +1.81        +2.84   (median gap 9e+02: not solved in most runs)
    Levy                         -8.28        -8.59        -8.04        -8.43
    Rosenbrock                   -5.55        -6.19        -5.60        -5.73   (median gap 1e-05: not solved in most runs)
    Ackley                       -6.01        -6.14        -5.46        -8.46
    Griewank                     -2.92        -2.35        -2.02        -3.56   (median gap 9e-03: not solved in most runs)
    Schwefel 1.2                 -8.37        -8.17        -7.64        -8.52
    Expanded Schaffer F6         -1.71        -2.03        -1.71        -2.38   (median gap 2e-02: not solved in most runs)

Better than what auto chose before (rotated_functions, -4.86) on most functions, mostly through Rastrigin (-5.95 against -2.90: most runs
now reach the global minimum, median 4e-9) and Ackley; better than the baseline on 9 of the 10 functions (Wilcoxon p = 0.027). The rotated
High-Conditioned Elliptic, Griewank and Expanded Schaffer F6 are solved by no configuration compared here. The other two validated
configurations (-5.30, -5.41) are only a little better than the baseline, so part of the margin may be luck.

A population of 48, of which 42 % are kept; 75 % of it mating, chosen by the roulette wheel; blending crossover with alpha 0.42; a mutation
probability of 0.16 per gene for the offspring worse than the average and 0.003 for the others.

Not validated for other numbers of variables, other budgets. The population differs from the common one (--population_size, 64), so PyGAD
does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=48,
    keep_elitism_percentage=41.94,
    parents_percentage=74.65,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.4227,
    mutation_probability_low_quality=0.1649,
    mutation_probability_high_quality=0.002963,
)
