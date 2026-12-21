"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the benchmark functions
when they are SHIFTED AND ROTATED, with 2 VARIABLES: the ten scalable functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform
shifted_rotated), with a budget of 2,000 evaluations per variable (4,000 evaluations). `--pygad_random_config auto` chooses it instead of
rotated_functions when a rotated function runs with 2 variables (see config_selection); with other numbers of variables auto keeps
rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-all-2d-2000-shifted-rotated-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the mutation probability were tuned), with 4 runs per function and trial, started from the best configurations validated
with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for 2 variables before. The score was the AREA
score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of
the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs that both get there the faster one scores lower;
a run that does not reach 1e-8 keeps its final gap. This is trial 162, the best of the three configurations validated (-5.94 to -6.29).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.29 for this configuration, -5.53 for the 20-variable
configuration rotated_functions_20d (trial 141), -5.94 for what auto chose for 2 variables before (rotated_functions) and -5.76 for the
common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation
probability 0.1); better than the baseline on 5 of the 10 functions (Wilcoxon p = 0.28). Mean log10 gap per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -8.95        -8.66        -8.95        -8.86
    Rastrigin                    -5.61        -6.28        -6.82        -8.49
    Styblinski-Tang              -8.80        -8.48        -8.77        -8.70
    High-Conditioned Elliptic    +2.26        +1.85        +2.49        +1.58   (median gap 5e+01: not solved in most runs)
    Levy                         -8.89        -8.60        -8.89        -8.84
    Rosenbrock                   -5.13        -6.56        -6.76        -6.40   (median gap 1e-07: not solved in most runs)
    Ackley                       -8.58        -6.19        -8.60        -8.51
    Griewank                     -3.25        -2.12        -2.82        -4.22   (median gap 4e-03: not solved in most runs)
    Schwefel 1.2                 -8.19        -8.31        -8.53        -8.58
    Expanded Schaffer F6         -2.43        -1.98        -1.71        -1.89   (median gap 2e-02: not solved in most runs)

WEAK EVIDENCE. Better than what auto chose before (rotated_functions, -5.94) mostly through Rastrigin (fewer runs in a local minimum: -8.49
against -6.82), Griewank and the rotated High-Conditioned Elliptic, which no PyGAD configuration solves (gaps of 1e1 to 1e3); a little
slower on the functions all of them solve. Better than the baseline on only 5 of the 10 functions.

A large population of 137, of which 68 % are kept; 72 % of it mating, chosen by the roulette wheel; blending crossover with a small alpha
of 0.072; a mutation probability of 0.018 per gene.

Not validated for other numbers of variables, other budgets. The population differs from the common one (--population_size, 64), so PyGAD
does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=137,
    keep_elitism_percentage=68.29,
    parents_percentage=71.76,
    parent_selection="roulette_wheel",
    crossover_type="blend",
    blend_alpha=0.07219,
    mutation_probability=0.0182,
)
