"""
PyGAD with random mutation, optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations
per variable (200,000 evaluations). `--pygad_random_config auto` chooses it instead of rotated_functions when a rotated function runs with
20 variables (see config_selection); with other numbers of variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-all-20d-shifted-rotated-target of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and
the mutation probability were tuned), started from rotated_functions, with 4 runs per function and trial. The score was the FIXED-TARGET
score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final
gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 154, the best of the three configurations validated (-3.18 to
-3.47).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -3.47 for this configuration, -2.29 for
rotated_functions (tuned for 50 variables and 800 evaluations per variable) and -0.28 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability 0.1); better than the common settings
on 9 of the 10 functions (Wilcoxon p = 0.014). Mean log10 gap per function:

    function                      common settings     rotated_functions     this configuration
    Sphere                        -4.91               -9.32                 -9.10
    Rastrigin                     +1.27               +1.28                 +1.21    (about 16: not solved)
    Styblinski-Tang               -0.02               +1.59                 +0.46    (about 32: not solved)
    High-Conditioned Elliptic     +6.59               +5.75                 +5.66    (about 5e5: not solved)
    Levy                          -2.32               -3.98                 -7.14
    Rosenbrock                    -1.73               -1.81                 -1.94    (about 0.01: not solved)
    Ackley                        -2.47               -8.40                 -8.85
    Griewank                      -2.26               -6.23                 -8.90
    Schwefel 1.2                  +2.26               -2.54                 -6.86    (median gap 0.025 -> 2.3e-7)
    Expanded Schaffer F6          +0.84               +0.73                 +0.78    (about 6: not solved)

Against rotated_functions the gain is on Schwefel 1.2, Levy and Griewank; the five functions that neither solves stay about the same.

Compared with rotated_functions, the population is larger (117 against 80) and nearly the whole population mates (98 % against 56 %); the
elite (71 %), the blending (alpha 0.62) and the mutation probability (0.0029) are close to the earlier ones. The mutation operator itself
(replacement by a uniform random value) is the one of the experiments; only its probability was tuned.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population (117) differs from the
common one (--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=117,
    keep_elitism_percentage=71.4,
    parents_percentage=98.16,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.6236,
    mutation_probability=0.002915,
)
