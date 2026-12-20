"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the benchmark functions
when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform
shifted_rotated), with a budget of 2,000 evaluations per variable (40,000 evaluations). `--pygad_random_config auto` chooses it instead of
rotated_functions when a rotated function runs with 20 variables (see config_selection); with other numbers of variables auto keeps
rotated_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-all-20d-2000-shifted-rotated-blend-area of gadapt_hyperparameter_optimization,
30 random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover type and its
parameters, and the mutation probability were tuned), with 4 runs per function and trial, started from the best configurations of the
earlier search with 10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8
x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 141, the best of the three configurations validated (-1.91 to
-2.36). All of the 20 best trials used the blending crossover and the roulette wheel selection of the experiments.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -2.36 for this configuration, -2.37 for the configuration
it replaced (tuned for 10,000 evaluations per variable), -1.68 for rotated_functions (tuned for 50 variables and 800 evaluations per
variable) and +0.48 for the common settings (population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover
(alpha 0.5), mutation probability 0.1); better than the common settings on all 10 functions (Wilcoxon p = 0.00195). Mean log10 gap per
function:

    function                      common       50-variable replaced    this configuration
    Sphere                        -3.17        -8.92       -8.71       -8.65
    Rastrigin                     +2.02        +1.34       +1.50       +1.67   (about 85: not solved)
    Styblinski-Tang               +0.57        +1.59       +0.51       -0.65   (about 14: not solved)
    High-Conditioned Elliptic     +6.75        +6.37       +6.31       +6.18   (about 1.7e+06: not solved)
    Levy                          -1.23        -3.78       -6.25       -6.01   (median gap 2.1e-06)
    Rosenbrock                    -0.84        -1.69       -1.80       -1.77   (about 0.014: not solved)
    Ackley                        -1.60        -8.09       -8.49       -8.43
    Griewank                      -1.40        -6.03       -8.54       -8.44
    Schwefel 1.2                  +2.80        +1.53       +0.88       +1.62   (about 49: not solved)
    Expanded Schaffer F6          +0.90        +0.84       +0.89       +0.88   (about 7.6: not solved)

NO EVIDENCE of a gain over the replaced configuration, which is as good in the mean: this one is better on Styblinski-Tang, the replaced one
on Schwefel 1.2 and Rastrigin. It replaces it because the rule of this tuning is that the configurations tuned for 2,000 evaluations per
variable replace the older ones. Sphere, Ackley and Griewank are solved in (nearly) every run; Levy comes close (median gap 2e-6).

Compared with the replaced configuration, the population is larger (181 against 117), the elite smaller (64 % against 71 %), nearly every
candidate solution mates (97 %, as before), the blending is narrower (alpha 0.51 against 0.62) and the mutation probability lower (0.0022
against 0.0029).

Not validated for other numbers of variables or other budgets. The population differs from the common one (--population_size, 64), so PyGAD
does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=181,
    keep_elitism_percentage=63.6,
    parents_percentage=97.23,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5109,
    mutation_probability=0.002151,
)
