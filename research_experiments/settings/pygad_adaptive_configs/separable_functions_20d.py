"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the
SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11
15 16), shifted, with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations). `--pygad_adaptive_config auto`
chooses it instead of separable_functions when a separable function runs with 20 variables (see config_selection); with other numbers of
variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-adaptive-separable-20d-shifted-target of gadapt_hyperparameter_optimization, 30
random start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and
the two mutation probabilities were tuned), started from separable_functions, with 8 runs per function and trial. At this budget nearly
every good configuration reaches the 1e-8 floor of the gap, so the score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after
t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of
the budget". This is trial 110, the best of the three configurations validated (all three scored -8.90 to -8.91).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -8.91 for this configuration, -8.35 for
separable_functions (tuned for 50 variables and 800 evaluations per variable) and -1.90 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probabilities (0.6, 0.1)); better than the common
settings on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean gap to the optimum (final, not
fixed-target):

    function                      common settings     separable_functions     this configuration
    Sphere                        1.1e-4              1.4e-7                  below 1e-8
    Rastrigin                     3.9                 below 1e-8 (mostly)     below 1e-8 in nearly every run (mean log10 -8.53)
    Styblinski-Tang               9.1e-4              below 1e-8 (mostly)     below 1e-8
    High-Conditioned Elliptic     116                 1.7e-4                  below 1e-8
    Levy                          1.1e-4              2.8e-8                  below 1e-8

Compared with separable_functions, the population is smaller (39 against 61), the elite larger (90 % against 75 %), the mating pool larger
(62 % against 35 %) and the blending wider (alpha 0.79 against 0.58); the two mutation probabilities are close to the earlier ones. The
mutation operator itself (replacement by a uniform random value) is the one of the experiments; only its probabilities were tuned.

Not validated for other numbers of variables, other budgets or rotated functions. The population (39) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=39,
    keep_elitism_percentage=89.98,
    parents_percentage=62.19,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.7874,
    mutation_probability_low_quality=0.06893,
    mutation_probability_high_quality=0.002238,
)
