"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the SEPARABLE benchmark
functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted,
with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations). `--pygad_random_config auto` chooses it instead of
separable_functions when a separable function runs with 20 variables (see config_selection); with other numbers of variables auto keeps
separable_functions.

HOW IT WAS FOUND. A search of 200 trials (study pygad-random-separable-20d-shifted-target of gadapt_hyperparameter_optimization, 30 random
start trials, pygad 3.5.0; the population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the
mutation probability were tuned), started from separable_functions, with 8 runs per function and trial. At this budget nearly every good
configuration reaches the 1e-8 floor of the gap, so the score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its
B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the
budget". This is trial 112, the best of the three configurations validated (all three scored -9.15).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -9.16 for this configuration, -8.76 for
separable_functions (tuned for 50 variables and 800 evaluations per variable) and -3.00 for the common settings (population 64, the best
50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability 0.1); better than the common settings
on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean gap to the optimum (final, not fixed-target):

    function                      common settings     separable_functions     this configuration
    Sphere                        3.1e-5              below 1e-8              below 1e-8
    Rastrigin                     8.8e-3              1.4e-2                  below 1e-8 in nearly every run (mean log10 -8.68)
    Styblinski-Tang               2.1e-4              below 1e-8              below 1e-8
    High-Conditioned Elliptic     57                  1.8e-6                  below 1e-8
    Levy                          3.9e-5              below 1e-8              below 1e-8

Compared with separable_functions, the population is smaller (33 against 60), the elite larger (79 % against 63 %), the blending wider
(alpha 0.78 against 0.60) and the mutation probability higher (0.0076 against 0.0027, about one gene in seven offspring at 20 variables).
The mutation operator itself (replacement by a uniform random value) is the one of the experiments; only its probability was tuned.

Not validated for other numbers of variables, other budgets or rotated functions. The population (33) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=33,
    keep_elitism_percentage=79.03,
    parents_percentage=39.1,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.7816,
    mutation_probability=0.007607,
)
