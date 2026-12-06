"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED: the ten scalable functions (Sphere,
Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy;
--function_transform shifted_rotated).

Needs gadapt >= 0.6.1: the configuration uses parent_pool="evaluated" (the parents are chosen among all the evaluated candidate solutions of a
generation, also those that the elitism then drops, as PyGAD does; GAdapt chose them among the survivors only) and BLX-alpha crossover.

HOW IT WAS FOUND. A matched comparison of GAdapt and PyGAD on one shifted and rotated function (Ackley, 50 variables, one run each with
GAdapt's logging) showed that GAdapt converged prematurely: its population collapsed into a local optimum. The cause was the pool the parents
are selected from (survivors only: a higher selection pressure than PyGAD's), not the pairing of the parents or the crossover. With parent_pool
"evaluated" GAdapt matched PyGAD on Ackley (24 paired seeds: mean log10 gap -3.50 with the survivors, -6.66 with all the evaluated candidate
solutions, -6.27 for PyGAD). This configuration is PyGAD's tuned configuration for the rotated functions (population 80, 66.9 % of the
population kept, 45 parents, rank roulette selection, BLX alpha 0.5618, about 3 genes replaced by a random value per generation) written with
GAdapt's options (candidate solutions and variables chosen at random, 2.5 % of the candidate solutions and 2 % of the variables mutated).
A search of 250 trials (study gadapt-v5-all-50d-shifted-rotated of gadapt_hyperparameter_optimization, started from this configuration and from the
previous one) found nothing better on fresh seeds, and changing one option at a time (the rate and the selection of the mutation) changed the
score by less than 0.11, within the noise; only returning to parent_pool="survivors" was clearly worse (+0.42).

VALIDATION on fresh seeds: shifted and rotated functions, 50 variables, 800 evaluations per variable, 30 runs per function (10 shifts and
rotations, run % 10), the mean log10 gap to the optimum (1e-8 is the floor): -0.47 for this configuration, +0.29 for the previous
rotated_functions configuration of this package (run under the same conditions), +1.76 for the defaults of GAdapt. Mean gap, the previous
configuration -> this one (Mann-Whitney on the runs, Holm correction over the ten functions):

    function                      previous              this configuration
    Sphere                        1e-8                  1e-8     (the same)
    Rosenbrock                    4.7e-2                3.3e-2   (not significant)
    Rastrigin                     208                   237      (not significant)
    Ackley                        4.6                   7.4e-6   (better, p < 1e-4)
    Griewank                      3.9e-3                2.0e-3   (worse by the mean of the log10 gaps, p = 0.005)
    Styblinski-Tang               110                   146      (worse, p = 0.014)
    Schwefel 1.2                  1.8e4                 1.0e4    (better, p < 1e-4)
    Expanded Schaffer F6          20.3                  22.3     (worse, p < 1e-4)
    High-Conditioned Elliptic     8.8e6                 1.8e7    (worse, p < 1e-4)
    Levy                          50                    2.0      (better, p < 1e-4)

It is better on 3 functions (Ackley, Schwefel 1.2, Levy) and worse on 4 (Griewank, Styblinski-Tang, Expanded Schaffer F6, High-Conditioned
Elliptic); the gain in the score comes from Ackley and Levy. The configuration was picked among the previous one, the defaults and the best three
trials of the search; the best three trials of the search (-0.29 to -0.42) are not better than it. Not validated for other numbers of
variables, other budgets, or --function_transform rotated (rotation without a shift), and not tested on the separable and non-separable
functions with shifts only (use separable_functions and non_separable_functions for those).

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list. Only these functions are rotated; the others
# (Beale, Himmelblau, Booth, the trigonometric ones) are not transformed.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=80,
    keep_elitism_percentage=66.9,
    number_of_crossover_parents=45,
    percentage_of_mutation_candidate_solutions=2.5,
    percentage_of_mutation_decision_variables=2.0,
    population_mutation_rate="random",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="random",
    parent_selection="roulette_wheel",
    parent_pool="evaluated",
    crossover="blx",
    crossover_blx_alpha=0.5618,
    crossover_probability_method="fixed",
    crossover_probability=1.0,
    immigration_number=0,
    ensure_unique_individuals=False,
    mutation_focus_generations=None,
    normal_distribution_mutation_min_std_dev_decay_generations=None,
)
