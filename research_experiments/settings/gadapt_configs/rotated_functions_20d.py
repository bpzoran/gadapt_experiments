"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations per
variable (200,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20
variables (see config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.1 (parent_pool="evaluated", BLX-alpha crossover). Validated with gadapt 0.6.4.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-all-20d-shifted-rotated-target of gadapt_hyperparameter_optimization, 40 random
start trials, --search-space full5, gadapt 0.6.4), started from the rotated_functions configuration of this package, with 4 runs per
function and trial. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of
1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 219, the best of
the three configurations validated (-3.17 to -3.47).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -3.47 for this configuration, -2.55 for
rotated_functions (tuned for 50 variables and 800 evaluations per variable) and -0.64 for GAdapt with a population of 64 and the default
operators; better than the default on 8 of the 10 functions (Wilcoxon p = 0.014). Mean log10 gap per function:

    function                      default configuration     rotated_functions     this configuration
    Sphere                        -8.34                     -9.30                 -8.80
    Rastrigin                     +1.39                     +1.24                 +0.98    (about 9: not solved)
    Styblinski-Tang               +0.43                     +0.44                 -5.70    (median gap 35 -> 2e-9)
    High-Conditioned Elliptic     +5.85                     +5.84                 +5.86    (about 6e5: not solved)
    Levy                          +0.39                     -5.54                 -8.17
    Rosenbrock                    -1.99                     -1.63                 -2.48    (about 0.01: not solved)
    Ackley                        -1.75                     -9.05                 -8.54
    Griewank                      -2.78                     -7.14                 -8.48
    Schwefel 1.2                  -0.38                     -1.06                 -0.18
    Expanded Schaffer F6          +0.83                     +0.70                 +0.80    (about 6: not solved)

Against rotated_functions the gain is on Styblinski-Tang, Levy, Griewank and Rosenbrock; Sphere and Ackley are solved a little slower and
Schwefel 1.2 is worse. Most of the gain is Styblinski-Tang, where a run either finds the global minimum or stops in a local one, so with 10
runs it depends on a few runs: the third validated configuration reached only -1.73 there.

Compared with rotated_functions: a population three times as large (242 against 80) with a larger elite (89 % against 67 %); the parents
are chosen at random instead of by the roulette wheel, still from all the evaluated candidate solutions; a few more decision variables
mutated (4 % of 3.5 % of the candidate solutions against 2 % of 2.5 %), now by a random value or a normal-distribution step; 2 immigrants per
generation; BLX-alpha crossover with alpha 0.49 and a probability of 0.88 instead of 1.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=242,
    keep_elitism_percentage=89.11,
    number_of_crossover_parents=144,
    percentage_of_mutation_candidate_solutions=3.526,
    percentage_of_mutation_decision_variables=4.071,
    population_mutation_rate="random",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="random, normal_distribution",
    parent_selection="random",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.6,
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=None,
    mutation_focus_exploration_probability=0.1,
    crossover="blx",
    crossover_blx_alpha=0.4912,
    crossover_probability_method="fixed",
    crossover_probability=0.8847,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    immigration_number=2,
    ensure_unique_individuals=False,
)
