"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations per
variable (200,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20
variables (see config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.1 (parent_pool="evaluated", BLX-alpha crossover, saturation_to_reset). Validated with gadapt 0.6.4.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-all-20d-shifted-rotated-target-diverse of gadapt_hyperparameter_optimization, 40
random start trials, --search-space full6, gadapt 0.6.4), with 4 runs per function and trial. The full6 space only allows configurations
that use AT LEAST ONE DIVERSITY MUTATION RULE (population_mutation_rate with cost_diversity or variable_columnar_diversity,
population_mutation_selection with parent_diversity, candidate_solution_mutation_rate or _selection with variable_columnar_diversity,
decision_variable_mutation with variable_columnar_diversity, cost_diversity or adaptive_step), follows the rules of the GAdapt README
(adaptive_step on its own) and tunes no parameter that does not change the run. It started from the best trials of an earlier search
without that rule which already kept it. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B
evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the
budget". This is trial 71, the best of the three configurations validated (-2.91 to -3.12).

Its diversity mutation: the number of mutated decision variables of a mutated candidate solution is chosen, for each candidate solution, by
the variable columnar diversity (up to a limit that shrinks as the population converges) or at random (then 1, since 1 % of 20 variables
rounds below 1).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -3.12 for this configuration, -2.55 for
rotated_functions (tuned for 50 variables and 800 evaluations per variable), -3.47 for the configuration this one replaced (the best of the
search without the diversity rule: only random mutation rules) and -0.64 for GAdapt with a population of 64 and the default operators;
better than the default on 8 of the 10 functions (Wilcoxon p = 0.010). Mean log10 gap per function:

    function                      default      rotated_functions     replaced (no diversity)     this configuration
    Sphere                        -8.34        -9.30                 -8.80                       -8.95
    Rastrigin                     +1.39        +1.24                 +0.98                       +1.04    (about 10: not solved)
    Styblinski-Tang               +0.43        +0.44                 -5.70                       -1.73    (median gap 14: mostly not solved)
    High-Conditioned Elliptic     +5.85        +5.84                 +5.86                       +5.86    (about 8e5: not solved)
    Levy                          +0.39        -5.54                 -8.17                       -8.27
    Rosenbrock                    -1.99        -1.63                 -2.48                       -2.30    (about 0.02: not solved)
    Ackley                        -1.75        -9.05                 -8.54                       -8.69
    Griewank                      -2.78        -7.14                 -8.48                       -8.61
    Schwefel 1.2                  -0.38        -1.06                 -0.18                       -0.33
    Expanded Schaffer F6          +0.83        +0.70                 +0.80                       +0.76    (about 6: not solved)

Against the replaced configuration it is a little better on 7 of the 10 functions (not significant, p = 0.63) and clearly worse on
Styblinski-Tang, where a run either finds the global minimum or stops in a local one; that function alone makes the difference of the
means. Against rotated_functions the gain is on Levy, Griewank, Rosenbrock and Styblinski-Tang; Sphere and Ackley are solved a little
slower and Schwefel 1.2 is worse.

Compared with rotated_functions: a population twice as large (173 against 80) with a larger elite (83 % against 67 %); the parents are
chosen at random instead of by the roulette wheel, still from all the evaluated candidate solutions; more candidate solutions mutated (8.6 %
against 2.5 %), by a normal-distribution step instead of a random value, with the number of their mutated decision variables set by the
variable columnar diversity or at random; BLX-alpha crossover with alpha 0.49 and a probability of 0.88 instead of 1; the bounds are
narrowed after 1038 generations without a better minimal cost.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=173,
    keep_elitism_percentage=83.36,
    number_of_crossover_parents=148,
    percentage_of_mutation_candidate_solutions=8.606,
    percentage_of_mutation_decision_variables=1.05,
    population_mutation_rate="random",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="variable_columnar_diversity, random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="normal_distribution",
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
    crossover_blx_alpha=0.4886,
    crossover_probability_method="fixed",
    crossover_probability=0.8754,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    immigration_number=0,
    saturation_to_reset=1038,
    ensure_unique_individuals=False,
)
