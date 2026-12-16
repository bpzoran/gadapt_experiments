"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with the CEC standard budget of 10,000 evaluations per variable
(200,000 evaluations). `--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20
variables (see config_selection); with other numbers of variables auto keeps non_separable_functions.

Needs gadapt >= 0.6.2 ("adaptive_step"). It was validated with gadapt 0.6.4, but it uses none of the columnar diversity selection that
0.6.4 changed, so gadapt 0.6.3 runs the same configuration.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-nonseparable-20d-shifted-target of gadapt_hyperparameter_optimization, 40 random
start trials, --search-space full5, gadapt 0.6.4), started from the non_separable_functions configuration of this package, with 8 runs per
function and trial. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of
1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 238, the best of
the three configurations validated.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -6.21 for this configuration, -5.55 for
non_separable_functions (tuned for 50 variables and 800 evaluations per variable) and -2.17 for GAdapt with a population of 64 and the
default operators; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean log10
gap per function:

    function                      default configuration     non_separable_functions     this configuration
    Rosenbrock                    -2.45                     -5.97                       -6.01   (about 1e-6: not solved to 1e-8)
    Ackley                        -4.53                     -9.47                       -9.45
    Griewank                      -2.96                     -3.42                       -6.58
    Schwefel 1.2                  -0.67                     -8.52                       -8.59
    Expanded Schaffer F6          -0.23                     -0.37                       -0.41   (about 0.5: not solved)

WEAK EVIDENCE against non_separable_functions. The whole gain is on Griewank, where a run either reaches 1e-8 or stops in a local minimum
near 0.01, so its mean log10 gap counts how many of the 10 runs got out (median gap 1.5e-10 here, mean 0.012). On the other four functions
the two configurations are equal. The other two validated configurations of the search reached -4.16 and -4.99 on Griewank, so do not
expect the full 0.66 on other seeds. Against the default configuration the gain is large and certain.

Compared with non_separable_functions: a much larger elite (88 % against 54 %) and more crossover parents (9 against 4); more decision
variables mutated (27 % against 13 %) but fewer candidate solutions (66 % against 83 %); a smaller random share of "adaptive_step" (0.024
against 0.060, which at 50 variables was worse on Expanded Schaffer F6, but not here), a narrower first step (0.18 of the range against 0.6)
and a saturation reset after 33 generations instead of 80.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=30,
    keep_elitism_percentage=88.21,
    number_of_crossover_parents=9,
    percentage_of_mutation_candidate_solutions=65.69,
    percentage_of_mutation_decision_variables=27.02,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.02425,
    parent_selection="from_top_to_bottom",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="random",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.1841,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.9502,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.8295,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=33,
    immigration_number=0,
    ensure_unique_individuals=False,
)
