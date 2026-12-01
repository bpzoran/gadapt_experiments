"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED: the ten scalable functions (Sphere,
Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy;
--function_transform shifted_rotated).

Found by gadapt_hyperparameter_optimization (study gadapt-full-all-functions-50d-shifted-rotated: one score for the ten functions, 250
trials, 40 random start trials, gadapt 0.5.6, the "full" search space with 35 parameters), for shifted and rotated functions with 50
variables and a budget of 800 evaluations per variable (--budget_mode evaluations_per_variable --evaluations_per_variable 800
--variable_numbers 50). Validated on fresh seeds with 20 runs per function (trial 77, the best of the three configurations validated):
the mean log10 gap to the optimum fell from +1.24 (GAdapt with a population of 64 and the default operators) to +0.46, and from +0.68 for
the previous rotated_functions configuration of this package:

    function                      default configuration     this configuration
    Sphere                        7.3e-5                    1e-8 (the floor of the score)
    Rosenbrock                    0.82                      0.026
    Griewank                      2.6e-2                    4.1e-3
    High-Conditioned Elliptic     2.2e7                     1.5e7
    Schwefel 1.2                  1.9e4                     2.2e4    (worse)
    Expanded Schaffer F6          19.0                      21.5     (worse)
    Styblinski-Tang               97                        137      (worse)
    Ackley                        2.6                       6.1      (worse)
    Rastrigin                     92                        304      (worse)
    Levy                          16                        79       (worse)

THE EVIDENCE FOR THIS CONFIGURATION IS WEAK: it is better on 4 functions and worse on 6 (Wilcoxon p = 0.77), and the other two validated
configurations of the study score about the same. The mean of log10 gaps is dominated by the large gains on Sphere, Rosenbrock and
Griewank. GAdapt does badly on rotated functions in general: its operators work on one variable at a time, which helps only when the
function is (nearly) separable (see separable_functions). Another optimizer may suit the rotated Rastrigin, Styblinski-Tang, Levy and
Ackley better. Sphere is rotation-invariant: rotating it does not change it.

Not validated for other numbers of variables, other budgets, or --function_transform rotated (rotation without a shift).

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies. The configuration also sets options that the earlier configurations left at their defaults (parent selection, the number of
parents of the crossover, the sampling of the diversity operators, the standard deviations of the normal-distribution mutation, the
mutation focus and the range of the adaptive crossover probability); see OPTIONAL_OPTIONS in this package's __init__.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list. Only these functions are rotated; the others
# (Beale, Himmelblau, Booth, the trigonometric ones) are not transformed.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=9,
    keep_elitism_percentage=41.48,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=77.88,
    percentage_of_mutation_decision_variables=3.373,
    population_mutation="cost_diversity, parent_diversity",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="roulette_wheel",
    parent_diversity_mutation_candidate_solution_sampling="random",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.006443,
    normal_distribution_mutation_max_std_dev=1.479,
    normal_distribution_mutation_min_std_dev_decay_generations=2.5,
    mutation_focus_generations=1.0,
    mutation_focus_exploration_probability=0.0552,
    crossover="blending, variable_columnar_diversity, cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.4968,
    crossover_max_probability=0.9103,
    immigration_number=0,
    ensure_unique_individuals=False,
)
