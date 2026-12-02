"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED: the ten scalable functions (Sphere,
Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy;
--function_transform shifted_rotated).

Found by gadapt_hyperparameter_optimization (study gadapt-sat-all-functions-50d-shifted-rotated: one score for the ten functions, 250
trials, 40 random start trials, gadapt 0.5.7, the "full2" search space with 37 parameters, started from the previous configuration of this
package), for shifted and rotated functions with 50 variables and a budget of 800 evaluations per variable (--budget_mode
evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50). Validated on fresh seeds with 20 runs per function (trial
214, the best of the three configurations validated): the mean log10 gap to the optimum fell from +1.24 (GAdapt with a population of 64 and
the default operators) to +0.30, and from +0.46 for the previous rotated_functions configuration of this package (run under the same
conditions with gadapt 0.5.7):

    function                      default configuration     this configuration
    Sphere                        7.3e-5                    1e-8 (the floor of the score)
    Rosenbrock                    0.82                      0.049
    Griewank                      2.6e-2                    2.7e-3
    High-Conditioned Elliptic     2.2e7                     1.0e7
    Schwefel 1.2                  1.9e4                     1.9e4    (the same)
    Expanded Schaffer F6          19.0                      20.4     (worse)
    Styblinski-Tang               97                        123      (worse)
    Ackley                        2.6                       4.3      (worse)
    Rastrigin                     92                        203      (worse)
    Levy                          16                        50       (worse)

THE EVIDENCE FOR THIS CONFIGURATION IS WEAK: it is better on 5 functions and worse on 5 (Wilcoxon p = 0.56), it is 0.17 better than the
previous configuration in the score, which is about the size of the optimism of a best-of-250 selection (the trial scored +0.12 in the
study and +0.30 on fresh seeds), and the other two validated configurations of the study score about the same. The mean of log10 gaps is
dominated by the large gains on Sphere, Rosenbrock and Griewank. GAdapt does badly on rotated functions in general: its operators work on
one variable at a time, which helps only when the function is (nearly) separable (see separable_functions). Another optimizer may suit
the rotated Rastrigin, Styblinski-Tang, Levy and Ackley better. Sphere is rotation-invariant: rotating it does not change it.

The configuration uses saturation_to_reset = 569 (gadapt >= 0.5.7): after 569 generations without a better minimal cost, the bounds of
the variables are narrowed around the surviving candidate solutions for 569 generations, then restored. The three best configurations of
the study used 536-640, so the region is consistent, but the study did not show that the option itself causes the gain (the population
size also went from 9 to 22).

Not validated for other numbers of variables, other budgets, or --function_transform rotated (rotation without a shift).

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies. The configuration also sets options that the earlier configurations left at their defaults (parent selection, the number of
parents of the crossover, the sampling of the diversity operators, the standard deviations of the normal-distribution mutation, the
mutation focus, the range of the adaptive crossover probability and saturation_to_reset); see OPTIONAL_OPTIONS in this package's __init__.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list. Only these functions are rotated; the others
# (Beale, Himmelblau, Booth, the trigonometric ones) are not transformed.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=22,
    keep_elitism_percentage=36.2,
    number_of_crossover_parents=4,
    percentage_of_mutation_candidate_solutions=84.42,
    percentage_of_mutation_decision_variables=2.029,
    population_mutation="cost_diversity, parent_diversity",
    candidate_solution_mutation="random, strict",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="roulette_wheel",
    parent_diversity_mutation_candidate_solution_sampling="from_top_to_bottom",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.0002566,
    normal_distribution_mutation_max_std_dev=1.409,
    normal_distribution_mutation_min_std_dev_decay_generations=2.5,
    mutation_focus_generations=1.0,
    mutation_focus_exploration_probability=0.1507,
    crossover="blending, variable_columnar_diversity, cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.5157,
    crossover_max_probability=0.933,
    saturation_to_reset=569,
    immigration_number=0,
    ensure_unique_individuals=False,
)
