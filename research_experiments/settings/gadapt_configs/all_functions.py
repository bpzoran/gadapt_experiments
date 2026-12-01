"""
GAdapt (diversity mutation) optimized for ALL ten scalable benchmark functions together: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank,
Styblinski-Tang, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 4 5 6 7 8 11 13 14 15 16).

Found by gadapt_hyperparameter_optimization (study gadapt-full-all-functions-50d: one score for the ten functions, 250 trials, 40 random
start trials, gadapt 0.5.6, the "full" search space with 35 parameters: every option that can change the result, including the parent
selection, the operator lists, the sampling and standard-deviation options and the mutation focus), for shifted functions with 50
variables and a budget of 800 evaluations per variable (--function_transform shifted --budget_mode evaluations_per_variable
--evaluations_per_variable 800 --variable_numbers 50). Validated on fresh seeds with 20 runs per function (trial 230, the best of the
three configurations validated): the mean log10 gap to the optimum fell from -0.58 (GAdapt with a population of 64 and the default
operators) to -4.17, and from -2.01 for the previous all_functions configuration of this package; better than the default on 9 of the 10
functions (Wilcoxon p = 0.004):

    function                      default configuration     this configuration
    Sphere                        7.1e-5                    1e-8 (the floor of the score)
    Rosenbrock                    0.65                      0.030
    Rastrigin                     15.0                      0.11
    Ackley                        5.4e-3                    6.6e-8
    Griewank                      7.7e-3                    1.6e-2   (worse)
    Styblinski-Tang               1.5e-2                    1e-8 (the floor)
    Schwefel 1.2                  1.9e4                     4.4e4    (worse)
    Expanded Schaffer F6          5.6                       2.0
    High-Conditioned Elliptic     1.2e3                     1.7e-2
    Levy                          4.7e-3                    1e-8 (the floor)

The parameters come from the best of 250 trials in a space of 35 parameters, so they are somewhat optimistic; they are validated on fresh
seeds, but only for shifted functions with 50 variables and 800 evaluations per variable. The configuration mutates only about 3% of the
decision variables of a candidate solution (1-2 of 50) and keeps a very small population (11); it is not validated for other numbers of
variables, other budgets, or rotated functions (see rotated_functions).

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies. The configuration also sets options that the earlier configurations left at their defaults (parent selection, the number of
parents of the crossover, the sampling of the diversity operators, the standard deviations of the normal-distribution mutation, the
mutation focus and the range of the adaptive crossover probability); see OPTIONAL_OPTIONS in this package's __init__.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=11,
    keep_elitism_percentage=36.99,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=96.46,
    percentage_of_mutation_decision_variables=2.758,
    population_mutation="cost_diversity, parent_diversity, random, strict",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="random",
    parent_diversity_mutation_candidate_solution_sampling="random",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.0009451,
    normal_distribution_mutation_max_std_dev=0.2015,
    normal_distribution_mutation_min_std_dev_decay_generations=1.0,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.9227,
    crossover="uniform",
    crossover_probability=0.6996,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    immigration_number=0,
    ensure_unique_individuals=False,
)
