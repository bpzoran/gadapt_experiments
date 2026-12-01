"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions together: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned
Elliptic and Levy (each is a sum of terms that depend on one variable only; Rosenbrock, Ackley, Griewank, ... couple
their variables and are not separable).

Found by gadapt_hyperparameter_optimization (study gadapt-full-separable-50d-shifted: one score for the five functions, 250 trials, 40 random
start trials, gadapt 0.5.6, the "full" search space with 35 parameters), for shifted functions with 50 variables and a budget of 800
evaluations per variable (--function_transform shifted --budget_mode evaluations_per_variable --evaluations_per_variable 800
--variable_numbers 50). Validated on fresh seeds with 20 runs per function (trial 206, the best of the three configurations validated):
the mean log10 gap to the optimum fell from -1.11 (GAdapt with a population of 64 and the default operators) to -6.26, and from -2.91 for the
previous separable_functions configuration of this package; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest
possible with 5 functions):

    function                      default configuration     this configuration
    Sphere                        7.1e-5                    1e-8 (the floor of the score)
    Rastrigin                     15.0                      3.6
    Styblinski-Tang               1.5e-2                    1e-8 (the floor)
    High-Conditioned Elliptic     1.1e3                     1.1e-8
    Levy                          1.2e-3                    2.1e-7

The operator variable_columnar_diversity helps because the functions are separable. The configuration is very elitist (87% of the population
of 8: only about one new candidate solution per generation) and mutates about half of the decision variables with a wide normal
distribution (maximum standard deviation 1.5). The benefit disappears on ROTATED functions (they are no longer separable): use
all_functions or rotated_functions, or another optimizer, for them. Not validated for other numbers of variables or other budgets.

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies. The configuration also sets options that the earlier configurations left at their defaults (parent selection, the number of
parents of the crossover, the sampling of the diversity operators, the standard deviations of the normal-distribution mutation, the
mutation focus and the range of the adaptive crossover probability); see OPTIONAL_OPTIONS in this package's __init__.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=8,
    keep_elitism_percentage=86.58,
    number_of_crossover_parents=3,
    percentage_of_mutation_candidate_solutions=69.02,
    percentage_of_mutation_decision_variables=48.02,
    population_mutation="cost_diversity, variable_columnar_diversity, random",
    candidate_solution_mutation="variable_columnar_diversity",
    decision_variable_mutation="variable_columnar_diversity, cost_diversity, random",
    parent_selection="roulette_wheel",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="random",
    normal_distribution_mutation_min_std_dev=0.0002098,
    normal_distribution_mutation_max_std_dev=1.496,
    normal_distribution_mutation_min_std_dev_decay_generations=5.0,
    mutation_focus_generations=2.5,
    mutation_focus_exploration_probability=0.2282,
    crossover="blending, cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.2257,
    crossover_max_probability=0.8344,
    immigration_number=0,
    ensure_unique_individuals=False,
)
