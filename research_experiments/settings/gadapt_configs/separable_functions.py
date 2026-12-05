"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions together: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned
Elliptic and Levy (each is a sum of terms that depend on one variable only; Rosenbrock, Ackley, Griewank, ... couple
their variables and are not separable).

Found by gadapt_hyperparameter_optimization (study gadapt-blx-separable-50d-shifted: one score for the five functions, 250 trials, 40 random
start trials, gadapt 0.5.8, the "full3" search space: every option that can change the result, including the BLX crossover and
saturation_to_reset), for shifted functions with 50 variables and a budget of 800 evaluations per variable (--function_transform shifted
--budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50). Validated on fresh seeds with 20 runs per
function (trial 232, the best of the three configurations validated): the mean log10 gap to the optimum fell from -1.11 (GAdapt with a
population of 64 and the default operators) to -7.38, and from -6.26 for the previous separable_functions configuration of this package;
better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). The mean gaps:

    function                      default configuration     previous configuration     this configuration
    Sphere                        7.1e-5                    1e-8                       1e-8 (the floor of the score)
    Rastrigin                     15.0                      3.6                        0.20
    Styblinski-Tang               1.5e-2                    1e-8                       1.0e-8
    High-Conditioned Elliptic     1.1e3                     1.1e-8                     5.3e-8
    Levy                          1.2e-3                    2.1e-7                     1e-8 (the floor)

The gain over the previous configuration comes from Rastrigin (and a little from Levy); High-Conditioned Elliptic is slightly worse,
though still solved. All three validated configurations were better than the previous one (-7.38, -7.11, -6.83), but this one was chosen as
the best of them on the validation runs, so its score is somewhat optimistic.

The configuration keeps a very small population (6), mutates most candidate solutions (84%) but only about 1% of their decision variables
(one of 50), selects the parents at random and uses the blending crossover. It does not use the columnar-diversity operators or
saturation_to_reset. Not validated for other numbers of variables, other budgets or rotated functions (see rotated_functions).

The population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies. The configuration also sets options that the earlier configurations left at their defaults (parent selection, the number of
parents of the crossover, the sampling of the diversity operators, the standard deviations of the normal-distribution mutation, the
mutation focus and the range of the adaptive crossover probability); see OPTIONAL_OPTIONS in this package's __init__.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=6,
    keep_elitism_percentage=45.74,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=84.1,
    percentage_of_mutation_decision_variables=1.114,
    population_mutation="cost_diversity, parent_diversity, random, strict",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="random",
    parent_diversity_mutation_candidate_solution_sampling="from_top_to_bottom",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.03893,
    normal_distribution_mutation_max_std_dev=0.378,
    normal_distribution_mutation_min_std_dev_decay_generations=1.0,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.8543,
    crossover="blending",
    crossover_probability=0.6179,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    immigration_number=0,
    ensure_unique_individuals=False,
)
