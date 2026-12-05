"""
GAdapt (diversity mutation) for the NON-SEPARABLE benchmark functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6
(their variables are coupled), shifted.

The parameters are the ones of all_functions (tuned for all ten scalable functions together, see there). Two searches for the five
non-separable functions alone (gadapt 0.5.7 and 0.5.8, 250 trials each) found nothing clearly better. In the second one (study
gadapt-blx-nonseparable-50d-shifted: shifted functions, 50 variables, 800 evaluations per variable, gadapt 0.5.8) the mean log10 gap to the
optimum on fresh seeds, with 20 runs per function, was -0.01 for GAdapt with a population of 64 and the default operators, -1.97 for these
parameters and -2.08 for the best new configuration, a difference within the noise (that configuration was better on 3 functions and worse
on 2). The mean gaps of these parameters:

    function                      default configuration     this configuration
    Rosenbrock                    0.75                      0.035
    Ackley                        5.3e-3                    1.3e-8
    Griewank                      8.3e-3                    2.2e-2   (the mean gap is larger, the mean log10 gap smaller)
    Schwefel 1.2                  2.0e4                     2.0e4    (no gain)
    Expanded Schaffer F6          5.2                       2.1

It needs gadapt >= 0.5.7 (saturation_to_reset). It is not validated for other numbers of variables, other budgets, or rotated functions
(see rotated_functions).

This configuration is separate from all_functions, so that the values for the non-separable functions can be changed without changing the
values for the other functions.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=12,
    keep_elitism_percentage=40.06,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=64.67,
    percentage_of_mutation_decision_variables=5.389,
    population_mutation="cost_diversity, parent_diversity, random, strict",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="from_top_to_bottom",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001714,
    normal_distribution_mutation_max_std_dev=0.3023,
    normal_distribution_mutation_min_std_dev_decay_generations=2.5,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.4161,
    crossover="uniform",
    crossover_probability=0.8512,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=63,
    immigration_number=0,
    ensure_unique_individuals=False,
)
