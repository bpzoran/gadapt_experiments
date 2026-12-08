"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded
Schaffer F6 (their variables are coupled), shifted.

Needs gadapt >= 0.6.2: the decision variables are mutated by "adaptive_step" only, a step whose width is learned for every variable from the
success of the earlier steps, with a share of adaptive_step_random_probability of the values drawn anywhere in the range instead.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-v8-nonseparable-50d-shifted of gadapt_hyperparameter_optimization, --search-space full5), started
from the previous configuration of this file, the defaults of GAdapt and earlier good configurations. This is the best of its top three trials
on fresh seeds (trial 142). The trial used parent_pool="evaluated"; "survivors" is set here, since it gave identical results in every one of
100 check runs.

VALIDATION on fresh seeds: shifted functions, 50 variables, 800 evaluations per variable, 30 runs per function, the mean log10 gap to the
optimum (1e-8 is the floor): -2.40 for this configuration, -1.81 for the previous one of this file (the parameters of all_functions) and
+0.49 for the defaults of GAdapt. Median gap, the previous configuration -> this one (Mann-Whitney on the runs, Holm correction over the five
functions):

    function                      previous              this configuration
    Rosenbrock                    1.8e-2                5.4e-3   (better, p = 0.04)
    Ackley                        1e-8                  1e-8     (the same)
    Griewank                      9.9e-3                1e-8     (not significant)
    Schwefel 1.2                  2.0e4                 1.0e3    (better, p < 1e-4)
    Expanded Schaffer F6          2.0                   3.1      (worse, p < 1e-4)

On the same seeds the tuned PyGAD with random mutation of this project (pygad_random_configs/non_separable_functions) reached -2.01; this
configuration was better than it on Rosenbrock, Ackley, Schwefel 1.2 and Expanded Schaffer F6 (p < 0.001), with no significant difference on
Griewank.

THE RANDOM SHARE MATTERS. With the other values unchanged (20 runs per function, other seeds: -2.50 for 0.06), a share of 0.1 gave -2.03 and
the default of GAdapt, 0.25, gave +0.31, worse on all five functions. A share of 0.02 gave -2.68, better on one function and worse on another
(the median gap of Expanded Schaffer F6 rose from 3.1 to 5.1). Do not change it without the other values.

Not validated for other numbers of variables, other budgets, or rotated functions (see rotated_functions). Not meant for the separable
functions: "adaptive_step" with a small random share was much worse on Rastrigin.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=27,
    keep_elitism_percentage=54.3,
    number_of_crossover_parents=4,
    percentage_of_mutation_candidate_solutions=82.52,
    percentage_of_mutation_decision_variables=13.47,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.05995,
    parent_selection="from_top_to_bottom",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.6,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.9869,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.8756,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=80,
    immigration_number=0,
    ensure_unique_individuals=False,
)
