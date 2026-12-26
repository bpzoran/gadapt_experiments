"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 2 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel
1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations).
`--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 2 variables (see
config_selection); with other numbers of variables auto keeps non_separable_functions.

Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with 0.6.8 (requirements.txt):
with them off, 0.6.8 gives the same seeded runs as 0.6.7.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-noas-nonseparable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 40
random start trials, --search-space full6-noas, gadapt 0.6.7: the full6 space of the 20-variable campaign (only configurations that use AT
LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) without adaptive_step), with
8 runs per function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from
the configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8
x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 122, the best of the three configurations validated (-5.83 to -6.03).

Its diversity mutation: the number of candidate solutions to mutate is set by the cost diversity and the variable columnar diversity of the
population; they are chosen by the parent diversity; the number of their decision variables to mutate is set by the variable columnar
diversity or at random, and those variables are chosen by the variable columnar diversity or at random; they are mutated by the variable
columnar diversity, the cost diversity or at random. No adaptive_step.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.03 for this configuration, -4.92 for the 20-variable
configuration non_separable_functions_20d (trial 78), -5.15 for what auto chose for 2 variables before (non_separable_functions) and -5.39
for GAdapt with a population of 64 and the default operators; better than the baseline on all 5 functions (Wilcoxon p = 0.062). Mean log10
gap per function:

    function                baseline     20-var       auto 2-var   this
    Rosenbrock              -5.15        -2.53        -2.92        -5.30   (median gap 2e-05: not solved in most runs)
    Ackley                  -7.71        -8.99        -8.95        -8.50
    Griewank                -4.73        -1.77        -2.66        -5.29   (median gap 4e-03: not solved in most runs)
    Schwefel 1.2            -7.65        -9.06        -8.93        -8.57
    Expanded Schaffer F6    -1.71        -2.22        -2.30        -2.49   (median gap 2e-02: not solved in most runs)

Rosenbrock, Griewank and Expanded Schaffer F6 are not solved in most runs by any configuration compared here (median gaps from 1e-5 to
2e-2), so the means of those three count how many runs get closer, and they decide the scores. This configuration is ahead of what auto
chose before (non_separable_functions) and of the 20-variable configuration on Rosenbrock (-5.30 against -2.92 and -2.53: it gets within
about 1e-5 where they stop near 1e-3) and on Griewank, about equal on Expanded Schaffer F6, and a little slower on Ackley and Schwefel 1.2,
which all of them solve. Better than the baseline on all 5 functions, but the margins on the unsolved functions vary between the three
validated configurations (-5.83 to -6.03), so read the gain as real on Rosenbrock and uncertain elsewhere.

A large population of 101, of which 72 % are kept; 87 parents chosen by tournament, crossed by BLX-alpha 1.29 with a probability of 0.67;
15 % of the candidate solutions mutated; a wide normal-distribution step (from 1.3e-5 to 2.2 of the range, its lower bound decaying from
generation 5 on); no saturation reset.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=101,
    keep_elitism_percentage=71.52,
    number_of_crossover_parents=87,
    percentage_of_mutation_candidate_solutions=14.84,
    percentage_of_mutation_decision_variables=11.94,
    population_mutation_rate="cost_diversity, variable_columnar_diversity",
    population_mutation_selection="parent_diversity",
    candidate_solution_mutation_rate="variable_columnar_diversity, random",
    candidate_solution_mutation_selection="variable_columnar_diversity, random",
    decision_variable_mutation="variable_columnar_diversity, cost_diversity, random",
    parent_selection="tournament",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="from_top_to_bottom",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="from_top_to_bottom",
    normal_distribution_mutation_min_std_dev=1.317e-05,
    normal_distribution_mutation_max_std_dev=2.182,
    normal_distribution_mutation_min_std_dev_decay_generations=5.0,
    mutation_focus_generations=2.5,
    mutation_focus_exploration_probability=0.4413,
    crossover="blx",
    crossover_blx_alpha=1.285,
    crossover_probability_method="fixed",
    crossover_probability=0.6666,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=None,
    immigration_number=1,
    ensure_unique_individuals=False,
)
