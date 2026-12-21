"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (40,000
evaluations). `--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps non_separable_functions.

Needs gadapt >= 0.6.4: the candidate solutions to mutate are chosen by the variable columnar diversity, and 0.6.4 fixed the columnar
diversity selection (equal coefficients were taken in the order of the variables; they are now shuffled). Validated with gadapt 0.6.7. It
uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with 0.6.8 (requirements.txt): with them off, 0.6.8 gives the
same seeded runs as 0.6.7 (checked).

HOW IT WAS FOUND. A search of 100 trials (study gadapt-067-nonseparable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 20
random start trials, --search-space full7, gadapt 0.6.7), with 8 runs per function and trial. full7 is full6 (only configurations that use
AT LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) with the two options that
gadapt 0.6.7 added to "adaptive_step": a target success rate that follows the cost diversity (adaptive_step_min_success_rate) and the
selection of the decision variables by their learned step width ("adaptive_step" in candidate_solution_mutation_selection). It started from
the three configurations validated in the earlier search with the same budget (gadapt-nonseparable-20d-2000-shifted-area, gadapt 0.6.4)
and from the configuration it replaces with the new options added; those variants were worse (-4.23 to -4.56 against -5.02 for it in the
search), and no configuration near the top of the search uses either option. The score was the AREA score: a run that reaches a gap of
1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to
[1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 78, the best of the three
configurations validated (-4.60 to -4.87).

Its diversity rules: the number of candidate solutions to mutate is set by the cost diversity of the population or at random ("strict");
the parents of the next generation are chosen for mutation by their diversity or at random (parent_diversity, sampled by the roulette
wheel); the candidate solutions to mutate are chosen by the variable columnar diversity (sampled by the roulette wheel); the crossover
probability follows the variable columnar diversity, but between 0.319 and 0.319, so it is in effect fixed at 0.32. The decision variables
are mutated by "adaptive_step" (a step size that grows after successful mutations and shrinks after failed ones; it is not a diversity
rule), with a random share of 0.031.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -4.87 for this configuration, -4.67 for the
configuration it replaced (the earlier search with the same budget), -4.01 for non_separable_functions (tuned for 50 variables and 800
evaluations per variable; validated with gadapt 0.6.4 on the same seeds) and -1.16 for GAdapt with a population of 64 and the default
operators; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean log10 gap per
function:

    function                      default      non_separable_functions     replaced (2,000/variable)      this configuration
    Rosenbrock                    -2.28        -3.29                       -3.47                          -3.54    (about 8e-4: not solved)
    Ackley                        -3.57        -9.13                       -9.19                          -9.21
    Griewank                      -2.55        -3.34                       -2.44                          -3.05    (median 0.02: see below)
    Schwefel 1.2                  +2.63        -4.18                       -8.24                          -8.35
    Expanded Schaffer F6          -0.04        -0.11                       -0.02                          -0.19    (about 0.8: not solved)

Better than the replaced configuration on all 5 functions, but by small margins except on Griewank, where a run either reaches 1e-8 or
stops in a local minimum near 0.01 and more runs got out here (still fewer than half), and on Expanded Schaffer F6, which neither solves.
The two were not compared with a paired test. Against non_separable_functions it is better on 4 of the 5 functions and worse on Griewank.

The configuration: a population of only 11, of which 10 are kept (elite 89 %); 6 crossover parents taken from the top down, uniform
crossover; nearly all candidate solutions mutated (93 %), 28 % of their decision variables, with a first step of "adaptive_step" of 0.26
of the range; a saturation reset after 3839 generations without a better minimal cost.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=11,
    keep_elitism_percentage=89.09,
    number_of_crossover_parents=6,
    percentage_of_mutation_candidate_solutions=93.24,
    percentage_of_mutation_decision_variables=28.13,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.03091,
    parent_selection="from_top_to_bottom",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.2621,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.5575,
    crossover="uniform",
    crossover_probability_method="variable_columnar_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.3189,
    crossover_max_probability=0.3192,
    saturation_to_reset=3839,
    immigration_number=0,
    ensure_unique_individuals=False,
)
