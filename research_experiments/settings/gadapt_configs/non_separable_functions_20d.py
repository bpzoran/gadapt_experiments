"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (40,000
evaluations). `--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps non_separable_functions.

Needs gadapt >= 0.6.13 (directional_diversity_probability). Validated with gadapt 0.6.13.

HOW IT WAS FOUND. A search of 200 trials (study gadapt-0613-nonseparable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 60
random start trials, --search-space full8-0613, gadapt 0.6.13), with 8 runs per function and trial. full8-0613 always uses the directional
diversity (probability 0.1 to 1); every other rule is optional. It was tuned from the beginning: the only warm starts were GAdapt's defaults
with the directional diversity at 1 and populations of 100, 200 and 400, no earlier winner. The score was the AREA score: a run that
reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so
far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 121, the best
of the three configurations validated (-6.61 to -6.74).

Its diversity rules: a mutated candidate solution gets all its values, with probability 0.94, from the DIRECTIONAL DIVERSITY: a new point
around the weighted centre of the better half of the kept candidate solutions, spread as the kept ones are, so that variables that change
together stay together. For the other mutated candidate solutions (about 6 %) the usual rules apply: the decision variables to mutate are
chosen by the variable columnar diversity or at random, and mutated by the variable columnar diversity or at random. The number of
candidate solutions to mutate follows the cost diversity or the variable columnar diversity; the offspring to mutate are chosen by the
diversity of their parents (parent_diversity). No adaptive_step and no learned coordinates.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.74 for this configuration, -4.87 for the
configuration it replaced (gadapt-067 trial 78, on the same seeds) and -1.18 for GAdapt with a population of 64 and the default operators;
better than the default on 4 of the 5 functions (Wilcoxon p = 0.125). Mean log10 gap per function:

    function                      default      replaced      this configuration
    Rosenbrock                    -2.27        -3.54         -8.59
    Ackley                        -3.54        -9.21         -8.49    (both solve it; the replaced one faster)
    Griewank                      -2.70        -3.05         -8.63
    Schwefel 1.2                  +2.61        -8.35         -8.36
    Expanded Schaffer F6          -0.02        -0.19         +0.38    (about 3: not solved)

The gain is on Rosenbrock and Griewank, which the replaced configuration did not reliably solve. It is worse on Expanded Schaffer F6,
which neither solves, and slower on Ackley.

The configuration: a population of 165, about half of it kept; 30 crossover parents chosen by the roulette wheel from the evaluated
candidate solutions, blending crossover with probability 0.59; no saturation reset and no immigration.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]


GADAPT_PARAMETERS = dict(
    population_size=165,
    keep_elitism_percentage=48.51,
    number_of_crossover_parents=30,
    percentage_of_mutation_candidate_solutions=68.02,
    percentage_of_mutation_decision_variables=3.329,
    population_mutation_rate="cost_diversity, variable_columnar_diversity",
    population_mutation_selection="parent_diversity",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity, random",
    decision_variable_mutation="variable_columnar_diversity, random",
    directional_diversity_probability=0.9405,   # how often a mutated candidate solution is created by the directional diversity (gadapt >= 0.6.13)
    parent_selection="roulette_wheel",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=3.334e-06,
    normal_distribution_mutation_max_std_dev=0.4533,
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=None,
    mutation_focus_exploration_probability=0.1,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.5928,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=None,
    immigration_number=0,
    ensure_unique_individuals=False,
)
