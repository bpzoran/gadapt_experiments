"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(40,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.2 ("adaptive_step"). Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it
runs the same with 0.6.8 (requirements.txt): with them off, 0.6.8 gives the same seeded runs as 0.6.7 (checked).

HOW IT WAS FOUND. A search of 100 trials (study gadapt-067-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 20
random start trials, --search-space full7, gadapt 0.6.7), with 4 runs per function and trial. full7 is full6 (only configurations that use
AT LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) with the two options that
gadapt 0.6.7 added to "adaptive_step": a target success rate that follows the cost diversity (adaptive_step_min_success_rate) and the
selection of the decision variables by their learned step width ("adaptive_step" in candidate_solution_mutation_selection). It started from
the three configurations validated in the earlier search with the same budget (gadapt-all-20d-2000-shifted-rotated-area, gadapt 0.6.4) and
from the configuration it replaces with the new options added. The new selection looked better in the search, but the two validated
configurations that use it (-2.06 and -2.33) were worse than the replaced one; this configuration uses neither option. The score was the
AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap.
This is trial 91, the best of the three configurations validated (-2.06 to -2.81).

Its diversity rules: the number of candidate solutions to mutate is set by the variable columnar diversity of the population or at random
("strict"); the crossover probability follows the cost diversity of the population (between 0.39 and 0.95). The decision variables are
mutated by "adaptive_step" (a step size that grows after successful mutations and shrinks after failed ones; it is not a diversity rule),
with a random share of 0.10.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -2.81 for this configuration, -2.51 for the
configuration it replaced (the earlier search with the same budget), -2.05 for rotated_functions (tuned for 50 variables and 800
evaluations per variable; validated with gadapt 0.6.4 on the same seeds) and -0.05 for GAdapt with a population of 64 and the default
operators; better than the default on all 10 functions (Wilcoxon p = 0.002). Mean log10 gap per function:

    function                      default      rotated_functions     replaced (2,000/variable)      this configuration
    Sphere                        -7.13        -8.91                 -8.62                          -8.60
    Rastrigin                     +1.39        +1.24                 +1.17                          +1.17    (about 16: not solved)
    Styblinski-Tang               +0.70        +0.48                 -2.61                          -6.44    (median 4e-9: mostly solved)
    High-Conditioned Elliptic     +6.31        +6.36                 +6.33                          +6.04    (about 1e6: not solved)
    Levy                          +0.41        -5.02                 -5.28                          -4.78    (median 3e-6: not to 1e-8)
    Rosenbrock                    -1.94        -1.50                 -2.21                          -2.32    (about 0.008: not solved)
    Ackley                        -1.16        -8.69                 -8.43                          -8.15
    Griewank                      -2.25        -6.90                 -8.34                          -7.80
    Schwefel 1.2                  +2.32        +1.53                 +2.12                          +2.01    (about 130: not solved)
    Expanded Schaffer F6          +0.83        +0.86                 +0.83                          +0.80    (about 7: not solved)

WEAK EVIDENCE against the replaced configuration: the gain in the mean is Styblinski-Tang, where a run either finds the global minimum or
stops in a local one, and most runs found it here (median 4e-9, against 14). On the other functions it is better on 4 (Elliptic,
Rosenbrock, Schwefel 1.2, Expanded Schaffer F6, by small margins and none solved), worse on 4 (Sphere a little; Levy, Ackley, Griewank) and
equal on Rastrigin. Against rotated_functions it is better on Styblinski-Tang, Griewank, Rosenbrock and Elliptic, and worse on Sphere,
Levy, Ackley and Schwefel 1.2.

The configuration: a population of 111, of which 82 are kept (elite 74 %); 27 parents chosen at random from all the evaluated candidate
solutions, BLX-alpha crossover with alpha 0.28; two thirds of the candidate solutions mutated (67 %), 5 % of their decision variables, with
a first step of "adaptive_step" of 1.96 of the range; a saturation reset after 2078 generations without a better minimal cost.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=111,
    keep_elitism_percentage=74.20,
    number_of_crossover_parents=27,
    percentage_of_mutation_candidate_solutions=67.21,
    percentage_of_mutation_decision_variables=5.044,
    population_mutation_rate="variable_columnar_diversity, random, strict",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.1043,
    parent_selection="random",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=1.958,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=1.0,
    mutation_focus_exploration_probability=0.4259,
    crossover="blx",
    crossover_blx_alpha=0.2831,
    crossover_probability_method="cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.3902,
    crossover_max_probability=0.9507,
    saturation_to_reset=2078,
    immigration_number=0,
    ensure_unique_individuals=False,
)
