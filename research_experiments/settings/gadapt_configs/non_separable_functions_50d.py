"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 50 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (100,000
evaluations). `--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 50 variables
(see config_selection), whatever the budget; so a run with 50 variables and another budget gets it too.

Needs gadapt >= 0.6.13 (directional_diversity_probability; learned_coordinates_probability needs 0.6.10). Validated with gadapt 0.6.13.

HOW IT WAS FOUND. A search of 200 trials (study gadapt-0613-nonseparable-50d-2000-shifted-area of gadapt_hyperparameter_optimization, 60
random start trials, --search-space full8-0613, gadapt 0.6.13), with 8 runs per function and trial. full8-0613 always uses the directional
diversity (probability 0.1 to 1); every other rule is optional. The only warm starts were GAdapt's defaults with the directional diversity
at 1 and populations of 100, 150, 300 and 600, no earlier winner. The score was the AREA score: a run that reaches a gap of 1e-8 counts as
a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over
the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 167, the best of the three configurations
validated (-5.86 to -6.61).

What a mutated candidate solution gets: with probability 0.24 all its values from the DIRECTIONAL DIVERSITY (a new point around the
weighted centre of the better half of the kept candidate solutions, spread as the kept ones are); of the rest, 71 % from the LEARNED
COORDINATES (crossover and mutation along directions learned from the successful steps, as in the covariance adaptation of CMA-ES; NOT a
diversity rule); the others (about 22 % of all) by the usual rules: the number of decision variables to mutate is set by the variable
columnar diversity or by "adaptive_step", the variables are chosen at random and mutated by "adaptive_step" (a step size that grows after
successful mutations and shrinks after failed ones; not a diversity rule). Its other diversity rules: the number of candidate solutions to
mutate follows the cost diversity or the variable columnar diversity (or is random), and the crossover probability follows the cost
diversity (0.249 to 0.361).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.61 for this configuration and -0.72 for GAdapt with
a population of 64 and the default operators; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with
5 functions). A second paired test on other seeds, 20 runs per function, against non_separable_functions (the file that auto used for 50
variables before): -6.31 against -3.29, better in 84 of 100 pairs, 70 against 27 runs solved. Mean log10 gap per function:

    function                  validation (10 runs)             second test (20 runs)
                              default    this configuration    non_separable_functions    this configuration
    Rosenbrock                 -1.73      -8.89                 -4.00                      -8.89
    Ackley                     -3.15      -8.96                 -8.79                      -8.96
    Griewank                   -3.42      -7.07                 -4.17                      -5.60
    Schwefel 1.2               +4.05      -8.43                 +0.23                      -8.44
    Expanded Schaffer F6       +0.64      +0.30                 +0.28                      +0.33   (not solved)

WHERE THE GAIN COMES FROM. Not from the directional diversity. In the second test, the same configuration without it scored -6.22 (68 runs
solved; better than with it in 78 of 100 pairs, by solving sooner; only Griewank was worse, 8 runs solved against 10). Without the learned
coordinates it scored -2.96 (28 solved, no run of Rosenbrock or Schwefel 1.2), and without both -2.77. So the gain over the older
configurations on Rosenbrock and Schwefel 1.2 comes from the learned coordinates, which are not a diversity rule. This
configuration is therefore no evidence that the directional diversity helps here.
(Its other settings were tuned with the learned coordinates on.)

With EVERY diversity rule off (also the cost and columnar rules and the diversity-driven crossover probability; nothing tuned again) it
is a little better: -6.62 against -6.31, 73 against 70 runs solved, better in 85 of 100 pairs. At 50 variables the diversity rules of
this configuration do not help.

The configuration: a population of 28, about a quarter of it kept; 2 crossover parents taken from the top down, blending crossover; a
saturation reset after 565 generations without a better minimal cost; no immigration.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]


GADAPT_PARAMETERS = dict(
    population_size=28,
    keep_elitism_percentage=23.65,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=78.51,
    percentage_of_mutation_decision_variables=15.68,
    population_mutation_rate="cost_diversity, variable_columnar_diversity, random, strict",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="variable_columnar_diversity, adaptive_step",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.2401,
    adaptive_step_min_success_rate=0.09081,
    directional_diversity_probability=0.2423,   # how often a mutated candidate solution is created by the directional diversity (gadapt >= 0.6.13)
    learned_coordinates_probability=0.7142,     # of the others, how often by the learned coordinates (gadapt >= 0.6.10); not a diversity rule
    parent_selection="from_top_to_bottom",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=2.431,
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=2.5,
    mutation_focus_exploration_probability=0.4289,
    crossover="blending",
    crossover_probability_method="cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.2486,
    crossover_max_probability=0.3609,
    saturation_to_reset=565,
    immigration_number=0,
    ensure_unique_individuals=False,
)
