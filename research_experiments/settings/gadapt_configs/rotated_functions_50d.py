"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 50 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(100,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 50 variables (see
config_selection), whatever the budget; so a run with 50 variables and another budget gets it too.

Needs gadapt >= 0.6.13 (directional_diversity_probability; same_parents_tolerance needs 0.6.12, learned_coordinates_probability 0.6.10).
Validated with gadapt 0.6.13.

HOW IT WAS FOUND. A search of 200 trials (study gadapt-0613-all-50d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 60
random start trials, --search-space full8-0613, gadapt 0.6.13), with 4 runs per function and trial. full8-0613 always uses the directional
diversity (probability 0.1 to 1); every other rule is optional. The only warm starts were GAdapt's defaults with the directional diversity
at 1 and populations of 100, 150, 300 and 600, no earlier winner. The score was the AREA score: a run that reaches a gap of 1e-8 counts as
a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over
the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 112, the best of the three configurations
validated (-2.65 to -2.78; no two of them differ significantly).

What a mutated candidate solution gets: with probability 0.82 all its values from the DIRECTIONAL DIVERSITY (a new point around the
weighted centre of the better half of the kept candidate solutions, spread as the kept ones are); of the rest, 49 % from the LEARNED
COORDINATES (crossover and mutation along directions learned from the successful steps, as in the covariance adaptation of CMA-ES; NOT a
diversity rule); the others (about 9 % of all) by the usual rules: the number of decision variables to mutate is set by the variable
columnar diversity or at random, the variables are chosen at random or by "adaptive_step" and mutated by "adaptive_step" (a step size that
grows after successful mutations and shrinks after failed ones; not a diversity rule). Its other diversity rules: the number of candidate
solutions to mutate is set by the variable columnar diversity (or is random, or "strict"), those with parents that are nearly the same go
first (or they are chosen at random), the crossover probability follows the cost diversity (0.589 to 0.884), and so does the target success
rate of "adaptive_step" (down to 0.029).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -2.78 for this configuration and 0.87 for GAdapt with a
population of 64 and the default operators; better than the default on all 10 functions (Wilcoxon p = 0.002). A second paired test on other
seeds, 10 runs per function, against rotated_functions (the file that auto used for 50 variables before): -2.84 against -2.29, better in 53
of 100 pairs, worse in 46, and 33 against 34 runs solved: NOT a reliable gain over that file. Against the file that was tuned for 50
variables and 800 evaluations per variable: -2.84 against -0.97, better in 72 of 100 pairs. Mean log10 gap per function:

    function                  validation (10 runs)             second test (10 runs)
                              default    this configuration    rotated_functions    this configuration
    Sphere                     -5.51      -8.52                 -8.80                -8.51
    Rastrigin                  +1.95      +1.31                 +1.85                +1.31   (not solved)
    Styblinski-Tang            +1.80      +1.44                 +1.62                +0.70
    High-Conditioned Elliptic  +7.04      +5.30                 +6.04                +5.35   (not solved)
    Levy                       +1.17      -8.44                 -0.91                -8.43
    Rosenbrock                 -1.51      -4.13                 -7.68                -3.96
    Ackley                     +0.43      -8.02                 -8.62                -7.99
    Griewank                   -2.09      -8.41                 -8.65                -8.41
    Schwefel 1.2               +4.16      +0.39                 +1.00                +0.27
    Expanded Schaffer F6       +1.29      +1.24                 +1.30                +1.25   (not solved)

So it is much better than rotated_functions on Levy and much worse on Rosenbrock (3 of 10 runs solved there by rotated_functions, none
here).

THE DIRECTIONAL DIVERSITY HELPS HERE (unlike for the non-separable functions, see non_separable_functions_50d). In the second test:

    without the directional diversity                              -1.86 (28 runs solved; worse in 88 of 100 pairs)
    without the learned coordinates                                -2.78 (31)
    without both                                                   +0.06 (8)
    directional diversity as the ONLY diversity rule               -2.78 (32)
    the same, without the learned coordinates                      -2.70 (30)
    every diversity rule off                                       -2.15 (40)

As the only diversity rule it does about as well as this configuration, also without the learned coordinates. With every diversity rule off
the mean is worse but more runs are solved, because Ackley then ends just under 1e-8 and with the directional diversity mostly just over
it. The other settings were tuned with the directional diversity on, so these arms do not show what a configuration tuned without it
reaches.

The configuration: a population of 306, about 61 % of it kept; 72 parents taken at random, uniform crossover; a saturation reset after 6
generations without a better minimal cost; no immigration.

Not validated for other numbers of variables, other budgets or functions that are not rotated. The population size differs from the common
one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]


GADAPT_PARAMETERS = dict(
    population_size=306,
    keep_elitism_percentage=60.85,
    number_of_crossover_parents=72,
    percentage_of_mutation_candidate_solutions=54.06,
    percentage_of_mutation_decision_variables=9.33,
    population_mutation_rate="variable_columnar_diversity, random, strict",
    population_mutation_selection="same_parents, random",
    same_parents_tolerance=0.0003683,           # parents this close count as the same (gadapt >= 0.6.12)
    candidate_solution_mutation_rate="variable_columnar_diversity, random",
    candidate_solution_mutation_selection="random, adaptive_step",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.09363,
    adaptive_step_min_success_rate=0.0294,
    directional_diversity_probability=0.8222,   # how often a mutated candidate solution is created by the directional diversity (gadapt >= 0.6.13)
    learned_coordinates_probability=0.486,      # of the others, how often by the learned coordinates (gadapt >= 0.6.10); not a diversity rule
    parent_selection="random",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.3723,
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=1.0,
    mutation_focus_exploration_probability=0.08676,
    crossover="uniform",
    crossover_probability_method="cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.5893,
    crossover_max_probability=0.884,
    saturation_to_reset=6,
    immigration_number=0,
    ensure_unique_individuals=False,
)
