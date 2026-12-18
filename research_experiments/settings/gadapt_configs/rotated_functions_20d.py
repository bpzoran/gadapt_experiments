"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(40,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.2 ("adaptive_step"). Validated with gadapt 0.6.4.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 40 random
start trials, --search-space full6, gadapt 0.6.4), with 4 runs per function and trial. It started from the best configurations of the
earlier search with 10,000 evaluations per variable. The full6 space only allows configurations that use AT LEAST ONE DIVERSITY MUTATION
RULE, follows the rules of the GAdapt README and tunes no parameter that does not change the run. The score was the AREA score: a run that
reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so
far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 119, the best
of the three configurations validated (-2.21 to -2.51).

Its diversity rules: the number of candidate solutions to mutate is set by the variable columnar diversity of the population or at random
("strict"); the crossover probability follows the cost diversity of the population (between 0.31 and 0.85) or is fixed (0.86). The decision
variables are mutated by "adaptive_step" (a step size that grows after successful mutations and shrinks after failed ones; it is not a
diversity rule), with a random share of 0.039.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -2.51 for this configuration, -2.03 for the
configuration it replaced (tuned for 10,000 evaluations per variable), -2.05 for rotated_functions (tuned for 50 variables and 800
evaluations per variable) and -0.05 for GAdapt with a population of 64 and the default operators; better than the default on 9 of the 10
functions (Wilcoxon p = 0.006). Mean log10 gap per function:

    function                      default      rotated_functions     replaced (10,000/variable)     this configuration
    Sphere                        -7.13        -8.91                 -8.56                          -8.62
    Rastrigin                     +1.39        +1.24                 +1.97                          +1.17    (about 14: not solved)
    Styblinski-Tang               +0.70        +0.48                 -1.59                          -2.61    (median 14: mostly not solved)
    High-Conditioned Elliptic     +6.31        +6.36                 +6.28                          +6.33    (about 3e6: not solved)
    Levy                          +0.41        -5.02                 -4.57                          -5.28    (median 6e-7: mostly not solved to 1e-8)
    Rosenbrock                    -1.94        -1.50                 -2.04                          -2.21    (about 0.02: not solved)
    Ackley                        -1.16        -8.69                 -7.87                          -8.43
    Griewank                      -2.25        -6.90                 -6.82                          -8.34
    Schwefel 1.2                  +2.32        +1.53                 +2.05                          +2.12    (about 130: not solved)
    Expanded Schaffer F6          +0.83        +0.86                 +0.89                          +0.83    (about 7: not solved)

Against the replaced configuration it is better on 8 of the 10 functions; most of the difference is on Styblinski-Tang, where a run either
finds the global minimum or stops in a local one, and on Griewank, where nearly every run here reached 1e-8. Against rotated_functions it is
better on Styblinski-Tang, Griewank, Rosenbrock and Levy, and a little worse on Sphere, Ackley and Schwefel 1.2.

The configuration: a population of 113, of which 81 are kept (elite 71 %); 42 parents chosen at random from all the evaluated candidate
solutions, BLX-alpha crossover with alpha 0.40; nearly all candidate solutions mutated (92 %), 11 % of their decision variables, with a
first step of "adaptive_step" of 1.57 of the range; a saturation reset after 1615 generations without a better minimal cost.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=113,
    keep_elitism_percentage=71.47,
    number_of_crossover_parents=42,
    percentage_of_mutation_candidate_solutions=91.95,
    percentage_of_mutation_decision_variables=10.62,
    population_mutation_rate="variable_columnar_diversity, random, strict",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random, strict",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.03853,
    parent_selection="random",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=1.567,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=1.0,
    mutation_focus_exploration_probability=0.5607,
    crossover="blx",
    crossover_blx_alpha=0.3963,
    crossover_probability_method="cost_diversity, fixed",
    crossover_probability=0.8559,
    crossover_min_probability=0.3081,
    crossover_max_probability=0.8517,
    saturation_to_reset=1615,
    immigration_number=0,
    ensure_unique_individuals=False,
)
