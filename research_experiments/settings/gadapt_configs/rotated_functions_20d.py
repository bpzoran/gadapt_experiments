"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(40,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.13 (directional_diversity_probability). Validated with gadapt 0.6.13.

HOW IT WAS FOUND. A search of 200 trials (study gadapt-0613-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 60
random start trials, --search-space full8-0613, gadapt 0.6.13), with 4 runs per function and trial. full8-0613 always uses the directional
diversity (probability 0.1 to 1); every other rule is optional, the learned coordinates too. It was tuned from the beginning: the only warm
starts were GAdapt's defaults with the directional diversity at 1 and populations of 100, 200 and 400, no earlier winner. The search used
its own shifts and rotations, not the published ones of this project. The score was the AREA score: a run that reaches a gap of 1e-8 counts
as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2],
over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial 172, the best of the three configurations
validated (-5.37 to -5.72).

Its diversity rules: a mutated candidate solution gets all its values, with probability 0.95, from the DIRECTIONAL DIVERSITY: a new point
around the weighted centre of the better half of the kept candidate solutions, spread as the kept ones are, so that variables that change
together stay together. Of the other mutated candidate solutions, 86 % use the learned coordinates (not a diversity rule); the rest is
mutated by the variable columnar diversity, at random or from a normal distribution. The number of candidate solutions to mutate follows the
cost diversity, the variable columnar diversity or chance; the offspring to mutate are chosen by the diversity of their parents
(parent_diversity); the crossover probability follows the cost diversity. The learned coordinates matter little here: they act on about
4 % of the mutated candidate solutions, and only 3 of the 12 best trials of the search use them.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -5.72 for this configuration, -3.66 for the
configuration it replaced (gadapt-0610 trial 90, on the same seeds) and -0.03 for GAdapt with a population of 64 and the default operators;
better than the default on all 10 functions (Wilcoxon p = 0.002). Mean log10 gap per function:

    function                      default      replaced      this configuration
    Sphere                        -6.83        -8.68         -8.68
    Rastrigin                     +1.39        +1.38         +1.08    (about 12: not solved)
    Styblinski-Tang               +0.67        -3.60         -4.55    (more than half of the runs solved)
    High-Conditioned Elliptic     +6.31        +5.52         -4.12    (about 8e-5: not to 1e-8)
    Levy                          +0.41        -7.70         -8.59
    Rosenbrock                    -1.95        -4.19         -8.50
    Ackley                        -1.16        -8.46         -8.44
    Griewank                      -2.23        -7.92         -7.92
    Schwefel 1.2                  +2.31        -3.80         -8.27
    Expanded Schaffer F6          +0.83        +0.86         +0.76    (about 6: not solved)

The gain is mostly on High-Conditioned Elliptic, Rosenbrock and Schwefel 1.2. Rastrigin and Expanded Schaffer F6 are solved by neither.
Not tested on the published shifts and rotations of this project.

The configuration: a population of 142, about three quarters of it kept; 106 crossover parents chosen by the roulette wheel from the
evaluated candidate solutions, blending crossover; 1 immigrant per generation; no saturation reset.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]


GADAPT_PARAMETERS = dict(
    population_size=142,
    keep_elitism_percentage=76.51,
    number_of_crossover_parents=106,
    percentage_of_mutation_candidate_solutions=67.82,
    percentage_of_mutation_decision_variables=28.01,
    population_mutation_rate="cost_diversity, variable_columnar_diversity, random",
    population_mutation_selection="parent_diversity",
    candidate_solution_mutation_rate="variable_columnar_diversity, random",
    candidate_solution_mutation_selection="variable_columnar_diversity, random",
    decision_variable_mutation="variable_columnar_diversity, random, normal_distribution",
    directional_diversity_probability=0.9481,   # how often a mutated candidate solution is created by the directional diversity (gadapt >= 0.6.13)
    learned_coordinates_probability=0.857,   # of the rest: crossover and mutation along learned coordinates (gadapt >= 0.6.10)
    parent_selection="roulette_wheel",
    parent_pool="evaluated",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="tournament",
    normal_distribution_mutation_min_std_dev=0.0009308,
    normal_distribution_mutation_max_std_dev=0.1577,
    normal_distribution_mutation_min_std_dev_decay_generations=25.0,
    mutation_focus_generations=None,
    mutation_focus_exploration_probability=0.1,
    crossover="blending",
    crossover_probability_method="cost_diversity",
    crossover_probability=0.5,
    crossover_min_probability=0.2618,
    crossover_max_probability=0.841,
    saturation_to_reset=None,
    immigration_number=1,
    ensure_unique_individuals=False,
)
