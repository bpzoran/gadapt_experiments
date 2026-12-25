"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(40,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

Needs gadapt >= 0.6.10 (learned_coordinates_probability). Validated with gadapt 0.6.10.

HOW IT WAS FOUND. A search of 100 trials (study gadapt-0610-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 20
random start trials, --search-space full8, gadapt 0.6.10), with 4 runs per function and trial. full8 is full7 (only configurations that
use AT LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) with the learned
coordinates and the arithmetic crossover of gadapt 0.6.10 and the "adaptive_step" mutation rate of the decision variables. It started from
the three configurations validated in the earlier search (gadapt-067-all-20d-2000-shifted-rotated-area) and from the configuration it
replaces with the new options added. The search used its own shifts and rotations, not the published ones of this project. The score was
the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the
log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap.
This is trial 90, the best of the three configurations validated (-2.64 to -3.51).

The learned coordinates matter most: the 12 best trials all use them, with a probability of 0.62 to 0.79, together with the target success
rate that follows the cost diversity. Adding them (0.5) to the replaced configuration without tuning it again gives less than half of the
gain below. The arithmetic crossover and the "adaptive_step" mutation rate are in none of the best trials (tried in only 5 and 6).

Its diversity rules: the number of candidate solutions to mutate is set by the variable columnar diversity, at random or "strict" (one of
the three, chosen at random); the crossover probability follows the variable columnar diversity (between 0.36 and 0.99) or is fixed (0.93);
the target success rate of "adaptive_step" follows the cost diversity (from 0.2 down to 0.013). "adaptive_step" itself and the learned
coordinates are not diversity rules: they learn from successful mutations.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -3.51 for this configuration, -2.81 for the
configuration it replaced, -3.03 for the replaced one with learned coordinates (0.5) and -0.03 for GAdapt with a population of 64 and the
default operators; better than the default on 9 of 10 functions (Wilcoxon p = 0.004).

FINAL TEST on the published shifts and rotations of this project, which the search did not use: 20 other seeds per function, paired, the
mean log10 of the final gap (not below 1e-8): -3.26 against -2.13 for the replaced configuration, better in 19 of the 20 seeds
(p = 0.00001). Mean log10 gap per function:

                                  validation (area)             final test (final gap)
    function                      default  replaced  this       replaced  this    seeds better / worse
    Sphere                        -6.97    -8.60     -8.67      -8.00     -8.00   0 / 0     (about 22 % fewer evaluations to 1e-8)
    Rastrigin                     +1.39    +1.17     +1.36      +1.17     +1.38   1 / 19    (about 23: not solved)
    Styblinski-Tang               +0.70    -6.44     -2.61      -1.00     -0.46   8 / 9     (4 of 20 runs solved, 5 before)
    High-Conditioned Elliptic     +6.31    +6.04     +5.33      +6.24     +5.43   20 / 0    (about 3e5: not solved)
    Levy                          +0.41    -4.78     -6.95      -4.92     -7.30   18 / 2    (18 of 20 runs solved, none before)
    Rosenbrock                    -1.94    -2.32     -4.58      -2.86     -4.99   20 / 0    (about 1e-5: not to 1e-8)
    Ackley                        -1.12    -8.15     -8.46      -7.89     -8.00   12 / 0
    Griewank                      -2.21    -7.80     -7.25      -6.80     -7.41   4 / 1     (18 of 20 runs solved, 16 before)
    Schwefel 1.2                  +2.32    +2.01     -4.09      +1.96     -4.13   20 / 0    (about 5e-5: not to 1e-8)
    Expanded Schaffer F6          +0.84    +0.80     +0.86      +0.80     +0.84   7 / 13    (about 7: not solved)

STRONG EVIDENCE of a gain on Schwefel 1.2, Rosenbrock, Levy and High-Conditioned Elliptic. It is a little WORSE on Rastrigin
(p < 0.0001) and Expanded Schaffer F6 (p = 0.036), which no configuration solves. There is no evidence of a difference on Styblinski-Tang
and Griewank, where a run either finds the global minimum or stops in a local one. A run takes about 20 % longer.

The configuration: a population of 185, of which 123 are kept (elite 67 %); 60 parents chosen at random from them, BLX-alpha crossover
with alpha 0.18; 69 % of the candidate solutions mutated, 79 % of these by the crossover and mutation along the learned coordinates, the
others by "adaptive_step" in up to 45 % of their decision variables; a saturation reset after 4 generations without a better minimal cost.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=185,
    keep_elitism_percentage=66.68,
    number_of_crossover_parents=60,
    percentage_of_mutation_candidate_solutions=69.17,
    percentage_of_mutation_decision_variables=44.85,
    population_mutation_rate="variable_columnar_diversity, random, strict",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random, adaptive_step",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.1293,
    adaptive_step_min_success_rate=0.01274,   # the target success rate falls from 0.2 to this as the cost diversity falls (gadapt >= 0.6.7)
    learned_coordinates_probability=0.7893,   # crossover and mutation along learned coordinates (gadapt >= 0.6.10)
    parent_selection="random",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=2.974,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=None,
    mutation_focus_exploration_probability=0.1,
    crossover="blx",
    crossover_blx_alpha=0.1849,
    crossover_probability_method="variable_columnar_diversity, fixed",
    crossover_probability=0.9318,
    crossover_min_probability=0.3572,
    crossover_max_probability=0.9928,
    saturation_to_reset=4,
    immigration_number=0,
    ensure_unique_individuals=False,
)
