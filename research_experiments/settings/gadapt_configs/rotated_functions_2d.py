"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 2 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(4,000 evaluations). `--gadapt_config auto` chooses it instead of rotated_functions when a rotated function runs with 2 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with 0.6.8 (requirements.txt):
with them off, 0.6.8 gives the same seeded runs as 0.6.7.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-noas-all-2d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 40
random start trials, --search-space full6-noas, gadapt 0.6.7: the full6 space of the 20-variable campaign (only configurations that use AT
LEAST ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) without adaptive_step), with
4 runs per function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from
the configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8
x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 224, the best of the three configurations validated (-6.21 to -6.36).

Its diversity mutation: the candidate solutions to mutate are chosen by the parent diversity or at random, and their decision variables are
mutated by the cost diversity. The number of candidate solutions to mutate uses no diversity rule (population_mutation_rate "strict"). No
adaptive_step.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -6.36 for this configuration, -5.45 for the 20-variable
configuration rotated_functions_20d (trial 91), -5.77 for what auto chose for 2 variables before (rotated_functions) and -5.84 for GAdapt
with a population of 64 and the default operators; better than the baseline on 8 of the 10 functions (Wilcoxon p = 0.064). Mean log10 gap
per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -9.08        -8.53        -8.93        -9.10
    Rastrigin                    -7.82        -6.84        -5.17        -7.76
    Styblinski-Tang              -8.89        -8.41        -8.79        -8.90
    High-Conditioned Elliptic    +2.28        +2.13        +1.90        +2.35   (median gap 8e+02: not solved in most runs)
    Levy                         -9.00        -8.54        -8.43        -9.02
    Rosenbrock                   -5.19        -6.67        -5.84        -7.64
    Ackley                       -8.33        -4.88        -8.60        -8.68
    Griewank                     -2.61        -3.24        -3.19        -3.42   (median gap 7e-03: not solved in most runs)
    Schwefel 1.2                 -8.14        -7.58        -8.64        -8.71
    Expanded Schaffer F6         -1.65        -1.94        -1.99        -2.69   (median gap 2e-02: not solved in most runs)

Better than what auto chose before (rotated_functions) on 9 of the 10 functions. The clearest gains: Rosenbrock, now solved in most runs
(median gap 9e-9, against 4e-6), Rastrigin (fewer runs in a local minimum: -7.76 against -5.17) and Expanded Schaffer F6 (closer, though
not solved: median 2e-2). The rotated High-Conditioned Elliptic is solved by no GAdapt configuration compared here (gaps of 1e2 to 1e3),
and Griewank and Expanded Schaffer F6 by none either. The 20-variable configuration (adaptive_step, population 111) is worse with 2
variables (-5.45), mostly through Ackley.

A population of 112, of which 58 % are kept; 22 parents chosen by tournament and blended with a probability of 0.80; 17 % of the candidate
solutions mutated, most of their decision variables (89 %); a narrow normal-distribution step (0.0034 to 0.20 of the range, its lower bound
decaying from generation 2.5 on); a saturation reset after 2 generations.

Not validated for other numbers of variables, other budgets. The population differs from the common one (--population_size, 64), so GAdapt
does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=112,
    keep_elitism_percentage=57.85,
    number_of_crossover_parents=22,
    percentage_of_mutation_candidate_solutions=16.93,
    percentage_of_mutation_decision_variables=88.88,
    population_mutation_rate="strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="cost_diversity",
    parent_selection="tournament",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="from_top_to_bottom",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.003381,
    normal_distribution_mutation_max_std_dev=0.201,
    normal_distribution_mutation_min_std_dev_decay_generations=2.5,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.2222,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.8011,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=2,
    immigration_number=4,
    ensure_unique_individuals=False,
)
