"""
GAdapt (diversity mutation) optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (40,000
evaluations). `--gadapt_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps non_separable_functions.

Needs gadapt >= 0.6.4: the candidate solutions to mutate are chosen by the variable columnar diversity, and 0.6.4 fixed the columnar
diversity selection (equal coefficients were taken in the order of the variables; they are now shuffled). Validated with gadapt 0.6.4.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-nonseparable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 40
random start trials, --search-space full6, gadapt 0.6.4), with 8 runs per function and trial. It started from the best configurations of
the earlier search with 10,000 evaluations per variable. The full6 space only allows configurations that use AT LEAST ONE DIVERSITY
MUTATION RULE, follows the rules of the GAdapt README and tunes no parameter that does not change the run. The score was the AREA score: a
run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the
best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8 keeps its final gap. This is trial
245, the best of the three configurations validated (-4.22 to -4.67).

Its diversity rules: the number of candidate solutions to mutate is set by the cost diversity of the population or at random ("strict");
the parents of the next generation are chosen for mutation by their diversity or at random (parent_diversity, sampled by the roulette
wheel); the candidate solutions to mutate are chosen by the variable columnar diversity (sampled by tournament); the crossover probability
follows the variable columnar diversity (between 0.09 and 0.25) or is fixed (0.43). The decision variables are mutated by "adaptive_step"
(a step size that grows after successful mutations and shrinks after failed ones; it is not a diversity rule), with a random share of 0.038.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -4.67 for this configuration, -4.71 for the
configuration it replaced (tuned for 10,000 evaluations per variable), -4.01 for non_separable_functions (tuned for 50 variables and 800
evaluations per variable) and -1.16 for GAdapt with a population of 64 and the default operators. Mean log10 gap per function:

    function                      default      non_separable_functions     replaced (10,000/variable)     this configuration
    Rosenbrock                    -2.28        -3.29                       -2.60                          -3.47    (about 1e-3: not solved)
    Ackley                        -3.57        -9.13                       -9.06                          -9.19
    Griewank                      -2.55        -3.34                       -6.35                          -2.44    (median 0.015: mostly not solved)
    Schwefel 1.2                  +2.63        -4.18                       -5.59                          -8.24
    Expanded Schaffer F6          -0.04        -0.11                       +0.03                          -0.02    (about 1: not solved)

WEAK EVIDENCE against the replaced configuration. This one is better on Rosenbrock, Ackley and, clearly, Schwefel 1.2 (every run solved,
against none), the replaced one on Griewank, where a run either reaches 1e-8 or stops in a local minimum near 0.01: there more than half
of its 10 runs got out, against few here (median gap 0.015). That function alone makes the replaced configuration ahead in the mean (by 0.04). Against
the default it is better on 3 of the 5 functions (Wilcoxon p = 0.31): Griewank and Expanded Schaffer F6 stay at the level of the default.

The configuration: a population of only 7, of which 6 are kept (elite 88 %); 2 crossover parents taken from the top down, uniform
crossover; 43 % of the candidate solutions and a third of their decision variables mutated; a saturation reset after 1449 generations
without a better minimal cost.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [5, 7, 8, 13, 14]

GADAPT_PARAMETERS = dict(
    population_size=7,
    keep_elitism_percentage=88.20,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=43.40,
    percentage_of_mutation_decision_variables=33.01,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity",
    decision_variable_mutation="adaptive_step",
    adaptive_step_random_probability=0.03812,
    parent_selection="from_top_to_bottom",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="tournament",
    normal_distribution_mutation_min_std_dev=0.001,
    normal_distribution_mutation_max_std_dev=0.5376,   # the largest (and first) step width of "adaptive_step", a fraction of the range
    normal_distribution_mutation_min_std_dev_decay_generations=None,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.9175,
    crossover="uniform",
    crossover_probability_method="variable_columnar_diversity, fixed",
    crossover_probability=0.4282,
    crossover_min_probability=0.09089,
    crossover_max_probability=0.2464,
    saturation_to_reset=1449,
    immigration_number=0,
    ensure_unique_individuals=False,
)
