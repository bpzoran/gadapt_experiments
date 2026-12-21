"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions with 2 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations).
`--gadapt_config auto` chooses it instead of separable_functions when a separable function runs with 2 variables (see config_selection);
with other numbers of variables auto keeps separable_functions.

Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with 0.6.8 (requirements.txt):
with them off, 0.6.8 gives the same seeded runs as 0.6.7.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-noas-separable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 40 random
start trials, --search-space full6-noas, gadapt 0.6.7: the full6 space of the 20-variable campaign (only configurations that use AT LEAST
ONE DIVERSITY MUTATION RULE, the rules of the GAdapt README, no parameter that does not change the run) without adaptive_step), with 8 runs
per function and trial, started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the
configuration auto chose for 2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x
A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget,
normalized), so of two runs that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is
trial 206, the best of the three configurations validated (-9.18 to -9.36).

Its diversity mutation: the number of candidate solutions to mutate is set by the cost diversity of the population or at random ("strict":
the cost diversity rule is applied in every generation where it allows it); the candidate solutions to mutate are chosen by the parent
diversity (sampled from the top to the bottom) or at random; their decision variables are mutated by the variable columnar diversity, the
cost diversity or at random. No adaptive_step.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -9.36 for this configuration, -9.26 for the 20-variable
configuration separable_functions_20d (trial 303), -9.17 for what auto chose for 2 variables before (separable_functions) and -8.82 for
GAdapt with a population of 64 and the default operators; better than the baseline on all 5 functions (Wilcoxon p = 0.062). The median gap
of this configuration is below 1e-8 on every function. Mean log10 gap per function:

    function                     baseline     20-var       auto 2-var   this
    Sphere                       -9.08        -9.59        -9.35        -9.62
    Rastrigin                    -8.75        -9.04        -9.04        -8.96
    Styblinski-Tang              -8.90        -9.39        -9.27        -9.48
    High-Conditioned Elliptic    -8.29        -8.69        -8.74        -8.98
    Levy                         -9.07        -9.59        -9.44        -9.75

Every configuration compared here solves every function in most runs; the differences are in how fast. This one is faster than both the
configuration auto chose before (separable_functions, tuned for 50 variables) and the 20-variable configuration on 4 of the 5 functions
(Sphere, Styblinski-Tang, High-Conditioned Elliptic, Levy) and a little slower on Rastrigin. The second validated configuration (trial 151,
-9.33) is nearly as good, so the gain over the 20-variable configuration (0.10) is real but small.

A population of 22, of which 16 % are kept; 2 parents chosen by tournament and blended with a probability of 0.97; 64 % of the candidate
solutions mutated; a normal-distribution step from 0.00089 to 0.62 of the range, its lower bound decaying from generation 5 on; no
saturation reset.

Not validated for other numbers of variables, other budgets or rotated functions. The population differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=22,
    keep_elitism_percentage=15.97,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=63.99,
    percentage_of_mutation_decision_variables=3.943,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="variable_columnar_diversity, cost_diversity, random",
    parent_selection="tournament",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="from_top_to_bottom",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.0008903,
    normal_distribution_mutation_max_std_dev=0.6202,
    normal_distribution_mutation_min_std_dev_decay_generations=5.0,
    mutation_focus_generations=2.5,
    mutation_focus_exploration_probability=0.1489,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.9731,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=None,
    immigration_number=0,
    ensure_unique_individuals=False,
)
