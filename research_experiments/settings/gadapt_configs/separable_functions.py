"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations).
`--gadapt_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables (see config_selection);
with other numbers of variables auto keeps separable_functions.

Validated with gadapt 0.6.7. It uses none of the options that 0.6.7 and 0.6.8 added, so it runs the same with 0.6.8 (requirements.txt):
with them off, 0.6.8 gives the same seeded runs as 0.6.7 (checked). It uses the decaying lower bound of the normal-distribution step, which
0.6.6 changed (a smaller floor and a restart of the decay), so with gadapt older than 0.6.6 it runs a little differently.

HOW IT WAS FOUND. A search of 400 trials (study gadapt-dvdiv-separable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 40
random start trials, --search-space dvdiv-pd, gadapt 0.6.7), with 8 runs per function and trial. The dvdiv-pd space only allows
configurations with THREE DIVERSITY RULES: the decision variables are mutated by the cost diversity and/or the variable columnar diversity
(at random or by the normal distribution as well, optionally); the candidate solutions to mutate are chosen by the parent diversity (alone
or with random); the number of candidate solutions to mutate is set by the cost diversity and/or the variable columnar diversity (random and
strict optional). adaptive_step is not allowed; everything else is tuned as in the earlier full6 space (the rules of the GAdapt README, no
parameter that does not change the run). The search started from the best configurations of the earlier searches that meet these rules,
and from the configuration it replaces with parent_diversity added. The score was the AREA score: a run that reaches a gap of 1e-8 counts as
a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over
the budget, normalized), so a run that gets there sooner, and gets closer sooner, scores lower; a run that does not reach 1e-8 keeps its
final gap. A mean log10 gap of -9 is thus "solved, with a curve 10 % of the way between 1e-8 and 1e2". This is trial 303, the best of the
five configurations validated (-8.95 to -9.01).

Its diversity mutation: the number of candidate solutions to mutate is set by the cost diversity of the population or at random ("strict":
the cost diversity rule is applied in every generation where it allows it); the candidate solutions to mutate are chosen by the parent
diversity (sampled by the roulette wheel) or at random; their decision variables are mutated by the cost diversity rule or at random.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -9.01 for this configuration, -8.99 for the
configuration it replaced (trial 196 of the first search with 2,000 evaluations per variable, re-run with gadapt 0.6.7; -9.00 with 0.6.4),
-8.88 for separable_functions (tuned for 50 variables and 800 evaluations per variable; validated with gadapt 0.6.4) and -4.49 for GAdapt
with a population of 64 and the default operators; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible
with 5 functions). Every run of this configuration reached 1e-8 (the median gaps are all 0.4e-9 to 3e-9). Mean log10 gap per function:

    function                      default      separable_functions     replaced (trial 196)     this configuration
    Sphere                        -6.90        -9.09                   -9.32                    -9.34
    Rastrigin                     -3.21        -8.66                   -8.71                    -8.74
    Styblinski-Tang               -5.60        -8.96                   -9.19                    -9.21
    High-Conditioned Elliptic     -0.10        -8.60                   -8.55                    -8.51
    Levy                          -6.63        -9.07                   -9.19                    -9.22

WEAK EVIDENCE of a gain over the configuration it replaced: it is faster on 4 of the 5 functions and slower on the High-Conditioned
Elliptic, but by 0.02 to 0.04 on every function, less than the spread of the five validated configurations; both solve every function. It
was chosen because it is as good and uses three diversity rules (the replaced one used two: the cost diversity of the number of mutated
candidate solutions and of their variables, and the variable columnar diversity for their choice, which made no difference when removed).
In the search, "parent_diversity, random" did better than parent_diversity alone, and the 30 best configurations all mutate the decision
variables by "cost_diversity, random" (none by the variable columnar diversity).

The search ended on a plateau, so only the broad features matter: a small population of 14, of which 4 are kept; 2 parents chosen by
tournament and blended with a probability of 0.72; 64 % of the candidate solutions mutated, about 1 % of their decision variables (fewer
than one of 20 on average); a wide normal-distribution step (up to 2.2 of the range, its lower bound decaying from generation 10 on); no
saturation reset.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=14,
    keep_elitism_percentage=28.31,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=64.04,
    percentage_of_mutation_decision_variables=1.162,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="tournament",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=False,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=1.503e-06,
    normal_distribution_mutation_max_std_dev=2.202,
    normal_distribution_mutation_min_std_dev_decay_generations=10.0,
    mutation_focus_generations=2.5,
    mutation_focus_exploration_probability=0.6614,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.723,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=None,
    immigration_number=0,
    ensure_unique_individuals=False,
)
