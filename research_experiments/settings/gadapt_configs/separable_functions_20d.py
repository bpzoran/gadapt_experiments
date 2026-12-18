"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (40,000 evaluations).
`--gadapt_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables (see config_selection);
with other numbers of variables auto keeps separable_functions.

Needs gadapt >= 0.6.4: the candidate solutions to mutate are chosen by "variable_columnar_diversity, random", and 0.6.4 fixed the columnar
diversity selection (equal coefficients were taken in the order of the variables; they are now shuffled). Validated with gadapt 0.6.4.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-separable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 40 random
start trials, --search-space full6, gadapt 0.6.4), with 8 runs per function and trial. It started from the best configurations of the
earlier search with 10,000 evaluations per variable. The full6 space only allows configurations that use AT LEAST ONE DIVERSITY MUTATION
RULE, follows the rules of the GAdapt README and tunes no parameter that does not change the run. The score was the AREA score: a run that
reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its convergence curve (the log10 of the best gap so
far, clipped to [1e-8, 1e2], over the budget, normalized), so a run that gets there sooner, and gets closer sooner, scores lower; a run
that does not reach 1e-8 keeps its final gap. A mean log10 gap of -9 is thus "solved, with a curve 10 % of the way between 1e-8 and 1e2".
This is trial 196, the best of the three configurations validated (-8.96 to -9.00).

Its diversity mutation: the number of candidate solutions to mutate is set by the cost diversity of the population or at random ("strict":
the cost diversity rule is applied in every generation where it allows it); the candidate solutions to mutate are chosen by the variable
columnar diversity or at random; their decision variables are mutated by the cost diversity rule or at random.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -9.00 for this configuration, -8.97 for the
configuration it replaced (tuned for 10,000 evaluations per variable), -8.88 for separable_functions (tuned for 50 variables and 800
evaluations per variable) and -4.49 for GAdapt with a population of 64 and the default operators; better than the default on all 5
functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Every run of this configuration reached 1e-8. Mean log10 gap per
function:

    function                      default      separable_functions     replaced (10,000/variable)     this configuration
    Sphere                        -6.90        -9.09                   -9.27                          -9.32
    Rastrigin                     -3.21        -8.66                   -8.63                          -8.70
    Styblinski-Tang               -5.60        -8.96                   -9.12                          -9.20
    High-Conditioned Elliptic     -0.10        -8.60                   -8.60                          -8.57
    Levy                          -6.63        -9.07                   -9.24                          -9.20

The three tuned configurations are close: they all solve every function, and differ only in how fast. The search ended on a plateau (the
top configurations differ by 0.04), so only the broad features matter: a small population of 14, of which 5 are kept; 2 parents chosen
by tournament and blended with a probability of 0.82; 42 % of the candidate solutions mutated, about 4 % of their decision variables
(fewer than one of 20 on average); a wide normal-distribution step (0.00013 to 1.99 of the range, its lower bound decaying from
generation 5 on); no saturation reset.

Removing the diversity rules one at a time from this configuration (50 runs per function): without the cost diversity of the mutated
decision variables (random only) no run reaches 1e-8 (-1.7); without the cost diversity of the number of mutated candidate solutions one
Rastrigin run of 50 stops at a gap of 1 (-8.79); without the columnar diversity selection of the candidate solutions nothing changes
(-9.01, against -9.00).

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=14,
    keep_elitism_percentage=38.41,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=42.22,
    percentage_of_mutation_decision_variables=3.832,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity, random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="tournament",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="roulette_wheel",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="tournament",
    normal_distribution_mutation_min_std_dev=0.0001297,
    normal_distribution_mutation_max_std_dev=1.991,
    normal_distribution_mutation_min_std_dev_decay_generations=5.0,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.2298,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.8194,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    saturation_to_reset=None,
    immigration_number=0,
    ensure_unique_individuals=False,
)
