"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with the CEC standard budget of 10,000 evaluations per variable
(200,000 evaluations). `--gadapt_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps separable_functions.

Needs gadapt >= 0.6.4: the decision variables are chosen by "variable_columnar_diversity, random", and 0.6.4 fixed the columnar diversity
selection (equal coefficients were taken in the order of the variables; they are now shuffled). With gadapt 0.6.3 the configuration runs,
but it is not the one that was validated.

HOW IT WAS FOUND. A search of 250 trials (study gadapt-separable-20d-shifted-target of gadapt_hyperparameter_optimization, 40 random start
trials, --search-space full5, gadapt 0.6.4), started from the separable_functions configuration of this package, with 8 runs per function
and trial. At this budget nearly every good configuration reaches the 1e-8 floor of the gap, so the score was the FIXED-TARGET score: a run
that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of
-9 is thus "solved in 10 % of the budget". This is trial 242, the best of the three configurations validated.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -9.39 for this configuration, -9.26 for
separable_functions (tuned for 50 variables and 800 evaluations per variable) and -6.57 for GAdapt with a population of 64 and the default
operators; better than the default on all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Every run of this
configuration reached 1e-8. Mean log10 gap per function:

    function                      default configuration     separable_functions     this configuration
    Sphere                        -8.32                     -9.39                   -9.60
    Rastrigin                     -6.40                     -9.15                   -9.16
    Styblinski-Tang               -7.87                     -9.26                   -9.49
    High-Conditioned Elliptic     -2.00                     -9.10                   -9.12
    Levy                          -8.27                     -9.37                   -9.59

The gain over separable_functions is speed: this configuration reaches 1e-8 about 1.4 times faster on average (0.14 in the mean log10).
The search ended on a plateau (the top configurations differ by 0.04), so only the broad features matter: a population of 9, of which 3 are
kept, 2 parents chosen at random and blended; most candidate solutions mutated (70 %) but only about 2 % of their decision variables (on
average fewer than one of 20), a wide normal-distribution step (0.002 to 0.93 of the range, its lower bound decaying
from generation 2.5 on), and no saturation reset.

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=9,
    keep_elitism_percentage=30.99,
    number_of_crossover_parents=2,
    percentage_of_mutation_candidate_solutions=69.95,
    percentage_of_mutation_decision_variables=2.125,
    population_mutation_rate="cost_diversity, random, strict",
    population_mutation_selection="parent_diversity, random",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity, random",
    decision_variable_mutation="cost_diversity, random",
    parent_selection="random",
    parent_pool="survivors",
    parent_diversity_mutation_candidate_solution_sampling="tournament",
    must_mutate_for_same_parents=True,
    variable_columnar_diversity_mutation_decision_variable_sampling="roulette_wheel",
    normal_distribution_mutation_min_std_dev=0.002134,
    normal_distribution_mutation_max_std_dev=0.9336,
    normal_distribution_mutation_min_std_dev_decay_generations=2.5,
    mutation_focus_generations=5.0,
    mutation_focus_exploration_probability=0.3718,
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.5484,
    crossover_min_probability=0.5,
    crossover_max_probability=1.0,
    immigration_number=0,
    ensure_unique_individuals=False,
)
