"""
GAdapt (diversity mutation) optimized for the benchmark functions when they are SHIFTED AND ROTATED: Sphere, Rosenbrock, Rastrigin,
Ackley, Griewank and Styblinski-Tang (--function_transform shifted_rotated).

Found by gadapt_hyperparameter_optimization (study all-functions-50d-shifted-rotated: one score for the six functions, 250 trials,
gadapt 0.5.6), for shifted and rotated functions with 50 variables and a budget of 800 evaluations per variable (--budget_mode
evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50). Validated on fresh seeds with 20 runs per function
against the earlier hand-set configuration (the mean log10 gap fell from -0.27 to -1.20):

    function           earlier configuration     this configuration
    Sphere             7.3e-5                    3.1e-7
    Rosenbrock         0.82                      0.014
    Griewank           2.6e-2                    5.5e-3
    Rastrigin          91.7                      179.5   (worse)
    Ackley             2.58                      4.20    (worse)
    Styblinski-Tang    96.7                      95.4    (no change)

The evidence for this configuration is weak. It is better on three functions, worse on two and unchanged on one (Wilcoxon p = 0.44),
and the three best configurations of the study differ little. The score is a mean of log10 gaps, so the large gains on the easy
functions outweigh the losses on Rastrigin and Ackley. GAdapt does badly on rotated functions in general: its operators work on one
variable at a time, which helps only when the function is (nearly) separable (see separable_functions). On rotated Rastrigin and
Styblinski-Tang the gaps stay around 100 whatever the configuration, so another optimizer may suit those functions better. Sphere is
rotation-invariant: rotating it does not change it.

Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 13-16) were added to the experiment after this
optimization and are not part of it: the parameters were not tuned for them.

Not validated for other numbers of variables, other budgets, or --function_transform rotated (rotation without a shift). The
population size differs from the common one (--population_size, 64), so GAdapt does not share its population size with the other
strategies.
"""

# The functions this configuration is meant for (use cases: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, and the later
# Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy). They run
# when neither the run file (USE_CASES) nor the command line (--usecase) says which functions to run; those override this list. Only these
# functions are rotated; the others (Beale, Himmelblau, Booth, the trigonometric ones) are not transformed.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=16,
    keep_elitism_percentage=58.04,
    percentage_of_mutation_candidate_solutions=99.49,
    percentage_of_mutation_decision_variables=5.248,
    population_mutation="cost_diversity, parent_diversity, random",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    crossover_probability=0.6811,
    immigration_number=0,
    crossover="blending, variable_columnar_diversity, cost_diversity",
)
