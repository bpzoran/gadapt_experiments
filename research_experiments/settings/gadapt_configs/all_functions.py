"""
GAdapt (diversity mutation) optimized for ALL the scalable benchmark functions together: Sphere, Rosenbrock, Rastrigin, Ackley,
Griewank and Styblinski-Tang. Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 13-16) were added to the
experiment afterwards and are not part of this optimization: the parameters were not tuned for them.

Found by gadapt_hyperparameter_optimization (study all-functions-50d: one score for all six functions, 250 trials, gadapt 0.5.6),
for shifted functions with 50 variables and a budget of 800 evaluations per variable (--function_transform shifted
--budget_mode evaluations_per_variable --evaluations_per_variable 800 --variable_numbers 50). Validated on fresh seeds with 20 runs per
function: the mean log10 gap to the optimum fell from -1.72 (the earlier hand-set configuration) to -3.45; better on all six functions,
Griewank only slightly (its mean gap is a little worse, 9.4e-3 against 7.7e-3).

Not validated for other numbers of variables, other budgets, or rotated functions. The population size differs from the common one
(--population_size, 64), so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Styblinski-Tang, and the later
# Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy). They run when neither the run file
# (USE_CASES) nor the command line (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 5, 6, 7, 8, 11, 13, 14, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=30,
    keep_elitism_percentage=59.57,
    percentage_of_mutation_candidate_solutions=76.47,
    percentage_of_mutation_decision_variables=5.496,
    population_mutation="cost_diversity, parent_diversity, random",
    candidate_solution_mutation="random",
    decision_variable_mutation="cost_diversity, random",
    crossover_probability=0.5837,
    immigration_number=0,
    crossover="uniform",
)
