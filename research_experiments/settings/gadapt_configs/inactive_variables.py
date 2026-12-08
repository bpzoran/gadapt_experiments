"""
GAdapt (diversity mutation) with COLUMNAR DIVERSITY SELECTION of the variables, for functions in which many variables have no effect on the
cost (use case 17, Rastrigin with inactive variables).

PURPOSE: to show what columnar diversity selection does, against inactive_variables_random, which differs in that selection only. It is NOT
the best configuration for the function at the usual budget, and "auto" never chooses it: use case 17 is separable, so auto gives it the
separable_functions configuration.

HOW IT WORKS. A change of a variable that has no effect costs nothing, so those variables tend to stay diverse. The variables that matter
converge, and the columnar diversity selection mutates the converged ones more often. It needs variables with no effect at all (with a
hundredth of the weight of the others the gain disappeared), very few mutated variables per candidate solution, and a population that is not
tiny.

These are the defaults of GAdapt except: one mutated variable per candidate solution (2 % of 50), its number drawn by "random" (the default
rate "variable_columnar_diversity,random" can raise it to 20 % of the variables), the columnar diversity selection with the tournament
sampling, and a uniform random new value. The values were chosen by hand, not tuned. With other numbers of variables than 50, 2 % is not one
variable.

MEASURED on use case 17, shifted (the instance of the experiments), 50 variables, 10 of them active, 30 runs, median cost (the optimum is 0):

    configuration                 4,000 evaluations    40,000 evaluations
    inactive_variables            2.8                  0.023
    inactive_variables_random     5.7                  0.15
    separable_functions           6.5                  6.5e-6
    all_functions                 4.1                  <= 1e-8

The columnar diversity selection is better than its control at both budgets (Wilcoxon, p < 1e-4). At 40,000 evaluations the tuned
configurations, which do not use it, are far better than both. These values are for a gadapt in which the selection breaks ties between
equal coefficients at random; with gadapt 0.6.3, which does not yet, the same comparison gave 3.4 and 0.015 for inactive_variables (the
tournament sampling used here was not biased by the ties).
"""

# The functions this configuration is meant for (use cases). They run when neither the run file (USE_CASES) nor the command line
# (--usecase) says which functions to run; those override this list.
USE_CASES = [17]

GADAPT_PARAMETERS = dict(
    population_size=32,
    keep_elitism_percentage=50.0,
    percentage_of_mutation_candidate_solutions=50.0,
    percentage_of_mutation_decision_variables=2.0,
    population_mutation_rate="cost_diversity, variable_columnar_diversity",
    population_mutation_selection="parent_diversity",
    candidate_solution_mutation_rate="random",
    candidate_solution_mutation_selection="variable_columnar_diversity",
    decision_variable_mutation="random",
    parent_selection="roulette_wheel",
    variable_columnar_diversity_mutation_decision_variable_sampling="tournament,4",
    crossover="blending",
    crossover_probability_method="fixed",
    crossover_probability=0.5,
    immigration_number=0,
    ensure_unique_individuals=False,
    mutation_focus_generations=None,
)
