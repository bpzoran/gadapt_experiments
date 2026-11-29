"""
GAdapt (diversity mutation) optimized for the SEPARABLE benchmark functions together: Sphere, Rastrigin and Styblinski-Tang (sums of
functions of one variable each; Rosenbrock, Ackley and Griewank couple their variables and are not separable). The separable
High-Conditioned Elliptic and Levy (use cases 15 and 16) were added to the experiment afterwards and are not part of this optimization:
the parameters were not tuned for them.

Found by gadapt_hyperparameter_optimization (study separable-50d-shifted-columnar: one score for the three functions, 250 trials,
gadapt 0.5.6, a search space with more ways to use variable_columnar_diversity), for shifted functions with 50 variables and a budget of
800 evaluations per variable. Validated on fresh seeds with 20 runs per function: the mean log10 gap fell from -1.66 (the earlier
hand-set configuration) to -3.37; mean gaps Sphere 1.3e-6, Rastrigin 2.6, Styblinski-Tang 4.5e-5. With 50 runs per function it is better
than the configuration optimized without the extra columnar choices (p < 0.001 on each function).

The operator variable_columnar_diversity helps because the functions are separable: removing it from candidate_solution_mutation made
the gaps 3-8 times worse. The benefit disappears on ROTATED functions (they are no longer separable): there GAdapt reaches gaps of about
160 on Rastrigin and 95 on Styblinski-Tang, whatever the configuration. Use all_functions, or another optimizer, for them.

Not validated for other numbers of variables or other budgets. The population size differs from the common one (--population_size, 64),
so GAdapt does not share its population size with the other strategies.
"""

# The functions this configuration is meant for (use cases: Sphere, Rastrigin, Styblinski-Tang, and the later
# High-Conditioned Elliptic and Levy). They run when neither the run file
# (USE_CASES) nor the command line (--usecase) says which functions to run; those override this list.
USE_CASES = [4, 6, 11, 15, 16]

GADAPT_PARAMETERS = dict(
    population_size=18,
    keep_elitism_percentage=71.07,
    percentage_of_mutation_candidate_solutions=98.55,
    percentage_of_mutation_decision_variables=27.96,
    population_mutation="cost_diversity, variable_columnar_diversity, parent_diversity, random",
    candidate_solution_mutation="variable_columnar_diversity",
    decision_variable_mutation="variable_columnar_diversity, cost_diversity, random",
    crossover_probability=0.4369,
    immigration_number=0,
    crossover="blending, variable_columnar_diversity, cost_diversity",
)
