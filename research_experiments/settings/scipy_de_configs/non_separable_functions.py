"""
SciPy Differential Evolution optimized for the NON-SEPARABLE scalable benchmark functions together: Rosenbrock, Ackley, Griewank, Schwefel 1.2
and Expanded Schaffer F6 (use cases 5 7 8 13 14).

Found by gadapt_hyperparameter_optimization (study scipy-de-nonseparable-50d-shifted: one score for the five functions, 250 trials, scipy
1.17.1; popsize, strategy, the mutation range and recombination were tuned), for shifted functions with 50 variables and a budget of 800
evaluations per variable. Validated on fresh seeds with 20 runs per function (the best of the top 3): the mean log10 gap fell from -0.28 (the
common settings: best1exp, mutation (0.5, 1), recombination 0.7, population 50) to -2.54; Ackley 5.8e-3 -> 1e-8, Griewank 1.8e-3 -> 1.2e-3 (in
the logarithm -3.1 -> -7.4), Rosenbrock 4.4e-2 -> 3.8e-3, Schwefel 1.2 about the same (1.9e4 -> 1.8e4), Expanded Schaffer F6 worse (10.1 -> 20.0).

It is only a little better than the `all_functions` configuration on these five functions (mean log10 gap -2.35 on the same runs): the
difference is within the noise of a five-function comparison (Wilcoxon p = 0.19 against the common settings, 5 functions at best 0.0625). Schwefel
1.2 and Expanded Schaffer F6 stay far from the optimum with every configuration of DE that was tried.

The search stopped at popsize = 1, the lowest value that was allowed (a population of 50 at 50 variables): a smaller population may be better.
Not validated for other numbers of variables, other budgets or rotated functions; popsize is a multiplier of the number of variables. The
population differs from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="currenttobest1bin",
    mutation_low=0.4245,
    mutation_high=0.8107,
    recombination=0.3945,
)
