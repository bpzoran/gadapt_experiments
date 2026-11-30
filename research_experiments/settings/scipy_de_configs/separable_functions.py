"""
SciPy Differential Evolution optimized for the SEPARABLE benchmark functions together: Sphere, Rastrigin and Styblinski-Tang (Rosenbrock,
Ackley and Griewank couple their variables and are not separable). The separable High-Conditioned Elliptic and Levy (use cases 15 and 16)
were added to the experiment afterwards and are not part of this optimization.

Found by gadapt_hyperparameter_optimization (study scipy-de-separable-50d-shifted: one score for the three functions, 250 trials, scipy
1.17.1; popsize, strategy, the mutation range and recombination were tuned), for shifted functions with 50 variables and a budget of 800
evaluations per variable. Validated on fresh seeds with 20 runs per function (the second best of the top 3): the mean log10 gap fell from
-1.50 (the common settings: best1exp, mutation (0.5, 1), recombination 0.7, population 50) to -4.96; mean gaps Sphere 1.5e-4 -> 1e-8,
Styblinski-Tang 5.1e-3 -> 1e-8, Rastrigin 47.5 -> 14.9. All three functions improved, but with only three functions the Wilcoxon test
cannot be significant (p = 0.25).

The very low recombination probability (0.056) makes DE change only a few variables at a time, which suits separable functions. The same
method for the rotated functions chose a much higher one (0.46), so do not use this configuration for them.

The search stopped at popsize = 1, the lowest value that was allowed (a population of 50 at 50 variables): a smaller population may be better.
Not validated for other numbers of variables or other budgets; popsize is a multiplier of the number of variables. The population differs
from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="randtobest1bin",
    mutation_low=0.1015,
    mutation_high=0.5807,
    recombination=0.05617,
)
